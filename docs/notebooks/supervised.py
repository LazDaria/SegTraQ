# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.5
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Module: supervised
# 
# In spatial data, transcripts can end up in the wrong cell, for example through diffusion or
# segmentation errors. Cells then partly look like their neighbours. The supervised module (`sp`)
# compares the cells with a single-cell RNA-seq reference with known cell types, and measures:
# 
# - how well each cell matches the markers of its cell type,
# - how much it expresses markers of neighbouring cell types,
# - how mixed its expression profile is.
# 
# <center>
#  <img src='../_static/img/docs/supervised.png' width='90%' />
# </center>
# 
# We use a crop of a Xenium human breast cancer sample and a breast cancer scRNA-seq reference
# (Janesick et al.), subsampled to at most 500 cells per cell type.

# %%
import warnings

import pandas as pd
import spatialdata_plot  # noqa: F401  (adds the .pl accessor to SpatialData)

import segtraq

warnings.filterwarnings("ignore")
segtraq.settings.n_jobs = 1  # number of CPU cores

sdata = segtraq.datasets.xenium_breast()
st = segtraq.SegTraQ(sdata)
adata_ref = segtraq.datasets.reference("breast")  # raw counts in .X

# %% [markdown]
# ## Transfer cell types
# 
# `run_label_transfer` gives each cell the reference cell type whose mean expression correlates best
# with the cell (Pearson correlation). Cells with fewer than 10 transcripts or 5 genes are not
# labelled; change this with `tx_min` and `gn_min`. The labels are stored in
# `obs["transferred_cell_type"]`.

# %%
st.run_label_transfer(adata_ref, ref_cell_type="celltype_major")
st.sdata.tables["table"].obs["transferred_cell_type"].value_counts()

# %% [markdown]
# The cell types in a 150 µm window:

# %%
st.sdata.pl.render_shapes("cell_boundaries", color="transferred_cell_type").pl.show()

# %% [markdown]
# ## Markers from the reference
# 
# The metrics below use **positive markers** (genes expressed in a cell type) and **negative
# markers** (genes off in a cell type but on in others). `markers_from_reference` finds them by
# comparing all pairs of cell types in the reference (differential expression, `mode="de"`, or AUC,
# `mode="auc"`). A gene is a positive marker if it is up in at least half of the comparisons
# (`vote_fraction_pos`) and detected in at least 10 % of the cells of the type (`min_pos_frac`). It is
# a negative marker of a cell type if it is detected in at most 5 % of its cells (`max_neg_frac`)
# and up in another type. The markers are stored in `uns["segtraq_markers"]` and used by default.

# %%
markers = st.markers_from_reference(adata_ref, ref_cell_type="celltype_major")
pd.DataFrame({ct: {"positive": len(m["positive"]), "negative": len(m["negative"])} for ct, m in markers.items()}).T

# %% [markdown]
# ## Marker balanced accuracy
# 
# `marker_balanced_accuracy` is the mean of two fractions:
# 
# - the fraction of positive markers of the cell's type that the cell expresses,
# - the fraction of relevant negative markers that the cell does not express. Relevant are negative
#   markers that are positive markers of the cell types around the cell and are expressed in at least one of these neighbouring cells (`require_neighbor_expression=True` by default).
# 
# High values mean that the cell expresses its own markers and not those of its neighbours. The
# neighbours are found with a Delaunay graph of the cell centroids.
# 
# Two further columns show how many markers each value is based on:
# 
# - `n_evaluated_positive_markers`: the number of positive markers of the cell's type,
# - `n_evaluated_negative_markers`: the number of relevant negative markers of the cell.
# 
# Cells without relevant negative markers, for example cells surrounded only by cells of the same
# type, missing values (NaN). 

# %%
mba = st.sp.marker_balanced_accuracy(cell_type_key="transferred_cell_type")
mba.head()

# %% [markdown]
# ## Contamination strength
# 
# `contamination_strength` is the fraction of a cell's transcripts that come from genes that are
# negative markers of its type and positive markers of a neighbouring type expressed nearby. It
# also returns, for each pair of cell types, the mean contamination of the target by the source
# (`uns["contamination_strength_matrix"]`) and the number of target cells that could be evaluated
# (`uns["contamination_evaluable_cells_matrix"]`).
# 
# `segtraq.pl.contamination_matrix` shows both: the colour of each bubble is the mean contamination
# strength of the target cell type by the source cell type, and its size the number of target cells
# that could be evaluated. Pairs with fewer than 10
# evaluable cells are not shown (`min_evaluable_cells`).

# %%
st.sp.contamination_strength(cell_type_key="transferred_cell_type")
_ = segtraq.pl.contamination_matrix(st)

# %% [markdown]
# ## RCTD contamination
# 
# `rctd_contamination` fits each cell as a mixture of all reference cell types with
# [RCTD](https://doi.org/10.1038/s41587-021-00830-w) (Python implementation
# [rctd-py](https://github.com/p-gueguen/rctd-py)). The score is 1 minus the weight of the main cell
# type: 0 means one cell type explains the cell, higher values mean a mixed profile. It needs neither
# transferred labels nor markers.
# 
# RCTD has a longer runtime, especially without a GPU, so `run_supervised` and `run_all` skip it unless
# `run_rctd=True`.

# %%
rctd = st.sp.rctd_contamination(adata_ref=adata_ref, ref_cell_type="celltype_major")
rctd.head()

# %% [markdown]
# ## Mutually exclusive co-expression
# 
# `mutually_exclusive_coexpression_rate` takes marker pairs that are rarely expressed together in
# the reference and tests, with Fisher's exact test, whether they are expressed together in the
# spatial cells more often than expected. For each pair, the spatial cells are counted in four
# groups:
# 
# - `a`: cells that express both genes,
# - `b`: cells that express only the first gene,
# - `c`: cells that express only the second gene,
# - `d`: cells that express neither gene.
# 
# The odds ratio compares how often the two genes appear together with how often they appear apart:
# 
# $$
# \text{odds ratio} = \frac{a \cdot d}{b \cdot c}
# $$
# 
# An odds ratio above 1 with a small adjusted p-value means that the two genes, which should be
# exclusive, often appear in the same cell. `coexpression_fraction` is the fraction of all cells
# that express both genes.
# 
# In this small crop, only a few cells express both genes of a pair, and many pairs are tested, so
# the adjusted p-values are rarely below 0.05.

# %%
mecr = st.sp.mutually_exclusive_coexpression_rate(adata_ref=adata_ref, ref_cell_type="celltype_major")
mecr.sort_values("pvalue_adj").head()

# %% [markdown]
# ## Per cell type
# 
# `segtraq.pl.boxplot` shows a per-cell metric for each cell type. It takes a dictionary of SegTraQ
# objects, so that several segmentation methods can be shown side by side.

# %%
for column in ["marker_balanced_accuracy", "contamination_strength", "rctd_contamination"]:
    _ = segtraq.pl.boxplot({"Xenium": st}, celltype_col="transferred_cell_type", value_key=column)

# %% [markdown]
# ## Run the whole module
# 
# `run_supervised` runs label transfer, marker detection and all metrics in one call. Add
# `run_rctd=True` to include RCTD.

# %%
st = segtraq.SegTraQ(segtraq.datasets.xenium_breast())
st.run_supervised(adata_ref=adata_ref, ref_cell_type="celltype_major")
st.sdata.tables["table"].obs.filter(regex="cell_type|marker|contamination").head()


