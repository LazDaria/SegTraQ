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
# # Module: point statistics
#
# Transcripts that spill over from a neighbouring cell lie near the cell border. The point
# statistics module (`ps`) describes where the transcripts of a cell lie relative to its centre, its
# membrane and its nucleus. This can be done for all transcripts or for selected genes and cell
# types.
#
# <center>
#  <img src='../_static/img/docs/point_statistics.png' width='90%' />
# </center>
#
# We compare two segmentations of the same crop of a Xenium human breast cancer sample: the default
# Xenium segmentation and Proseg. As an example gene we use ERBB2, a marker of DCIS2 tumour cells.

# %%
import warnings

import spatialdata as sd
from spatialdata.transformations import get_transformation, set_transformation

import segtraq

warnings.filterwarnings("ignore")
segtraq.settings.n_jobs = 1  # number of CPU cores

xenium = segtraq.datasets.xenium_breast()
proseg = segtraq.datasets.proseg_breast(raw=True)  # as written by Proseg, see the loading data tutorial

# Proseg writes no nucleus boundaries. We copy those of the Xenium object (same sample, stored in µm
# like the Proseg coordinates) and give them the transformation of the Proseg cells.
nuclei = sd.deepcopy(xenium.shapes["nucleus_boundaries"])
set_transformation(nuclei, get_transformation(proseg.shapes["cell_boundaries"], get_all=True), set_all=True)
proseg.shapes["nucleus_boundaries"] = nuclei

st = {
    "Xenium": segtraq.SegTraQ(xenium),
    "Proseg": segtraq.SegTraQ(
        proseg,
        images_key=None,
        tables_cell_id_key="cell",
        tables_area_key=None,
        tables_centroid_x_key="centroid_x",
        tables_centroid_y_key="centroid_y",
        points_cell_id_key="assignment",
        points_gene_key="gene",
        points_background_id=None,
        points_x_key="observed_x",  # measured positions (Proseg stores the moved ones in x, y, z)
        points_y_key="observed_y",
        points_z_key="observed_z",
        shapes_cell_id_key="cell",
        nucleus_shapes_cell_id_key="cell_id",
    ),
}

# %% [markdown]
# The metrics can be restricted to cell types with `cell_type_key` and `cell_type_query`. We transfer
# cell types from a breast cancer reference.

# %%
adata_ref = segtraq.datasets.reference("breast")
for s in st.values():
    s.run_label_transfer(adata_ref, ref_cell_type="celltype_major")

# %% [markdown]
# Reference data is not required for this module. The metrics below can also be computed across all cells.

# %% [markdown]
# ## Centroid offset
#
# `centroid_offset` measures how far the mean position of a cell's transcripts is from the
# centroid of the cell (or of its nucleus, `centroid_region='nucleus'`). Transcripts spread evenly
# over the cell give a small offset, even if they lie far from the centroid. A large offset means
# that the transcripts are concentrated in one part of the cell, for example because transcripts of a
# neighbouring cell were assigned to it on one side. The offset is divided by the square root of the
# cell area, so that cells of different size can be compared.
#
# Proseg assigns transcripts that lie outside its cell boundaries. With
# `restrict_to_within_boundary=True`, only transcripts inside the cell are used.

# %%
for restrict in [False, True]:
    df = st["Proseg"].ps.centroid_offset(genes="ERBB2", restrict_to_within_boundary=restrict)
    print(f"restrict_to_within_boundary={restrict}:")
    print(df.describe().round(3).iloc[:, -1:], "\n")

# %% [markdown]
# ## Distance to the membrane
#
# `distance_to_membrane` gives the mean distance of a cell's transcripts to its boundary (or to its
# nucleus boundary, `membrane_region='nucleus'`). Distances are signed: positive inside the cell,
# negative outside.

# %%
df = st["Xenium"].ps.distance_to_membrane(genes="ERBB2", cell_type_query="DCIS2")
df.head()

# %% [markdown]
# ## Transcripts in compartments
#
# `percentage_transcripts_in_compartments` gives, per cell, the percentage and count of transcripts in the
# nucleus, in the cytoplasm and outside the cell. It needs nucleus boundaries.
#
# A transcript can be assigned to a cell and still lie outside its boundary.
# Xenium assigns transcripts using its segmentation masks
# (raster images, stored as `labels` in SpatialData),
# and the boundary polygons (stored as `shapes`) are only simplified
# versions of these masks. Proseg moves transcripts towards the cell
# it assigns them to, so it can assign transcripts whose measured position
# lies outside the cell boundary, for example because they leaked out
# of the cell. Because we pass the measured positions
# (`observed_x`, `observed_y`) to SegTraQ, these transcripts are
# counted as outside the cell.

# %%
for method, s in st.items():
    df = s.ps.percentage_transcripts_in_compartments(genes="ERBB2")
    print(method)
    print(df.filter(like="perc_").mean().round(1), "\n")

# %% [markdown]
# ## Membrane distance skewness
#
# `membrane_distance_skewness` measures the asymmetry of the distances of a cell's transcripts to its
# boundary, using transcripts inside the cell. Positive values mean that transcripts accumulate near
# the membrane, negative values that they accumulate in the interior. Cells with fewer than
# `min_transcripts` transcripts are not evaluated.

# %%
for method, s in st.items():
    df = s.ps.membrane_distance_skewness(min_transcripts=5)
    print(method, df.iloc[:, -1].describe().round(2).to_dict())

# %%
_ = segtraq.pl.boxplot(st, celltype_col="transferred_cell_type", value_key=df.columns[-1])

# %% [markdown]
# ## Run the whole module
#
# `run_point_statistics` computes all metrics in one call, for all genes and cell types by default.

# %%
st_xenium = segtraq.SegTraQ(segtraq.datasets.xenium_breast())
st_xenium.run_point_statistics()
st_xenium.sdata.tables["table"].obs.iloc[:, -6:].head()
