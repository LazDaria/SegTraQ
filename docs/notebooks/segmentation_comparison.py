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
# # Comparing segmentation methods on Xenium data
#
# Different segmentation methods assign the same transcripts to cells in different ways.
# SegTraQ can be used to compare the segmentation quality of different methods.
#
# We compare two segmentations of a Xenium human breast cancer sample (GEO GSM9509160): the
# default Xenium segmentation (nucleus expansion) and Proseg. We use a 450 µm crop, about 2,000
# cells.
#
# We use the Proseg object as Proseg writes it (see [Loading data](io.ipynb)). Proseg removes
# low-quality transcripts and control probes, so its object contains fewer transcripts than the
# Xenium object. Metrics that depend on the transcript total, such as the percentage of unassigned
# transcripts, are therefore computed from different totals for the two methods. The
# [appendix](harmonising_methods.ipynb) shows how to give both objects the same transcripts.

# %%
import warnings

import numpy as np
import pandas as pd
import spatialdata as sd
import spatialdata_plot  # noqa: F401  (adds the .pl accessor to SpatialData)
from spatialdata.transformations import get_transformation, set_transformation

import segtraq

warnings.filterwarnings("ignore")
segtraq.settings.n_jobs = 1  # number of CPU cores

# %% [markdown]
# ## Load the data

# %%
xenium = segtraq.datasets.xenium_breast()
proseg = segtraq.datasets.proseg_breast(raw=True)
for name, sdata in {"Xenium": xenium, "Proseg": proseg}.items():
    print(f"{name}: {len(sdata.points['transcripts']):,} transcripts")

# %% [markdown]
# Proseg writes no nucleus boundaries. To be able to compute nucleus-based metrics,
# we copy it from the Xenium object (same sample, stored in µm
# like the Proseg coordinates) and give it the transformation of the Proseg cells.

# %%
nuclei = sd.deepcopy(xenium.shapes["nucleus_boundaries"])
set_transformation(nuclei, get_transformation(proseg.shapes["cell_boundaries"], get_all=True), set_all=True)
proseg.shapes["nucleus_boundaries"] = nuclei

proseg

# %% [markdown]
# ## Run SegTraQ
#
# The Xenium object uses the SegTraQ defaults. Proseg names cells and genes differently, so we pass
# the keys. Proseg also assigns every transcript a cell ID column, with missing values for
# transcripts outside cells (`points_background_id=None`). Proseg stores the positions to which it
# moved the transcripts in `x`, `y` and `z`, so we pass the measured positions (`observed_x`,
# `observed_y`, `observed_z`).

# %%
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
        points_x_key="observed_x",
        points_y_key="observed_y",
        points_z_key="observed_z",
        shapes_cell_id_key="cell",
        nucleus_shapes_cell_id_key="cell_id",
    ),
}

# %% [markdown]
# For the supervised metrics we use a breast cancer scRNA-seq reference (Janesick et al.),
# subsampled to at most 500 cells per cell type. The slow RCTD contamination metric is off by
# default (see the [supervised module](supervised.ipynb)).

# %%
adata_ref = segtraq.datasets.reference("breast")

for method, s in st.items():
    print(method)
    s.run_all(adata_ref=adata_ref, ref_cell_type="celltype_major")

# %% [markdown]
# ## Cells coloured by cell type
#
# SegTraQ transfers cell types from the reference to the cells (`transferred_cell_type`). Cells with
# fewer than 10 transcripts or 5 genes are not labelled (grey).

# %%
for method, s in st.items():
    (
        s.sdata.pl.render_shapes(
            "cell_boundaries", color="transferred_cell_type", outline_color="black", outline_width=0.5
        )
        .pl.render_shapes("nucleus_boundaries", fill_alpha=0.0, outline_color="black", outline_width=0.5)
        .pl.show(title=str(method))
    )

# %% [markdown]
# `segtraq.pl.celltype_proportions` compares the cell-type composition of the whole crop between the
# methods.

# %%
_ = segtraq.pl.celltype_proportions(
    st,
    celltype_col="transferred_cell_type",
    missing_label="unlabelled",
)

# %% [markdown]
# Proseg segmentation is transcript-informed and not limited to a fixed distance around the nucleus.
# Cells are therefore more varied in shape.
#
# ## Compare cells with the same number of transcripts
#
# Many metrics depend on the number of transcripts per cell: with more transcripts, more
# transcripts of a neighbouring cell can be mixed in. A method that makes larger cells can look
# worse only because its cells contain more transcripts. We therefore compare cells with similar
# numbers of transcripts.
#
# `segtraq.pl.metric_by_depth` pools the cells of both methods and splits them into bins with the
# same number of cells (by default eight bins, the octiles of transcripts per cell; set with
# `n_bins`). Within each bin it shows the mean of each metric per method. The size of each dot shows
# the percentage of the method's cells in that bin, so that bins with few cells of a method stand
# out. Bins with fewer than 30 cells with a value are not shown (`min_cells`).

# %%
_ = segtraq.pl.metric_by_depth(
    st,
    metrics={
        "marker_balanced_accuracy": "Marker balanced accuracy",
        "contamination_strength": "Contamination strength",
        "border_admixture_score": "Border admixture",
        "similarity_top_bottom": "Top-bottom similarity",
    },
    directions={
        "marker_balanced_accuracy": +1,
        "contamination_strength": -1,
        "border_admixture_score": -1,
        "similarity_top_bottom": +1,
    },
)

# %% [markdown]
# ↑ higher is better, ↓ lower is better. Bands show 95 % confidence intervals.
#
# ## Summary table
#
# Finally, we summarise each method with one value per metric: the mean over cells for per-cell
# metrics, and the stored value for sample-level metrics. The better value of each metric is shown
# in bold.

# %%
SUMMARY = {  # label: (where, key, aggregation, +1 / -1 / 0 for no preferred direction)
    "Unassigned transcripts (%)": ("uns", "perc_unassigned_transcripts", None, -1),
    "Transcripts per cell": ("obs", "transcript_count", "mean", +1),
    "Genes per cell": ("obs", "gene_count", "mean", +1),
    "Cells": ("uns", "num_cells", None, 0),
    "Nucleus fraction": ("obs", "nucleus_fraction", "mean", +1),
    "IoU with nucleus": ("obs", "iou", "mean", +1),
    "Cell area (µm², median)": ("obs", "cell_area", "median", 0),
    "Marker balanced accuracy": ("obs", "marker_balanced_accuracy", "mean", +1),
    "Contamination strength": ("obs", "contamination_strength", "mean", -1),
    "Border admixture": ("obs", "border_admixture_score", "mean", -1),
    "Top-bottom similarity": ("obs", "similarity_top_bottom", "mean", +1),
    "Cell-type connectedness": ("uns", "connectedness_transferred_cell_type", None, +1),
    "Cell-type silhouette score": ("uns", "silhouette_score_transferred_cell_type", None, +1),
}


def summary_value(table, where, key, aggregation):
    if where == "uns":
        return float(np.asarray(table.uns[key])) if key in table.uns else np.nan
    return table.obs[key].agg(aggregation) if key in table.obs else np.nan


summary = pd.DataFrame(
    {
        method: {label: summary_value(s.sdata.tables["table"], *spec[:3]) for label, spec in SUMMARY.items()}
        for method, s in st.items()
    }
)


def bold_best(row):
    direction = SUMMARY[row.name][3]
    if direction == 0 or row.isna().all():
        return [""] * len(row)
    best = row.max() if direction > 0 else row.min()
    return ["font-weight: bold" if v == best else "" for v in row]


summary.style.apply(bold_best, axis=1).format("{:.3g}")

# %% [markdown]
# In this crop:
#
# - Xenium assigns almost all transcripts to cells; Proseg leaves about 6 % of its transcripts
#   outside cells. This percentage is computed from fewer transcripts for Proseg, which left out
#   low-quality transcripts (see above). Xenium has more transcripts and gene per cell.
# - Proseg cells overlap less with the nuclei (nucleus fraction, IoU), because Proseg does not
#   grow cells from the nuclei by a fixed distance.
# - Proseg cells are purer: higher marker balanced accuracy, higher top-bottom similarity, higher
#   connectedness and silhouette score, lower contamination strength and lower
#   border admixture, also at the same number of transcripts per cell.
#
# Which method is preferable depends on the downstream analysis. For example, cell typing needs pure
# cells, while some analyses benefit from higher transcript coverage.

# %% [markdown]
#
