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
# # Module: region similarity
#
# If transcripts are spread evenly within a cell, different parts of the cell should have a similar
# gene expression. If they do not, transcripts of neighbouring cells may have been assigned to the
# cell. The region similarity module (`rs`) compares the transcripts of different parts of each cell.
#
# <center>
#  <img src='../_static/img/docs/region_similarity.png' width='90%' />
# </center>
#
# Regions with few transcripts can look different by chance.
# SegTraQ therefore subtracts the similarity expected by chance,
# estimated by randomly redistributing each cell's transcripts between
# its regions. A score around 0 means 'as expected'.
# A small p-value (for example below 0.05) means that random
# redistributions rarely give a similarity this low,
# so the difference between the regions is unlikely to be due to chance alone.
#
# We use a crop of a Xenium human breast cancer sample. Most metrics need nucleus boundaries.

# %%
import logging
import warnings

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import spatialdata_plot  # noqa: F401  (adds the .pl accessor to SpatialData)

import segtraq

warnings.filterwarnings("ignore")
logging.getLogger("spatialdata_plot._logging").setLevel(logging.ERROR)  # grey cells are explained below
segtraq.settings.n_jobs = 1  # number of CPU cores

sdata = segtraq.datasets.xenium_breast()
st = segtraq.SegTraQ(sdata)

# %% [markdown]
# We plot the results in a 150 µm × 150 µm window of the crop. The helper function below draws
# the cells in this window and colours them by a metric,
# on top of nuclei (or cell centers) and transcripts of selected `genes`:

# %%
PX_PER_UM = 1 / 0.2125
x0, y0, size = 2330.125 * PX_PER_UM, 1755.0625 * PX_PER_UM, 150 * PX_PER_UM

# marker transcripts stromal cells
GENES = {"LUM": "#1b7837", "POSTN": "#1b7837"}

# outline drawn on top of the cells: the cell centres that the border admixture score compares with the
# border (stored by border_admixture_score), nuclei for the other metrics
OUTLINES = {"border_admixture_score": "cell_centers"}


def plot_cells(columns, titles, cmap="viridis", centred=False, genes=None):
    window = st.sdata.query.bounding_box(
        axes=("x", "y"),
        min_coordinate=[x0, y0],
        max_coordinate=[x0 + size, y0 + size],
        target_coordinate_system="global",
    )
    fig, axes = plt.subplots(1, len(columns), figsize=(6 * len(columns), 4))
    for ax, column, title in zip(axes, columns, titles, strict=True):
        norm = None
        if centred:  # symmetric colour scale around 0
            limit = np.nanpercentile(np.abs(window.tables["table"].obs[column].astype(float)), 99)
            norm = mpl.colors.Normalize(-limit, limit)
        plot = window.pl.render_shapes(
            "cell_boundaries", color=column, cmap=cmap, norm=norm, outline_alpha=1, outline_width=0.3
        ).pl.render_shapes(  # nuclei as black outlines on top of the cells
            OUTLINES.get(column, "nucleus_boundaries"),  # nuclei or cell centres as black outlines on top of the cells
            fill_alpha=0,
            outline_alpha=1,
            outline_color="black",
            outline_width=0.4,
        )
        if genes:  # marker transcripts on top
            plot = plot.pl.render_points(
                "transcripts", color="feature_name", groups=list(genes), palette=list(genes.values()), size=1.5
            )
        plot.pl.show(ax=ax, title=title, colorbar_params={"label": ""})
        ax.set(xlim=(x0, x0 + size), ylim=(y0 + size, y0), xticks=[], yticks=[], xlabel="", ylabel="")
    plt.tight_layout()
    plt.show()


# %% [markdown]
# ## Overlap of cell and nucleus
#
# `match_nuclei_to_cells` matches each cell to the nucleus it overlaps most and measures the overlap:
#
# - `nucleus_fraction`: the fraction of the nucleus covered by the cell. A low value means that the
#   cell covers only part of a nucleus (e.g. due to oversegmentation).
# - `iou`: intersection over union of cell and nucleus. A low value means that the cell extends far
#   beyond the nucleus.
# - `num_nuclei`: the number of nuclei the cell overlaps.

# %%
st.rs.match_nuclei_to_cells()
st.sdata.tables["table"].obs[["num_nuclei", "iou", "nucleus_fraction"]].describe().round(2)

# %%
plot_cells(["iou", "nucleus_fraction"], ["IoU", "Nucleus fraction"])

# %% [markdown]
# Xenium grows cells from the nuclei, so the nucleus fraction is close to 1 for most cells.
#
# ## Nucleus and cell
#
# `similarity_nucleus_cell` compares the transcripts of the whole cell with those in its nucleus. A
# negative score means that the two are less similar than expected, for example because transcripts
# of a neighbouring cell were assigned to the cell.

# %%
_ = st.rs.similarity_nucleus_cell()

# %% [markdown]
# ## Nucleus and cytoplasm
#
# `similarity_nucleus_cytoplasm` splits the transcripts of each cell into two parts:
# those in the part of the cell that overlaps its nucleus,
# and those in the rest of the cell (the cytoplasm).
# It then compares the two parts.
# Unlike the nucleus-cell similarity, the two parts share no transcripts,
# so the comparison is not inflated by transcripts counted in both.
# A low value indicates that the two parts are less similar than expected,
# which can be due to transcripts of neighbouring cells in the cytoplasm,
# but also to real differences between nucleus and cytoplasm,
# for example genes whose transcripts stay mostly in the nucleus.

# %%
_ = st.rs.similarity_nucleus_cytoplasm()

# %% [markdown]
# ## Border admixture
#
# A cell border can differ from the cell centre for many reasons. `border_admixture_score` asks
# whether the border is better explained as a mixture of the cell centre and the neighbouring cells:
#
# $$
# p_{\text{border}} \approx (1 - \alpha)\,p_{\text{centre}} + \alpha\,p_{\text{neighbourhood}}
# $$
#
# The score is how much better this mixture describes the border than the centre alone, minus the improvement expected
# by chance. Positive values mean that the border looks more like the neighbourhood than expected.
# This metric does not need nucleus boundaries.
#
# Cells are not evaluated (NaN) if the centre, the border or the neighbourhood contains fewer than 10 transcripts,
# or if these three parts together contain fewer than 5 genes.

# %%
scores = st.rs.border_admixture_score()
scores.dropna().head()

# %%
residuals = {
    "similarity_nucleus_cell": "Nucleus-cell similarity",
    "similarity_nucleus_cytoplasm": "Nucleus-cytoplasm similarity",
    "border_admixture_score": "Border admixture",
}
obs = st.sdata.tables["table"].obs
fig, axes = plt.subplots(1, 3, figsize=(12, 3))
for ax, (column, label) in zip(axes, residuals.items(), strict=True):
    ax.hist(obs[column].dropna(), bins=50, color="#99a3b5")
    ax.axvline(0, color="black", ls="--", lw=1)
    ax.set(xlabel=label, ylabel="Cells")
    ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.show()

# %% [markdown]
# In the window below, we show transcripts of two example genes (LUM, POSTN).
# We can see that they are often not aligned with the inferred cell boundaries.
#
# Cells are plotted on top of nuclei for nucleus-based metrics and cell centers for the border admixture score.
# Grey cells are not evaluated, for example because they have too few transcripts or no nucleus.

# %%
plot_cells(list(residuals), list(residuals.values()), cmap="coolwarm", centred=True, genes=GENES)

# %% [markdown]
# ## Run the whole module
#
# `run_region_similarity` computes all of the above in one call.

# %%
st = segtraq.SegTraQ(segtraq.datasets.xenium_breast())
st.run_region_similarity()
st.sdata.tables["table"].obs.filter(regex="iou|nucleus_fraction|similarity|admixture").head()
