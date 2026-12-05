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
# # Module: volume
#
# Tissue sections are about 5 to 10 µm thick, so cells can lie on top of each other. A 2D segmentation
# then assigns the transcripts of two stacked cells to one cell. The volume module (`vl`) uses the z
# positions of the transcripts to detect such cells.
#
# <center>
#  <img src='../_static/img/docs/volume.png' width='90%' />
# </center>
#
# We compare two segmentations of the same crop of a Xenium human breast cancer sample: the default
# Xenium segmentation (2D) and Proseg, which models cells in 3D. We load the Proseg object as Proseg
# writes it and add its cell boundaries per z layer, as in the [loading data tutorial](io.ipynb).

# %%
import gzip
import json
import warnings

import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from spatialdata.models import ShapesModel

import segtraq

warnings.filterwarnings("ignore")
segtraq.settings.n_jobs = 1  # number of CPU cores


def load_proseg():
    """Proseg object as written by Proseg, with the cell boundaries per z layer."""
    proseg = segtraq.datasets.proseg_breast(raw=True)
    with gzip.open(
        segtraq.datasets.proseg_breast_cell_layers(), "rt"
    ) as f:  # replace with your path/to/cell-polygons-layers.geojson.gz
        layers = gpd.GeoDataFrame.from_features(json.load(f)["features"])
    for layer, polygons in layers.groupby("layer"):
        proseg.shapes[f"cell_boundaries_z{layer}"] = ShapesModel.parse(polygons.set_index("cell")[["geometry"]])
    return proseg


PROSEG_KEYS = dict(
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
    nucleus_shapes_key=None,
)

st = {
    "Xenium": segtraq.SegTraQ(segtraq.datasets.xenium_breast()),
    "Proseg": segtraq.SegTraQ(load_proseg(), **PROSEG_KEYS),
}
adata_ref = segtraq.datasets.reference("breast")
for s in st.values():
    s.run_label_transfer(adata_ref, ref_cell_type="celltype_major")

# %% [markdown]
# ## Top-bottom similarity
#
# A single cell should have a similar expression at its top and at its bottom. Two stacked cells of
# different types do not. `similarity_top_bottom` takes the transcripts in the lowest and highest
# 30 % of each cell's z range and compares their expression (cosine similarity). As in the
# [region similarity module](region_similarity.ipynb), the score is the difference to the similarity
# expected by chance: negative values mean that top and bottom are less similar than expected, and
# the a low p-value means that the difference between the regions is unlikely to be due to chance alone.
#
# The tissue is often not perfectly flat. By default, this global z drift is removed first
# (`correct_z_drift=True`).

# %%
for method, s in st.items():
    s.vl.similarity_top_bottom()
    obs = s.sdata.tables["table"].obs
    significant = (obs["similarity_top_bottom_p_value"] < 0.05).sum()
    print(f"{method}: {obs['similarity_top_bottom'].notna().sum()} cells evaluated, {significant} with p < 0.05")

# %%
fig, ax = plt.subplots(figsize=(5, 3))
for method, s in st.items():
    ax.hist(s.sdata.tables["table"].obs["similarity_top_bottom"].dropna(), bins=50, alpha=0.6, label=method)
ax.axvline(0, color="black", ls="--", lw=1)
ax.set(xlabel="Top-bottom similarity", ylabel="Cells")
ax.legend(frameon=False)
ax.spines[["top", "right"]].set_visible(False)
plt.show()

# %% [markdown]
# ## Heterotypic overlap
#
# Proseg stores cell boundaries per z layer (`cell_boundaries_z0`, `cell_boundaries_z1`, ...).
# `fraction_heterotypic_overlap` takes the largest boundary of each cell and measures how much of it
# overlaps with cells of another type in other z layers:
#
# - `heterotypic_overlap_area`: the overlapping area,
# - `heterotypic_overlap_fraction`: the same area divided by the cell area.
#
# This shows where Proseg places cells of different types on top of each other. It cannot be computed
# for 2D segmentations such as Xenium.

# %%
proseg = st["Proseg"]
layers = sorted(k for k in proseg.sdata.shapes if k.startswith("cell_boundaries_z"))
print(layers)
proseg.vl.fraction_heterotypic_overlap(shapes_key_list=layers)
proseg.sdata.tables["table"].obs[["heterotypic_overlap_area", "heterotypic_overlap_fraction"]].describe().round(2)

# %% [markdown]
# Very small cells can have a high fraction even if the overlap is small, so the area is often more
# informative.
#
# The plot shows the z layers around the cell with the largest heterotypic
# overlap (red outline), with cells coloured by cell type, and the heterotypic overlap area of
# the cells.

# %%
obs = proseg.sdata.tables["table"].obs.set_index(proseg.sdata.tables["table"].obs["cell"].astype(str))
cell = obs["heterotypic_overlap_area"].idxmax()
cells = proseg.sdata.shapes["cell_boundaries"]
x, y = cells.geometry[cells.index.astype(str) == cell].iloc[0].centroid.coords[0]
half = 20  # window of 40 µm around the cell

cell_types = sorted(obs["transferred_cell_type"].dropna().unique())
palette = dict(zip(cell_types, plt.get_cmap("tab20").colors, strict=False))


def draw(ax, key, column, title, **kwargs):
    gdf = proseg.sdata.shapes[key].cx[x - half : x + half, y - half : y + half].copy()
    gdf[column] = obs[column].reindex(gdf.index.astype(str)).to_numpy()
    if column == "transferred_cell_type":
        gdf.plot(ax=ax, color=gdf[column].map(palette).fillna("#d9d9d9"), edgecolor="black", lw=0.3)
    else:
        gdf.plot(ax=ax, column=column, edgecolor="black", lw=0.3, **kwargs)
    ax.plot(x, y, marker="x", color="red", markersize=10, markeredgewidth=2)  # centre of the selected cell
    ax.set(xlim=(x - half, x + half), ylim=(y + half, y - half), xticks=[], yticks=[], title=title)


fig, axes = plt.subplots(1, len(layers) + 1, figsize=(4 * (len(layers) + 1), 4.5), layout="constrained")
for ax, key in zip(axes, layers, strict=False):
    draw(ax, key, "transferred_cell_type", f"z layer {key.removeprefix('cell_boundaries_z')}")
draw(
    axes[-1],
    "cell_boundaries",
    "heterotypic_overlap_area",
    "Heterotypic overlap area\n(projection)",
    legend=True,
    legend_kwds={"shrink": 0.8},
)
fig.legend(
    handles=[Patch(color=c, label=t) for t, c in palette.items()] + [Patch(color="#d9d9d9", label="no cell type")],
    loc="outside lower center",
    ncol=7,
    frameon=False,
    fontsize=8,
)
plt.show()

# %% [markdown]
# ## Vertical signal integrity
#
# [ovrlpy](https://doi.org/10.1038/s41587-026-03004-8) identifies regions where transcript
# neighborhoods in the top and bottom part of the tissue section differ in composition. The resulting
# vertical signal integrity (VSI) is high where top and bottom agree and low where cells overlap. It is
# computed from the transcripts alone, independent of the segmentation. `vertical_signal_integrity_per_cell`
# averages the VSI over the transcripts of each cell. We set the number of expression components to
# the number of cell types.

# %%
xenium = st["Xenium"]
n_cell_types = xenium.sdata.tables["table"].obs["transferred_cell_type"].nunique()
xenium.vl.vertical_signal_integrity_per_cell(ovrlpy_init_kwargs={"n_components": n_cell_types})
xenium.sdata.tables["table"].obs[["vertical_signal_integrity"]].describe().round(2)

# %% [markdown]
# ## Run the whole module
#
# `run_volume` computes the top-bottom similarity and, if cell types and per-layer boundaries are
# available, the heterotypic overlap. ovrlpy has a longer runtime and runs only with `run_ovrlpy=True`.

# %%
st_proseg = segtraq.SegTraQ(load_proseg(), **PROSEG_KEYS)
st_proseg.run_volume(
    adata_ref=adata_ref,
    ref_cell_type="celltype_major",
    heterotypic_overlap_kwargs={"shapes_key_list": layers},
)
st_proseg.sdata.tables["table"].obs.filter(regex="top_bottom|heterotypic").head()
