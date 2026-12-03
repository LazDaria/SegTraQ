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
# # Loading data
# 
# SegTraQ works on [SpatialData](https://spatialdata.scverse.org) objects. This tutorial shows how to
# get the output of different technologies and segmentation methods into SpatialData objects:
# Xenium, Proseg and Visium HD.
# 
# For each of them, we show the code that reads the original output. The original outputs are large,
# so we do not run this code here. Instead, we load small crops that we prepared with the shown code
# (`segtraq.datasets`).
# 
# ## What SegTraQ needs
# 
# Every SpatialData object needs:
# 
# - **transcripts** (points) with their positions, genes and assigned cell IDs,
# - **cell boundaries** (shapes),
# - a **cell x gene table**.
# 
# Some metrics need more. Without these elements, the metrics are skipped:
# 
# - without **nucleus boundaries**: the matching of nuclei and cells (IoU, nucleus fraction, number
#   of nuclei per cell), the nucleus-cell and nucleus-cytoplasm similarity (region similarity) and
#   the transcripts in compartments (point statistics),
# - without **z positions of the transcripts**: the volume module.
# 
# No metric uses an image. If an image is available (for example DAPI or H&E), it can be used to
# segment nuclei with `segtraq.cellpose` when nucleus boundaries are missing, and for visualization.

# %%
import warnings

import segtraq

warnings.filterwarnings("ignore")

# %% [markdown]
# ## Xenium
# 
# A Xenium output folder is read with [spatialdata-io](https://spatialdata.scverse.org/projects/io):
# 
# ```python
# import spatialdata_io
# 
# sdata = spatialdata_io.xenium("path/to/xenium_output")
# ```
# 
# Here we load a crop of the SpatialData object that this code returns for a Xenium human breast cancer sample. We read the full output folder with `spatialdata_io.xenium` as shown above and then cut out a small region, so the crop has the same elements and column names as the full object:

# %%
xenium = segtraq.datasets.xenium_breast()
xenium

# %% [markdown]
# The object contains everything SegTraQ uses: transcripts with quality values and z positions, cell
# and nucleus boundaries, and the cell x gene table. It also contains the DAPI image
# (`morphology_focus`). Its element and column names are the SegTraQ defaults, so no names have to be
# passed when initializign SegTraQ with `segtraq.SegTraQ()`. 
# The [quickstart](quickstart.ipynb) and the module tutorials run SegTraQ on this
# object.
# 
# ## Proseg
# 
# We ran [Proseg](https://github.com/dcjones/proseg) on the same Xenium sample.
# Proseg writes a SpatialData object directly. This object is read with spatialdata:
# 
# ```python
# import spatialdata as sd
# 
# sdata = sd.read_zarr("path/to/proseg_output.zarr")
# ```
# 
# Here we load a crop of that SpatialData object:

# %%
proseg = segtraq.datasets.proseg_breast(raw=True)
proseg

# %%
proseg.points["transcripts"].head()

# %% [markdown]
# Proseg uses its own column names: cell IDs are in `assignment` and genes in `gene`. Transcripts
# outside cells have a missing cell ID. The object has no nucleus boundaries, so the
# nucleus-based metrics would be skipped. The [clustering stability module](clustering_stability.ipynb)
# runs SegTraQ on this object and shows which names to pass.
# 
# ### Cell boundaries per z layer
# 
# Proseg segments cells in several z layers. It writes the boundaries per layer to a separate file
# when it is run with `--output-cell-polygon-layers`. Only one SegTraQ metric uses them: the
# heterotypic overlap of the [volume module](volume.ipynb), which measures how much a cell overlaps
# with cells of another type in other z layers. 
# 
# Here we show how to load the boundaries of each layer as a separate element, `cell_boundaries_z0`,
# `cell_boundaries_z1`, etc. on our crop. If these boundaries are not in the SpatialData object, the 
# heterotypic overlap fraction will be skipped. 

# %%
import gzip
import json

import geopandas as gpd
from spatialdata.models import ShapesModel
from spatialdata.transformations import get_transformation, set_transformation

with gzip.open(segtraq.datasets.proseg_breast_cell_layers(), "rt") as f:  # replace with your path/to/cell-polygons-layers.geojson.gz
    layers = gpd.GeoDataFrame.from_features(json.load(f)["features"])

for layer, polygons in layers.groupby("layer"):
    shapes = ShapesModel.parse(polygons.set_index("cell")[["geometry"]])
    set_transformation(shapes, get_transformation(proseg.shapes["cell_boundaries"], get_all=True), set_all=True)
    proseg.shapes[f"cell_boundaries_z{layer}"] = shapes
proseg

# %% [markdown]
# ## Visium HD
#  
# Visium HD measures counts in 2 µm bins. Space Ranger also segments cells and assigns bins to them.
# spatialdata-io reads the bins and the cells:
# 
# ```python
# import spatialdata_io
#  
# sdata = spatialdata_io.visium_hd(
#     "path/to/spaceranger_output",
#     bin_size=2,
#     load_nucleus_segmentations=True,
#     filtered_counts_file=False,  # all bins, not only those under the tissue
# )
# ```
# 
# Here we load a crop of that SpatialData object:

# %%
visium = segtraq.datasets.visium_hd_ovarian(raw=True)
visium

# %% [markdown]
# The object has no transcripts yet, only counts per bin (table `square_002um`).
# `segtraq.bins_to_transcripts` creates one transcript per count, placed at the centre of its bin. A
# transcript is assigned to the cell whose boundary contains the bin centre.

# %%
DATASET = "Visium_HD_Human_Ovarian_Cancer_FF"

visium = segtraq.bins_to_transcripts(
    visium,
    bins_tables_key="square_002um",
    cells_tables_key="cell_segmentations",
    bins_shapes_key=f"{DATASET}_square_002um",
    cell_shapes_key=f"{DATASET}_cell_segmentations",
    coordinate_system=DATASET,
    background_id="UNASSIGNED",
)
visium.points["transcripts"].head()

# %% [markdown]
# Visium HD has no z positions, so the volume module is skipped. It also has no quality values, so
# SegTraQ's quality filter has to be switched off. The [Visium HD tutorial](visium_hd.ipynb) runs
# SegTraQ on this object and shows how.
# 
# ## Segmentation methods change the data
# 
# Many segmentation methods do not only assign transcripts to cells, they also change the input
# data. For example, Proseg moves each transcript towards the cell it assigns it to (`x`, `y` and `z`
# are the moved positions, `observed_x`, `observed_y` and `observed_z` the measured ones) and leaves
# out low-quality transcripts. When several methods are compared, such changes can affect the metrics:
# a method that starts from fewer transcripts has, for example, fewer unassigned transcripts. The
# module tutorials use the Proseg object as it is and point out where this matters. The
# [appendix](harmonising_methods.ipynb) shows how to undo these changes, so that the objects of all
# methods contain the same transcripts at the same positions.


