# ---
# jupyter:
#   jupytext:
#     custom_cell_magics: kql
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.11.2
#   kernelspec:
#     display_name: allen (3.13.5)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Appendix: making segmentation methods comparable
#
# Each spatial transcriptomics platform, and each segmentation method applied to its output,
# stores its results in its own way.
# Many segmentation methods also change the underlying data:
# they remove transcripts (for example those of low quality or far from any cell),
# move transcripts towards the cells they assign them to,
# or rescale their coordinates. The objects of two methods therefore often
# no longer contain the same transcripts at the same positions,
# even when both come from the same sample.
#
# Some of these issues are described [here](https://github.com/LazDaria/SegTraQ/issues/195#event-29754989187).
# We are actively working on these [inconsistencies](https://github.com/dcjones/proseg/issues/136)
# with the developers of segmentation methods.
#
# Meanwhile, this tutorial shows how to remove such differences,
# so that the objects of all segmentation methods contain the
# same (raw) transcripts at the same positions. We also add nucleus boundaries to every object, so that
# SegTraQ can compute all metrics. We do this for a Xenium and a Proseg object of the same sample,
# and then for Visium HD. Read the [loading data tutorial](io.ipynb) first.
#
# As in the basic tutorial, we show code that reads the original outputs but load small,
# prepared crops instead (`segtraq.datasets`).

# %%
import warnings

import pandas as pd
from spatialdata.models import PointsModel
from spatialdata.transformations import get_transformation, set_transformation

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
# xenium = spatialdata_io.xenium("path/to/xenium_output")
# ```
#
# Here we load a crop of a Xenium human breast cancer sample that we
# already read into a SpatialData object with the code above.
# The Xenium object is the reference: other segmentation methods,
# such as Proseg, are run on the Xenium output,
# so its transcripts are the original ones.
# It also contains the nucleus boundaries and the DAPI image.

# %%
xenium = segtraq.datasets.xenium_breast()
xenium

# %% [markdown]
# ## Proseg
#
# Proseg already writes its results as a SpatialData object, which is read with `spatialdata` as shown below:
#
# ```python
# import spatialdata as sd
#
# proseg = sd.read_zarr("path/to/proseg_output.zarr")
# ```
#
# We load a crop of this object and compare it with the Xenium object. There are four differences.

# %%
proseg = segtraq.datasets.proseg_breast(raw=True)
transcripts = proseg.points["transcripts"].compute()
transcripts.head()

# %% [markdown]
# **1. Positions.** Proseg moves each transcript towards the cell it is assigned to. `x`, `y` and
# `z` are these moved positions; `observed_x`, `observed_y` and `observed_z` are the true ones.
# SegTraQ metrics such as the distance of tr'anscripts to the cell membrane should use the true positions. We rename the
# columns, so that `x`, `y` and `z` are the true positions and the moved ones are kept as
# `repositioned_x`, `repositioned_y` and `repositioned_z`.

# %%
transcripts = transcripts.rename(
    columns={
        "x": "repositioned_x",
        "y": "repositioned_y",
        "z": "repositioned_z",
        "observed_x": "x",
        "observed_y": "y",
        "observed_z": "z",
    }
)

# %% [markdown]
# **2. z positions.** In addition, the `observed_z` (now renamed to `z`)
# is not the true z position:
# Proseg rescales z to values
# between 0 and 1 and sets values outside this range to 0 or 1.
# When we compare the z positions between Xenium and Proseg, we
# can see that they were changed.
# This will affect the metrics of the [volume module](volume.ipynb).

# %%
xenium_transcripts = xenium.points["transcripts"][["transcript_id", "x", "y", "z", "feature_name", "qv"]].compute()
pd.DataFrame({"Proseg": transcripts["z"].describe(), "Xenium": xenium_transcripts["z"].describe()}).round(2)

# %% [markdown]
# Both objects keep the Xenium `transcript_id`, so we take the true `z` from the Xenium object,
# as SegTraQ metrics evaluating the distribution of transcripts across depth
# (such as the vertical signal integrity) should use the true `z` position in µm.

# %%
transcripts["z"] = transcripts["transcript_id"].map(xenium_transcripts.set_index("transcript_id")["z"])
transcripts = transcripts[transcripts["z"].notna()]  # remove out-of-crop transcripts that proseg moved into the crop

# %% [markdown]
# **3. Missing transcripts.** Proseg removes transcripts with a quality value below 20 and control
# probes. It also removes transcripts that are more than 60 µm away from the initial cell centroids.

# %%
left_out = xenium_transcripts[~xenium_transcripts["transcript_id"].isin(transcripts["transcript_id"])]

# %% [markdown]
# We add all left-out transcripts back, as transcripts outside cells. Otherwise Proseg would start
# from fewer transcripts than Xenium, and metrics such as the percentage of unassigned transcripts
# would not be comparable.
#
# We add the DAPI image and the nucleus boundaries (point 4 below)
# from Xenium to be able to
# compute all SegTraQ metrics.
# For aligned elements, we use the xenium transformation for all of them.

# %%
left_out = left_out.rename(columns={"feature_name": "gene"}).assign(assignment=float("nan"), background=True)
transcripts = pd.concat([transcripts, left_out], ignore_index=True)
transcripts["gene"] = transcripts["gene"].astype("category")

xenium_transformation = get_transformation(xenium.shapes["cell_boundaries"], get_all=True)
proseg.points["transcripts"] = PointsModel.parse(
    transcripts,
    coordinates={"x": "x", "y": "y", "z": "z"},
    feature_key="gene",
    instance_key="assignment",
    transformations=xenium_transformation,
)
set_transformation(proseg.shapes["cell_boundaries"], xenium_transformation, set_all=True)
print(f"Proseg now has {len(transcripts)} transcripts, Xenium {len(xenium_transcripts)}")

# %% [markdown]
# **4. Nuclei.** Proseg does not write nucleus boundaries. To compute the nucleus-based metrics, we
# add the nucleus boundaries of the Xenium object, and the DAPI image for plots.

# %%
proseg.shapes["nucleus_boundaries"] = xenium.shapes["nucleus_boundaries"]
proseg.images["morphology_focus"] = xenium.images["morphology_focus"]

# %% [markdown]
# ### Cell boundaries per z layer
#
# Proseg segments cells in several z layers. Optionally, the boundaries per layer can be added to
# be able to compute the heterotypic
# overlap fraction of the volume module, the only metric that uses them.
# Proseg writes them to a
# separate file when it is run with `--output-cell-polygon-layers`. We read it as in the
# [loading data tutorial](io.ipynb), here with the Xenium transformation
# (for alignment with the other layers copied from Xenium):

# %%
import gzip
import json

import geopandas as gpd
from spatialdata.models import ShapesModel

with gzip.open(
    segtraq.datasets.proseg_breast_cell_layers(), "rt"
) as f:  # replace with your path/to/cell-polygons-layers.geojson.gz
    layers = gpd.GeoDataFrame.from_features(json.load(f)["features"])

for layer, polygons in layers.groupby("layer"):
    shapes = ShapesModel.parse(polygons.set_index("cell")[["geometry"]])
    set_transformation(shapes, xenium_transformation, set_all=True)
    proseg.shapes[f"cell_boundaries_z{layer}"] = shapes
proseg

# %% [markdown]
# The Proseg object now contains the same transcripts at the same positions as the Xenium object,
# the nucleus boundaries, the DAPI image and the cell boundaries per z layer, so that SegTraQ can
# compute all metrics for both methods.
#
# ## Visium HD
#
# As in the [basic tutorial](io.ipynb), we load a crop of a Visium HD human ovarian cancer sample,
# read with
#
# ```python
# import spatialdata_io
#
# visium = spatialdata_io.visium_hd(
#     "path/to/spaceranger_output",
#     bin_size=2,
#     load_nucleus_segmentations=True,
#     filtered_counts_file=False,
# )
# ```

# %%
visium = segtraq.datasets.visium_hd_ovarian(raw=True)
visium

# %% [markdown]
# **Which bins.** With `filtered_counts_file=False`, spatialdata-io reads all bins, not only those
# under the tissue. Segmentation methods that are run on the Visium HD bins, such as Proseg in its
# Visium HD mode, also use all bins. Reading all bins keeps the transcripts of the Space Ranger cells
# and of these methods the same.
#
# **Genes.** The bin table contains more genes than the Space Ranger cell table, including probes
# that 10x marks as deprecated (gene names starting with `DEPRECATED_`). Space Ranger leaves the
# deprecated probes out of its cell table:

# %%
bins = visium.tables["square_002um"]
deprecated = bins.var_names.str.startswith("DEPRECATED_")
print(
    f"deprecated probes in the bins: {deprecated.sum()}, "
    f"with {bins[:, deprecated].X.sum() / bins.X.sum():.1%} of all counts"
)

# %% [markdown]
# **Positions.** `segtraq.bins_to_transcripts` creates one transcript per count, placed at the
# centre of its 2 µm bin. All transcripts of a bin share one position, and they are assigned to the
# cell whose boundary contains the bin centre. Distances below the bin size are therefore not
# meaningful. The transcripts are created from the bin table, so they include the deprecated probes.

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
# We remove the deprecated probes when running SegTraQ, with its control-probe filter, for all
# segmentation methods in the same way. The [Visium HD tutorial](visium_hd.ipynb) shows how.

# %% [markdown]
#
