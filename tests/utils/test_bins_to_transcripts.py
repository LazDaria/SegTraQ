import anndata as ad
import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
import spatialdata as sd
from shapely.geometry import box
from spatialdata.models import ShapesModel, TableModel
from spatialdata.transformations import Scale

import segtraq as st


def test_bins_to_transcripts_with_scaled_shapes():
    """Bins and cells stored in a frame scaled into the coordinate system (e.g. pixels) are assigned correctly."""
    scale = {"global": Scale([0.5, 0.5], axes=("x", "y"))}
    # 4 x 4 bins of size 2 in their own coordinates; cell c1 covers the left half, c2 the right half
    bins = gpd.GeoDataFrame(
        geometry=[box(2 * i, 2 * j, 2 * i + 2, 2 * j + 2) for i in range(4) for j in range(4)],
        index=[f"b{k}" for k in range(16)],
    )
    cells = gpd.GeoDataFrame(geometry=[box(0, 0, 4, 8), box(4, 0, 8, 8)], index=pd.Index(["c1", "c2"], name="cell_id"))
    sdata = sd.SpatialData(
        shapes={
            "bins": ShapesModel.parse(bins, transformations=scale),
            "cells": ShapesModel.parse(cells, transformations=scale),
        },
        tables={
            "bins_table": TableModel.parse(ad.AnnData(np.ones((16, 1)), obs=pd.DataFrame(index=bins.index))),
            "cells_table": TableModel.parse(
                ad.AnnData(np.ones((2, 1)), obs=pd.DataFrame({"cell_id": ["c1", "c2"]}, index=["0", "1"]))
            ),
        },
    )

    st.bins_to_transcripts(
        sdata,
        bins_tables_key="bins_table",
        cells_tables_key="cells_table",
        bins_shapes_key="bins",
        cell_shapes_key="cells",
        coordinate_system="global",
    )

    # as plotted: in the coordinate system, each transcript lies in the polygon of its cell
    tx = sd.transform(sdata.points["transcripts"], to_coordinate_system="global").compute()
    polygons = sd.transform(sdata.shapes["cells"], to_coordinate_system="global").geometry
    assert set(tx["cell_id"].astype(str)) == {"c1", "c2"}
    assert shapely.covers(polygons.loc[tx["cell_id"].astype(str)].to_numpy(), shapely.points(tx["x"], tx["y"])).all()
