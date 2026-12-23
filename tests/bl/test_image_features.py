import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import shapely
import spatialdata as sd
from spatialdata.models import Image2DModel, ShapesModel
from spatialdata.transformations import Affine, Identity

import segtraq as st


@pytest.mark.parametrize("scale, angle", [(0.2125, 0), (0.5, 30)])
def test_image_features_matches_brute_force(scale, angle):
    # 12 cells (in um) and one outside the image; the image is rotated and scaled relative to the cells
    centers = [(x, y) for x in range(10, 70, 15) for y in range(10, 50, 15)] + [(1e5, 1e5)]
    cells = gpd.GeoDataFrame(geometry=[shapely.Point(c).buffer(5) for c in centers])
    size = int(120 / scale)
    th = np.radians(angle)
    A = np.eye(3)
    A[:2, :2] = scale * np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    A[:2, 2] = np.array([32.5, 25]) - A[:2, :2] @ [size / 2, size / 2]
    img = np.random.default_rng(0).integers(0, 4000, (1, size, size)).astype(np.uint16)
    transformation = {"global": Affine(A, ("x", "y"), ("x", "y"))}
    sdata = sd.SpatialData(
        images={
            "image": Image2DModel.parse(img, dims=("c", "y", "x"), c_coords=["DAPI"], transformations=transformation)
        },
        shapes={"cell_boundaries": ShapesModel.parse(cells, transformations={"global": Identity()})},
    )
    result = st.bl.image_features(sdata, images_key="image", band_height=50, inplace=False)  # cells cross bands

    # brute force: a pixel belongs to a cell if its center, mapped to um, lies inside the cell
    jj, ii = np.meshgrid(np.arange(size) + 0.5, np.arange(size) + 0.5)  # pixel centers
    xy = np.c_[jj.ravel(), ii.ravel(), np.ones(jj.size)] @ A.T
    for k, cell in enumerate(cells.geometry):
        v = img[0].ravel()[shapely.contains_xy(cell, xy[:, 0], xy[:, 1])].astype(float)
        assert result["image_num_pixels"][k] == v.size
        expected = [v.mean(), v.std(), np.median(v), v.min(), v.max()] if v.size else [np.nan] * 5
        np.testing.assert_allclose(result.filter(like="DAPI_").iloc[k], expected)


def test_image_features_xenium_test_data(sdata_new):
    result = st.bl.image_features(sdata_new, images_key="image")
    assert (result["image_num_pixels"] > 0).mean() > 0.9
    assert set(result.columns[1:]) <= set(sdata_new.tables["table"].obs.columns)
    banded = st.bl.image_features(sdata_new, images_key="image", band_height=97, inplace=False)
    pd.testing.assert_frame_equal(result, banded)
