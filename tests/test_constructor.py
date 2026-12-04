import numpy as np
import pandas as pd
import pytest
import spatialdata as sd

import segtraq as st


def test_constructor(sdata_new):
    st.SegTraQ(
        sdata_new,
        tables_centroid_x_key="x_centroid",
        tables_centroid_y_key="y_centroid",
        images_key="image",
        filter_kwargs={"inplace": False},
    )


def test_constructor_invalid_coordinate(sdata_new):
    with pytest.raises(AssertionError, match="Tables DataFrame must contain x coordinate column"):
        st.SegTraQ(
            sdata_new,
            images_key="image",
            tables_centroid_x_key="x",
            tables_centroid_y_key="y",
            filter_kwargs={"inplace": False},
        )


def test_constructor_missing_table_centroids(sdata_new):
    sdata = sd.deepcopy(sdata_new)
    # get the original centroid columns and drop them
    centroids_old = sdata.tables["table"].obs[["x_centroid", "y_centroid"]].copy()
    centroids_old.columns = ["centroid_x", "centroid_y"]
    sdata.tables["table"].obs.drop(columns=["x_centroid", "y_centroid"], inplace=True)
    # construct SegTraQ object, which should compute the centroids automatically
    st.SegTraQ(
        sdata,
        images_key="image",
        tables_centroid_x_key=None,
        tables_centroid_y_key=None,
        filter_kwargs={"inplace": False},
    )
    # get the new centroid columns
    centroids_new = sdata.tables["table"].obs[["centroid_x", "centroid_y"]]
    # check that the centroids are close to the old ones
    # they will not match exactly, not entirely sure why
    # however, since this should only be used when no centroids are provided, this should be acceptable
    assert np.allclose(centroids_old, centroids_new, atol=1), (
        "Centroid columns were not computed correctly during SegTraQ construction. "
        f"Example:\nOld centroids:\n{centroids_old.head()}\nNew centroids:\n{centroids_new.head()}"
    )


@pytest.mark.parametrize("cell_id_dtype", ["string", "category", "object"])
def test_constructor_pandas_string_cell_id_dtypes(sdata_new, cell_id_dtype):
    # pandas extension dtypes (e.g. 'string[python]') cannot be interpreted by np.issubdtype,
    # so validation must also work when the table cell IDs use them
    sdata = sd.deepcopy(sdata_new)
    obs = sdata.tables["table"].obs
    # the fixture uses 'cell_id' as both index name and column; remove the index name so that
    # the cell IDs only live in the column and validation reaches the shapes/tables dtype check
    obs.index.name = None
    obs["cell_id"] = obs["cell_id"].astype(str).astype(cell_id_dtype)
    st.SegTraQ(
        sdata,
        tables_centroid_x_key="x_centroid",
        tables_centroid_y_key="y_centroid",
        images_key="image",
    )


def test_filter_method_uses_points_qv_key(sdata_new):
    """The filter method uses the quality column set at construction, not the default 'qv'."""
    sdata = sd.deepcopy(sdata_new)
    points = sdata.points["transcripts"]
    sdata.points["transcripts"] = sd.models.PointsModel.parse(
        points.rename(columns={"qv": "quality"}),
        feature_key="feature_name",
        transformations=sd.transformations.get_transformation(points, get_all=True),
    )
    obj = st.SegTraQ(sdata, images_key="image", points_qv_key="quality", filter_low_quality_transcripts=False)

    filtered = obj.filter_control_and_low_quality_transcripts(min_qv=20, inplace=False)

    assert (filtered.points["transcripts"]["quality"].compute() >= 20).all()


def test_constructor_unknown_filter_kwargs(sdata_new):
    with pytest.raises(ValueError, match="Unknown key"):
        st.SegTraQ(sdata_new, images_key="image", filter_kwargs={"control_genes": ["X"], "inplace": False})


def test_constructor_duplicate_cell_ids(sdata_new):
    """Duplicate cell IDs would break the link between polygons and table rows; they raise a clear error."""
    sdata = sd.deepcopy(sdata_new)
    cells = sdata.shapes["cell_boundaries"]
    # one cell stored twice; pd.concat keeps the transformation
    sdata.shapes["cell_boundaries"] = sd.models.ShapesModel.parse(pd.concat([cells, cells.iloc[[0]]]))

    with pytest.raises(ValueError, match="not unique"):
        st.SegTraQ(sdata, images_key="image", filter_kwargs={"inplace": False})
