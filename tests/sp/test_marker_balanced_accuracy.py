import pandas as pd
import spatialdata as sd

import segtraq as st


def test_marker_balanced_accuracy_values_are_in_unit_interval(sdata_labeled, markers):
    df = st.sp.marker_balanced_accuracy(
        sdata=sdata_labeled,
        cell_type_key="transferred_cell_type",
        markers=markers,
        neighbors_key="spatial_connectivities",
        inplace=False,
    )

    metric_cols = [
        "marker_balanced_accuracy",
    ]

    for col in metric_cols:
        vals = df[col].dropna()
        assert ((vals >= 0) & (vals <= 1)).all()


def test_marker_balanced_accuracy_realdata_inplace_writes_obs(sdata_labeled, markers):
    df = st.sp.marker_balanced_accuracy(
        sdata=sdata_labeled,
        cell_type_key="transferred_cell_type",
        markers=markers,
        neighbors_key="spatial_connectivities",
        inplace=True,
    )

    assert isinstance(df, pd.DataFrame)

    expected_cols = {
        "marker_balanced_accuracy",
        "n_evaluated_positive_markers",
        "n_evaluated_negative_markers",
    }

    assert expected_cols.issubset(df.columns)

    for c in expected_cols:
        assert c in sdata_labeled.tables["table"].obs.columns


def test_marker_balanced_accuracy_custom_neighbors_key(sdata_labeled, markers):
    """A missing neighbor graph with a custom name is computed under that name."""
    sdata = sd.deepcopy(sdata_labeled)
    table = sdata.tables["table"]

    st.sp.marker_balanced_accuracy(
        sdata=sdata,
        cell_type_key="transferred_cell_type",
        markers=markers,
        neighbors_key="delaunay_connectivities",
        inplace=False,
    )

    assert "delaunay_connectivities" in table.obsp
