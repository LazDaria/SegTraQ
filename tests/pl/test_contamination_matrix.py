import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import pytest
import spatialdata as sd

import segtraq as st


@pytest.fixture(scope="module", name="sdata_contamination")
def fixture_sdata_contamination(sdata_labeled, markers):
    sdata = sd.deepcopy(sdata_labeled)
    st.sp.contamination_strength(
        sdata=sdata,
        cell_type_key="transferred_cell_type",
        markers=markers,
        tables_cell_id_key="cell_id",
        inplace=True,
    )
    return sdata


def test_contamination_matrix(sdata_contamination):
    fig, ax = plt.subplots()
    df = st.pl.contamination_matrix(sdata_contamination, min_evaluable_cells=1, ax=ax)
    assert isinstance(df, pd.DataFrame)
    assert list(df.columns) == ["source", "target", "contamination_strength", "evaluable_cells"]
    assert (df["evaluable_cells"] >= 1).all()
    assert df["contamination_strength"].notna().all()
    # one bubble per shown pair
    assert len(ax.collections[0].get_offsets()) == len(df)
    plt.close(fig)


def test_contamination_matrix_min_evaluable_cells(sdata_contamination):
    fig, ax = plt.subplots()
    df_all = st.pl.contamination_matrix(sdata_contamination, min_evaluable_cells=0, ax=ax)
    df_some = st.pl.contamination_matrix(sdata_contamination, min_evaluable_cells=10**9, ax=ax)
    assert len(df_some) == 0 and len(df_all) >= len(df_some)
    plt.close(fig)


def test_contamination_matrix_requires_contamination_strength(sdata_labeled):
    sdata = sd.deepcopy(sdata_labeled)
    for key in ("contamination_strength_matrix", "contamination_evaluable_cells_matrix"):
        sdata.tables["table"].uns.pop(key, None)
    with pytest.raises(ValueError, match="contamination_strength"):
        st.pl.contamination_matrix(sdata)
