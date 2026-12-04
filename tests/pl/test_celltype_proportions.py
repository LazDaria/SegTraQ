import numpy as np
import pandas as pd
import pytest

import segtraq
from segtraq.pl.utils import _fill_celltype


def test_celltype_proportions(segtraq_obj):
    st_dict = {"test1": segtraq_obj, "test2": segtraq_obj}
    ct_proportions = segtraq.pl.celltype_proportions(st_dict, celltype_col="transferred_cell_type")
    # check that the output is a DataFrame with the expected columns
    assert isinstance(ct_proportions, pd.DataFrame)
    assert set(ct_proportions.columns) == {"Segmentation Method", "Cell Type", "Count"}
    # check that both datasets have the same total count of cells
    assert np.all(ct_proportions.groupby("Segmentation Method")["Count"].sum() == 751)


@pytest.mark.filterwarnings("error::DeprecationWarning")
def test_fill_celltype_categorical_without_deprecated_api():
    """pd.api.types.is_categorical_dtype is deprecated in pandas 2 and removed in pandas 3."""
    s = pd.Series(["B", None, "T"], dtype="category")
    filled = _fill_celltype(s, missing_label="unlabelled")
    assert filled.tolist() == ["B", "unlabelled", "T"]
