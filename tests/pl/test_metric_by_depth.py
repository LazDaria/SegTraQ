import matplotlib

matplotlib.use("Agg")

import pandas as pd

import segtraq


def test_metric_by_depth(segtraq_obj, tmp_path):
    st_dict = {"test1": segtraq_obj, "test2": segtraq_obj}
    path = tmp_path / "depth.png"
    result = segtraq.pl.metric_by_depth(
        st_dict, {"gene_count": "Genes per cell"}, directions={"gene_count": 1}, n_bins=4, min_cells=1, save=str(path)
    )
    assert isinstance(result, pd.DataFrame)
    assert set(result["method"]) == {"test1", "test2"}
    assert result["bin"].nunique() <= 4
    # the percentages of each method's cells over all bins add up to 100 %
    per_method = result.groupby("method")["percent_of_cells"].sum()
    assert ((per_method > 99.9) & (per_method < 100.1)).all()
    assert path.is_file()
