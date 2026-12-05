import numpy as np
import pandas as pd
import pytest

import segtraq as st

st.settings.n_jobs = -1


def _pick_present_gene(sdata, points_key="transcripts", points_gene_key="feature_name", n=2000):
    """
    Pick a gene that is actually present in the (possibly subsetted) points table.
    Works even if the points are backed by dask.
    """
    pts = sdata.points[points_key]
    # sample a small chunk
    sample = pts.head(n)
    if hasattr(sample, "compute"):
        sample = sample.compute()
    gene = sample[points_gene_key].dropna().astype(str).iloc[0]
    return gene


def _pick_cell_type(sdata, tables_key="table", cell_type_key="transferred_cell_type"):
    """
    Pick a cell type label present in the subset.
    """
    obs = sdata.tables[tables_key].obs
    if cell_type_key not in obs.columns:
        pytest.skip(f"{cell_type_key} not in sdata.tables['{tables_key}'].obs columns.")
    vals = obs[cell_type_key].dropna().astype(str)
    if vals.empty:
        pytest.skip(f"No non-null values in {cell_type_key}.")
    return vals.iloc[1]


def test_percentage_transcripts_in_compartments_invariants(sdata_new):
    gene = _pick_present_gene(sdata_new)

    out = st.ps.percentage_transcripts_in_compartments(
        sdata_new,
        genes=gene,
        predicate="intersects",
        inplace=False,
    )

    # Required columns exist (gene-specific naming)
    feature = gene
    expected = {
        f"num_total_{feature}",
        f"num_outside_cell_{feature}",
        f"num_in_nucleus_overlap_{feature}",
        f"num_in_cytoplasm_{feature}",
        f"perc_outside_cell_{feature}",
        f"perc_nucleus_{feature}",
        f"perc_cytoplasm_{feature}",
    }
    assert expected.issubset(set(out.columns))

    # Counts should be integers (after fillna + astype in your code)
    for c in [
        f"num_total_{feature}",
        f"num_outside_cell_{feature}",
        f"num_in_nucleus_overlap_{feature}",
        f"num_in_cytoplasm_{feature}",
    ]:
        assert pd.api.types.is_integer_dtype(out[c])

    # Invariants:
    # inside cell = total - outside
    inside = out[f"num_total_{feature}"] - out[f"num_outside_cell_{feature}"]
    # inside must equal nucleus_overlap + cytoplasm
    assert np.all(
        inside.to_numpy() == (out[f"num_in_nucleus_overlap_{feature}"] + out[f"num_in_cytoplasm_{feature}"]).to_numpy()
    )

    # Percentages sum to ~100 for cells where denominator > 0
    mask = out[f"num_total_{feature}"] > 0
    pct_sum = (
        out.loc[mask, f"perc_outside_cell_{feature}"]
        + out.loc[mask, f"perc_nucleus_{feature}"]
        + out.loc[mask, f"perc_cytoplasm_{feature}"]
    )
    assert np.allclose(pct_sum.to_numpy(), 100.0, rtol=0, atol=1e-6)


def test_percentage_transcripts_in_compartments_gene_filter_reduces_totals(sdata_new):
    out_all = st.ps.percentage_transcripts_in_compartments(sdata_new, genes=None, inplace=False)
    gene = _pick_present_gene(sdata_new)
    out_gene = st.ps.percentage_transcripts_in_compartments(sdata_new, genes=gene, inplace=False)

    # total counts for a specific gene should be <= total counts for all genes (per cell)
    # (not every cell will have that gene; align by index)
    common_idx = out_all.index.intersection(out_gene.index)
    assert not common_idx.empty

    assert np.all(
        out_gene.loc[common_idx, f"num_total_{gene}"].to_numpy()
        <= out_all.loc[common_idx, "num_total_all_genes"].to_numpy()
    )


def test_percentage_transcripts_in_compartments_cell_type_filter_runs(sdata_labeled):
    ct = _pick_cell_type(sdata_labeled)
    gene = _pick_present_gene(sdata_labeled)

    out = st.ps.percentage_transcripts_in_compartments(
        sdata_labeled,
        genes=gene,
        cell_type_key="transferred_cell_type",
        cell_type_query=ct,
        inplace=False,
    )

    assert isinstance(out, pd.DataFrame)
    assert out.shape[0] >= 1


def test_percentage_transcripts_in_compartments_all_outside(sdata_new):
    """A cell whose transcripts all lie outside its boundary has 100 % outside, not 0 %."""
    import spatialdata as sd
    from spatialdata.models import PointsModel
    from spatialdata.transformations import get_transformation

    gene = _pick_present_gene(sdata_new)
    points = sdata_new.points["transcripts"]
    df = points.compute()
    cell = df.loc[(df["feature_name"] == gene) & (df["cell_id"] != "UNASSIGNED"), "cell_id"].iloc[0]
    moved = (df["feature_name"] == gene) & (df["cell_id"] == cell)
    df.loc[moved, ["x", "y"]] = [df["x"].max() + 1000, df["y"].max() + 1000]  # outside every cell
    sdata = sd.SpatialData(
        points={
            "transcripts": PointsModel.parse(
                df,
                coordinates={"x": "x", "y": "y", "z": "z"},
                feature_key="feature_name",
                instance_key="cell_id",
                transformations=get_transformation(points, get_all=True),
            )
        },
        shapes=dict(sdata_new.shapes),
        tables=dict(sdata_new.tables),
    )

    out = st.ps.percentage_transcripts_in_compartments(sdata, genes=gene, inplace=False)

    assert out.loc[cell, f"num_outside_cell_{gene}"] == moved.sum()
    assert out.loc[cell, f"perc_outside_cell_{gene}"] == 100.0
