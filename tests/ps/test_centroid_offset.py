import numpy as np
import pytest
import spatialdata as sd
from spatialdata.transformations import Translation, get_transformation, set_transformation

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


def test_centroid_offset_columns_and_nonnegative(sdata_new):
    gene = _pick_present_gene(sdata_new)

    out = st.ps.centroid_offset(
        sdata_new,
        genes=gene,
        centroid_region="cell",
        restrict_to_within_boundary=False,
        inplace=False,
    )

    assert f"centroid_offset_cell_norm_{gene}" in out.columns

    # distances are Euclidean => non-negative
    assert np.all(out[f"centroid_offset_cell_norm_{gene}"].to_numpy() >= 0)


def test_centroid_offset_restrict_within_boundary_smaller_or_equal(sdata_new):
    """
    When, restricting to within cell, distance to centroid should be equal or smaller.
    We check a weak, robust condition: median shouldn't increase substantially.
    """
    gene = _pick_present_gene(sdata_new)

    out_all = st.ps.centroid_offset(
        sdata_new,
        genes=gene,
        centroid_region="cell",
        restrict_to_within_boundary=False,
        inplace=False,
    )
    out_in = st.ps.centroid_offset(
        sdata_new,
        genes=gene,
        centroid_region="cell",
        restrict_to_within_boundary=True,
        inplace=False,
    )

    col = f"centroid_offset_cell_norm_{gene}"

    med_all = np.nanmedian(out_all[f"{col}"].to_numpy())
    med_in = np.nanmedian(out_in[f"{col}"].to_numpy())

    assert med_in <= med_all


def test_centroid_offset_invalid_region_raises(sdata_new):
    with pytest.raises(ValueError):
        st.ps.centroid_offset(sdata_new, centroid_region="bad_region", inplace=False)


def test_centroid_offset_misaligned_transcripts_raise(sdata_new):
    """Transcripts shifted relative to the cell boundaries are detected instead of giving wrong offsets."""
    sdata = sd.deepcopy(sdata_new)
    points = sdata.points["transcripts"]
    for cs in get_transformation(points, get_all=True):
        set_transformation(points, Translation([5.0, 5.0], axes=("x", "y")), to_coordinate_system=cs)

    with pytest.raises(AssertionError, match="not aligned"):
        st.ps.centroid_offset(sdata, inplace=False)
