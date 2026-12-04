import numpy as np
import pandas as pd
import pytest
import scanpy as sc
import scipy.sparse as sp
import spatialdata as sd
from anndata import AnnData
from spatialdata.models import TableModel

import segtraq as st
from segtraq.cs.utils import _connectedness


def test_connectedness(sdata_new):
    cc = st.cs.connectedness(sdata_new, resolution=1.0, key_prefix="leiden")
    assert isinstance(cc, float), "Cluster connectedness should be a float"
    assert 0 < cc <= 1, "Connectedness of Leiden clusters should be above chance and at most 1"
    assert "connectedness_leiden" in sdata_new.tables["table"].uns.keys(), (
        "'connectedness_leiden' should be present in uns"
    )


def test_connectedness_invalid_resolution(sdata_new):
    with pytest.raises(ValueError):
        st.cs.connectedness(
            sdata_new,
            resolution=-1,
            key_prefix="leiden",
        )


def test_connectedness_single_cluster(sdata_new):
    # Use a very low resolution to force a single cluster
    cc = st.cs.connectedness(sdata_new, resolution=0, key_prefix="leiden_single_cluster")
    assert np.isnan(cc), "Cluster connectedness should be NaN when only one cluster is produced"
    assert "connectedness_leiden" in sdata_new.tables["table"].uns.keys(), (
        "'connectedness_leiden' should be present in uns"
    )


def test_connectedness_cell_type_key(sdata_new):
    adata = sdata_new.tables["table"]
    cell_type_key = "test_cell_type"
    # Simple synthetic labels with two groups
    adata.obs[cell_type_key] = pd.Categorical(np.where(np.arange(adata.n_obs) % 2 == 0, "A", "B"))
    adata.uns.pop("connectedness_leiden", None)

    cc = st.cs.connectedness(sdata_new, cell_type_key=cell_type_key)

    # merge_into_uns may replace the table object, so re-fetch it
    uns = sdata_new.tables["table"].uns
    assert isinstance(cc, float), "Cluster connectedness should be a float"
    # the labels are unrelated to expression, so the chance-corrected score is close to 0
    assert abs(cc) < 0.1, "Connectedness of labels unrelated to expression should be close to 0"
    assert f"connectedness_{cell_type_key}" in uns, f"'connectedness_{cell_type_key}' should be present in uns"
    assert uns[f"connectedness_{cell_type_key}"] == pytest.approx(cc)
    assert "connectedness_leiden" not in uns, (
        "'connectedness_leiden' should not be written when a cell_type_key is provided"
    )


def test_connectedness_cell_type_key_missing(sdata_new):
    with pytest.raises(ValueError, match="not found"):
        st.cs.connectedness(sdata_new, cell_type_key="does_not_exist")


def test_connectedness_cell_type_key_single_label(sdata_new):
    adata = sdata_new.tables["table"]
    adata.obs["single_cell_type"] = pd.Categorical(["A"] * adata.n_obs)

    with pytest.raises(ValueError, match="more than one cluster"):
        st.cs.connectedness(sdata_new, cell_type_key="single_cell_type")


def _block_graph(sizes, noise_labels=None, seed=0):
    """kNN-like graph where every cell is connected to 10 random cells of its own block."""
    rng = np.random.default_rng(seed)
    labels = np.concatenate([[f"c{k}"] * n for k, n in enumerate(sizes)])
    n = len(labels)
    rows, cols = [], []
    for i in range(n):
        same = np.flatnonzero(labels == labels[i])
        same = same[same != i]
        nb = rng.choice(same, size=min(10, len(same)), replace=False)
        rows.extend([i] * len(nb))
        cols.extend(nb)
    G = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    return G, labels


def test_connectedness_perfect_separation():
    G, labels = _block_graph([50, 30, 20])
    assert _connectedness(G, labels) == pytest.approx(1.0)


def test_connectedness_random_labels_close_to_zero():
    G, labels = _block_graph([400, 50, 50])
    shuffled = np.random.default_rng(1).permutation(labels)
    assert abs(_connectedness(G, shuffled)) < 0.05


def test_connectedness_not_inflated_by_dominant_cluster():
    # random labels on a dominant-cluster partition: the per-cell mean would be about 0.82,
    # the chance-corrected mean of per-cluster means stays close to 0
    G, labels = _block_graph([900, 50, 50])
    shuffled = np.random.default_rng(2).permutation(labels)
    assert abs(_connectedness(G, shuffled)) < 0.05


def test_connectedness_min_cluster_size_excludes_small_clusters():
    G, labels = _block_graph([50, 50, 50])
    # one cell gets a label of its own; its neighbors all carry another label, so it scores 0
    labels = labels.copy()
    labels[0] = "singleton"
    with_singleton = _connectedness(G, labels, min_cluster_size=1)
    without_singleton = _connectedness(G, labels, min_cluster_size=10)
    assert with_singleton < 0.8
    assert without_singleton > 0.95


def test_connectedness_too_few_large_clusters_returns_nan():
    G, labels = _block_graph([50, 5, 5])
    with pytest.warns(UserWarning, match="Fewer than two clusters"):
        assert np.isnan(_connectedness(G, labels, min_cluster_size=10))


@pytest.mark.parametrize("min_cluster_size", [0, -1, 2.5, True])
def test_connectedness_invalid_min_cluster_size(min_cluster_size):
    G, labels = _block_graph([20, 20])
    with pytest.raises(ValueError, match="min_cluster_size"):
        _connectedness(G, labels, min_cluster_size=min_cluster_size)


def test_connectedness_min_cluster_size_passed_through(sdata_new):
    adata = sdata_new.tables["table"]
    adata.obs["mostly_one_type"] = pd.Categorical(["A"] * (adata.n_obs - 5) + ["B"] * 5)
    with pytest.warns(UserWarning, match="Fewer than two clusters"):
        cc = st.cs.connectedness(sdata_new, cell_type_key="mostly_one_type", min_cluster_size=10, inplace=False)
    assert np.isnan(cc)


def test_connectedness_raw_counts_layer(sdata_new):
    """Counts in a layer with a normalized X give the same result as counts in X."""
    table = sdata_new.tables["table"]
    counts = AnnData(X=table.X.copy(), obs=table.obs[[]].copy(), var=table.var[[]].copy())
    in_layer = counts.copy()
    in_layer.layers["counts"] = in_layer.X.copy()
    sc.pp.normalize_total(in_layer)
    sc.pp.log1p(in_layer)

    cc_x = st.cs.connectedness(sd.SpatialData(tables={"table": TableModel.parse(counts)}), inplace=False)
    cc_layer = st.cs.connectedness(
        sd.SpatialData(tables={"table": TableModel.parse(in_layer)}),
        tables_raw_counts_layer="counts",
        inplace=False,
    )

    assert cc_layer == pytest.approx(cc_x)


def test_connectedness_stored_results_follow_parameters(sdata_new):
    """Stored PCA/neighbors are kept for cells without counts (NaN/no edges) and reused only for the same parameters."""
    table = sdata_new.tables["table"]

    def fresh():
        adata = AnnData(X=table.X.copy(), obs=table.obs[[]].copy(), var=table.var[[]].copy())
        return sd.SpatialData(tables={"table": TableModel.parse(adata)})

    sdata = fresh()
    st.cs.connectedness(sdata, n_pcs=30, inplace=False)
    stored = sdata.tables["table"]
    no_counts = np.asarray(stored.X.sum(axis=1)).ravel() == 0
    assert no_counts.any()
    assert np.isnan(stored.obsm["X_pca_segtraq"][no_counts]).all()

    second = st.cs.connectedness(sdata, n_pcs=5, inplace=False)
    assert second == pytest.approx(st.cs.connectedness(fresh(), n_pcs=5, inplace=False))
