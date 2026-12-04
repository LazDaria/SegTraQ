import warnings

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
import spatialdata as sd
from anndata import AnnData

from ..constants import (
    CONNECTIVITIES_KEY,
    CS_PARAMS_KEY,
    DEFAULT_EXCLUDE_GENE_PREFIXES,
    DISTANCES_KEY,
    HVG_KEY,
    NEIGHBORS_KEY,
    NORM_LOG_LAYER,
    NORM_LOG_PARAMS_KEY,
    PCA_KEY,
)
from ..utils import (
    _compute_hvg_mask,
    _exclude_genes_by_prefix,
    _get_genes,
    _get_norm_log,
    _params_string,
    _resolve_use_hvg,
)


def _get_pca_and_neighbors(
    adata: AnnData,
    gene_key: str | None = None,
    raw_layer: str | None = None,
    n_neighbors: int = 15,
    n_pcs: int = 50,
    target_sum: float | None = 1e4,
    use_hvg: bool | None = None,
    exclude_gene_prefixes: str | list[str] | tuple[str, ...] | None = DEFAULT_EXCLUDE_GENE_PREFIXES,
) -> AnnData:
    """
    Compute (or reuse) PCA and neighbors using the pipeline's norm_log layer.

    All results are stored under namespaced keys so they can be
    distinguished from any externally-computed PCA/neighbors:
    - adata.layers[NORM_LOG_LAYER]
    - adata.var[HVG_KEY] if HVGs are used
    - adata.obsm[PCA_KEY]
    - adata.uns[NEIGHBORS_KEY]
    - adata.obsp[CONNECTIVITIES_KEY], adata.obsp[DISTANCES_KEY]

    Parameters
    ----------
    adata : AnnData
    raw_layer : str or None
        Layer with raw counts. None → use `.X`.
    gene_key : str or None, default=None
        Column in `adata.var` containing gene identifiers.
        If `None`, `adata.var_names` are used.
    n_neighbors : int
        Number of neighbors for `sc.pp.neighbors`.
    n_pcs : int
        Number of PCs for `sc.pp.pca` and `sc.pp.neighbors`.
    target_sum : float or None
        If not None, passed as `target_sum` to `sc.pp.normalize_total` when
        computing the norm_log layer. Ignored if the norm_log layer already exists.
    use_hvg : bool or None, default=None
        If `None`, use HVGs automatically when the panel contains more than
        8,000 genes. If `True`, always use HVGs. If False, use all genes
        remaining after `exclude_gene_prefixes` filtering.
    exclude_gene_prefixes : str, list of str, tuple of str, or None, default=('MT-', 'RPL', 'RPS')
        Gene prefixes excluded from PCA feature selection. By default (``('MT-', 'RPL', 'RPS')``),
        mitochondrial and ribosomal genes are excluded. This filtering is
        applied independently of HVG selection. Set to None to use all genes.

    Returns
    -------
    AnnData
        The same object (modified in place), returned for convenience.
    """
    # stored HVGs, PCA and neighbors are reused only if they were computed with the same parameters
    params = _params_string(
        raw_layer=raw_layer,
        target_sum=target_sum,
        gene_key=gene_key,
        use_hvg=use_hvg,
        exclude_gene_prefixes=exclude_gene_prefixes,
        n_pcs=n_pcs,
        n_neighbors=n_neighbors,
    )
    if adata.uns.get(CS_PARAMS_KEY) != params:
        _drop_cs_results(adata)

    adata = _get_norm_log(
        adata,
        layer=raw_layer,
        target_sum=target_sum,
    )

    genes = _get_genes(adata, gene_key)
    genes_to_use = _exclude_genes_by_prefix(
        genes,
        exclude_gene_prefixes,
    )
    gene_mask = genes.isin(genes_to_use)

    resolved_use_hvg = _resolve_use_hvg(
        len(genes_to_use),
        use_hvg,
    )

    if resolved_use_hvg:
        if HVG_KEY not in adata.var:
            adata.var[HVG_KEY] = _compute_hvg_mask(
                adata,
                gene_key=gene_key,
                exclude_gene_prefixes=exclude_gene_prefixes,
            )
        pca_mask = HVG_KEY
    else:
        pca_mask = gene_mask

    if PCA_KEY not in adata.obsm:
        sc.pp.pca(
            adata,
            n_comps=n_pcs,
            layer=NORM_LOG_LAYER,
            mask_var=pca_mask,
            key_added=PCA_KEY,
        )

    if NEIGHBORS_KEY not in adata.uns:
        sc.pp.neighbors(
            adata,
            n_neighbors=n_neighbors,
            n_pcs=n_pcs,
            use_rep=PCA_KEY,
            key_added=NEIGHBORS_KEY,
        )

    adata.uns[CS_PARAMS_KEY] = params
    return adata


def _drop_cs_results(adata: AnnData) -> None:
    """Remove stored HVGs, PCA and neighbors (computed with other parameters)."""
    adata.var.drop(columns=[HVG_KEY], errors="ignore", inplace=True)
    adata.obsm.pop(PCA_KEY, None)
    adata.varm.pop(PCA_KEY, None)
    for key in (PCA_KEY, NEIGHBORS_KEY, CS_PARAMS_KEY):
        adata.uns.pop(key, None)
    for key in (CONNECTIVITIES_KEY, DISTANCES_KEY):
        adata.obsp.pop(key, None)


def _store_cs_results(table: AnnData, adata: AnnData, keep: np.ndarray) -> None:
    """Store the results computed on the cells `keep` of `table` in `table` itself.

    The normalized counts of the other cells (without counts) are 0, their PCA coordinates NaN, and
    they have no edges in the neighbor graph. The metrics always use only the cells with counts.
    """
    idx = np.flatnonzero(keep)
    expand = sp.csr_matrix((np.ones(len(idx)), (idx, np.arange(len(idx)))), shape=(table.n_obs, len(idx)))

    layer = adata.layers[NORM_LOG_LAYER]
    table.layers[NORM_LOG_LAYER] = (expand @ layer).tocsr() if sp.issparse(layer) else expand @ np.asarray(layer)
    if HVG_KEY in adata.var:
        table.var[HVG_KEY] = adata.var[HVG_KEY].to_numpy()
    pca = np.full((table.n_obs, adata.obsm[PCA_KEY].shape[1]), np.nan)
    pca[idx] = adata.obsm[PCA_KEY]
    table.obsm[PCA_KEY] = pca
    if PCA_KEY in adata.varm:
        table.varm[PCA_KEY] = adata.varm[PCA_KEY]
    for key in (CONNECTIVITIES_KEY, DISTANCES_KEY):
        table.obsp[key] = (expand @ adata.obsp[key] @ expand.T).tocsr()
    for key in (PCA_KEY, NEIGHBORS_KEY, CS_PARAMS_KEY, NORM_LOG_PARAMS_KEY):
        if key in adata.uns:
            table.uns[key] = adata.uns[key]


def _prepare_cs_adata(
    sdata: sd.SpatialData,
    tables_key: str,
    use_hvg: bool | None,
    tables_gene_key: str | None = None,
    exclude_gene_prefixes: str | list[str] | tuple[str, ...] | None = DEFAULT_EXCLUDE_GENE_PREFIXES,
    n_neighbors: int = 15,
    n_pcs: int = 50,
    target_sum: float | None = None,
    tables_raw_counts_layer: str | None = None,
):
    """Return the cells with counts, with normalized counts, PCA and neighbors (stored ones are reused when
    computed with the same parameters). The results are also stored in the table."""
    table = sdata.tables[tables_key]
    counts = table.layers[tables_raw_counts_layer] if tables_raw_counts_layer is not None else table.X
    keep = np.asarray(counts.sum(axis=1)).ravel() > 0
    if keep.sum() < 2:
        raise ValueError("Fewer than two non-zero-count cells remain for cluster separability analysis.")
    # cells without counts cannot be normalized; compute on the others and store the results in the table
    adata = table if keep.all() else table[keep].copy()

    adata = _get_pca_and_neighbors(
        adata,
        raw_layer=tables_raw_counts_layer,
        gene_key=tables_gene_key,
        n_neighbors=n_neighbors,
        n_pcs=n_pcs,
        target_sum=target_sum,
        use_hvg=use_hvg,
        exclude_gene_prefixes=exclude_gene_prefixes,
    )
    if not keep.all():
        _store_cs_results(table, adata, keep)
    return adata


def _validate_resolution(resolution: list[float] | tuple[float, ...] | float | int) -> list[float]:
    if isinstance(resolution, float | int):
        resolution = [resolution]
    for res in resolution:
        if not isinstance(res, float | int):
            raise ValueError(f"Resolution {res} is not a float or int.")
        if res < 0:
            raise ValueError(f"Resolution {res} must be positive.")
    return resolution


def run_leiden_clustering_on_adata(
    adata_input,
    resolution: float = 1.0,
    key_added: str = "leiden",
    recompute_neighbors: bool = True,
    n_neighbors: int = 15,
    leiden_kwargs: dict | None = None,
):
    """
    Run Leiden clustering on a provided AnnData object with a precomputed SegTraQ PCA.

    Parameters
    ----------
    adata_input : AnnData
        The AnnData object to cluster. Can be a subset of cells, but must contain
        precomputed PCA coordinates in `adata_input.obsm[PCA_KEY]`.
    resolution : float
        Resolution parameter for Leiden.
    key_added : str
        Key under which to store clustering results in `.obs`.
    recompute_neighbors : bool
        Whether to recompute the neighbor graph from the precomputed SegTraQ PCA.
        If `False`, the existing SegTraQ neighbor graph is reused.
    n_neighbors : int, default=15
        Number of neighbors used when recomputing the neighbor graph.
        Ignored if `recompute_neighbors=False`.
    leiden_kwargs : dict or None, default=None
        Additional keyword arguments to pass to `scanpy.tl.leiden()`.
        By default, `n_iterations=2` is used. This can be overridden via
        `leiden_kwargs`. For example, `flavor='igraph'` can be used to specify
        the Leiden implementation.

    Returns
    -------
    labels : pd.Series
        The Leiden cluster labels.
    """
    adata = adata_input.copy()

    if recompute_neighbors:
        sc.pp.neighbors(
            adata,
            n_neighbors=n_neighbors,
            use_rep=PCA_KEY,
        )
    else:
        adata.uns["neighbors"] = adata.uns[NEIGHBORS_KEY]
        adata.obsp["connectivities"] = adata.obsp[CONNECTIVITIES_KEY]

    # setting the default number of Leiden iterations to 2,
    # while allowing the user to override it via leiden_kwargs
    kwargs = {"n_iterations": 2, **(leiden_kwargs or {})}

    sc.tl.leiden(
        adata,
        resolution=resolution,
        key_added=key_added,
        **kwargs,
    )

    return adata.obs[key_added].copy()


def subset_adata(
    adata: ad.AnnData,
    frac_cells_subset: float,
    random_state: int,
):
    rng = np.random.default_rng(random_state)

    n_cells = adata.shape[0]
    if frac_cells_subset <= 0.0 or frac_cells_subset > 1.0:
        raise ValueError("frac_cells_subset must be in the interval (0, 1].")

    n_cells_subset = int(n_cells * frac_cells_subset)
    if n_cells_subset < 2:
        raise ValueError(
            "frac_cells_subset results in fewer than 2 cells in the subset. "
            "Please increase frac_cells_subset or provide more cells."
        )

    if n_cells_subset == n_cells:
        return adata.copy(), f"cells{n_cells_subset}"

    cell_idx = rng.choice(n_cells, size=n_cells_subset, replace=False)
    return adata[cell_idx, :], f"cells{n_cells_subset}"


def run_leiden_clustering_on_random_subset(
    sdata: sd.SpatialData,
    adata_prepared: ad.AnnData,
    tables_key: str,
    resolution: float = 1.0,
    frac_cells_subset: float = 0.63,
    key_prefix: str = "leiden",
    random_state: int = 42,
    n_neighbors: int = 15,
    leiden_kwargs: dict | None = None,
    inplace: bool = True,
):
    adata_full = sdata.tables[tables_key]

    adata_subset, subset_label = subset_adata(
        adata_prepared,
        frac_cells_subset=frac_cells_subset,
        random_state=random_state,
    )

    if frac_cells_subset < 1.0:
        key_added = f"{key_prefix}_{subset_label}_res{resolution}_seed{random_state}"
    else:  # all cells: the seed is not used
        key_added = f"{key_prefix}_res{resolution}"

    labels = run_leiden_clustering_on_adata(
        adata_subset,
        resolution=resolution,
        key_added=key_added,
        recompute_neighbors=frac_cells_subset < 1.0,
        n_neighbors=n_neighbors,
        leiden_kwargs=leiden_kwargs,
    )

    if inplace:
        adata_full.obs[key_added] = labels.reindex(adata_full.obs_names).astype("category")

    return key_added, labels.values


def _connectedness(
    connectivities: sp.spmatrix,
    labels: np.ndarray,
    use_weights: bool = False,
    min_cluster_size: int = 10,
) -> float:
    """
    Compute how well connected a clustering is in a kNN graph.

    For every labeled cell, the fraction of its labeled neighbors that share its
    label is computed (weighted by edge weight if `use_weights=True`). These
    per-cell values are averaged per cluster, and the per-cluster means are
    averaged with equal weight, so that large clusters do not dominate the score.
    Clusters with fewer than `min_cluster_size` cells are left out of this average.

    The mean of per-cluster means is then corrected for chance. If labels were
    assigned at random, a cell in cluster k would be expected to score
    ``(n_k - 1) / (n - 1)``, where ``n_k`` is the size of cluster k and ``n`` the
    number of labeled cells. With ``E`` the mean of these expected values over the
    kept clusters, the score is ``(observed - E) / (1 - E)``. It is 1 when every
    neighbor shares the cell's label, about 0 for random labels, and negative
    when cells are less connected to their own cluster than expected by chance.

    Parameters
    ----------
    connectivities : scipy.sparse.spmatrix
        Sparse connectivity matrix (n_cells x n_cells), e.g. from Scanpy.
        Nonzero entries indicate graph neighbors.
    labels : np.ndarray
        Cluster labels of shape (n_cells,).
    use_weights : bool
        Use edge weights to evaluate connectedness. If false, fraction of
        equal neighbors is used.
    min_cluster_size : int, default=10
        Clusters with fewer cells than this are not included in the average.
        Their cells still count as neighbors of other cells.

    Returns
    -------
    float
        Chance-corrected mean cluster connectedness, at most 1. NaN if fewer than
        two clusters have at least `min_cluster_size` cells.
    """

    if not sp.issparse(connectivities):
        raise ValueError("connectivities must be a scipy sparse matrix")

    if connectivities.shape[0] != len(labels):
        raise ValueError("connectivities and labels must have compatible shapes")

    if isinstance(min_cluster_size, bool) or not isinstance(min_cluster_size, int | np.integer) or min_cluster_size < 1:
        raise ValueError(f"min_cluster_size must be a positive integer, got {min_cluster_size!r}")

    G = connectivities.tocsr()

    labels = np.asarray(labels, dtype=object)
    # Define which cells are labeled (non-missing)
    # to avoid false negatives in comparison below
    labeled_mask = ~pd.isna(labels)

    n = G.shape[0]
    per_cell = np.empty(n)
    per_cell.fill(np.nan)

    for i in range(n):
        if not labeled_mask[i]:
            continue

        start, end = G.indptr[i], G.indptr[i + 1]
        neighbors = G.indices[start:end]

        if len(neighbors) == 0:
            continue

        # Only consider labeled neighbors
        neigh_labeled = labeled_mask[neighbors]
        if not np.any(neigh_labeled):
            continue

        neighbors = neighbors[neigh_labeled]
        same = labels[neighbors] == labels[i]

        if use_weights:
            row_w = G.data[start:end]
            row_w = row_w[neigh_labeled]
            denom = row_w.sum()
            if denom <= 0:
                continue

            per_cell[i] = float(row_w[same].sum() / denom)

        else:
            per_cell[i] = float(np.mean(same))

    cluster_sizes = pd.Series(labels[labeled_mask]).value_counts()
    kept = cluster_sizes[cluster_sizes >= min_cluster_size]
    if len(kept) < 2:
        warnings.warn(
            f"Fewer than two clusters have at least {min_cluster_size} cells. Connectedness is set to NaN.",
            stacklevel=2,
        )
        return float("nan")

    scored = ~np.isnan(per_cell)
    per_cluster = pd.Series(per_cell[scored]).groupby(labels[scored]).mean().reindex(kept.index)
    if per_cluster.isna().any():
        kept = kept[per_cluster.notna()]
        per_cluster = per_cluster.dropna()
        if len(kept) < 2:
            warnings.warn(
                "Fewer than two clusters have cells with labeled neighbors. Connectedness is set to NaN.",
                stacklevel=2,
            )
            return float("nan")

    n_labeled = int(labeled_mask.sum())
    expected = float(((kept - 1) / (n_labeled - 1)).mean())
    observed = float(per_cluster.mean())
    return (observed - expected) / (1 - expected)
