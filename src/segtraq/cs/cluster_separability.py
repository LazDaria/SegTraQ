import warnings

import numpy as np
import pandas as pd
import spatialdata as sd
from sklearn.metrics import silhouette_score as _silhouette_score

from .._threads import with_pinned_threads
from ..constants import CONNECTIVITIES_KEY, DEFAULT_EXCLUDE_GENE_PREFIXES, PCA_KEY
from ..utils import merge_into_uns
from .utils import (
    _connectedness,
    _prepare_cs_adata,
    _validate_resolution,
    run_leiden_clustering_on_random_subset,
)


@with_pinned_threads
def connectedness(
    sdata: sd.SpatialData,
    tables_gene_key: str | None = None,
    tables_raw_counts_layer: str | None = None,
    resolution: float | list[float] = 0.2,
    use_weights: bool = False,
    min_cluster_size: int = 10,
    tables_key: str = "table",
    key_prefix: str = "leiden",
    cell_type_key: str | None = None,
    use_hvg: bool | None = None,
    exclude_gene_prefixes: str | list[str] | tuple[str, ...] | None = DEFAULT_EXCLUDE_GENE_PREFIXES,
    n_neighbors: int = 15,
    n_pcs: int = 50,
    target_sum: float | None = None,
    inplace: bool = True,
    leiden_kwargs: dict | None = None,
    n_jobs: int | None = None,
) -> float:
    """
    Compute how well cell labels agree with the expression neighbors of the cells.

    For each cell, connectedness is the fraction of its neighbors in the kNN graph (in PCA space) that
    share its label. The values are averaged per cluster, the cluster means are averaged with equal
    weight, and the result is corrected for chance: 1 means that all neighbors share the label, 0 that
    they do so as often as expected by chance, and negative values less often. Clusters with fewer
    than `min_cluster_size` cells and cells without a label are not scored.

    The labels are taken from `cell_type_key`. If it is None, the cells are clustered with Leiden at
    `resolution` (default 0.2); if several resolutions are given, the highest connectedness is returned.

    Parameters
    ----------
    sdata : SpatialData
        SpatialData object with the transcripts (`points`), the cell boundaries (`shapes`) and the
        cell x gene table (`tables`).
    tables_gene_key : str or None, default=None
        Column in `sdata.tables[tables_key].var` with the gene names. If None, `var_names` are used.
    tables_raw_counts_layer : str or None, default=None
        Layer of `sdata.tables[tables_key]` with the raw counts. If None, `X` is used.
    resolution : float or list of float, default=0.2
        The resolution parameter(s) for Leiden clustering.
    use_weights : bool, default=False
        Use edge weights to evaluate connectedness. If false, fraction of
        equal neighbors is used.
    min_cluster_size : int, default=10
        Clusters (or cell types) with fewer cells than this are not included in the
        average. Their cells still count as neighbors of other cells.
    tables_key : str, default='table'
        Key of the cell x gene table in `sdata.tables`.
    key_prefix : str, default='leiden'
        Prefix of the Leiden cluster columns written to `sdata.tables[tables_key].obs`. The
        columns are named `{key_prefix}_res{resolution}`.
    cell_type_key : str or None, default=None
        If provided, compute cluster connectedness for this clustering only.
    use_hvg : bool or None, default=None
        If `None`, use 2,000 HVGs for PCA when the panel contains more than
        8,000 genes. If `True`, always use HVGs. If `False`, use all genes.
    exclude_gene_prefixes : str, list of str, tuple of str, or None, default=('MT-', 'RPL', 'RPS')
        Gene prefixes excluded from PCA feature selection. By default (``('MT-', 'RPL', 'RPS')``),
        mitochondrial and ribosomal genes are excluded. This filtering is
        applied independently of HVG selection. Set to None to use all genes.
    n_neighbors : int, default=15
        Number of neighbors to use for computing the connectivity matrix.
    n_pcs : int, default=50
        Number of principal components to compute for PCA.
    target_sum : float or None, default=None
        Target sum for normalization in `scanpy.pp.normalize_total()` before PCA.
    inplace : bool, default=True
        If True, store the connectedness in
        `sdata.tables[tables_key].uns['connectedness_<cell_type_key>']`, or in
        `uns['connectedness_leiden']` without `cell_type_key`.
    leiden_kwargs : dict or None, default=None
        Additional keyword arguments to pass to `scanpy.tl.leiden()`.
        For example, `flavor='igraph'` can be used to specify the Leiden implementation.
    n_jobs : int or None, default=None
        Number of threads used by numba, BLAS and OpenMP for PCA, neighbor
        graph construction and clustering. If None, uses `segtraq.settings.n_jobs` (default: 1).
        Set to -1 to use all CPUs available to the current process.
        Results are only reproducible for a fixed number of threads.

    Returns
    -------
    float
        Connectedness of `cell_type_key`, or the highest connectedness across resolutions. NaN if
        fewer than two clusters have at least `min_cluster_size` cells.
        If `inplace=True`, also stored in
        `sdata.tables[tables_key].uns['connectedness_<cell_type_key>']`, or in
        `uns['connectedness_leiden']` without `cell_type_key`, and the Leiden labels in
        `obs['<key_prefix>_res<resolution>']`. Intermediate results are stored in the table also with
        `inplace=False`, so that later calls with the same parameters can reuse them: the normalized
        counts (`layers['norm_log_segtraq']`), the PCA (`X_pca_segtraq`) and the kNN graph
        (`neighbors_segtraq`). Cells without counts have normalized counts of 0, NaN in the PCA and no
        edges in the kNN graph.
    """
    adata = _prepare_cs_adata(
        sdata,
        tables_key=tables_key,
        tables_gene_key=tables_gene_key,
        use_hvg=use_hvg,
        exclude_gene_prefixes=exclude_gene_prefixes,
        n_neighbors=n_neighbors,
        n_pcs=n_pcs,
        target_sum=target_sum,
        tables_raw_counts_layer=tables_raw_counts_layer,
    )
    # transforming the resolutions into a list if it is not already one
    resolution = _validate_resolution(resolution)

    best_distance = np.nan
    if cell_type_key is not None:
        if cell_type_key not in adata.obs:
            raise ValueError(
                f"cell_type_key '{cell_type_key}' not found in adata.obs. Available keys: {list(adata.obs.keys())}"
            )
        labels = adata.obs[cell_type_key].values
        valid_labels = labels[~pd.isna(labels)]
        if len(pd.unique(valid_labels)) > 1:
            distance_val = float(
                _connectedness(
                    adata.obsp[CONNECTIVITIES_KEY],
                    labels,
                    use_weights=use_weights,
                    min_cluster_size=min_cluster_size,
                )
            )
            if inplace:
                merge_into_uns(
                    sdata,
                    tables_key=tables_key,
                    updates={f"connectedness_{cell_type_key}": distance_val},
                )
            return distance_val
        else:
            raise ValueError(f"cell_type_key '{cell_type_key}' must contain more than one cluster")

    for res in resolution:
        _, labels = run_leiden_clustering_on_random_subset(
            sdata=sdata,
            adata_prepared=adata,
            tables_key=tables_key,
            resolution=res,
            frac_cells_subset=1.0,
            key_prefix=key_prefix,
            n_neighbors=n_neighbors,
            leiden_kwargs=leiden_kwargs,
            inplace=inplace,
        )
        valid_labels = labels[~pd.isna(labels)]

        if len(pd.unique(valid_labels)) > 1:
            distance_val = _connectedness(
                adata.obsp[CONNECTIVITIES_KEY],
                labels,
                use_weights=use_weights,
                min_cluster_size=min_cluster_size,
            )
            if np.isnan(best_distance) or distance_val > best_distance:
                best_distance = float(distance_val)
        else:
            warnings.warn(
                f"Leiden clustering at resolution {res} produced only one cluster. Skipping connectedness calculation.",
                stacklevel=2,
            )

    if inplace:
        merge_into_uns(sdata, tables_key=tables_key, updates={"connectedness_leiden": best_distance})

    return best_distance


@with_pinned_threads
def silhouette_score(
    sdata: sd.SpatialData,
    tables_gene_key: str | None = None,
    tables_raw_counts_layer: str | None = None,
    resolution: float | list[float] = 0.2,
    metric: str = "euclidean",
    tables_key: str = "table",
    key_prefix: str = "leiden",
    cell_type_key: str | None = None,
    use_hvg: bool | None = None,
    exclude_gene_prefixes: str | list[str] | tuple[str, ...] | None = DEFAULT_EXCLUDE_GENE_PREFIXES,
    n_neighbors: int = 15,
    n_pcs: int = 50,
    target_sum: float | None = None,
    inplace: bool = True,
    leiden_kwargs: dict | None = None,
    n_jobs: int | None = None,
) -> float:
    """
    Compute the silhouette score of cell labels in the PCA space of the expression.

    The score ranges from -1 to 1; higher values mean that cells are closer to cells with the same
    label than to cells with other labels.

    The labels are taken from `cell_type_key`. If it is None, the cells are clustered with Leiden at
    `resolution` (default 0.2); if several resolutions are given, the highest score is returned.

    Parameters
    ----------
    sdata : SpatialData
        SpatialData object with the transcripts (`points`), the cell boundaries (`shapes`) and the
        cell x gene table (`tables`).
    tables_gene_key : str or None, default=None
        Column in `sdata.tables[tables_key].var` with the gene names. If None, `var_names` are used.
    tables_raw_counts_layer : str or None, default=None
        Layer of `sdata.tables[tables_key]` with the raw counts. If None, `X` is used.
    resolution : float or list of float, default=0.2
        The resolution parameter(s) for Leiden clustering.
    metric : str, default='euclidean'
        The metric to use for silhouette score calculation.
    tables_key : str, default='table'
        Key of the cell x gene table in `sdata.tables`.
    key_prefix : str, default='leiden'
        Prefix of the Leiden cluster columns written to `sdata.tables[tables_key].obs`. The
        columns are named `{key_prefix}_res{resolution}`.
    cell_type_key : str or None, default=None
        If provided, compute the silhouette score for provided labels.
    use_hvg : bool or None, default=None
        If `None`, use 2,000 HVGs for PCA when the panel contains more than
        8,000 genes. If `True`, always use HVGs. If `False`, use all genes.
    exclude_gene_prefixes : str, list of str, tuple of str, or None, default=('MT-', 'RPL', 'RPS')
        Gene prefixes excluded from PCA feature selection. By default (``('MT-', 'RPL', 'RPS')``),
        mitochondrial and ribosomal genes are excluded. This filtering is
        applied independently of HVG selection. Set to None to use all genes.
    n_neighbors : int, default=15
        Number of neighbors to use for computing the connectivity matrix.
    n_pcs : int, default=50
        Number of principal components to compute for PCA.
    target_sum : float or None, default=None
        Target sum for normalization in `scanpy.pp.normalize_total()` before PCA.
    inplace : bool, default=True
        If True, store the score in
        `sdata.tables[tables_key].uns['silhouette_score_<cell_type_key>']`, or in
        `uns['silhouette_score_leiden']` without `cell_type_key`.
    leiden_kwargs : dict or None, default=None
        Additional keyword arguments to pass to `scanpy.tl.leiden()`.
        For example, `flavor='igraph'` can be used to specify the Leiden implementation.
    n_jobs : int or None, default=None
        Number of threads used by numba, BLAS and OpenMP for PCA, neighbor
        graph construction and clustering. If None, uses `segtraq.settings.n_jobs` (default: 1).
        Set to -1 to use all CPUs available to the current process.
        Results are only reproducible for a fixed number of threads.

    Returns
    -------
    float
        Silhouette score of `cell_type_key`, or the highest score across resolutions. NaN if there
        are fewer than two clusters.
        If `inplace=True`, also stored in
        `sdata.tables[tables_key].uns['silhouette_score_<cell_type_key>']`, or in
        `uns['silhouette_score_leiden']` without `cell_type_key`, and the Leiden labels in
        `obs['<key_prefix>_res<resolution>']`. Intermediate results are stored in the table also with
        `inplace=False`, so that later calls with the same parameters can reuse them: the normalized
        counts (`layers['norm_log_segtraq']`), the PCA (`X_pca_segtraq`) and the kNN graph
        (`neighbors_segtraq`). Cells without counts have normalized counts of 0, NaN in the PCA and no
        edges in the kNN graph.
    """
    adata = _prepare_cs_adata(
        sdata,
        tables_key=tables_key,
        tables_gene_key=tables_gene_key,
        use_hvg=use_hvg,
        exclude_gene_prefixes=exclude_gene_prefixes,
        n_neighbors=n_neighbors,
        n_pcs=n_pcs,
        target_sum=target_sum,
        tables_raw_counts_layer=tables_raw_counts_layer,
    )
    best_silhouette_score = np.nan
    # transforming the resolutions into a list if it is not already one
    resolution = _validate_resolution(resolution)

    if cell_type_key is not None:
        if cell_type_key not in adata.obs:
            raise ValueError(
                f"cell_type_key '{cell_type_key}' not found in adata.obs. Available keys: {list(adata.obs.keys())}"
            )

        labels_nn = adata.obs[cell_type_key].dropna()
        if labels_nn.nunique() > 1:  # Ensure more than one cluster exists
            # remove NaN labels
            adata_subset = adata[~pd.isna(adata.obs[cell_type_key]), :]
            labels = adata_subset.obs[cell_type_key].values
            silhouette_avg = _silhouette_score(adata_subset.obsm[PCA_KEY], labels, metric=metric)
            best_silhouette_score = float(silhouette_avg)
            key = f"silhouette_score_{cell_type_key}"

            # handle inplace within the branch and return early, avoiding fall-through
            if inplace:
                merge_into_uns(sdata, tables_key=tables_key, updates={key: best_silhouette_score})
            return best_silhouette_score
        else:
            raise ValueError(f"cell_type_key '{cell_type_key}' must contain more than one cluster")

    else:
        key = "silhouette_score_leiden"
        for res in resolution:
            _, labels = run_leiden_clustering_on_random_subset(
                sdata=sdata,
                adata_prepared=adata,
                tables_key=tables_key,
                resolution=res,
                frac_cells_subset=1.0,
                key_prefix=key_prefix,
                n_neighbors=n_neighbors,
                leiden_kwargs=leiden_kwargs,
                inplace=inplace,
            )

            if len(pd.unique(labels)) > 1:  # Ensure more than one cluster exists
                silhouette_avg = _silhouette_score(adata.obsm[PCA_KEY], labels, metric=metric)

                if np.isnan(best_silhouette_score) or silhouette_avg > best_silhouette_score:
                    best_silhouette_score = float(silhouette_avg)
            else:
                warnings.warn(
                    f"Leiden clustering at resolution {res} produced only one cluster. "
                    f"Skipping silhouette score calculation.",
                    stacklevel=2,
                )

    if inplace:
        merge_into_uns(sdata, tables_key=tables_key, updates={key: best_silhouette_score})

    return best_silhouette_score
