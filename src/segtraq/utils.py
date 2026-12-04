import collections
import copy
import json
import math
import warnings
from collections.abc import Callable, Set
from importlib.metadata import version

import dask.dataframe as dd
import geopandas as gpd
import numpy as np
import pandas as pd
import scanpy as sc
import shapely
import spatialdata as sd
import xarray as xr
from anndata import AnnData
from dask import delayed
from joblib import Parallel
from joblib import delayed as joblib_delayed
from packaging import version as pkg_version
from rasterio.features import shapes
from scipy import sparse
from scipy.spatial.distance import cdist
from scipy.stats import rankdata
from shapely.affinity import affine_transform, translate
from shapely.geometry import shape
from sklearn.metrics import roc_auc_score
from spatialdata.models import PointsModel
from spatialdata.transformations import (
    get_transformation,
    get_transformation_between_coordinate_systems,
    set_transformation,
)

from ._settings import settings
from .bl import baseline as bl
from .constants import (
    DEFAULT_CONTROL_PREFIXES,
    DEFAULT_EXCLUDE_GENE_PREFIXES,
    NORM_LOG_LAYER,
    NORM_LOG_PARAMS_KEY,
    NUCLEUS_MATCHING_PARAMS_KEY,
    SEGTRAQ_CELL_ID_KEY,
)


def _params_string(**params) -> str:
    """Encode the parameters of a stored result as a string (JSON), so that it can be stored in `uns`."""
    return json.dumps(params, sort_keys=True, default=list)


def _nucleus_matching_params(nucleus_shapes_key, select_by, min_intersection_area) -> str:
    return _params_string(
        nucleus_shapes_key=nucleus_shapes_key, select_by=select_by, min_intersection_area=float(min_intersection_area)
    )


def _has_current_nucleus_matching(adata, nucleus_shapes_key, select_by, min_intersection_area) -> bool:
    """Whether `adata.obs` holds a nucleus matching computed with these parameters (and can be reused)."""
    return "nucleus_id" in adata.obs.columns and adata.uns.get(NUCLEUS_MATCHING_PARAMS_KEY) == _nucleus_matching_params(
        nucleus_shapes_key, select_by, min_intersection_area
    )


def _to_ndarray(x) -> np.ndarray:
    return x.toarray() if hasattr(x, "toarray") else np.asarray(x)


def _looks_like_counts(x, n: int = 1000, tol: float = 1e-8) -> bool:
    """Quickly check if data looks like non-negative integer counts."""
    if sparse.issparse(x):
        # Nonzero entries only (zeros are fine for count check)
        arr = x.data
    elif hasattr(x, "values") and not isinstance(x, np.ndarray):
        arr = np.asarray(x.values).ravel()
    else:
        arr = np.asarray(x).ravel()

    if arr.size == 0:
        return False
    if np.issubdtype(arr.dtype, np.integer):
        return True

    # a local generator: deterministic, and the global random state of the user is not changed
    samp = arr if arr.size <= n else np.random.default_rng(0).choice(arr, n, replace=False)
    return np.all(samp >= 0) and np.allclose(samp, np.round(samp), atol=tol)


def _resolve_use_hvg(n_genes: int, use_hvg: bool | None) -> bool:
    """Resolve whether HVGs should be used based on panel size and user override."""
    if use_hvg is None:
        return n_genes > 8000
    return use_hvg


def _compute_hvg_mask(
    adata: AnnData,
    *,
    n_top_genes: int = 2000,
    gene_key: str | None = None,
    exclude_gene_prefixes: str | list[str] | tuple[str, ...] | None = None,
) -> np.ndarray:
    """Compute an HVG mask from SegTraQ's normalized-log expression layer."""
    if NORM_LOG_LAYER not in adata.layers:
        raise KeyError(f"{NORM_LOG_LAYER!r} not found in `adata.layers`.")

    genes = _get_genes(adata, gene_key)
    genes_to_use = _exclude_genes_by_prefix(
        genes,
        exclude_gene_prefixes,
    )
    keep = genes.isin(genes_to_use)

    # Work on a copy
    adata_hvg = adata[:, keep].copy()

    hvg = sc.pp.highly_variable_genes(
        adata_hvg,
        flavor="seurat",
        n_top_genes=min(n_top_genes, adata_hvg.n_vars),
        layer=NORM_LOG_LAYER,
        inplace=False,
    )

    # Map HVGs back to the original gene space
    mask = np.zeros(adata.n_vars, dtype=bool)
    mask[np.flatnonzero(keep)] = hvg["highly_variable"].to_numpy()

    return mask


def _apply_overlap_filter(marker_dict: dict[str, list[str]], t, n_ct) -> dict[str, list[str]]:
    """Drop genes that appear in the lists of at least `t * n_ct` cell types, and of at least two.

    A gene in the list of a single cell type is never dropped. Without this lower bound, every gene
    would be dropped for `t * n_ct <= 1`, e.g. with the default `t_pos=0.25` and four or fewer cell
    types.
    """
    all_genes = [g for gl in marker_dict.values() for g in gl]
    if not all_genes:
        return {k: [] for k in marker_dict}
    counts = pd.Series(all_genes).value_counts()
    drop_genes = set(counts[counts >= max(2, t * n_ct)].index)

    return {ct: [g for g in gl if g not in drop_genes] for ct, gl in marker_dict.items()}


def _resolve_obs_index_ambiguity(
    sdata: sd.SpatialData,
    tables_key: str,
    tables_cell_id_key: str,
) -> None:
    """
    Ensure tables_cell_id_key exists as a plain column in adata.obs.

    Three cases:

    - Cell ID is only a column → no action needed.
    - Cell ID is only the index name → add it as a column from the index values.
    - Cell ID is both index name and column → verify they are identical and have
      the same dtype, raise if not.

    Parameters
    ----------
    sdata : SpatialData
        The SpatialData object to fix in place.
    tables_key : str
        Key of the cell x gene table in `sdata.tables`.
    tables_cell_id_key : str
        Column name that should exist in obs (and may also be the index name).
    """
    table = sdata.tables[tables_key]
    obs = table.obs

    is_column = tables_cell_id_key in obs.columns
    is_index_name = obs.index.name == tables_cell_id_key

    if is_column and not is_index_name:
        # Perfect — nothing to do
        return

    elif is_index_name and not is_column:
        # Add the index as a column
        obs[tables_cell_id_key] = obs.index.values

    elif is_index_name and is_column:
        # Both exist — verify they are consistent
        index_vals = obs.index.astype(obs[tables_cell_id_key].dtype)
        if not (index_vals == obs[tables_cell_id_key].values).all():
            raise ValueError(
                f"'{tables_cell_id_key}' exists as both the obs index name and a column "
                f"in sdata.tables['{tables_key}'], but their values are not identical. "
                "Please resolve this inconsistency before proceeding."
            )
        if obs.index.dtype != obs[tables_cell_id_key].dtype:
            raise ValueError(
                f"'{tables_cell_id_key}' exists as both the obs index name and a column "
                f"in sdata.tables['{tables_key}'], but their dtypes differ: "
                f"index is {obs.index.dtype}, column is {obs[tables_cell_id_key].dtype}. "
                "Please ensure they have the same dtype before proceeding."
            )
        # Values and dtypes match — no action needed
        return


def _assign_celltype_by_pearson(
    adata: AnnData,
    ref_mean_df: pd.DataFrame,
    tables_cell_id_key: str = "cell_id",
    genes_to_use: set[str] | None = None,
) -> pd.DataFrame:
    """
    Assign cell types to query cells by Pearson correlation to reference mean profiles.

    Parameters
    ----------
    adata : AnnData
        Query dataset after normalization and log1p transformation.
    ref_mean_df : pd.DataFrame
        Reference mean expression profiles with cell types as rows and genes as columns.
    tables_cell_id_key : str, default='cell_id'
        Column in `adata.obs` containing unique cell identifiers.
    genes_to_use : set of str or None, default=None
        Optional subset of genes to use for Pearson correlation.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns `tables_cell_id_key`, `'transferred_cell_type'`,
        and `'pearson_score'`.
    """
    if tables_cell_id_key not in adata.obs.columns:
        raise KeyError(f"'{tables_cell_id_key}' not found in `adata.obs`.")

    genes = adata.var_names

    X_query = pd.DataFrame(
        _to_ndarray(adata.X),
        index=adata.obs[tables_cell_id_key].values,
        columns=genes,
    )

    common_genes = X_query.columns.intersection(ref_mean_df.columns)

    if genes_to_use is not None:
        common_genes = common_genes.intersection(pd.Index(list(genes_to_use)))

    if len(common_genes) == 0:
        raise ValueError("No common genes found between query and reference after filtering.")

    X_query = X_query[common_genes]
    X_ref = ref_mean_df[common_genes]

    cor_mat = 1.0 - cdist(X_query.values, X_ref.values, metric="correlation")
    cor_df = pd.DataFrame(cor_mat, index=X_query.index, columns=X_ref.index)

    best_celltype = cor_df.idxmax(axis=1)
    best_score = cor_df.max(axis=1)

    return pd.DataFrame(
        {
            tables_cell_id_key: X_query.index,
            "transferred_cell_type": best_celltype.values,
            "pearson_score": best_score.values,
        }
    )


def _get_count_matrix(adata, layer: str | None = None, layer_arg: str = "tables_raw_counts_layer"):
    """Return raw count matrix from `adata.layers[layer]` or `adata.X`.

    Parameters
    ----------
    adata : AnnData
        AnnData object containing count data.
    layer : str or None, default=None
        Layer containing raw counts. If `None`, counts are expected in `adata.X`.
    layer_arg : str, default='tables_raw_counts_layer'
        Name of the user-facing parameter that sets the layer, for the error message:
        'tables_raw_counts_layer' for the spatial table, 'ref_raw_counts_layer' for the reference.

    Returns
    -------
    scipy.sparse matrix or numpy.ndarray
        Raw count matrix.
    """
    if layer is not None:
        if layer not in adata.layers:
            raise KeyError(f"Layer {layer!r} not found in `adata.layers`.")
        X = adata.layers[layer]
        source = f"adata.layers[{layer!r}]"
    else:
        X = adata.X
        source = "adata.X"

    if not _looks_like_counts(X):
        raise ValueError(
            f"Expected raw count data in `{source}`, but the selected matrix "
            "does not look like non-negative integer counts. "
            f"You can set the layer containing raw counts with the `{layer_arg}` parameter "
            f"(available layers: {list(adata.layers.keys())})."
        )

    return X


def _get_norm_log(
    adata: AnnData,
    layer: str | None = None,
    target_sum: float = 1e4,
    layer_arg: str = "tables_raw_counts_layer",
) -> AnnData:
    """
    Ensure `adata.layers[NORM_LOG_LAYER]` exists and return its key.

    If the layer already exists and was computed with the same `layer` and `target_sum` (stored in
    `adata.uns[NORM_LOG_PARAMS_KEY]`), it is reused. Otherwise, raw counts are taken from `layer` (or `.X` if None),
    normalized with `sc.pp.normalize_total`, log-transformed with
    `sc.pp.log1p`, and stored in `adata.layers[NORM_LOG_LAYER]`.

    Parameters
    ----------
    adata : AnnData
    layer : str or None
        Source of raw counts. None → use `.X`.
    target_sum : float
        Passed to `sc.pp.normalize_total`.
    layer_arg : str, default='tables_raw_counts_layer'
        Name of the user-facing parameter that sets the layer, for the error message (see
        `_get_count_matrix`).

    Returns
    -------
    AnnData
        The AnnData object with `NORM_LOG_LAYER` added.
    """
    # reuse the layer only if it was computed from the same counts with the same target sum, e.g. not
    # the layer of the cluster separability metrics (target_sum=None) for label transfer (1e4)
    params = _params_string(layer=layer, target_sum=target_sum)
    if NORM_LOG_LAYER in adata.layers and adata.uns.get(NORM_LOG_PARAMS_KEY) == params:
        return adata

    if adata.is_view:
        adata = adata.copy()

    raw = _get_count_matrix(adata, layer=layer, layer_arg=layer_arg)  # validates integer counts
    # scanpy < 1.13 notes in uns['log1p'] that the object is log-transformed, also when only a layer is;
    # X still holds counts, so the note of the user (if any) is restored after the transformation
    log1p_note = adata.uns.pop("log1p", None)

    # Preserve raw counts and create the SegTraQ-normalized layer.
    adata.layers[NORM_LOG_LAYER] = raw.copy()

    sc.pp.normalize_total(
        adata,
        target_sum=target_sum,
        layer=NORM_LOG_LAYER,
    )

    sc.pp.log1p(
        adata,
        layer=NORM_LOG_LAYER,
    )
    adata.uns.pop("log1p", None)
    if log1p_note is not None:
        adata.uns["log1p"] = log1p_note
    adata.uns[NORM_LOG_PARAMS_KEY] = params

    return adata


def _get_genes(
    adata: AnnData,
    gene_key: str | None = None,
) -> pd.Index:
    """
    Return gene identifiers from an AnnData object.

    Parameters
    ----------
    adata : AnnData
        AnnData object.
    gene_key : str or None, default=None
        Column in `adata.var` containing gene identifiers. If `None`,
        `adata.var_names` are used.

    Returns
    -------
    pandas.Index
        Gene identifiers from `adata.var_names` or `adata.var[gene_key]`.
    """
    if gene_key is None:
        genes = pd.Index(adata.var_names)
    else:
        if gene_key not in adata.var.columns:
            raise KeyError(f"'{gene_key}' not found in `adata.var`.")
        genes = pd.Index(adata.var[gene_key].values)

    if genes.duplicated().any():
        raise ValueError("Gene identifiers are not unique.")

    return genes


def _exclude_genes_by_prefix(
    genes: pd.Index,
    exclude_gene_prefixes: str | list[str] | tuple[str, ...] | None = DEFAULT_EXCLUDE_GENE_PREFIXES,
) -> pd.Index:
    """Return genes excluding those matching the specified prefixes."""
    if exclude_gene_prefixes is None:
        return genes

    if isinstance(exclude_gene_prefixes, str):
        exclude_gene_prefixes = (exclude_gene_prefixes,)

    prefixes = tuple(prefix.upper() for prefix in exclude_gene_prefixes)
    keep = ~genes.astype(str).str.upper().str.startswith(prefixes)

    return genes[keep]


def _make_ref_genes_unique(
    adata_ref: AnnData,
    ref_gene_key: str | None = None,
) -> AnnData:
    """
    Ensure gene identifiers used as var_names are unique.

    If `ref_gene_key` is provided, use `adata_ref.var[ref_gene_key]`
    as `var_names`. Duplicate identifiers are made unique using
    `var_names_make_unique()`.
    """
    adata_ref = adata_ref.copy()

    if ref_gene_key is not None:
        if ref_gene_key not in adata_ref.var.columns:
            raise KeyError(f"'{ref_gene_key}' not found in `adata_ref.var`.")

        adata_ref.var_names = adata_ref.var[ref_gene_key].astype(str)

    if not adata_ref.var_names.is_unique:
        warnings.warn(
            "Gene identifiers are not unique. Making them unique with `adata_ref.var_names_make_unique()`.",
            UserWarning,
            stacklevel=2,
        )
        adata_ref.var_names_make_unique()

    return adata_ref


def _align_query_reference_genes(
    adata_q: AnnData,
    adata_ref: AnnData,
    tables_gene_key: str | None = None,
    query_gene_key: str | None = None,
    ref_gene_key: str | None = None,
) -> tuple[AnnData, AnnData]:
    """
    Align query and reference genes and convert both to the canonical
    table gene namespace.

    `query_gene_key` and `ref_gene_key` define the identifiers used to
    match query and reference genes. The returned AnnData objects contain
    only shared genes, with `var_names` set to the corresponding
    `tables_gene_key` identifiers.
    """
    matching_gene_key = query_gene_key if query_gene_key is not None else tables_gene_key

    query_genes = _get_genes(
        adata=adata_q,
        gene_key=matching_gene_key,
    )

    table_genes = _get_genes(
        adata=adata_q,
        gene_key=tables_gene_key,
    )

    # Put reference matching identifiers into var_names.
    adata_ref = _make_ref_genes_unique(
        adata_ref,
        ref_gene_key=ref_gene_key,
    )

    # Find reference genes present in the query.
    mask = adata_ref.var_names.isin(query_genes)

    if mask.sum() == 0:
        raise ValueError(
            "No common genes found between query and reference. "
            "Check that `ref_gene_key` and `query_gene_key` contain "
            "matching gene identifiers."
        )

    shared_matching_genes = adata_ref.var_names[mask]

    adata_ref = adata_ref[:, mask].copy()

    query_to_table = pd.Series(
        table_genes.to_numpy(),
        index=query_genes,
    )

    canonical_genes = pd.Index(query_to_table.loc[shared_matching_genes].to_numpy())

    adata_ref.var_names = canonical_genes

    query_mask = query_genes.isin(shared_matching_genes)
    adata_q = adata_q[:, query_mask].copy()

    query_genes_subset = query_genes[query_mask]

    adata_q.var_names = pd.Index(query_to_table.loc[query_genes_subset].to_numpy())

    # Put both objects in exactly the same gene order.
    adata_q = adata_q[:, adata_ref.var_names].copy()

    return adata_q, adata_ref


def run_label_transfer(
    sdata,
    adata_ref: AnnData,
    ref_cell_type: str,
    tables_raw_counts_layer: str | None = None,
    ref_raw_counts_layer: str | None = None,
    tables_key: str = "table",
    tables_cell_id_key: str = "cell_id",
    tables_gene_key: str | None = None,
    query_gene_key: str | None = None,
    points_key: str = "transcripts",
    points_cell_id_key: str = "cell_id",
    points_gene_key: str = "feature_name",
    tx_min: float = 10.0,
    tx_max: float = float("inf"),
    gn_min: float = 5.0,
    gn_max: float = np.inf,
    cell_type_key: str = "transferred_cell_type",
    ref_gene_key: str | None = None,
    use_hvg: bool | None = None,
    exclude_gene_prefixes: str | list[str] | tuple[str, ...] | None = DEFAULT_EXCLUDE_GENE_PREFIXES,
    inplace: bool = True,
) -> pd.DataFrame | None:
    """
    Transfer cell types from a reference to the cells by correlation.

    The counts of the reference and of the cells are normalized (`sc.pp.normalize_total`) and
    log-transformed. Each cell gets the cell type whose mean reference profile has the highest Pearson
    correlation with its profile. Only cells with `tx_min` to `tx_max` transcripts and `gn_min` to
    `gn_max` genes are labelled.

    Parameters
    ----------
    sdata : SpatialData
        SpatialData object containing the query dataset. Cell-level expression
        data are expected in `sdata.tables[tables_key]`.
    adata_ref : AnnData
        Reference AnnData object containing annotated cells.
    ref_cell_type : str
        Column in `adata_ref.obs` with the reference cell types.
    tables_raw_counts_layer : str or None, default=None
        Layer in `sdata.tables[tables_key].layers` containing raw counts for
        the query data. If `None`, raw counts are expected in
        `sdata.tables[tables_key].X`.
    ref_raw_counts_layer : str or None, default=None
        Layer of `adata_ref` with the raw counts. If None, `adata_ref.X` is used.
    tables_key : str, default='table'
        Key of the cell x gene table in `sdata.tables`.
    tables_cell_id_key : str, default='cell_id'
        Column in `sdata.tables[tables_key].obs` with the cell IDs.
    tables_gene_key : str or None, default=None
        Column in `sdata.tables[tables_key].var` with the gene names. If None, `var_names` are used.
    query_gene_key : str or None, default=None
        Column in `sdata.tables[tables_key].var` with the gene names that match the reference genes.
        If None, `tables_gene_key` is used.
    points_key : str, default='transcripts'
        Key of the transcripts in `sdata.points`.
    points_cell_id_key : str, default='cell_id'
        Column in `sdata.points[points_key]` with the ID of the cell that each transcript is
        assigned to.
    points_gene_key : str, default='feature_name'
        Column in `sdata.points[points_key]` with the gene name of each transcript.
    tx_min : float, default=10.0
        Minimum number of detected transcripts required for a cell to be retained.
    tx_max : float, default=inf
        Maximum number of detected transcripts allowed for a cell to be retained.
    gn_min : float, default=5.0
        Minimum number of detected genes required for a cell to be retained.
    gn_max : float, default=np.inf
        Maximum number of detected genes allowed for a cell to be retained.
    cell_type_key : str, default='transferred_cell_type'
        Column of `sdata.tables[tables_key].obs` in which the transferred cell types are stored.
    ref_gene_key : str or None, default=None
        Column in `adata_ref.var` with the gene names. If None, `adata_ref.var_names` are used.
    use_hvg : bool or None, default=None
        If `None`, restrict label transfer to 2,000 highly variable genes when
        more than 8,000 genes are shared between query and reference. If
        `True`, always use HVGs. If `False`, always use all shared genes.
    exclude_gene_prefixes : str, list of str, tuple of str, or None, default=('MT-', 'RPL', 'RPS')
        Gene prefixes excluded from label transfer. By default (``('MT-', 'RPL', 'RPS')``), mitochondrial
        and ribosomal genes are excluded. This filtering is applied independently
        of HVG selection. Set to None to use all shared genes.
    inplace : bool, default=True
        If True, store the cell types (`cell_type_key`) and `pearson_score` in
        `sdata.tables[tables_key].obs` and return None.

    Returns
    -------
    pd.DataFrame or None
        If `inplace=True`, None; the cell types (`cell_type_key`) and `pearson_score` are stored in
        `sdata.tables[tables_key].obs`. If `inplace=False`, one row per labelled cell with
        `tables_cell_id_key`, `cell_type_key` and `pearson_score`. If `transcript_count` or
        `gene_count` are not in `obs`, they are computed and stored there in any case.
    """

    if ref_cell_type not in adata_ref.obs.columns:
        raise KeyError(f"'{ref_cell_type}' not found in `adata_ref.obs`.")

    adata_ref = adata_ref.copy()

    tbl = sdata.tables[tables_key]

    need_tx = "transcript_count" not in tbl.obs.columns
    need_gn = "gene_count" not in tbl.obs.columns

    if need_tx:
        bl.transcripts_per_cell(
            sdata,
            tables_cell_id_key=tables_cell_id_key,
            points_key=points_key,
            points_cell_id_key=points_cell_id_key,
            tables_key=tables_key,
        )
        tbl = sdata.tables[tables_key]
    if need_gn:
        bl.genes_per_cell(
            sdata,
            tables_cell_id_key=tables_cell_id_key,
            points_key=points_key,
            points_cell_id_key=points_cell_id_key,
            points_gene_key=points_gene_key,
            tables_key=tables_key,
        )
        # refetching the table after modification
        tbl = sdata.tables[tables_key]

    qc_range = {
        "transcript_count": (tx_min, tx_max),
        "gene_count": (gn_min, gn_max),
    }

    mask = np.ones(tbl.n_obs, dtype=bool)

    for key, (low, high) in qc_range.items():
        if key not in tbl.obs.columns:
            raise KeyError(f"QC column '{key}' not found in table `.obs`.")

        values = tbl.obs[key].to_numpy()
        mask &= (values >= low) & (values <= high)

    adata_q = tbl[mask].copy()

    adata_q, adata_ref = _align_query_reference_genes(
        adata_q=adata_q,
        adata_ref=adata_ref,
        tables_gene_key=tables_gene_key,
        query_gene_key=query_gene_key,
        ref_gene_key=ref_gene_key,
    )

    # getting the normalized and log-transformed data into adata_ref and adata_q,
    # stored in a namespaced layer to avoid conflicts
    adata_ref = _get_norm_log(adata_ref, layer=ref_raw_counts_layer, layer_arg="ref_raw_counts_layer")
    adata_q = _get_norm_log(adata_q, layer=tables_raw_counts_layer)

    genes = adata_ref.var_names

    norm_log_counts = _to_ndarray(adata_ref.layers[NORM_LOG_LAYER])
    celltypes = adata_ref.obs[ref_cell_type]

    norm_log_counts_df = pd.DataFrame(norm_log_counts, columns=genes)
    norm_log_counts_df["celltype"] = celltypes.values
    ref_mean_df = norm_log_counts_df.groupby("celltype", observed=True).mean()

    genes_to_use = _exclude_genes_by_prefix(
        adata_ref.var_names,
        exclude_gene_prefixes,
    )

    if len(genes_to_use) == 0:
        raise ValueError("No genes remain after applying `exclude_gene_prefixes`.")

    resolved_use_hvg = _resolve_use_hvg(
        len(genes_to_use),
        use_hvg,
    )

    if resolved_use_hvg:
        ref_common = adata_ref[:, adata_ref.var_names.isin(genes_to_use)].copy()

        hvg_mask = _compute_hvg_mask(ref_common)
        genes_to_use = set(ref_common.var_names[hvg_mask])
    else:
        genes_to_use = set(genes_to_use)

    # using the normalized and log-transformed data for label transfer
    adata_q.X = adata_q.layers[NORM_LOG_LAYER]
    ct_corr = _assign_celltype_by_pearson(
        adata=adata_q,
        ref_mean_df=ref_mean_df,
        tables_cell_id_key=tables_cell_id_key,
        genes_to_use=genes_to_use,
    )

    out = ct_corr.rename(columns={"transferred_cell_type": cell_type_key})
    out[cell_type_key] = out[cell_type_key].astype("category")

    if inplace:
        merge_into_obs(
            sdata=sdata,
            tables_key=tables_key,
            df_to_merge=out,
            tables_cell_id_key=tables_cell_id_key,
            df_cell_id_key=tables_cell_id_key,
        )
        return None

    return out


def merge_into_obs(
    sdata,
    tables_key: str,
    df_to_merge: pd.DataFrame,
    tables_cell_id_key: str,
    df_cell_id_key: str,
    fillna_cols=None,
) -> None:
    """
    Left-join df_to_merge into sdata.tables[tables_key].obs without resetting the index
    and without creating duplicate key columns.
    - Preserves obs index
    - Uses obs[tables_cell_id_key] as the join key
    - Drops overlapping columns on the right before joining
    """
    table = sdata.tables[tables_key].copy()
    obs = table.obs

    # Temporarily clear the index name to avoid pandas ambiguity when
    # tables_cell_id_key is both a column and the index name
    original_index_name = obs.index.name
    obs.index.name = None

    # Build right indexed by the join key
    right = df_to_merge.set_index(df_cell_id_key, drop=True)
    # Drop overlapping columns from obs to avoid duplicates
    overlapping_cols = [c for c in right.columns if c in obs.columns]
    if overlapping_cols:
        obs = obs.drop(columns=overlapping_cols)

    joined = obs.join(right, on=tables_cell_id_key, how="left")
    # Restore the original index name
    joined.index.name = original_index_name

    # Fill NAs if requested
    if fillna_cols:
        for c in fillna_cols:
            if c in joined.columns:
                joined[c] = joined[c].fillna(0)

    table.obs = joined
    sdata.tables[tables_key] = table


def merge_into_var(
    sdata,
    tables_key: str,
    df_to_merge: pd.DataFrame,
) -> None:
    """
    Left-join df_to_merge into sdata.tables[tables_key].var by index.
    Drops overlapping columns before joining to avoid duplicates.
    """
    table = sdata.tables[tables_key].copy()
    var = table.var

    overlapping = [c for c in df_to_merge.columns if c in var.columns]
    if overlapping:
        var = var.drop(columns=overlapping)

    table.var = var.merge(df_to_merge, left_index=True, right_index=True, how="left")
    sdata.tables[tables_key] = table


def merge_into_uns(
    sdata,
    tables_key: str,
    updates: dict,
    overwrite: bool = True,
) -> None:
    """
    Merge a dict of key-value pairs into sdata.tables[tables_key].uns.

    Parameters
    ----------
    updates : dict
        Key-value pairs to write into uns.
    overwrite : bool, default=True
        If False, existing keys are left untouched.
    """
    table = sdata.tables[tables_key].copy()

    if overwrite:
        table.uns.update(updates)
    else:
        for k, v in updates.items():
            table.uns.setdefault(k, v)

    sdata.tables[tables_key] = table


def _pairwise_auc(
    adata: AnnData,
    ctypes: pd.Categorical,
    ref_cell_type: str,
    ct_a: str,
    ct_b: str,
    max_fpr: float | None,
    auc_pos_thresh: float,
    min_cells_per_celltype: int,
) -> tuple[tuple[str, str, list[str], bool], tuple[str, str, list[str], bool]]:
    """
    Helper: compute per-gene AUC/pAUC for one pair (ct_a, ct_b) and return
    genes up in ct_a vs ct_b AND genes up in ct_b vs ct_a.

    For full AUC (max_fpr=None) the ROC AUC is symmetric under swapping the
    positive class (AUC_b = 1 - AUC_a), so a single per-gene pass suffices.
    For partial AUC (max_fpr set) this symmetry does not hold - the FPR range
    being standardized over is defined relative to the positive class - so
    both directions must be computed explicitly.
    """
    empty = lambda: ((ct_a, ct_b, [], False), (ct_b, ct_a, [], False))  # noqa: E731

    mask = ctypes.isin([ct_a, ct_b])
    if mask.sum() < 2 * min_cells_per_celltype:
        return empty()

    ad_pair = adata[mask].copy()

    # if not enough cells in either type, skip this pair
    labels_a = (ad_pair.obs[ref_cell_type].values == ct_a).astype(int)
    if labels_a.sum() == 0 or labels_a.sum() == labels_a.size:
        return empty()

    # drop genes with zero expression across the whole pair - AUC is 0.5
    # for them regardless (constant score), so skip the per-gene ROC call
    if sparse.issparse(ad_pair.X):
        gene_mask = ad_pair.X.getnnz(axis=0) > 0
    else:
        gene_mask = (ad_pair.X > 0).any(axis=0)
    ad_pair = ad_pair[:, gene_mask]

    X_pair = ad_pair.X
    X_pair = X_pair.toarray() if hasattr(X_pair, "toarray") else np.asarray(X_pair)

    genes = ad_pair.var_names

    mask_a = labels_a == 1
    mask_b = ~mask_a
    mean_a = X_pair[mask_a].mean(axis=0)
    mean_b = X_pair[mask_b].mean(axis=0)

    n_genes = genes.size
    n_a = int(mask_a.sum())
    n_b = int(mask_b.sum())

    if max_fpr is None:
        # full AUC == tie-corrected Mann-Whitney rank-sum statistic.
        # One vectorized ranking over all genes replaces n_genes separate
        # roc_auc_score calls, and the reverse direction is free (AUC_b = 1 - AUC_a).
        ranks = rankdata(X_pair, axis=0)
        rank_sum_a = ranks[mask_a].sum(axis=0)
        aucs_a = (rank_sum_a - n_a * (n_a + 1) / 2) / (n_a * n_b)
        aucs_b = 1.0 - aucs_a
    else:
        # partial AUC has no equivalent closed-form rank-sum shortcut and is not
        # symmetric under swapping the positive class, so both directions still
        # need an explicit per-gene call here.
        aucs_a = np.full(n_genes, 0.5, dtype=float)
        aucs_b = np.full(n_genes, 0.5, dtype=float)
        labels_b = 1 - labels_a
        for j in range(n_genes):
            scores = X_pair[:, j]
            if not np.all(scores == scores[0]):
                aucs_a[j] = roc_auc_score(labels_a, scores, max_fpr=max_fpr)
                aucs_b[j] = roc_auc_score(labels_b, scores, max_fpr=max_fpr)

    def _select(aucs, mean_pos, mean_neg):
        up_mask = (aucs >= auc_pos_thresh) & (mean_pos > mean_neg)
        idx = np.where(up_mask)[0]
        idx = idx[np.argsort(-aucs[idx])][:200]
        return genes[idx].tolist()

    pos_genes_a = _select(aucs_a, mean_a, mean_b)
    pos_genes_b = _select(aucs_b, mean_b, mean_a)

    return (ct_a, ct_b, pos_genes_a, True), (ct_b, ct_a, pos_genes_b, True)


def _pairwise_de(
    adata: AnnData,
    ctypes: pd.Categorical,
    ref_cell_type: str,
    ct_a: str,
    ct_b: str,
    method: str,
    pval_adj_thresh: float,
    logfc_pos_thresh: float,
    min_cells_per_celltype: int,
    max_cells_per_celltype: int,
    random_state: int,
) -> tuple[tuple[str, str, list[str], bool], tuple[str, str, list[str], bool]]:
    """
    Helper: run DE for one pair (ct_a, ct_b) and return genes up in ct_a.
    """
    # for logreg, the symmetry assumption does not hold, hence we do not support it
    assert method in (
        "t-test",
        "wilcoxon",
        "t-test_overestim_var",
    ), f"Invalid DE method: {method}. Please choose from 't-test', 'wilcoxon', or 't-test_overestim_var'."
    rng = np.random.default_rng(random_state)

    idx_a = np.flatnonzero(ctypes == ct_a)
    idx_b = np.flatnonzero(ctypes == ct_b)

    # need enough cells in each type before sampling
    if len(idx_a) < min_cells_per_celltype or len(idx_b) < min_cells_per_celltype:
        return (ct_a, ct_b, [], False), (ct_b, ct_a, [], False)

    # downsample each cell type independently if needed
    if len(idx_a) > max_cells_per_celltype:
        idx_a = rng.choice(idx_a, size=max_cells_per_celltype, replace=False)
    if len(idx_b) > max_cells_per_celltype:
        idx_b = rng.choice(idx_b, size=max_cells_per_celltype, replace=False)

    pair_idx = np.concatenate([idx_a, idx_b])
    ad_pair = adata[pair_idx].copy()

    # drop genes with zero expression across the whole pair — they can never pass thresholds
    if sparse.issparse(ad_pair.X):
        gene_mask = ad_pair.X.getnnz(axis=0) > 0
    else:
        gene_mask = (ad_pair.X > 0).any(axis=0)

    ad_pair = ad_pair[:, gene_mask].copy()

    sc.tl.rank_genes_groups(ad_pair, groupby=ref_cell_type, groups=[ct_a], reference=ct_b, method=method)
    df = sc.get.rank_genes_groups_df(ad_pair, group=ct_a)

    pos_a = df[(df["pvals_adj"] < pval_adj_thresh) & (df["logfoldchanges"] > logfc_pos_thresh)]
    pos_a = pos_a.sort_values("logfoldchanges", ascending=False).head(200)

    pos_b = df[(df["pvals_adj"] < pval_adj_thresh) & (df["logfoldchanges"] < -logfc_pos_thresh)]
    pos_b = pos_b.sort_values("logfoldchanges", ascending=True).head(200)

    return (ct_a, ct_b, pos_a["names"].tolist(), True), (ct_b, ct_a, pos_b["names"].tolist(), True)


def _get_segtraq_markers(
    adata,
    markers: dict[str, dict[str, list[str]]] | None,
    tables_gene_key: str | None = None,
) -> dict[str, dict[str, list[str]]]:
    """Return provided markers or load stored SegTraQ markers from ``adata.uns``.

    Stored markers are gene names (in `tables_gene_key`). Marker genes that are no longer in the table
    are left out with a warning. Markers stored by older SegTraQ versions as positions in the gene list
    are still read.
    """
    if markers is not None:
        return markers

    if "segtraq_markers" not in adata.uns:
        raise ValueError(
            "No markers were provided and no stored SegTraQ markers were found in "
            "adata.uns['segtraq_markers']. Run markers_from_reference(..., inplace=True) "
            "first or pass markers explicitly."
        )

    genes = _get_genes(
        adata=adata,
        gene_key=tables_gene_key,
    )
    stored = adata.uns["segtraq_markers"]

    def _to_names(values) -> list[str]:
        values = np.asarray(values)
        if np.issubdtype(values.dtype, np.integer):  # positions, as stored by older SegTraQ versions
            return genes[values.astype(int)].tolist()
        return [str(v) for v in values]

    loaded = {
        cell_type: {key: _to_names(marker_sets[key]) for key in ("positive", "negative")}
        for cell_type, marker_sets in stored.items()
    }

    all_markers = {g for marker_sets in loaded.values() for genes_ in marker_sets.values() for g in genes_}
    missing = all_markers - set(genes)
    if all_markers and missing == all_markers:
        raise ValueError(
            "None of the stored marker genes are in the table genes. The markers may have been stored "
            "with another gene column; check `tables_gene_key` or compute the markers again."
        )
    if missing:
        warnings.warn(
            f"{len(missing)} stored marker genes are no longer in the table and are left out, e.g. "
            f"{sorted(missing)[:5]}.",
            UserWarning,
            stacklevel=2,
        )
        loaded = {
            cell_type: {key: [g for g in genes_ if g not in missing] for key, genes_ in marker_sets.items()}
            for cell_type, marker_sets in loaded.items()
        }
    return loaded


def _store_segtraq_markers(
    sdata,
    markers: dict[str, dict[str, list[str]]],
    tables_key: str = "table",
    tables_gene_key: str | None = None,
) -> None:
    """Store SegTraQ markers in `.uns['segtraq_markers']` as gene names (in `tables_gene_key`)."""

    adata = sdata.tables[tables_key]

    genes = _get_genes(
        adata=adata,
        gene_key=tables_gene_key,
    )

    def _to_names(marker_genes):
        missing = sorted(set(marker_genes) - set(genes))
        if missing:
            raise ValueError(f"Marker genes not found in table genes: {missing}")
        return np.asarray(list(marker_genes), dtype=object)

    stored_markers = {
        cell_type: {
            "positive": _to_names(marker_sets["positive"]),
            "negative": _to_names(marker_sets["negative"]),
        }
        for cell_type, marker_sets in markers.items()
    }

    merge_into_uns(
        sdata=sdata,
        tables_key=tables_key,
        updates={"segtraq_markers": stored_markers},
    )


def markers_from_reference(
    sdata,
    adata_ref: AnnData,
    ref_cell_type: str,
    tables_key: str = "table",
    tables_gene_key: str | None = None,
    query_gene_key: str | None = None,
    ref_gene_key: str | None = None,
    ref_raw_counts_layer: str | None = None,
    exclude_gene_prefixes: str | list[str] | tuple[str, ...] | None = DEFAULT_EXCLUDE_GENE_PREFIXES,
    mode: str = "de",
    max_fpr: float | None = None,
    auc_pos_thresh: float = 0.9,
    method: str = "wilcoxon",
    pval_adj_thresh: float = 0.05,
    logfc_pos_thresh: float = 1.0,
    vote_fraction_pos: float = 0.5,
    min_pos_frac: float = 0.1,
    max_neg_frac: float = 0.05,
    t_pos: float = 0.25,
    t_neg: float = 1.0,
    min_cells_per_celltype: int = 10,
    max_cells_per_celltype: int = 1000,
    random_state: int = 42,
    n_jobs: int | None = None,
) -> dict[str, dict[str, list[str]]]:
    """
    Derive positive and negative marker genes for each cell type from a reference.

    The cell types are compared pairwise, by AUC (`mode='auc'`) or differential expression
    (`mode='de'`).

    - Positive markers of a cell type c are up in c in at least `vote_fraction_pos` of its
      comparisons and detected in at least `min_pos_frac` of the cells of c.
    - Negative markers of c are up in another cell type compared with c, detected in at most
      `max_neg_frac` of the cells of c and not up in c compared with any cell type.

    Genes that are positive (negative) markers of at least a fraction `t_pos` (`t_neg`) of all cell
    types, and of at least two cell types, are removed.

    Parameters
    ----------
    sdata : SpatialData
        SpatialData object containing the query dataset. Cell-level expression
        data are expected in `sdata.tables[tables_key]`.
    adata_ref : AnnData
        Reference single-cell dataset (cells x genes).
    ref_cell_type : str
        Column in `adata_ref.obs` with the reference cell types.
    tables_key : str, default='table'
        Key of the cell x gene table in `sdata.tables`.
    tables_gene_key : str or None, default=None
        Column in `sdata.tables[tables_key].var` with the gene names. If None, `var_names` are used.
    query_gene_key : str or None, default=None
        Column in `sdata.tables[tables_key].var` with the gene names that match the reference genes.
        If None, `tables_gene_key` is used.
    ref_gene_key : str or None, default=None
        Column in `adata_ref.var` with the gene names. If None, `adata_ref.var_names` are used.
    ref_raw_counts_layer : str or None, default=None
        Layer of `adata_ref` with the raw counts. If None, `adata_ref.X` is used.
    exclude_gene_prefixes : str, list of str, tuple of str, or None, default=('MT-', 'RPL', 'RPS')
            Gene prefixes excluded. By default (``('MT-', 'RPL', 'RPS')``), mitochondrial
            and ribosomal genes are excluded.
    mode : {'auc', 'de'}, default='de'
        Compare the cell types pairwise by AUC/pAUC (`'auc'`) or by differential expression (`'de'`).
    max_fpr : float or None, default=None
        (AUC mode only)
        If None, compute full AUC. If in (0, 1], compute standardized pAUC over
        [0, max_fpr] using sklearn's `roc_auc_score(max_fpr=max_fpr)`.
    auc_pos_thresh : float, default=0.9
        (AUC mode only)
        Minimum AUC/pAUC for a gene to be considered 'up in c_i vs c_j'.
    method : str, default='wilcoxon'
        (DE mode only)
        DE method passed to `sc.tl.rank_genes_groups` ('wilcoxon', 't-test', ...).
    pval_adj_thresh : float, default=0.05
        (DE mode only)
        FDR (adjusted p-value) cutoff for positive markers.
    logfc_pos_thresh : float, default=1.0
        (DE mode only)
        Minimum log fold-change for *positive* markers (c > d).
    vote_fraction_pos : float, default=0.5
        Fraction of valid pairwise contrasts in which a gene must be 'up in c'
        (AUC mode) / significantly up in c (DE mode) to be called a positive
        marker of c.
    min_pos_frac : float, default=0.1
        Minimum fraction of cells of type c in which a gene must be expressed
        (counts > 0) in the reference dataset to be considered a *positive*
        marker of c.
    max_neg_frac : float, default=0.05
        Maximum fraction of cells of type c in which a gene may be expressed
        (counts > 0) in the reference dataset to be considered a *negative*
        marker of c.
    t_pos : float, default=0.25
        Overlap filter for positive markers: genes that are positive markers of at least this
        fraction of all cell types, and of at least two, are removed.
    t_neg : float, default=1.0
        Overlap filter for negative markers, as `t_pos`. The default removes only genes that are
        negative markers of all cell types.
    min_cells_per_celltype : int, default=10
        Minimum number of cells required per cell type to be included in pairwise
        computations.
    max_cells_per_celltype : int, default=1000
        Maximum number of cells to include per cell type in pairwise computations.
        Only relevant for DE mode, where downsampling is performed to limit computation time.
    random_state : int, default=42
        Random seed for reproducibility of downsampling in DE mode.
    n_jobs : int or None, default=None
        Number of CPU cores used for the pairwise comparisons of cell types. If None,
        `segtraq.settings.n_jobs` is used (default 1); -1 uses all cores.

    Returns
    -------
    dict
        A dictionary mapping each cell type to its positive and negative
        markers using the gene identifiers specified by `tables_gene_key`:
        {cell_type: {'positive': [genes], 'negative': [genes]}}
    """
    if n_jobs is None:
        n_jobs = settings.n_jobs

    _, adata_ref = _align_query_reference_genes(
        adata_q=sdata.tables[tables_key],
        adata_ref=adata_ref,
        tables_gene_key=tables_gene_key,
        query_gene_key=query_gene_key,
        ref_gene_key=ref_gene_key,
    )

    # From this point onward, reference var_names are in tables_gene_key space.
    genes_to_use = _exclude_genes_by_prefix(
        adata_ref.var_names,
        exclude_gene_prefixes,
    )

    if len(genes_to_use) == 0:
        raise ValueError("No genes remain after applying `exclude_gene_prefixes`.")

    adata_ref = adata_ref[:, adata_ref.var_names.isin(genes_to_use)].copy()

    # getting gene names and mapping to indices for later use
    var_names = adata_ref.var_names
    gene_to_idx = {g: i for i, g in enumerate(var_names)}

    # raw counts for expression fraction computation (must be before normalization)
    counts = _get_count_matrix(adata_ref, layer=ref_raw_counts_layer, layer_arg="ref_raw_counts_layer")

    # applying normalization and log1p to get data ready for DE/AUC
    # stored in X directly, since adata_ref was copied previously
    adata_ref = _get_norm_log(adata_ref, layer=ref_raw_counts_layer, layer_arg="ref_raw_counts_layer")
    adata_ref.X = adata_ref.layers[NORM_LOG_LAYER]

    ctypes = pd.Categorical(adata_ref.obs[ref_cell_type])
    types = list(ctypes.categories)
    if len(types) < 2:
        raise ValueError("Need at least two cell types to compute markers.")

    # Cell counts per type -> filter rare cell types from pairwise contrasts
    cell_counts = ctypes.value_counts().to_dict()

    usable_celltypes = [ct for ct in types if cell_counts.get(ct, 0) >= min_cells_per_celltype]
    n_celltypes = len(usable_celltypes)
    if n_celltypes < 2:
        raise ValueError(
            f"Fewer than two cell types have at least {min_cells_per_celltype} cells; "
            f"cannot perform pairwise contrasts."
        )

    # ordered cell type pairs (a, b), a != b
    celltype_pairs = [(ct_a, ct_b) for ct_a in usable_celltypes for ct_b in usable_celltypes if ct_a != ct_b]
    # unordered pairs (a, b) with a < b to avoid duplicate computation
    unordered_pairs = [(a, b) for i, a in enumerate(usable_celltypes) for b in usable_celltypes[i + 1 :]]

    # Precompute fraction of cells with counts > 0 per type
    # This dictionary maps cell type to an array of shape (n_genes,)
    # with the fraction of cells of that type expressing each gene.
    expr_frac: dict[str, np.ndarray] = {}
    for ct in usable_celltypes:
        mask_ct = ctypes == ct
        X_ct = counts[mask_ct]

        if sparse.issparse(X_ct):
            frac = X_ct.getnnz(axis=0) / X_ct.shape[0]
        else:
            frac = (X_ct > 0).mean(axis=0)

        expr_frac[ct] = np.asarray(frac).ravel()

    # Choose worker based on mode
    if mode == "auc":

        def worker(ct_a: str, ct_b: str):
            return _pairwise_auc(
                adata=adata_ref,
                ctypes=ctypes,
                ref_cell_type=ref_cell_type,
                ct_a=ct_a,
                ct_b=ct_b,
                max_fpr=max_fpr,
                auc_pos_thresh=auc_pos_thresh,
                min_cells_per_celltype=min_cells_per_celltype,
            )

    elif mode == "de":

        def worker(ct_a: str, ct_b: str):
            return _pairwise_de(
                adata=adata_ref,
                ctypes=ctypes,
                ref_cell_type=ref_cell_type,
                ct_a=ct_a,
                ct_b=ct_b,
                method=method,
                pval_adj_thresh=pval_adj_thresh,
                logfc_pos_thresh=logfc_pos_thresh,
                min_cells_per_celltype=min_cells_per_celltype,
                max_cells_per_celltype=max_cells_per_celltype,
                random_state=random_state,
            )

    else:
        raise ValueError(f"Unknown mode '{mode}'. Use 'auc' or 'de'.")

    # Run over all pairs, possibly in parallel
    # We exploit the symmetry of the pairwise computation: (a, b) and (b, a) are computed together
    if n_jobs == 1:
        results = []
        for ct_a, ct_b in unordered_pairs:
            r_ab, r_ba = worker(ct_a, ct_b)
            results.append(r_ab)
            results.append(r_ba)
    else:
        pair_results = _Parallel(n_jobs=n_jobs)(joblib_delayed(worker)(ct_a, ct_b) for ct_a, ct_b in unordered_pairs)

        results = [r for pair in pair_results for r in pair]

    # the ok column indicates whether the pairwise computation was valid (enough cells, etc.)
    # we filter out invalid pairs before building the up_by_pair dictionary
    pair_df = pd.DataFrame(results, columns=["ct_a", "ct_b", "pos_genes_a", "ok"])
    pair_df = pair_df[pair_df["ok"]].reset_index(drop=True)

    # Dictionary mapping (ct_a, ct_b) -> list of genes up in ct_a vs ct_b
    up_by_pair: dict[tuple[str, str], list[str]] = {
        (row.ct_a, row.ct_b): list(row.pos_genes_a) for row in pair_df.itertuples(index=False)
    }

    # per-cell-type union of all "up" genes
    up_any: dict[str, set[str]] = {ct: set() for ct in usable_celltypes}
    for row in pair_df.itertuples(index=False):
        up_any[row.ct_a].update(row.pos_genes_a)

    # -------------------------------------------------------------------------
    # Aggregate positives by voting; aggregate negatives by union (no vote filter)
    # -------------------------------------------------------------------------
    pos_votes = {ct: collections.Counter() for ct in usable_celltypes}
    pair_counts_pos = {ct: 0 for ct in usable_celltypes}  # valid (ct as "a")
    neg_sets = {ct: set() for ct in usable_celltypes}  # accumulate negatives as a set (union)

    for ct_a, ct_b in celltype_pairs:
        up_ab = up_by_pair.get((ct_a, ct_b), set())
        if not up_ab:
            continue  # no genes passed in this contrast

        # positives: genes up in a vs b and common in a - vote for a
        frac_a = expr_frac[ct_a]
        for g in up_ab:
            idx = gene_to_idx.get(g)
            if idx is None:
                continue
            if frac_a[idx] >= min_pos_frac:
                pos_votes[ct_a][g] += 1
        pair_counts_pos[ct_a] += 1

        # negatives: genes up in a vs b, rare in b, AND not up in b vs any cell type
        frac_b = expr_frac[ct_b]
        up_b_any = up_any.get(ct_b, set())

        for g in up_ab:
            if g in up_b_any:
                continue
            idx = gene_to_idx.get(g)
            if idx is None:
                continue
            if frac_b[idx] <= max_neg_frac and (frac_a[idx] >= min_pos_frac):
                neg_sets[ct_b].add(g)

    # ------------------------------------------------------------
    # Build positive marker lists using per-type voting thresholds
    # ------------------------------------------------------------
    pos_lists: dict[str, list[str]] = {}
    for ct in usable_celltypes:
        M_c = pair_counts_pos.get(ct, 0)
        if M_c == 0:
            pos_lists[ct] = []
            continue

        min_pos_votes = max(1, int(np.ceil(vote_fraction_pos * M_c)))

        pos_genes = [g for g, k in pos_votes[ct].items() if (k >= min_pos_votes)]
        pos_genes = sorted(pos_genes, key=lambda g: pos_votes[ct][g], reverse=True)
        pos_lists[ct] = pos_genes

    # Overlap filter for positive markers
    pos_lists = _apply_overlap_filter(pos_lists, t=t_pos, n_ct=n_celltypes)

    # ------------------------------------------------------------
    # Build negative marker lists
    # ------------------------------------------------------------
    # Keep negative markers only if they are positive markers of at least one other cell type
    pos_any_final: set[str] = set().union(*pos_lists.values()) if len(pos_lists) else set()
    for ct in usable_celltypes:
        neg_sets[ct] = {g for g in neg_sets[ct] if g in pos_any_final}

    neg_lists: dict[str, list[str]] = {ct: sorted(list(neg_sets[ct])) for ct in usable_celltypes}

    # Overlap filter for negative markers
    neg_lists = _apply_overlap_filter(neg_lists, t=t_neg, n_ct=n_celltypes)

    markers: dict[str, dict[str, list[str]]] = {
        ct: {"positive": pos_lists.get(ct, []), "negative": neg_lists.get(ct, [])} for ct in usable_celltypes
    }

    return markers


def _is_missing(x):
    """Return True for any kind of NA / NaN / None."""
    try:
        # Works for np.nan, float('nan'), pd.NA, pd.NaT, None
        return pd.isna(x) or (isinstance(x, float) and math.isnan(x))
    except Exception:
        return False


def _ensure_index(
    gdf,
    *,
    shapes_key: str,
    id_key_name: str,
    id_key: str,
):
    """
    Ensure `gdf` is indexed by `id_key`.

    If `id_key` matches the current index name, the GeoDataFrame is returned unchanged.
    Otherwise, `id_key` must be a column name and will be set as the index.

    If the chosen IDs contain duplicates, the index is reset to a unique RangeIndex.
    """
    if id_key is None:
        # if the ID key is None, we set the index name to "segtraq_id" (if not already set) and use the index as IDs
        if gdf.index.name not in [None, "segtraq_id"]:
            raise ValueError(
                f"You set {id_key_name} to None, but the index of shapes '{shapes_key}' has a name '{gdf.index.name}'. "
                f"Please set {id_key_name}='{gdf.index.name}' instead."
            )
        else:
            warnings.warn(
                f"The dataframe for shapes '{shapes_key}' has no index name. "
                f"Setting index name to {SEGTRAQ_CELL_ID_KEY}.",
                UserWarning,
                stacklevel=2,
            )
            gdf.index.name = SEGTRAQ_CELL_ID_KEY
            id_key = gdf.index.name

    if gdf.index.name == id_key:
        if gdf.index.has_duplicates:
            warnings.warn(
                f"Duplicate IDs detected in index '{id_key}' for shapes '{shapes_key}'. "
                f"Resetting and renaming index to `{SEGTRAQ_CELL_ID_KEY}` to ensure uniqueness.",
                UserWarning,
                stacklevel=2,
            )
            if gdf.index.name in gdf.columns:
                gdf = gdf.drop(columns=[gdf.index.name])
            gdf = gdf.reset_index(drop=False)
            gdf.index.name = SEGTRAQ_CELL_ID_KEY
        return gdf

    if id_key not in gdf.columns:
        raise KeyError(
            f"'{id_key}' not found in shapes '{shapes_key}'. "
            f"Available columns: {gdf.columns.tolist()}. "
            f"Provide a valid {id_key_name}, or set it to the current "
            f"index name ({gdf.index.name}) if IDs are in the index."
        )

    if gdf[id_key].duplicated().any():
        warnings.warn(
            f"Duplicate IDs detected in column '{id_key}' for shapes '{shapes_key}'. "
            f"Instead of using {id_key} as index, resetting the current index and "
            f"renaming it to `{SEGTRAQ_CELL_ID_KEY}`.",
            UserWarning,
            stacklevel=2,
        )
        if gdf.index.name in gdf.columns:
            gdf = gdf.drop(columns=[gdf.index.name])
        gdf = gdf.reset_index(drop=False)
        gdf.index.name = SEGTRAQ_CELL_ID_KEY
        return gdf

    warnings.warn(
        f"Setting column '{id_key}' as the index for shapes '{shapes_key}', "
        "as this is required to link the table to shapes in SpatialData.",
        UserWarning,
        stacklevel=2,
    )
    return gdf.set_index(id_key, drop=True)


def bins_to_transcripts(
    sdata: sd.SpatialData,
    bins_tables_key: str,
    cells_tables_key: str,
    cell_shapes_key: str,
    bins_tables_gene_key: str | None = None,
    bins_shapes_key: str | None = None,
    coordinate_system: str | None = None,
    bins_points_key: str | None = None,
    tables_cell_id_key: str = "cell_id",
    shapes_cell_id_key: str = "cell_id",
    background_id: str | int = "UNASSIGNED",
    chunk_bins: int = 50_000,
    max_molecules_per_chunk: int = 2_000_000,
) -> sd.SpatialData:
    """
    Convert binned counts, such as those of Visium HD, into transcripts.

    Each count becomes one transcript at the center of its bin. It is assigned to the cell whose
    boundary contains the bin center, otherwise to `background_id`. Cells without transcripts get
    zero counts in the cell table: with Visium HD, `spatialdata_io` can leave out bins outside the
    tissue that the cell table still counts.

    Parameters
    ----------
    sdata : SpatialData
        SpatialData object containing tables, shapes and/or points layers.
    bins_tables_key : str
        Key in `sdata.tables` containing the per-bin/spot count matrix.
    cells_tables_key : str
        Key in `sdata.tables` containing the per-cell count matrix.
    cell_shapes_key : str
        Key in `sdata.shapes` containing cell polygons.
    bins_tables_gene_key : str or None, default=None
        Column in `sdata.tables[bins_tables_key].var` containing gene identifiers.
        If None, `var_names` are used.
    bins_shapes_key : str or None, default=None
        Key containing bin/spot geometries. Centroids are computed from these
        shapes. Exactly one of `bins_shapes_key` or `bins_points_key` must be provided.
    coordinate_system : str or None, default=None
        Coordinate system used to check that the bin and cell shapes have the same transformation;
        required when the centroids are computed from `bins_shapes_key`.
    bins_points_key : str or None, default=None
        Key containing precomputed bin/spot centroid points.
    tables_cell_id_key : str, default='cell_id'
        Column name identifying cells in `cells_tables_key`.
    shapes_cell_id_key : str, default='cell_id'
        Column or index name identifying cells in `cell_shapes_key`.
    background_id : str or int, default='UNASSIGNED'
        ID assigned to bins not intersecting any cell.
    chunk_bins : int, default=50_000
        Maximum number of input bins per expansion partition.
    max_molecules_per_chunk : int, default=2_000_000
        Approximate maximum number of output transcript rows per partition.

    Returns
    -------
    SpatialData
        SpatialData object with a `'transcripts'` points element.
    """
    if (bins_shapes_key is None) == (bins_points_key is None):
        raise ValueError("Provide exactly one of bins_shapes_key or bins_points_key.")
    if chunk_bins <= 0:
        raise ValueError("chunk_bins must be > 0.")
    if max_molecules_per_chunk <= 0:
        raise ValueError("max_molecules_per_chunk must be > 0.")

    bins_adata = sdata.tables[bins_tables_key]
    cells_adata = sdata.tables[cells_tables_key]
    X = bins_adata.X.tocsr() if sparse.issparse(bins_adata.X) else sparse.csr_matrix(bins_adata.X)

    if X.nnz and (np.any(X.data < 0) or not np.allclose(X.data, np.round(X.data))):
        raise ValueError("The count matrix must contain non-negative integer counts.")

    genes = _get_genes(bins_adata, bins_tables_gene_key)
    gene_names = np.asarray(genes)

    # build centroid points for bins/spots, in the coordinates of the bin shapes; the cells are
    # compared in their own coordinates below, so bins and cells must share the same transformation
    if bins_points_key is None:
        if coordinate_system is None:
            raise ValueError("coordinate_system is required when computing centroids from shapes.")
        bins = sdata.shapes[bins_shapes_key]
        axes = ("x", "y")
        bins_to_cs = get_transformation(bins, to_coordinate_system=coordinate_system).to_affine_matrix(axes, axes)
        cells_to_cs = get_transformation(
            sdata.shapes[cell_shapes_key], to_coordinate_system=coordinate_system
        ).to_affine_matrix(axes, axes)
        if not np.allclose(bins_to_cs, cells_to_cs):
            raise ValueError(
                f"The bin shapes {bins_shapes_key!r} and cell shapes {cell_shapes_key!r} must have the same "
                f"transformation to the coordinate system {coordinate_system!r}."
            )

        centres = bins.geometry.centroid
        centroids = PointsModel.parse(
            pd.DataFrame({"x": centres.x.to_numpy(), "y": centres.y.to_numpy()}, index=bins.index),
            transformations=get_transformation(bins, get_all=True),
        )

        bins_points_key = f"{bins_shapes_key}_centroids"
        sdata.points[bins_points_key] = centroids

    cent = sdata.points[bins_points_key]
    cent_pd = cent[["x", "y"]].compute()

    # ensure same order as count matrix
    if "location_id" in bins_adata.obs.columns:
        bin_ids = bins_adata.obs["location_id"].to_numpy()
    else:
        bin_ids = bins_adata.obs_names

    cent_pd = cent_pd.reindex(bin_ids)

    if cent_pd[["x", "y"]].isna().any().any():
        raise ValueError(
            "Centroid x/y contains NaNs after alignment. Check bin points/shapes against table row identifiers."
        )
    if len(cent_pd) != X.shape[0]:
        raise ValueError("Number of aligned bin coordinates does not match the number of rows in the count matrix.")

    x_spatial = cent_pd["x"].to_numpy(copy=False)
    y_spatial = cent_pd["y"].to_numpy(copy=False)

    # only cast for transcript output
    x_all = x_spatial.astype(np.float32, copy=False)
    y_all = y_spatial.astype(np.float32, copy=False)

    # assign bins/spots to cells using a spatial index
    cells = sdata.shapes[cell_shapes_key]

    if shapes_cell_id_key in cells.columns:
        cell_ids = cells[shapes_cell_id_key].to_numpy()
    elif cells.index.name == shapes_cell_id_key:
        cell_ids = cells.index.to_numpy()
    else:
        raise ValueError(
            f"cell_id_key={shapes_cell_id_key!r} not found as a column or index name "
            f"in sdata.shapes[{cell_shapes_key!r}]."
        )

    cell_ids = np.asarray(cell_ids)

    if not pd.Index(cell_ids).is_unique:
        raise ValueError(f"Cell identifiers in {cell_shapes_key!r} must be unique.")

    cell_geometries = cells.geometry.to_numpy()

    usable_cells = ~shapely.is_empty(cell_geometries) & ~shapely.is_missing(cell_geometries)
    usable_cell_pos = np.flatnonzero(usable_cells)

    if len(usable_cell_pos) == 0:
        raise ValueError(f"No usable cell geometries found in {cell_shapes_key!r}.")

    tree = shapely.STRtree(cell_geometries[usable_cell_pos])

    cell_categories = np.concatenate([cell_ids.astype(object), np.asarray([background_id], dtype=object)])
    background_code = len(cell_ids)
    bin_cell_codes = np.full(X.shape[0], background_code, dtype=np.int32)

    # spatial assignment is chunked to avoid constructing all bin geometries at once
    for start in range(0, X.shape[0], chunk_bins):
        end = min(start + chunk_bins, X.shape[0])
        bin_points = shapely.points(x_spatial[start:end], y_spatial[start:end])
        matches = tree.query(bin_points, predicate="intersects")

        if matches.size == 0:
            continue

        query_idx, tree_idx = matches
        original_cell_idx = usable_cell_pos[tree_idx]

        # if polygons overlap, select the first cell deterministically
        order = np.lexsort((original_cell_idx, query_idx))
        query_sorted = query_idx[order]
        cell_sorted = original_cell_idx[order]
        first = np.r_[True, query_sorted[1:] != query_sorted[:-1]]

        bin_cell_codes[start + query_sorted[first]] = cell_sorted[first].astype(np.int32, copy=False)

    # define chunks based on both number of bins and resulting number of molecules
    molecules_per_bin = np.asarray(X.sum(axis=1)).ravel().astype(np.int64, copy=False)

    # zero cell-table counts for cells absent from generated points
    bins_with_molecules = molecules_per_bin > 0
    represented_codes = np.unique(bin_cell_codes[bins_with_molecules & (bin_cell_codes != background_code)])
    represented_cell_ids = pd.Index(cell_ids[represented_codes].astype(str))

    if tables_cell_id_key in cells_adata.obs.columns:
        table_cell_ids = cells_adata.obs[tables_cell_id_key].astype(str)
    else:
        raise ValueError(
            f"cell_id_key={tables_cell_id_key!r} not found as a column name in sdata.tables[{cells_tables_key!r}].obs."
        )

    missing_from_points = ~table_cell_ids.isin(represented_cell_ids)
    missing_from_points = np.asarray(missing_from_points)

    if sparse.issparse(cells_adata.X):
        cells_adata.X = cells_adata.X.multiply((~missing_from_points)[:, None]).tocsr()
        cells_adata.X.eliminate_zeros()
    else:
        cells_adata.X[missing_from_points, :] = 0

    cumulative = np.cumsum(molecules_per_bin, dtype=np.int64)

    if len(cumulative):
        molecule_bucket = np.maximum(cumulative - 1, 0) // max_molecules_per_chunk
        bin_bucket = np.arange(X.shape[0], dtype=np.int64) // chunk_bins
        boundaries = (
            np.flatnonzero((molecule_bucket[1:] != molecule_bucket[:-1]) | (bin_bucket[1:] != bin_bucket[:-1])) + 1
        )
        starts = np.r_[0, boundaries]
        ends = np.r_[boundaries, X.shape[0]]
        chunks = list(zip(starts, ends, strict=True))
    else:
        chunks = []

    # categorical IDs avoid repeated Python strings for every molecule
    gene_dtype = pd.CategoricalDtype(categories=pd.Index(gene_names), ordered=False)
    cell_dtype = pd.CategoricalDtype(categories=pd.Index(cell_categories), ordered=False)

    @delayed
    def chunk_to_molecules(start: int, end: int) -> pd.DataFrame:
        Xc = X[start:end].tocoo()

        if Xc.nnz == 0:
            return pd.DataFrame(
                {
                    "x": pd.Series(dtype="float32"),
                    "y": pd.Series(dtype="float32"),
                    "feature_name": pd.Series(pd.Categorical([], dtype=gene_dtype)),
                    "cell_id": pd.Series(pd.Categorical([], dtype=cell_dtype)),
                }
            )

        counts = np.rint(Xc.data).astype(np.int64, copy=False)
        bin_idx = Xc.row.astype(np.int64, copy=False) + start

        bin_rep = np.repeat(bin_idx, counts)
        gene_codes = np.repeat(Xc.col.astype(np.int32, copy=False), counts)
        cell_codes = bin_cell_codes[bin_rep]

        return pd.DataFrame(
            {
                "x": x_all[bin_rep],
                "y": y_all[bin_rep],
                "feature_name": pd.Categorical.from_codes(gene_codes, dtype=gene_dtype),
                "cell_id": pd.Categorical.from_codes(cell_codes, dtype=cell_dtype),
            }
        )

    meta = pd.DataFrame(
        {
            "x": pd.Series(dtype="float32"),
            "y": pd.Series(dtype="float32"),
            "feature_name": pd.Series(pd.Categorical([], dtype=gene_dtype)),
            "cell_id": pd.Series(pd.Categorical([], dtype=cell_dtype)),
        }
    )

    parts = [chunk_to_molecules(int(start), int(end)) for start, end in chunks]
    molecules_ddf = dd.from_delayed(parts, meta=meta)

    # wrap as SpatialData points
    transforms = cent.attrs.get("transform", None)
    molecules_points = PointsModel.parse(
        molecules_ddf,
        feature_key="feature_name",
        transformations=transforms,
    )

    sdata.points["transcripts"] = molecules_points

    return sdata


def validate_spatialdata(
    sdata: sd.SpatialData,
    images_key: str | None = "morphology_focus",
    tables_key: str = "table",
    tables_cell_id_key: str = "cell_id",
    tables_area_key: str | None = "cell_area",
    tables_centroid_x_key: str | None = "x_centroid",
    tables_centroid_y_key: str | None = "y_centroid",
    tables_gene_key: str | None = None,
    tables_raw_counts_layer: str | None = None,
    points_key: str = "transcripts",
    points_cell_id_key: str = "cell_id",
    points_background_id: str | int | None = "UNASSIGNED",
    points_x_key: str = "x",
    points_y_key: str = "y",
    points_z_key: str | None = "z",
    points_gene_key: str = "feature_name",
    shapes_key: str | list[str] = "cell_boundaries",
    shapes_cell_id_key: str = "cell_id",
    nucleus_shapes_key: str | None = "nucleus_boundaries",
    nucleus_shapes_cell_id_key: str = "cell_id",
) -> bool:
    """
    Check that the cell IDs of the transcripts, the cell boundaries and the cell table agree.

    Parameters
    ----------
    sdata : SpatialData
        The SpatialData object to validate.
    images_key : str or None, default='morphology_focus'
        Key in `sdata.images` of a nuclear or morphology image (e.g., DAPI). If None, no image is
        expected.
    tables_key : str, default='table'
        Key of the cell x gene table in `sdata.tables`.
    tables_cell_id_key : str, default='cell_id'
        Column in `sdata.tables[tables_key].obs` with the cell IDs.
    tables_area_key : str or None, default='cell_area'
        Column in the cell table with cell area (2D).
        If `None`, area/volume-based metrics will be computed via `segtraq.bl.morphological_features`.
    tables_centroid_x_key : str or None, default='x_centroid'
        Column in the cell table with the x-coordinate of the cell centroid.
    tables_centroid_y_key : str or None, default='y_centroid'
        Column in the cell table with the y-coordinate of the cell centroid.
    tables_gene_key : str or None, default=None
        Column in `sdata.tables[tables_key].var` with the gene names. If None, `var_names` are used.
    tables_raw_counts_layer : str or None, default=None
        Layer containing count data. If `None`, `adata.X` is used if it looks
        like counts.
        If a layer is specified, it must exist and contain count-like values.
    points_key : str, default='transcripts'
        Key of the transcripts in `sdata.points`.
    points_cell_id_key : str, default='cell_id'
        Column in `sdata.points[points_key]` with the ID of the cell that each transcript is
        assigned to.
    points_background_id : str, int or None, default='UNASSIGNED'
        Cell ID of transcripts that are not assigned to a cell. If None, transcripts with a missing
        cell ID are unassigned.
    points_x_key : str, default='x'
        Column in `sdata.points[points_key]` with the x coordinate of each transcript.
    points_y_key : str, default='y'
        Column in `sdata.points[points_key]` with the y coordinate of each transcript.
    points_z_key : str or None, default='z'
        Column in `sdata.points[points_key]` with the z coordinate of each transcript. If None,
        the data are treated as 2D.
    points_gene_key : str, default='feature_name'
        Column in `sdata.points[points_key]` with the gene name of each transcript.
    shapes_key : str or list[str], default='cell_boundaries'
        Key of the cell boundaries in `sdata.shapes`.
    shapes_cell_id_key : str, default='cell_id'
        Cell ID key for `sdata.shapes[shapes_key]`. Must match either the shapes index name
        or a column name (which will be set as the index if needed).
        If `None`, the index is assumed to contain cell IDs and
        renamed to 'segtraq_cell_id'.
    nucleus_shapes_key : str or None, default='nucleus_boundaries'
        Key in `sdata.shapes` for nucleus boundary polygons, if available.
        If None, nuclei can be segmented with `segtraq.cellpose`.
    nucleus_shapes_cell_id_key : str, default='cell_id'
        Cell ID key for `sdata.shapes[nucleus_shapes_key]`. Must match either the shapes
        index name or a column name (which will be set as the index if needed).

    Returns
    -------
    bool
        True if the SpatialData object passes all validation checks. Otherwise, an error or warning is raised.

    Raises
    ------
    TypeError
        If the input is not an instance of sd.SpatialData.
    ValueError
        If the SpatialData object does not contain points or if there are inconsistencies in cell IDs.
    """
    if not isinstance(sdata, sd.SpatialData):
        raise TypeError("Input must be an instance of sd.SpatialData")

    # check if there is an image at the specified key
    if images_key is not None:
        assert images_key in sdata.images.keys(), (
            f"{images_key} not found in the image layer. "
            f"Available keys: {sdata.images.keys()}. "
            "You can set this with the 'images_key' parameter (set to None if you do not have this)."
        )

    contains_points = len(sdata.points) > 0
    contains_shapes = len(sdata.shapes) > 0
    contains_tables = len(sdata.tables) > 0

    # check if there are points in the spatial data
    if not contains_points:
        raise ValueError("SpatialData object must contain points (transcripts)")

    # get the cell IDs from the points
    assert points_key in sdata.points, (
        f"SpatialData must contain points with key: {points_key}. "
        f"Available keys: {list(sdata.points.keys())}. "
        f"You can set this with the 'points_key' argument."
    )
    points = sdata.points[points_key]

    # check gene column in points
    assert points_cell_id_key in points.columns, (
        f"Points DataFrame must contain column to identify cells: {points_cell_id_key}. "
        f"Available columns: {points.columns.tolist()}. "
        f"You can set this with the 'points_cell_id_key' argument."
    )

    # check coordinate columns in points
    for coord_key, arg_name in [
        (points_x_key, "points_x_key"),
        (points_y_key, "points_y_key"),
    ]:
        assert coord_key in points.columns, (
            f"Points DataFrame must contain coordinate column '{coord_key}'. "
            f"Available columns: {points.columns.tolist()}. "
            f"You can set this with the '{arg_name}' argument."
        )

    if points_z_key is not None:
        assert points_z_key in points.columns, (
            f"Points DataFrame must contain z coordinate column '{points_z_key}'. "
            f"Available columns: {points.columns.tolist()}. "
            f"You can set this with the 'points_z_key' argument. Set to None if you do not have z coordinates."
        )

    # check gene key
    assert points_gene_key in points.columns, (
        f"Points DataFrame must contain gene feature column '{points_gene_key}'. "
        f"Available columns: {points.columns.tolist()}. "
        f"You can set this with the 'points_gene_key' argument."
    )

    # get unique cell IDs from points
    points_df = points.compute() if hasattr(points, "compute") else points  # precompute is faster
    transcript_ids = set(points_df[points_cell_id_key].unique())
    shapes_cell_ids = set()

    # if there are shapes, ensure that there are no cell IDs in the points that are not in the shapes
    if contains_shapes:
        # we can have multiple shape keys (e. g. when using multiple layers in proseg), so we need to handle them here
        if isinstance(shapes_key, str):
            assert shapes_key in sdata.shapes, (
                f"Shapes DataFrame must contain key: {shapes_key}. "
                f"Available keys: {list(sdata.shapes.keys())}. "
                f"If you want to use a different key, you can set this with the 'shapes_key' argument."
            )
            shapes = sdata.shapes[shapes_key]

            # cell IDs link the polygons to the table, so they must be unique (unlike nucleus IDs,
            # where several nuclei can belong to one cell)
            if shapes_cell_id_key is None or shapes_cell_id_key == shapes.index.name:
                cell_ids = pd.Index(shapes.index)
                where = "the index, as `shapes_cell_id_key=None`" if shapes_cell_id_key is None else "the index"
            elif shapes_cell_id_key in shapes.columns:
                cell_ids = pd.Index(shapes[shapes_cell_id_key])
                where = f"column {shapes_cell_id_key!r}"
            else:
                cell_ids = None  # missing key: _ensure_index raises a clear KeyError below
            if cell_ids is not None and cell_ids.has_duplicates:
                counts = cell_ids.value_counts()
                examples = ", ".join(f"{i!r} ({n}x)" for i, n in counts[counts > 1].head(3).items())
                raise ValueError(
                    f"Cell IDs in shapes {shapes_key!r} ({where}) are not unique, e.g. {examples}. Store one "
                    "polygon per cell, e.g. merge the parts of each cell with `gdf.dissolve(by=...)` or keep one "
                    "z plane."
                )

            # this ensures that the index of the shapes df is always the cell ID
            shapes = _ensure_index(
                shapes, shapes_key=shapes_key, id_key=shapes_cell_id_key, id_key_name="shapes_cell_id_key"
            )
            # setting the coordinate system to None to avoid issues when computing cell area
            # or other morphological features later on
            shapes = shapes.set_crs(None, allow_override=True)
            sdata.shapes[shapes_key] = shapes
            shapes_cell_ids = set(shapes.index.tolist())
        else:
            raise ValueError("'shapes_key' must be a string or a list of strings")

        # ensuring that all cell IDs have the same dtype (either str or numeric)
        # taking a random ID from each set and comparing dtypes
        transcript_sample = next(iter(transcript_ids))
        shapes_sample = next(iter(shapes_cell_ids))

        def is_numeric(x):
            return isinstance(x, int | float | np.integer | np.floating)

        def is_string(x):
            return isinstance(x, str)

        if (is_numeric(transcript_sample) and is_numeric(shapes_sample)) or (
            is_string(transcript_sample) and is_string(shapes_sample)
        ):
            pass  # OK, both numeric or both string
        else:
            raise TypeError(
                f"Cell ID types between points and shapes are incompatible: "
                f"{type(transcript_sample)} (points) vs {type(shapes_sample)} (shapes). "
                f"Please ensure that cell IDs are all strings or all numeric."
            )

        ids = points_df[points_cell_id_key]

        if points_background_id is None:
            # points_background_id=None is treated as matching None, np.nan, and pd.NA.
            is_background = ids.isna()
        else:
            # fillna is needed for nullable dtypes, where .eq() returns pd.NA for missing values
            is_background = ids.eq(points_background_id).fillna(False).astype(bool)

        n_background = int(is_background.sum())

        # Most common ID among the non-background points. With an explicit background ID,
        # this can be a missing value.
        counts = ids[~is_background].value_counts(dropna=False)
        if counts.empty:
            most_common_points_id, most_common_count, most_common_is_na = None, 0, False
        else:
            most_common_points_id = counts.index[0]
            most_common_count = int(counts.iloc[0])
            most_common_is_na = bool(pd.isna(most_common_points_id))

        most_common_msg = (
            f"The most common cell ID among points is {most_common_points_id!r} ({most_common_count} points). "
            if most_common_count
            else ""
        )

        if points_background_id is not None:
            na_suggestion = "Consider setting 'points_background_id=None'. " if most_common_is_na else ""

            if n_background == 0:
                warnings.warn(
                    f"points_background_id={points_background_id!r} matches no point cell IDs. "
                    + most_common_msg
                    + na_suggestion
                    + "If your dataset has background points, check how their cell IDs are encoded.",
                    UserWarning,
                    stacklevel=2,
                )
            # as a more stringent check, warn if another ID strictly outnumbers the background ID
            elif most_common_count > n_background:
                warnings.warn(
                    f"points_background_id={points_background_id!r} matches {n_background} points, "
                    f"but cell ID {most_common_points_id!r} occurs more often "
                    f"({most_common_count} points). "
                    "This may indicate that your background ID is not correctly set. "
                    + na_suggestion
                    + "If you are sure that 'points_background_id' is correct, you can ignore this warning.",
                    UserWarning,
                    stacklevel=2,
                )
        else:
            # Ensure there actually are missing values among the point cell IDs -- otherwise
            # this silently means "no background filtering happens at all".
            if n_background == 0:
                warnings.warn(
                    "You set `points_background_id=None`, but no missing values (None/np.nan/pd.NA) were "
                    "found among point cell IDs. "
                    + most_common_msg
                    + "If your background points are denoted with an explicit value (e.g. 0, -1, 'background'), "
                    "pass that value as 'points_background_id' instead.",
                    UserWarning,
                    stacklevel=2,
                )
            # as a more stringent check, warn if some real ID strictly outnumbers the missing values
            elif most_common_count > n_background:
                warnings.warn(
                    "You set `points_background_id=None`, but the most common cell ID among points is "
                    f"{most_common_points_id!r} ({most_common_count} points), not a missing value "
                    f"({n_background} missing points). "
                    "This may indicate that 'points_background_id' "
                    "should be set explicitly rather than left as None. "
                    "If you are sure that 'points_background_id=None' is correct, you can ignore this warning.",
                    UserWarning,
                    stacklevel=2,
                )

        # missing_in_polygons = { #TODO - after querying sdata objects, this breaks
        #     x
        #     for x in (transcript_ids - shapes_cell_ids - {points_background_id})
        #     if not _is_missing(x)  # also removing any NAs (no matter if from pandas, np, or None)
        # }
        # assert len(missing_in_polygons) == 0, (
        #     f"Missing {len(missing_in_polygons)} cell IDs from polygons: "
        #     f"{list(missing_in_polygons)[: min(5, len(missing_in_polygons))]}... "
        #     f"These cell IDs are present in the points, but not in the shapes. "
        #     f"If your missing cell ID is indicating an unassigned transcript, "
        #     f"you can set the points_background_id parameter."
        # )

        # if shapes and tables are present, ensure that the cell IDs match
        # checking that the adata and the polygons have the same cell IDs
        if contains_tables:
            assert tables_key in sdata.tables, (
                f"Tables DataFrame must contain key: {tables_key}. "
                f"Available keys: {list(sdata.tables.keys())}. "
                f"If you want to use a different key, set the 'tables_key' parameter."
            )
            table = sdata.tables[tables_key]
            # checking if the tables_cell_id_key is a column or an index name,
            # and turning it into a column if it's an index
            _resolve_obs_index_ambiguity(sdata, tables_key, tables_cell_id_key)
            assert tables_cell_id_key in table.obs.columns, (
                f"Tables DataFrame must contain column: {tables_cell_id_key}. "
                f"Available columns: {table.obs.columns.tolist()}. "
                f"If you want to use a different column, set the 'tables_cell_id_key' parameter."
            )

            _check_if_raw = _get_count_matrix(sdata.tables[tables_key], tables_raw_counts_layer)

            assert "spatialdata_attrs" in table.uns, "Could not find 'spatialdata_attrs' in table.uns. "
            "You can set them like this: \n"
            "sdata.tables['table'].obs['region'] = 'cell_boundaries'\n"
            "sdata.set_table_annotates_spatialelement('table', region='cell_boundaries')"

            tables_cell_ids = set(table.obs[tables_cell_id_key].values)

            # checking that the dtype of the table cell IDs matches that of the shapes
            table_dtype = table.obs[tables_cell_id_key].dtype
            shapes_sample = next(iter(shapes_cell_ids))
            if isinstance(table_dtype, pd.CategoricalDtype):
                table_dtype = table_dtype.categories.dtype
            if is_numeric(shapes_sample):
                if not pd.api.types.is_numeric_dtype(table_dtype):
                    raise TypeError(
                        f"Cell ID types between shapes and tables are incompatible: "
                        f"{type(shapes_sample)} (shapes) vs {table_dtype} (tables). "
                        f"Please ensure that cell IDs are all strings or all numeric."
                    )
            elif is_string(shapes_sample):
                if not pd.api.types.is_object_dtype(table_dtype) and not pd.api.types.is_string_dtype(table_dtype):
                    raise TypeError(
                        f"Cell ID types between shapes and tables are incompatible: "
                        f"{type(shapes_sample)} (shapes) vs {table_dtype} (tables). "
                        f"Please ensure that cell IDs are all strings or all numeric."
                    )

            # --- Ensure consistent types between shapes and tables ---
            # Ignore missing values (e.g. NaN, None) when checking type
            non_missing_shapes = [x for x in shapes_cell_ids if not _is_missing(x)]
            non_missing_tables = [x for x in tables_cell_ids if not _is_missing(x)]

            # Determine dominant type (str or numeric)
            shapes_has_str = any(isinstance(x, str) for x in non_missing_shapes)
            tables_has_str = any(isinstance(x, str) for x in non_missing_tables)

            # If one side contains strings, convert both sides to string
            if shapes_has_str or tables_has_str:
                shapes_cell_ids = {str(x) for x in shapes_cell_ids if not _is_missing(x)}
                tables_cell_ids = {str(x) for x in tables_cell_ids if not _is_missing(x)}
                points_background_id = str(points_background_id)
            else:
                # Ensure we drop any NAs (NaN, None, etc.) before comparison
                shapes_cell_ids = {x for x in shapes_cell_ids if not _is_missing(x)}
                tables_cell_ids = {x for x in tables_cell_ids if not _is_missing(x)}

            # --- Perform set comparisons ---
            missing_in_shapes = tables_cell_ids - shapes_cell_ids - {points_background_id}
            missing_in_tables = shapes_cell_ids - tables_cell_ids - {points_background_id}

            if len(missing_in_tables) != 0:
                warnings.warn(
                    f"Missing {len(missing_in_tables)} cell IDs in tables: "
                    f"{list(missing_in_tables)[: min(5, len(missing_in_tables))]}... "
                    "These cells are present in shapes, but not in tables. "
                    "This might lead to inconsistencies in the spatialdata object.",
                    stacklevel=2,
                )
            if len(missing_in_shapes) != 0:
                warnings.warn(
                    f"Missing {len(missing_in_shapes)} cell IDs in shapes: "
                    f"{list(missing_in_shapes)[: min(5, len(missing_in_shapes))]}... "
                    "These cells are present in tables, but not in shapes. "
                    "This might lead to inconsistencies in the spatialdata object.",
                    stacklevel=2,
                )

            # check that gene names in the table are compatible with those in the points
            table_genes = _get_genes(table, tables_gene_key)

            if not table_genes.is_unique:
                duplicated_genes = table_genes[table_genes.duplicated()].unique()
                raise ValueError(
                    f"`tables_gene_key` must contain unique gene identifiers to allow "
                    f"exact matching between table and points."
                    f"Found {len(duplicated_genes)} duplicated gene identifiers, e.g. "
                    f"{duplicated_genes[:5].tolist()}."
                )

            genes_in_points = set(points_df[points_gene_key].unique())
            genes_in_table = set(table_genes)
            common_genes = genes_in_points & genes_in_table

            if len(common_genes) == 0:
                raise ValueError(
                    "No common genes found between points and tables. "
                    "Please ensure that the gene names in both are compatible. "
                    f"Genes in points: {list(genes_in_points)[:5]}..., "
                    f"Genes in tables: {list(genes_in_table)[:5]}..."
                )

            if tables_area_key is not None:
                assert tables_area_key in table.obs.columns, (
                    f"Tables DataFrame must contain area/volume column '{tables_area_key}'. "
                    f"Available columns: {table.obs.columns.tolist()}. "
                    f"You can set this with the 'tables_area_key' argument (set to None if you do not have this)."
                )
            if tables_area_key is None:
                warnings.warn(
                    "No area column specified for tables. Area will be automatically computed from shapes.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                bl.morphological_features(
                    sdata,
                    features_to_compute=["cell_area"],
                    tables_cell_id_key=tables_cell_id_key,
                    tables_centroid_x_key=tables_centroid_x_key,
                    tables_centroid_y_key=tables_centroid_y_key,
                    shapes_key=shapes_key,
                    tables_key=tables_key,
                    inplace=True,
                )

            if tables_centroid_x_key is not None:
                assert tables_centroid_x_key in table.obs.columns, (
                    f"Tables DataFrame must contain x coordinate column '{tables_centroid_x_key}'. "
                    f"Available columns: {table.obs.columns.tolist()}. "
                    f"You can set this with the 'tables_centroid_x_key' argument (set to None if you do not have this)."
                )

            if tables_centroid_y_key is not None:
                assert tables_centroid_y_key in table.obs.columns, (
                    f"Tables DataFrame must contain y coordinate column '{tables_centroid_y_key}'. "
                    f"Available columns: {table.obs.columns.tolist()}. "
                    f"You can set this with the 'tables_centroid_y_key' argument (set to None if you do not have this)."
                )

            if tables_centroid_x_key is None or tables_centroid_y_key is None:
                warnings.warn(
                    "No centroids specified for tables. Centroids will be automatically computed from shapes.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                bl.morphological_features(
                    sdata,
                    tables_cell_id_key=tables_cell_id_key,
                    tables_centroid_x_key=tables_centroid_x_key,
                    tables_centroid_y_key=tables_centroid_y_key,
                    shapes_key=shapes_key,
                    features_to_compute=["centroid"],
                    tables_key=tables_key,
                    inplace=True,
                )
        else:
            raise ValueError("SpatialData object must contain a table.")
    else:
        raise ValueError("SpatialData object must contain shapes.")

    # Check nucleus shapes
    if nucleus_shapes_key is not None:
        if nucleus_shapes_key not in sdata.shapes:
            raise KeyError(
                f"Nucleus shapes key '{nucleus_shapes_key}' not found in sdata.shapes. "
                f"Available keys: {list(sdata.shapes.keys())}."
                f"You can set this with the 'nucleus_shapes_key' argument. "
                f"Set to None if you do not have nucleus shapes."
            )

        nucleus_shapes = sdata.shapes[nucleus_shapes_key]
        nucleus_shapes = _ensure_index(
            nucleus_shapes,
            shapes_key=nucleus_shapes_key,
            id_key=nucleus_shapes_cell_id_key,
            id_key_name="nucleus_shapes_cell_id_key",
        )
        # setting the coordinate system to None to avoid issues when computing cell area
        # or other morphological features later on
        nucleus_shapes = nucleus_shapes.set_crs(None, allow_override=True)
        sdata.shapes[nucleus_shapes_key] = nucleus_shapes

    return True


def _process_image(
    sdata: sd.SpatialData,
    channel: str = "DAPI",
    images_key: str = "morphology_focus",
    images_data_key: str = "scale0/image",
    key_added: str = "nucleus_boundaries",
    return_values: bool = True,
):
    if key_added is not None:
        assert key_added not in sdata.labels.keys(), (
            f"Key {key_added} already exists in spatial data object. Please choose another key."
        )

    image = sdata.images[images_key]

    if isinstance(image, xr.DataTree):
        assert images_data_key is not None, (
            f"It looks like your image is stored as a DataTree. "
            f"Please provide a data_key to access the image data. "
            f"Available keys are: {list(image.keys())}."
        )
        assert images_data_key.split("/")[0] in image.keys(), (
            f"Data key {images_data_key} not found in the image data. Available keys: {list(image.keys())}"
        )

        image = image[images_data_key]

        assert isinstance(image, xr.DataArray), (
            f"The image data should be a DataArray. "
            f"Please provide a valid data key. "
            f"Available keys are: {[images_data_key + '/' + x for x in list(image.keys())]}."
        )

    try:
        image = image.sel(c=[channel])
    except KeyError as err:
        raise KeyError(
            f"Channel {[channel]} not found in the image data. Available channels: {list(image.c.values)}"
        ) from err

    if return_values:
        # returning a numpy array
        return image.values
    # returning an xarray object
    return image


def _cellpose(
    img: np.ndarray,
    diameter: float = None,
    channel_settings: list = None,
    num_iterations: int = 2000,
    cellprob_threshold: float = 0.0,
    flow_threshold: float = 0.4,
    batch_size: int = 8,
    gpu: bool = True,
    model_type: str = "cyto3",  # cellpose < 4.0
    pretrained_model: str = "cpsam",  # cellpose 4.0
    postprocess_func: Callable = lambda x: x,
    **kwargs,
):
    from cellpose import models

    cp_version = version("cellpose")

    # checking that the input is 2D or 3D
    if img.ndim not in [2, 3]:
        raise ValueError(f"Input image must be 2D or 3D, got {img.ndim}.")

    # if the input is 2D, we add a channel dimension
    if img.ndim == 2:
        img = img[np.newaxis, :, :]

    # The cellpose API has changed in version 4.0, so we need to check the version

    if pkg_version.parse(cp_version).major < 4 and channel_settings != [0, 0]:
        assert channel_settings is not None, (
            "The argument channel_settings must be provided for Cellpose < 4.0. "
            "For independent segmentation of each channel, set it to [0, 0]. "
            "For joint segmentation, set it to [1, 2] or [2, 1]."
        )
        assert img.shape[0] == 2, (
            f"Joint segmentation requires exactly two channels. "
            f"You set channel_settings to {channel_settings}, "
            f"but provided {img.shape[0]} channels in the object."
        )
        model = models.Cellpose(gpu=gpu, model_type=model_type)
    else:
        # model_type is not used in cellpose 4.0
        model = models.CellposeModel(gpu=gpu, pretrained_model=pretrained_model)

    all_masks = []
    # if the channels are [0, 0], independent segmentation is performed on all channels
    if channel_settings == [0, 0]:
        if img.shape[0] > 1:
            warnings.warn(
                "Performing independent segmentation on all markers. "
                "If you want to perform joint segmentation, "
                "please set the channel_settings argument appropriately.",
                RuntimeWarning,
                stacklevel=2,
            )
        for ch in range(img.shape[0]):
            # Build version-aware keyword arguments
            eval_kwargs = dict(
                diameter=diameter,
                niter=num_iterations,
                cellprob_threshold=cellprob_threshold,
                flow_threshold=flow_threshold,
                batch_size=batch_size,
                **kwargs,
            )

            if pkg_version.parse(cp_version).major < 4:
                eval_kwargs["channels"] = channel_settings

            # Get the image at the channel and run Cellpose
            output = model.eval(img[ch].squeeze(), **eval_kwargs)

            # Unpack outputs based on version
            if pkg_version.parse(cp_version).major >= 4:
                masks_pred, _, diams = output
            else:
                masks_pred, _, _, diams = output

            masks_pred = postprocess_func(masks_pred)
            all_masks.append(masks_pred)
    else:
        # if the channels are anything else, joint segmentation is attempted
        eval_kwargs = dict(
            diameter=diameter,
            niter=num_iterations,
            cellprob_threshold=cellprob_threshold,
            flow_threshold=flow_threshold,
            batch_size=batch_size,
            **kwargs,
        )

        if pkg_version.parse(cp_version).major < 4:
            eval_kwargs["channels"] = channel_settings

        output = model.eval(img.squeeze(), **eval_kwargs)

        # Unpack based on version
        if pkg_version.parse(cp_version).major >= 4:
            masks_pred, _, diams = output
        else:
            masks_pred, _, _, diams = output

        masks_pred = postprocess_func(masks_pred)
        all_masks.append(masks_pred)

    return np.array(all_masks), diams


def _labels_to_shapes(label_img: np.ndarray, simplify_tolerance: float | None = 0.5) -> gpd.GeoDataFrame:
    """
    Convert a 2D label image into polygon boundaries.

    Each connected label is represented by one Polygon or MultiPolygon.

    Parameters
    ----------
    label_img : np.ndarray
        2D array of integer labels. Background should be 0.
    simplify_tolerance : float or None, default=0.5
        Simplification tolerance for polygon boundaries. Set to None or 0
        to disable simplification.

    Returns
    -------
    gpd.GeoDataFrame
        GeoDataFrame with columns ['cell_id', 'geometry']. Each row corresponds to one labeled region.
    """
    if label_img.ndim != 2:
        raise ValueError("Input label_img must be 2D.")

    mask = (label_img != 0).astype(np.uint8)
    geometries = []
    cell_ids = []

    # shapes() only accepts either of these dtypes: int16, int32, uint8, uint16, float32, float64, int8
    # if our labels are in uint32, and we have label_img.max() < 2_147_483_647, we need to convert to int32
    if label_img.dtype == np.uint32 and label_img.max() < np.iinfo(np.int32).max:
        label_img = label_img.astype(np.int32)

    for geom, value in shapes(label_img, mask=mask, connectivity=8):
        if value == 0:
            continue
        poly = shape(geom)
        # this turns disconnected polygons into MultiPolygons (which are valid)
        if not poly.is_valid:
            poly = poly.buffer(0)
        if not poly.is_valid or poly.area == 0:
            continue
        if simplify_tolerance and simplify_tolerance > 0:
            poly = poly.simplify(simplify_tolerance, preserve_topology=True)
        geometries.append(poly)
        cell_ids.append(int(value))

    gdf = gpd.GeoDataFrame({"cell_id": cell_ids, "geometry": geometries})
    # Merge multiple geometries per label into a single MultiPolygon
    gdf = gdf.dissolve(by="cell_id", as_index=True)
    # rasterio operates on the pixel centroids instead of the corners
    # to get sub-pixel accurate geometries, we need to shift the geometries by -0.5 in x and y
    gdf["geometry"] = gdf["geometry"].apply(lambda p: translate(p, xoff=-0.5, yoff=-0.5))

    return gdf


def cellpose(
    sdata: sd.SpatialData,
    channel: str = "DAPI",
    images_key: str = "morphology_focus",
    images_data_key: str = "scale0/image",
    shapes_key: str = "cell_boundaries",
    key_added: str = "nucleus_boundaries",
    inplace: bool = True,
    **kwargs,
):
    """
    Segment an image with Cellpose and add the masks as shapes.

    The channel `channel` of `sdata.images[images_key]` is segmented, and the masks are converted to
    polygons and stored in `sdata.shapes[key_added]`, by default as nucleus boundaries.

    Parameters
    ----------
    sdata : SpatialData
        SpatialData object with the transcripts (`points`), the cell boundaries (`shapes`) and the
        cell x gene table (`tables`).

    channel : str, default='DAPI'
        The channel(s) to be used for segmentation.

    images_key : str, default='morphology_focus'
        Key in `sdata.images` for a nuclear or morphology image (e.g., DAPI).
        Used for segmentation.

    images_data_key : str, default='scale0/image'
        Key for accessing data in `sdata.images` if they are stored as a DataTree.
        Consider using a higher scale (lower resolution) for segmentation to
        speed up computation and reduce memory usage during Cellpose.

    shapes_key : str, default='cell_boundaries'
        Key of the cell boundaries in `sdata.shapes`.

    key_added : str, default='nucleus_boundaries'
        The key under which the segmentation masks will be stored in the shapes attribute
        of the spatialdata object.

    inplace : bool, default=True
        If True, add the boundaries to `sdata.shapes[key_added]`; otherwise to a copy of `sdata`.
    **kwargs
        Additional keyword arguments passed to the Cellpose algorithm.

    Returns
    -------
    SpatialData or None
        If `inplace=True`, None; the boundaries are added to `sdata.shapes[key_added]`. If
        `inplace=False`, a copy of `sdata` with the new shapes.

    References
    ----------
    Stringer et al. (2021), Nat. Methods. https://doi.org/10.1038/s41592-020-01018-x
    """

    if not inplace:
        sdata = sd.deepcopy(sdata)

    # assert that the format is correct and extract the image
    image = _process_image(
        sdata, channel=channel, images_key=images_key, key_added=key_added, images_data_key=images_data_key
    )

    # run cellpose
    segmentation_masks, _ = _cellpose(image, **kwargs)

    # convert labels to shapes
    nuc_shapes = _labels_to_shapes(segmentation_masks[0])

    # get transformations
    S = get_transformation(sdata.images[images_key][images_data_key]).to_affine_matrix(
        ("x", "y"), ("x", "y")
    )  # get scaling factors
    T = get_transformation_between_coordinate_systems(
        sdata, sdata.images[images_key], sdata.shapes[shapes_key]
    ).to_affine_matrix(("x", "y"), ("x", "y"))  # get affine transformation between image and shapes
    A = T @ S
    t_params = [A[0, 0], A[0, 1], A[1, 0], A[1, 1], A[0, 2], A[1, 2]]

    # apply affine transformation to nuclear shapes to have them in the same coordinate system as cell shapes
    nuc_shapes["geometry"] = nuc_shapes["geometry"].apply(lambda g: affine_transform(g, t_params))

    sdata.shapes[key_added] = sd.models.ShapesModel.parse(nuc_shapes, transformations=None)

    # set transformation for nucleus shapes to be the same as for cell shapes
    cell_shape_transformation = get_transformation(sdata.shapes[shapes_key])
    set_transformation(sdata.shapes[key_added], cell_shape_transformation)

    if not inplace:
        return sdata


def _is_background(series: pd.Series, background_id):
    """
    Checks if values in a Pandas Series match the background_id,
    handling None, np.nan, or pd.NA correctly.

    Args:
        series (pd.Series): The column data (e.g., 'cell_id').
        background_id: The value representing background (e.g., 'UNASSIGNED', 0, np.nan).

    Returns:
        pd.Series (bool): A boolean Series (True if background, False otherwise).
    """
    # Use pd.isna() to reliably check for None, np.nan, or pd.NA in background_id
    if pd.isna(background_id):
        # If the background ID is a null value, check for missing data in the Series
        is_background = series.isna()
    else:
        # Otherwise, perform a direct equality check
        is_background = series == background_id

    return is_background


def filter_cells(adata, col: str, func: Callable):
    """
    Keep the cells for which `func(adata.obs[col])` is True.

    Parameters
    ----------
    adata : AnnData
        The AnnData object containing cell data.
    col : str
        The column name in the cell metadata to apply the filter on.
    func : Callable
        A function that takes a Pandas Series (column data) and returns a boolean mask.

    Returns
    -------
    AnnData
        A new AnnData object containing only the cells that satisfy the condition.
    """
    assert col in adata.obs.columns, (
        f"Column '{col}' not found in adata.obs. Available columns: {adata.obs.columns.tolist()}"
    )
    mask = func(adata.obs[col])
    return adata[mask]


def _filter_control_and_low_quality_transcripts(
    sdata,
    min_qv: float | None = 20.0,
    control_prefixes: tuple | list | None = DEFAULT_CONTROL_PREFIXES,
    extra_control_prefixes: str | list | tuple | None = None,
    points_key: str = "transcripts",
    points_gene_key: str = "feature_name",
    points_cell_id_key: str = "cell_id",
    points_qv_key: str = "qv",
    points_background_id: str | int | None = "UNASSIGNED",
    tables_key: str = "table",
    tables_cell_id_key: str = "cell_id",
    tables_gene_key: str | None = None,
    inplace: bool = True,
) -> sd.SpatialData:
    r"""
    Filter control and low-quality transcripts from the SpatialData points element.

    Control genes matching `control_prefixes` are removed from both the transcript
    points and the cell-level expression table. Quality filtering is applied only
    to transcript points, leaving the expression matrix otherwise unchanged.

    After filtering, the genes and cell IDs represented by assigned transcripts
    are compared with those represented in the cell-level table. Differences are
    reported as warnings because they may indicate that the transcript assignments
    and expression matrix were generated using different filtering or assignment
    procedures.

    Parameters
    ----------
    sdata : SpatialData
        SpatialData object with the transcripts (`points`), the cell boundaries (`shapes`) and the
        cell x gene table (`tables`).
    min_qv : float or None, default=20.0
        Minimum quality value (qv) threshold for transcripts to be retained.
        If None, no filtering is applied based on quality.
    control_prefixes : tuple, list or None, default=DEFAULT_CONTROL_PREFIXES
        Gene-name prefixes identifying control probes to remove; replaces the default list. The
        default covers the control probes of Xenium, CosMx and MERSCOPE and the deprecated probes of
        Visium HD: ``('NegControlProbe_', 'antisense_', 'NegControlCodeword', 'BLANK_', 'Blank-',
        'NegPrb', 'DeprecatedCodeword_', 'UnassignedCodeword_', 'Intergenic_Region_', 'DEPRECATED_')``.
        If None, no control probes are removed (except `extra_control_prefixes`).
    extra_control_prefixes : str, list, tuple or None, default=None
        Further gene-name prefixes of control probes, added to `control_prefixes`, e.g.
        ``['SystemControl']``.
    points_key : str, default='transcripts'
        Key of the transcripts in `sdata.points`.
    points_gene_key : str, default='feature_name'
        Column in `sdata.points[points_key]` with the gene name of each transcript.
    points_cell_id_key : str, default='cell_id'
        Column in `sdata.points[points_key]` with the ID of the cell that each transcript is
        assigned to.
    points_qv_key : str, default='qv'
        Column containing quality values for transcripts.
    points_background_id : str, int or None, default='UNASSIGNED'
        Cell ID of transcripts that are not assigned to a cell. If None, transcripts with a missing
        cell ID are unassigned.
    tables_key : str, default='table'
        Key of the cell x gene table in `sdata.tables`.
    tables_cell_id_key : str, default='cell_id'
        Column in `sdata.tables[tables_key].obs` with the cell IDs.
    tables_gene_key : str or None, default=None
        Column in `sdata.tables[tables_key].var` with the gene names. If None, `var_names` are used.
    inplace : bool, default=True
        Whether to modify the SpatialData object in place.

    Returns
    -------
    SpatialData
        SpatialData object with filtered transcript points and control genes
        removed from the expression table.
    """
    if isinstance(extra_control_prefixes, str):
        extra_control_prefixes = [extra_control_prefixes]
    control_prefixes = (*(control_prefixes or ()), *(extra_control_prefixes or ()))

    if inplace:
        if control_prefixes or min_qv is not None:
            filtering = f"control probes matching prefixes {tuple(control_prefixes)}" if control_prefixes else ""

            if min_qv is not None:
                filtering += f"{' and ' if filtering else ''}transcripts with qv < {min_qv}"

            warnings.warn(
                f"Filtering {filtering} from transcript points in-place; control probes are also "
                "removed from the expression table if present. Configure `min_qv`, `control_prefixes`, "
                "and `inplace` via `filter_kwargs`.",
                UserWarning,
                stacklevel=2,
            )
    else:
        sdata = sd.deepcopy(sdata)

    pts = sdata.points[points_key]
    adata = sdata.tables[tables_key]

    # Materialize the points to perform filtering.
    pts_pd = pts.compute()
    points_transformation = pts.attrs["transform"]
    # keep the partitioning and the SpatialData metadata (gene and cell ID columns) of the points
    n_partitions = pts.npartitions
    points_keys = {
        key: column
        for key, column in pts.attrs.get("spatialdata_attrs", {}).items()
        if key in ("feature_key", "instance_key") and column in pts_pd.columns
    }

    # Control probes: prefix filters.
    prefix_mask = (
        pts_pd[points_gene_key].str.startswith(tuple(control_prefixes))
        if control_prefixes
        else pd.Series(False, index=pts_pd.index)
    )

    # Quality filtering.
    if min_qv is not None and points_qv_key is not None:
        if points_qv_key not in pts_pd.columns:
            raise KeyError(
                f"Quality value column '{points_qv_key}' not found in points DataFrame. "
                f"Available columns: {pts_pd.columns.tolist()}. "
                "If you do not want to filter by quality, set points_qv_key=None."
            )
        quality_mask = pts_pd[points_qv_key] < min_qv
    else:
        quality_mask = pd.Series(False, index=pts_pd.index)

    invalid_mask = prefix_mask | quality_mask
    pts_pd = pts_pd.loc[~invalid_mask].copy()

    # Write filtered points back.
    sdata.points[points_key] = sd.models.PointsModel.parse(
        dd.from_pandas(pts_pd, npartitions=n_partitions),
        transformations=points_transformation,
        **points_keys,
    )

    # Remove control genes from the expression table.
    table_genes = pd.Series(_get_genes(adata, tables_gene_key))
    table_control_mask = (
        table_genes.str.startswith(tuple(control_prefixes))
        if control_prefixes
        else pd.Series(False, index=table_genes.index)
    )

    if table_control_mask.any():
        removed_table_genes = table_genes.loc[table_control_mask].tolist()
        warnings.warn(
            f"{len(removed_table_genes)} control genes matching `control_prefixes` "
            "were present in the expression table and were removed "
            f"(e.g. {removed_table_genes[:5]}).",
            RuntimeWarning,
            stacklevel=2,
        )
        adata = adata[:, ~table_control_mask.to_numpy()].copy()
        sdata.tables[tables_key] = adata

    # Check consistency between assigned points and the expression table.
    is_background = _is_background(
        pts_pd[points_cell_id_key],
        points_background_id,
    )
    assigned = pts_pd.loc[~is_background]

    point_genes = set(assigned[points_gene_key].dropna().unique())
    table_genes = set(_get_genes(adata, tables_gene_key))

    point_cells = set(assigned[points_cell_id_key].dropna().unique())
    table_cells = set(adata.obs[tables_cell_id_key].dropna().unique())

    genes_only_points = point_genes - table_genes
    genes_only_table = table_genes - point_genes

    if genes_only_points or genes_only_table:
        warnings.warn(
            "Gene sets differ between assigned transcript points and the expression table. "
            f"{len(genes_only_points)} genes occur only in points "
            f"(e.g. {list(genes_only_points)[:5]}), and "
            f"{len(genes_only_table)} occur only in the table "
            f"(e.g. {list(genes_only_table)[:5]}). "
            "Genes only occurring in the table can be introduced by cropping (`SpatialData`),"
            " but differences may also be due to the filtering used to generate the "
            "transcript data and expression matrix. Please check that `filter_kwargs`, "
            "particularly `min_qv` and `control_prefixes`, are consistent "
            "with the filtering used to generate the expression table.",
            RuntimeWarning,
            stacklevel=2,
        )

    cells_only_points = point_cells - table_cells
    cells_only_table = table_cells - point_cells

    if cells_only_points or cells_only_table:
        parts = ["Cell IDs differ between assigned transcript points and the expression table."]
        if cells_only_points:
            parts.append(f"{len(cells_only_points)} cells occur only in points (e.g. {list(cells_only_points)[:5]}).")
        if cells_only_table:
            parts.append(f"{len(cells_only_table)} cells occur only in the table (e.g. {list(cells_only_table)[:5]}). ")
        also = " also" if cells_only_table else ""
        parts.append(
            f"Differences may{also} be due to the filtering used to generate the "
            "transcript data and expression matrix. Please check that `filter_kwargs`, "
            "particularly `min_qv` and `control_prefixes`, are consistent "
            "with the filtering used to generate the expression table."
        )
        warnings.warn(" ".join(parts), RuntimeWarning, stacklevel=2)

    return sdata


## code written by claude.ai
def estimate_theta_simple(x):
    """
    Rough theta estimate from variance-to-mean relationship
    assuming var = mean + mean²/theta of a negative binomial distribution

    Parameters
    ----------
    x : numpy.ndarray
        The matrix containing the counts

    Returns
    -------
    float
        An estimate of the overdispersion parameter
    """

    gene_means = x.mean(axis=0)
    gene_vars = x.var(axis=0)

    # Only use genes with sufficient expression
    mask = (gene_means > 0.05) & (gene_vars > gene_means)

    # Solve: var = mean + mean²/theta for theta
    theta_estimates = gene_means[mask] ** 2 / (gene_vars[mask] - gene_means[mask])

    # Take median to be robust
    theta = np.median(theta_estimates[theta_estimates > 0])
    return theta


## adapted from https://github.com/scverse/scanpy licensed under BSD-3 to scverse
## implementing the method from Lause et al. (2021) https://link.springer.com/article/10.1186/s13059-021-02451-7
def pearson_residuals(x: np.ndarray, theta, clip: None):
    """
    Computes the Analytic pearson residuals from a negative binomial distribution to
    normalize the data

    Args:
        x (np.ndarray): The raw counts
        theta (float): The estimated overdispersion parameter
        clip: Whether or not to clip the variance, if None np.sqrt(n) is the max variance
        .

    Returns:
        pd.Series (bool): A boolean Series (True if background, False otherwise).
    """
    x = x.copy() if copy else x

    # check theta
    if theta <= 0:
        # TODO: would "underdispersion" with negative theta make sense?
        # then only theta=0 were undefined..
        msg = "Pearson residuals require theta > 0"
        raise ValueError(msg)
    # prepare clipping
    if clip is None:
        n = x.shape[0]
        clip = np.sqrt(n)
    if clip < 0:
        msg = "Pearson residuals require `clip>=0` or `clip=None`."
        raise ValueError(msg)

    sums_genes = np.sum(x, axis=0, keepdims=True)
    sums_cells = np.sum(x, axis=1, keepdims=True)
    sum_total = np.sum(sums_genes)

    mu = np.array(sums_cells @ sums_genes / sum_total)
    diff = np.array(x - mu)
    residuals = diff / np.sqrt(mu + mu**2 / theta)

    # clip
    residuals = np.clip(residuals, a_min=-clip, a_max=clip)

    # fill NA
    residuals = np.nan_to_num(residuals, nan=0.0)

    return residuals


class _Parallel(Parallel):
    """
    `joblib.Parallel` that restores the caller's warning filters once all jobs have finished.

    Before Python 3.14, `warnings.catch_warnings()` is not thread-safe: when libraries use it
    inside worker threads (e.g. with the 'threading' backend), the interleaved save/restore of the
    global filter list can leak an 'ignore' filter, silencing all subsequent warnings in the session.
    """

    def __call__(self, iterable):
        with warnings.catch_warnings():
            return super().__call__(iterable)


def _require_reference(
    adata_ref: AnnData | None,
    ref_cell_type: str | None,
    *,
    condition: str,
) -> None:
    """Raise if `adata_ref` / `ref_cell_type` are missing when a reference is needed."""
    if adata_ref is None:
        raise ValueError(f"`adata_ref` is required when {condition}.")
    if ref_cell_type is None:
        raise ValueError(f"`ref_cell_type` is required when {condition}.")


def _check_reserved_kwargs(name: str, kwargs: dict, reserved: Set[str]) -> None:
    """
    Guard a `*_kwargs` dict against keys that the calling wrapper already passes explicitly.

    `_leave` is internal and always controlled by the wrapper, so it is silently dropped.
    Any other reserved key raises a `ValueError`, since forwarding it would otherwise fail with
    `TypeError: got multiple values for keyword argument` (or be silently ignored).
    Modifies `kwargs` in place.
    """
    kwargs.pop("_leave", None)
    clash = set(reserved) & kwargs.keys()
    if clash:
        raise ValueError(f"`{name}` must not contain {sorted(clash)}; pass these arguments directly instead.")


def _nucleus_shapes_status(sdata: sd.SpatialData, nucleus_shapes_key: str | None) -> tuple[bool, str | None]:
    """
    Check whether a usable nucleus shapes layer is available.

    Parameters
    ----------
    sdata : SpatialData
        SpatialData object to check.
    nucleus_shapes_key : str or None
        Key of the nucleus shapes layer in `sdata.shapes`.

    Returns
    -------
    tuple[bool, str | None]
        `(True, None)` if the layer exists. Otherwise `(False, reason)`, where
        `reason` describes why the layer is unavailable.
    """
    if nucleus_shapes_key is None:
        return False, "`nucleus_shapes_key` is None"
    if nucleus_shapes_key not in sdata.shapes:
        return False, f"nucleus shapes '{nucleus_shapes_key}' not found in `sdata.shapes`"
    return True, None


def _same_xy_transformations(a: dict, b: dict) -> bool:
    """
    Check whether two `{coordinate_system: transformation}` dicts agree in the x/y plane.

    Comparing spatialdata transformations with `==` raises instead of returning False when one
    is defined over (x, y) and the other over (x, y, z), so the 2D affine matrices are compared.
    """
    if a.keys() != b.keys():
        return False
    return all(
        np.allclose(
            a[cs].to_affine_matrix(input_axes=("x", "y"), output_axes=("x", "y")),
            b[cs].to_affine_matrix(input_axes=("x", "y"), output_axes=("x", "y")),
        )
        for cs in a
    )
