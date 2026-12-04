import warnings
from collections import defaultdict

import numpy as np
import pandas as pd
import squidpy as sq
from anndata import AnnData
from scipy import sparse
from scipy.stats import fisher_exact
from statsmodels.stats.multitest import multipletests

from ..utils import (
    _align_query_reference_genes,
    _get_count_matrix,
    _get_genes,
    _get_segtraq_markers,
    _make_ref_genes_unique,
    merge_into_obs,
    merge_into_uns,
)
from .utils import _binary_detection_matrix


def _ensure_spatial_neighbors(
    adata: AnnData, neighbors_key: str, tables_centroid_x_key: str, tables_centroid_y_key: str
):
    """Compute a Delaunay neighbor graph from the cell centroids as `adata.obsp[neighbors_key]`, if missing."""
    if neighbors_key in adata.obsp:
        return
    if not neighbors_key.endswith("_connectivities"):
        raise KeyError(
            f"neighbors_key={neighbors_key!r} not found in adata.obsp. Pass a precomputed neighbor graph, or a key "
            "ending in '_connectivities' to compute a Delaunay graph under that name."
        )
    warnings.warn(
        f"neighbors_key={neighbors_key!r} not found in adata.obsp; computing a Delaunay neighbor graph.",
        RuntimeWarning,
        stacklevel=3,
    )
    adata.obsm["spatial"] = adata.obs[[tables_centroid_x_key, tables_centroid_y_key]].to_numpy()
    sq.gr.spatial_neighbors_delaunay(adata, key_added=neighbors_key.removesuffix("_connectivities"))


def mutually_exclusive_coexpression_rate(
    sdata,
    adata_ref: AnnData,
    ref_cell_type: str,
    markers: dict[str, dict[str, list[str]]] | None = None,
    tables_key: str = "table",
    tables_gene_key: str | None = None,
    query_gene_key: str | None = None,
    tables_raw_counts_layer: str | None = None,
    ref_gene_key: str | None = None,
    ref_raw_counts_layer: str | None = None,
    min_pos_frac: float = 0.25,
    max_ref_coexpression_ratio: float = 0.75,
    inplace: bool = True,
) -> pd.DataFrame:
    """
    Test whether genes that are not co-expressed in the reference are co-expressed in the cells.

    A gene pair is tested if, for two cell types A and B, the first gene is a positive marker of A
    and a negative marker of B and the second gene vice versa, each positive marker is detected in
    at least `min_pos_frac` of the cells of its type, and the two genes are co-expressed in the
    reference at most `max_ref_coexpression_ratio` times as often as expected under independence.
    For each pair, a one-sided Fisher's exact test on the detection of the two genes in the cells
    tests for co-expression; p-values are corrected with Benjamini-Hochberg.

    Parameters
    ----------
    sdata : SpatialData
        SpatialData object with the transcripts (`points`), the cell boundaries (`shapes`) and the
        cell x gene table (`tables`).
    adata_ref : AnnData
        Reference AnnData object containing annotated cells.
    ref_cell_type : str
        Column in `adata_ref.obs` with the reference cell types.
    markers : dict or None, default=None
        Mapping of cell types to positive and negative markers:
        `{cell_type: {'positive': list[str], 'negative': list[str]}}`.
        If None, markers are loaded from
        `sdata.tables[tables_key].uns['segtraq_markers']`.
    tables_key : str, default='table'
        Key of the cell x gene table in `sdata.tables`.
    tables_gene_key : str or None, default=None
        Column in `sdata.tables[tables_key].var` with the gene names. If None, `var_names` are used.
    query_gene_key : str or None, default=None
        Column in `sdata.tables[tables_key].var` with the gene names that match the reference genes.
        If None, `tables_gene_key` is used.
    tables_raw_counts_layer : str or None, default=None
        Layer containing raw spatial counts. If None, `.X` is used.
    ref_gene_key : str or None, default=None
        Column in `adata_ref.var` with the gene names. If None, `adata_ref.var_names` are used.
    ref_raw_counts_layer : str or None, default=None
        Layer of `adata_ref` with the raw counts. If None, `adata_ref.X` is used.
    min_pos_frac : float, default=0.25
        Minimum fraction of cells of the corresponding reference cell type
        in which a positive marker must be detected.
    max_ref_coexpression_ratio : float, default=0.75
        Maximum ratio of observed to expected co-expression in the reference
        for a candidate pair to be considered mutually exclusive.
    inplace : bool, default=True
        If True, store the table in
        `sdata.tables[tables_key].uns['mutually_exclusive_coexpression_rate']`.

    Returns
    -------
    pd.DataFrame
        One row per reference-defined mutually exclusive marker pair with
        columns `gene1`, `gene2`, `odds_ratio`, `pvalue`, `pvalue_adj`,
        `a`, `b`, `c`, `d` and `coexpression_fraction`.

        `a` is the number of cells detecting both genes, `b` gene1 only,
        `c` gene2 only, and `d` neither. Odds ratios greater than 1 indicate
        positive association in the spatial data. `pvalue` is the one-sided
        Fisher exact p-value and `pvalue_adj` its Benjamini-Hochberg-adjusted
        value. `coexpression_fraction` is the fraction of cells expressing both genes.
        If `inplace=True`, also stored in
        `sdata.tables[tables_key].uns['mutually_exclusive_coexpression_rate']`.
    """
    adata = sdata.tables[tables_key]
    columns = ["gene1", "gene2", "odds_ratio", "pvalue", "pvalue_adj", "a", "b", "c", "d", "coexpression_fraction"]

    # Stored marker indices refer to the original table gene axis.
    markers = _get_segtraq_markers(
        adata=adata,
        markers=markers,
        tables_gene_key=tables_gene_key,
    )

    # Convert query and reference to the same canonical gene namespace/order.
    adata, adata_ref = _align_query_reference_genes(
        adata_q=adata,
        adata_ref=adata_ref,
        tables_gene_key=tables_gene_key,
        query_gene_key=query_gene_key,
        ref_gene_key=ref_gene_key,
    )

    X = _get_count_matrix(adata, layer=tables_raw_counts_layer)
    X_ref = _get_count_matrix(
        adata_ref,
        layer=ref_raw_counts_layer,
        layer_arg="ref_raw_counts_layer",
    )

    gene_index = adata.var_names
    shared_genes = set(gene_index)
    n_cells = X.shape[0]
    n_ref_cells = X_ref.shape[0]

    # Pairs that are positive markers of any same cell type are not mutually
    # exclusive, irrespective of the stricter MECR detection filter below.
    co_positive_pairs = set()

    for marker_set in markers.values():
        positive = sorted(set(marker_set.get("positive", [])) & shared_genes)

        co_positive_pairs.update((g1, g2) for i, g1 in enumerate(positive) for g2 in positive[i + 1 :])

    # Restrict all markers to genes shared between query and reference.
    marker_sets = {
        ct: {
            "positive": set(m.get("positive", [])) & shared_genes,
            "negative": set(m.get("negative", [])) & shared_genes,
        }
        for ct, m in markers.items()
    }

    # Require robust detection of positive markers in their reference cell type.
    for ct, marker_set in marker_sets.items():
        genes = sorted(marker_set["positive"])
        if not genes:
            continue

        cell_mask = np.asarray(adata_ref.obs[ref_cell_type] == ct)

        if not cell_mask.any():
            marker_set["positive"].clear()
            continue

        gene_idx = gene_index.get_indexer(genes)
        det = _binary_detection_matrix(X_ref[cell_mask], gene_idx)
        detection_fraction = np.asarray(det.mean(axis=0)).ravel()

        marker_set["positive"] = {
            gene for gene, frac in zip(genes, detection_fraction, strict=False) if frac >= min_pos_frac
        }

    # Build reciprocal positive/negative candidate pairs.
    candidate_pairs = set()
    celltypes = list(marker_sets)

    for i, ct_a in enumerate(celltypes):
        pos_a = marker_sets[ct_a]["positive"]
        neg_a = marker_sets[ct_a]["negative"]

        for ct_b in celltypes[i + 1 :]:
            pos_b = marker_sets[ct_b]["positive"]
            neg_b = marker_sets[ct_b]["negative"]

            candidate_pairs.update(
                tuple(sorted((g_a, g_b))) for g_a in pos_a & neg_b for g_b in pos_b & neg_a if g_a != g_b
            )

    candidate_pairs -= co_positive_pairs

    # Confirm mutual exclusivity in the reference.
    mutually_exclusive_pairs = set()

    if candidate_pairs:
        candidate_genes = sorted({gene for pair in candidate_pairs for gene in pair})
        gene_to_idx = {gene: i for i, gene in enumerate(candidate_genes)}

        idx = gene_index.get_indexer(candidate_genes)
        det_ref = _binary_detection_matrix(X_ref, idx)
        # gene x gene co-expression matrix
        coexpr_ref = det_ref.T @ det_ref

        if sparse.issparse(coexpr_ref):
            coexpr_ref = coexpr_ref.tocsr()

        ref_marginals = np.asarray(coexpr_ref.diagonal()).ravel()

        for g1, g2 in candidate_pairs:
            i1 = gene_to_idx[g1]
            i2 = gene_to_idx[g2]

            n1 = int(ref_marginals[i1])
            n2 = int(ref_marginals[i2])

            if n1 == 0 or n2 == 0:
                continue

            observed = int(coexpr_ref[i1, i2])
            expected = n1 * n2 / n_ref_cells

            if observed / expected <= max_ref_coexpression_ratio:
                mutually_exclusive_pairs.add((g1, g2))

    # Test retained pairs for positive association in the spatial data.
    rows = []

    if mutually_exclusive_pairs:
        genes = sorted({gene for pair in mutually_exclusive_pairs for gene in pair})
        gene_to_idx = {gene: i for i, gene in enumerate(genes)}

        idx = gene_index.get_indexer(genes)
        det = _binary_detection_matrix(X, idx)
        coexpr = det.T @ det

        if sparse.issparse(coexpr):
            coexpr = coexpr.tocsr()

        marginals = np.asarray(coexpr.diagonal()).ravel()

        for g1, g2 in sorted(mutually_exclusive_pairs):
            i1 = gene_to_idx[g1]
            i2 = gene_to_idx[g2]

            n1 = int(marginals[i1])
            n2 = int(marginals[i2])
            a = int(coexpr[i1, i2])
            b = n1 - a
            c = n2 - a
            d = n_cells - a - b - c

            odds_ratio, pvalue = fisher_exact(
                [[a, b], [c, d]],
                alternative="greater",
            )

            rows.append(
                {
                    "gene1": g1,
                    "gene2": g2,
                    "odds_ratio": float(odds_ratio),
                    "pvalue": float(pvalue),
                    "a": a,
                    "b": b,
                    "c": c,
                    "d": d,
                    "coexpression_fraction": a / n_cells if n_cells > 0 else np.nan,
                }
            )

    df = pd.DataFrame(rows)

    if len(df):
        df["pvalue_adj"] = multipletests(
            df["pvalue"],
            method="fdr_bh",
        )[1]
        df = df[columns]
    else:
        df = pd.DataFrame(columns=columns)

    if inplace:
        merge_into_uns(
            sdata=sdata,
            tables_key=tables_key,
            updates={"mutually_exclusive_coexpression_rate": df},
        )

    return df


def contamination_strength(
    sdata,
    cell_type_key: str,
    markers: dict[str, dict[str, list[str]]] | None = None,
    tables_key: str = "table",
    tables_raw_counts_layer: str | None = None,
    tables_cell_id_key: str = "cell_id",
    tables_centroid_x_key: str = "x_centroid",
    tables_centroid_y_key: str = "y_centroid",
    tables_gene_key: str | None = None,
    require_neighbor_expression: bool = True,
    neighbors_key: str = "spatial_connectivities",
    inplace: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Estimate the fraction of each cell's transcripts that come from neighboring cells of other types.

    The contamination markers of a cell are the negative markers of its type that are positive
    markers of a neighboring cell type (with `require_neighbor_expression=True`, they must also be
    detected in a neighboring cell of that type). The contamination strength is the number of
    transcripts of these markers divided by the transcripts of the cell, stored in `obs`. The mean
    per source and target cell type is stored in `uns['contamination_strength_matrix']` and the
    number of evaluable cells in `uns['contamination_evaluable_cells_matrix']` (see
    :func:`segtraq.pl.contamination_matrix`).

    Parameters
    ----------
    sdata : SpatialData
        SpatialData object with the transcripts (`points`), the cell boundaries (`shapes`) and the
        cell x gene table (`tables`).
    cell_type_key : str
        Column in the AnnData `.obs` with cell-type labels.
    markers : dict or None, default=None
        Mapping of cell types to positive and negative markers:
        {cell_type: {'positive': list[str], 'negative': list[str]}}.
        If None, markers are loaded from `adata.uns['segtraq_markers']`.
    tables_key : str, default='table'
        Key of the cell x gene table in `sdata.tables`.
    tables_raw_counts_layer : str or None, default=None
        Layer containing count data. If `None`, `adata.X` is used if it looks
        like counts.
        If a layer is specified, it must exist and contain count-like values.
    tables_cell_id_key : str, default='cell_id'
        Column in `sdata.tables[tables_key].obs` with the cell IDs.
    tables_centroid_x_key : str or None, default='x_centroid'
        Column in the cell table with the x-coordinate of the cell centroid.
    tables_centroid_y_key : str or None, default='y_centroid'
        Column in the cell table with the y-coordinate of the cell centroid.
    tables_gene_key : str or None, default=None
        Column in `sdata.tables[tables_key].var` with the gene names. If None, `var_names` are used.
    require_neighbor_expression : bool, default=True
        If True, contamination is only counted when the relevant gene is
        expressed in at least one neighboring cell of the source type.
    neighbors_key : str, default='spatial_connectivities'
        Key in `adata.obsp` of the cell x cell neighbor graph that defines the spatial neighborhood.
        If it is missing and ends in '_connectivities', a Delaunay graph of the cell centroids is
        computed and stored under this key.
    inplace : bool, default=True
        If True, store `contamination_strength` in `sdata.tables[tables_key].obs` and the matrices in
        `sdata.tables[tables_key].uns['contamination_strength_matrix']` and
        `sdata.tables[tables_key].uns['contamination_evaluable_cells_matrix']`.

    Returns
    -------
    per_cell_df : pd.DataFrame
        One row per cell with `tables_cell_id_key` and
        `contamination_strength`.
    contamination_strength_matrix_df : pd.DataFrame
        Mean contamination strength per source (rows) and target (columns)
        cell type.
    contamination_evaluable_cells_matrix_df : pd.DataFrame
        Number of evaluable target cells per source (rows) and target
        (columns) cell type.

    Notes
    -----
    If `inplace=True`, `contamination_strength` is also stored in
    `sdata.tables[tables_key].obs`. The matrices are stored in
    `sdata.tables[tables_key].uns['contamination_strength_matrix']` and
    `sdata.tables[tables_key].uns['contamination_evaluable_cells_matrix']`.

    If the table has no spatial neighbor graph (`neighbors_key`), a
    Delaunay graph is computed and added to the table regardless of
    `inplace`.
    """

    contamination_strength_matrix_key = "contamination_strength_matrix"
    contamination_evaluable_cells_matrix_key = "contamination_evaluable_cells_matrix"

    # load expression matrix and metadata
    adata = sdata.tables[tables_key]

    markers = _get_segtraq_markers(
        adata=adata,
        markers=markers,
        tables_gene_key=tables_gene_key,
    )

    X = _get_count_matrix(adata, layer=tables_raw_counts_layer)
    X_dense = X.toarray() if hasattr(X, "toarray") else np.asarray(X)

    var_index = _get_genes(adata=adata, gene_key=tables_gene_key)
    cell_types = np.asarray(adata.obs[cell_type_key])
    n_cells = X_dense.shape[0]
    total_counts = np.asarray(X_dense.sum(axis=1)).ravel()

    # compute neighborhood graph if missing
    _ensure_spatial_neighbors(adata, neighbors_key, tables_centroid_x_key, tables_centroid_y_key)

    # extract neighbor indices
    G = adata.obsp[neighbors_key]
    if sparse.issparse(G):
        G = G.tocsr()
        neighbor_indices = [G[i].indices for i in range(n_cells)]
    else:
        G = np.asarray(G)
        neighbor_indices = [np.where(G[i] > 0)[0] for i in range(n_cells)]

    # marker sets
    positive_sets = {ct: set(m.get("positive", [])) for ct, m in markers.items()}
    negative_sets = {ct: set(m.get("negative", [])) for ct, m in markers.items()}

    all_cts = sorted({ct for ct in cell_types if not pd.isna(ct)})

    # precompute relevant genes for each directed source-target pair:
    # genes that are negative in the target and positive in the source
    type_pair_genes: dict[tuple[str, str], np.ndarray] = {}

    for c_tgt in all_cts:
        neg = negative_sets.get(c_tgt, set())

        for c_src in all_cts:
            genes = list(neg & positive_sets.get(c_src, set()))
            if not genes:
                continue

            idx = var_index.get_indexer(genes)
            idx = idx[idx >= 0]

            if idx.size:
                type_pair_genes[(c_src, c_tgt)] = idx

    # per-cell outputs
    contamination_counts = np.full(n_cells, np.nan, dtype=float)
    contamination_strength = np.full(n_cells, np.nan, dtype=float)

    # source-target accumulators
    pair_evaluable_cells = defaultdict(int)
    pair_strength_sum = defaultdict(float)

    # iterate over target cells.
    for i, c_tgt in enumerate(cell_types):
        if pd.isna(c_tgt) or c_tgt not in negative_sets:
            continue

        if total_counts[i] == 0:
            continue

        nbs = neighbor_indices[i]
        if len(nbs) == 0:
            continue

        x_i = X_dense[i, :]
        nb_cts = cell_types[nbs]

        used_genes_cell = set()
        pair_counts_this_cell = defaultdict(float)

        # evaluate contamination separately for each neighboring source type
        for c_src in {ct for ct in nb_cts if not pd.isna(ct)}:
            pair = (c_src, c_tgt)
            gene_idx = type_pair_genes.get(pair)

            if gene_idx is None:
                continue

            nb_src = nbs[nb_cts == c_src]
            X_nb_src = X_dense[np.ix_(nb_src, gene_idx)]

            valid_gene_idx = []
            for k, g_idx in enumerate(gene_idx):
                # optionally require expression in at least one neighboring
                # source cell
                if require_neighbor_expression and not (X_nb_src[:, k] > 0).any():
                    continue
                valid_gene_idx.append(g_idx)

            if not valid_gene_idx:
                continue

            # at least one locally relevant marker exists, so the cell is evaluable
            if np.isnan(contamination_counts[i]):
                contamination_counts[i] = 0.0

            for g_idx in valid_gene_idx:
                x_i_g = x_i[g_idx]

                # source-specific counts are accumulated per source-target pair
                pair_counts_this_cell[pair] += x_i_g

                # per-cell counts should count each gene only once, even if the
                # gene is relevant for multiple neighboring source types
                if g_idx not in used_genes_cell:
                    contamination_counts[i] += x_i_g
                    used_genes_cell.add(g_idx)

        # per-cell contamination strength
        if not np.isnan(contamination_counts[i]):
            contamination_strength[i] = contamination_counts[i] / total_counts[i]

        # source-target summaries for this target cell
        for pair, counts in pair_counts_this_cell.items():
            pair_evaluable_cells[pair] += 1

            source_strength = counts / total_counts[i]
            pair_strength_sum[pair] += source_strength

    per_cell_df = pd.DataFrame(
        {
            tables_cell_id_key: adata.obs[tables_cell_id_key],
            "contamination_strength": contamination_strength,
        }
    )

    # build source-target matrices
    idxmap = {ct: i for i, ct in enumerate(all_cts)}

    strength_mat = np.full((len(all_cts), len(all_cts)), np.nan, dtype=float)
    evaluable_mat = np.full((len(all_cts), len(all_cts)), np.nan, dtype=float)

    for (c_src, c_tgt), n_eval in pair_evaluable_cells.items():
        row = idxmap[c_src]
        col = idxmap[c_tgt]

        evaluable_mat[row, col] = n_eval

    for (c_src, c_tgt), total_strength in pair_strength_sum.items():
        n = pair_evaluable_cells[(c_src, c_tgt)]
        strength_mat[idxmap[c_src], idxmap[c_tgt]] = total_strength / n

    contamination_strength_matrix_df = pd.DataFrame(
        strength_mat,
        index=all_cts,
        columns=all_cts,
    )

    contamination_evaluable_cells_matrix_df = pd.DataFrame(
        evaluable_mat,
        index=all_cts,
        columns=all_cts,
    )

    if inplace:
        merge_into_obs(
            sdata=sdata,
            tables_key=tables_key,
            df_to_merge=per_cell_df,
            tables_cell_id_key=tables_cell_id_key,
            df_cell_id_key=tables_cell_id_key,
        )
        merge_into_uns(
            sdata,
            tables_key=tables_key,
            updates={
                contamination_strength_matrix_key: contamination_strength_matrix_df,
                contamination_evaluable_cells_matrix_key: contamination_evaluable_cells_matrix_df,
            },
        )

    return (
        per_cell_df,
        contamination_strength_matrix_df,
        contamination_evaluable_cells_matrix_df,
    )


def marker_balanced_accuracy(
    sdata,
    cell_type_key: str,
    markers: dict[str, dict[str, list[str]]] | None = None,
    tables_key: str = "table",
    tables_raw_counts_layer: str | None = None,
    tables_cell_id_key: str = "cell_id",
    tables_centroid_x_key: str = "x_centroid",
    tables_centroid_y_key: str = "y_centroid",
    tables_gene_key: str | None = None,
    require_neighbor_expression: bool = True,
    neighbors_key: str = "spatial_connectivities",
    inplace: bool = True,
) -> pd.DataFrame:
    """
    Score how well the markers detected in each cell fit its cell type.

    The balanced accuracy is the mean of the fraction of positive markers of the cell's type that are
    detected (`positive_marker_recall`) and the fraction of relevant negative markers that are not
    detected (`negative_marker_avoidance`). Relevant negative markers are negative markers of the
    cell's type that are positive markers of a neighboring cell type.

    Parameters
    ----------
    sdata : SpatialData
        SpatialData object with the transcripts (`points`), the cell boundaries (`shapes`) and the
        cell x gene table (`tables`).
    cell_type_key : str
        Column in the AnnData `.obs` with cell-type labels.
    markers : dict or None, default=None
        Mapping of cell types to positive and negative markers:
        {cell_type: {'positive': list[str], 'negative': list[str]}}.
        If None, markers are loaded from `adata.uns['segtraq_markers']`.
    tables_key : str, default='table'
        Key of the cell x gene table in `sdata.tables`.
    tables_raw_counts_layer : str or None, default=None
        Layer containing count data. If `None`, `adata.X` is used if it looks
        like counts.
        If a layer is specified, it must exist and contain count-like values.
    tables_cell_id_key : str, default='cell_id'
        Column in `sdata.tables[tables_key].obs` with the cell IDs.
    tables_centroid_x_key : str or None, default='x_centroid'
        Column in the cell table with the x-coordinate of the cell centroid.
    tables_centroid_y_key : str or None, default='y_centroid'
        Column in the cell table with the y-coordinate of the cell centroid.
    tables_gene_key : str or None, default=None
        Column in `sdata.tables[tables_key].var` with the gene names. If None, `var_names` are used.
    require_neighbor_expression : bool, default=True
        If True, contamination is only counted when the relevant gene is
        expressed in at least one neighboring cell of the source type.
    neighbors_key : str, default='spatial_connectivities'
        Key in `adata.obsp` of the cell x cell neighbor graph that defines the spatial neighborhood.
        If it is missing and ends in '_connectivities', a Delaunay graph of the cell centroids is
        computed and stored under this key.
    inplace : bool, default=True
        If True, store the returned columns in `sdata.tables[tables_key].obs`.

    Returns
    -------
    pd.DataFrame
        One row per cell with `tables_cell_id_key`, `marker_balanced_accuracy`,
        `n_evaluated_positive_markers` and `n_evaluated_negative_markers`.
        If `inplace=True`, the columns are also stored in `sdata.tables[tables_key].obs`. If the
        table has no spatial neighbor graph (`neighbors_key`), a Delaunay graph is computed and
        added to the table in any case.
    """
    adata = sdata.tables[tables_key]

    markers = _get_segtraq_markers(
        adata=adata,
        markers=markers,
        tables_gene_key=tables_gene_key,
    )

    X = _get_count_matrix(adata, layer=tables_raw_counts_layer)
    X_dense = X.toarray() if hasattr(X, "toarray") else np.asarray(X)

    var_index = _get_genes(
        adata=adata,
        gene_key=tables_gene_key,
    )

    cell_types = np.asarray(adata.obs[cell_type_key])
    n_cells = X_dense.shape[0]

    # Compute spatial neighborhood graph if it is not already present.
    _ensure_spatial_neighbors(adata, neighbors_key, tables_centroid_x_key, tables_centroid_y_key)

    G = adata.obsp[neighbors_key]
    if sparse.issparse(G):
        G = G.tocsr()
        neighbor_indices = [G[i].indices for i in range(n_cells)]
    else:
        G = np.asarray(G)
        neighbor_indices = [np.where(G[i] > 0)[0] for i in range(n_cells)]

    # Keep only markers that are present in the spatial expression matrix.
    pos_sets = {ct: set(m.get("positive", [])) & set(var_index) for ct, m in markers.items()}
    neg_sets = {ct: set(m.get("negative", [])) & set(var_index) for ct, m in markers.items()}

    positive_recall = np.full(n_cells, np.nan, dtype=float)
    negative_avoidance = np.full(n_cells, np.nan, dtype=float)
    balanced_accuracy = np.full(n_cells, np.nan, dtype=float)
    n_pos_markers = np.zeros(n_cells, dtype=int)
    n_neg_markers = np.zeros(n_cells, dtype=int)

    for i, ct in enumerate(cell_types):
        if pd.isna(ct) or ct not in markers:
            continue

        pos_genes = pos_sets.get(ct, set())
        neg_all = neg_sets.get(ct, set())
        nbs = neighbor_indices[i]

        if not pos_genes:
            continue

        # Positive recall is computed globally for the focal cell type,
        # independent of the cell's neighborhood.
        pos_idx = var_index.get_indexer(list(pos_genes))
        pos_idx = pos_idx[pos_idx >= 0]

        n_pos_markers[i] = pos_idx.size
        pos_expr = X_dense[i, pos_idx] > 0
        positive_recall[i] = pos_expr.mean()

        # Negative avoidance is neighborhood-aware.
        if not neg_all or len(nbs) == 0:
            continue

        relevant_neg_genes = set()

        for nb_ct in pd.unique(cell_types[nbs]):
            if pd.isna(nb_ct) or nb_ct not in pos_sets:
                continue

            # Relevant negatives are focal negatives that are positive markers
            # of at least one neighboring cell type.
            candidate_genes = neg_all & pos_sets[nb_ct]
            if not candidate_genes:
                continue

            if not require_neighbor_expression:
                relevant_neg_genes.update(candidate_genes)
                continue

            nb_idx = nbs[cell_types[nbs] == nb_ct]

            # Optionally require the candidate gene to be expressed
            # in at least one neighbor of the corresponding source type.
            for g in candidate_genes:
                g_idx = var_index.get_loc(g)
                if (X_dense[nb_idx, g_idx] > 0).any():
                    relevant_neg_genes.add(g)

        if not relevant_neg_genes:
            continue

        neg_idx = var_index.get_indexer(list(relevant_neg_genes))
        neg_idx = neg_idx[neg_idx >= 0]

        n_neg_markers[i] = neg_idx.size
        neg_expr = X_dense[i, neg_idx] > 0

        negative_avoidance[i] = (~neg_expr).mean()
        balanced_accuracy[i] = 0.5 * (positive_recall[i] + negative_avoidance[i])

    result = pd.DataFrame(
        {
            tables_cell_id_key: adata.obs[tables_cell_id_key],
            "marker_balanced_accuracy": balanced_accuracy,
            "n_evaluated_positive_markers": n_pos_markers,
            "n_evaluated_negative_markers": n_neg_markers,
        },
    )

    if inplace:
        merge_into_obs(
            sdata=sdata,
            tables_key=tables_key,
            df_to_merge=result,
            tables_cell_id_key=tables_cell_id_key,
            df_cell_id_key=tables_cell_id_key,
        )

    return result


def rctd_contamination(
    sdata,
    adata_ref: AnnData,
    ref_cell_type: str,
    tables_key: str = "table",
    tables_cell_id_key: str = "cell_id",
    tables_gene_key: str | None = None,
    query_gene_key: str | None = None,
    tables_raw_counts_layer: str | None = None,
    ref_gene_key: str | None = None,
    ref_raw_counts_layer: str | None = None,
    rctd_kwargs: dict | None = None,
    inplace: bool = True,
) -> pd.DataFrame:
    """
    Estimate the contribution of other cell types to each cell with RCTD.

    RCTD (Python implementation rctd-py) is run in full mode, which estimates the weight of every
    reference cell type in each cell. The score is one minus the largest weight after normalizing the
    weights to sum to one: 0 means that one cell type explains the cell, higher values a mixed
    profile.

    Parameters
    ----------
    sdata : SpatialData
        SpatialData object with the transcripts (`points`), the cell boundaries (`shapes`) and the
        cell x gene table (`tables`).
    adata_ref : AnnData
        Reference AnnData containing raw counts and cell-type annotations.
        Cells with missing annotations are excluded.
    ref_cell_type : str
        Column in `adata_ref.obs` with the reference cell types.
    tables_key : str, default='table'
        Key of the cell x gene table in `sdata.tables`.
    tables_cell_id_key : str, default='cell_id'
        Column in `sdata.tables[tables_key].obs` with the cell IDs.
    tables_gene_key : str or None, default=None
        Column in `sdata.tables[tables_key].var` with the gene names. If None, `var_names` are used.
    query_gene_key : str or None, default=None
        Column in `sdata.tables[tables_key].var` with the gene names that match the reference genes.
        If None, `tables_gene_key` is used.
    tables_raw_counts_layer : str or None, default=None
        Layer containing raw spatial counts. If None, `.X` is used.
    ref_gene_key : str or None, default=None
        Column in `adata_ref.var` with the gene names. If None, `adata_ref.var_names` are used.
    ref_raw_counts_layer : str or None, default=None
        Layer of `adata_ref` with the raw counts. If None, `adata_ref.X` is used.
    rctd_kwargs : dict or None, default=None
        Nested dictionary of optional arguments for RCTD, with sections
        'reference', 'config', and 'run', e.g.
        {'config': {'device': 'cuda'}, 'run': {'batch_size': 5000}}.
        Defaults use the Xenium query thresholds from Bilous et al. (2026):
        UMI_min=10 and UMI_min_sigma=100. User-provided settings override
        these values. All other arguments use RCTD defaults.
    inplace : bool, default=True
        If True, store `rctd_contamination` in `sdata.tables[tables_key].obs`.

    Returns
    -------
    pd.DataFrame
        One row per cell with `tables_cell_id_key` and `rctd_contamination`. Cells that RCTD excludes
        or cannot fit get NaN.
        If `inplace=True`, `rctd_contamination` is also stored in `sdata.tables[tables_key].obs`.

    Notes
    -----
    Requires the optional package `rctd-py`.

    References
    ----------
    Cable et al. (2022), Nat. Biotechnol. https://doi.org/10.1038/s41587-021-00830-w
    """
    try:
        from rctd import RCTDConfig, Reference, run_rctd
    except ModuleNotFoundError as exc:
        if exc.name != "rctd":
            raise
        raise ImportError(
            "RCTD contamination requires the optional dependency "
            "'rctd-py'. Install it with: pip install \"segtraq[rctd]\""
        ) from exc

    # Prepare the spatial table and annotated reference cells.
    adata = sdata.tables[tables_key]

    annotated = adata_ref.obs[ref_cell_type].notna()
    adata_ref = adata_ref[annotated].copy()

    matching_gene_key = query_gene_key if query_gene_key is not None else tables_gene_key

    query_genes = _get_genes(
        adata=adata,
        gene_key=matching_gene_key,
    )

    adata_ref = _make_ref_genes_unique(
        adata_ref,
        ref_gene_key=ref_gene_key,
    )
    ref_genes = adata_ref.var_names

    if not query_genes.isin(ref_genes).any():
        raise ValueError(
            "No common genes found between query and reference. "
            "Check `query_gene_key`, `tables_gene_key`, and `ref_gene_key`."
        )

    # Select raw counts using the existing count-validation helper.
    X = _get_count_matrix(adata, layer=tables_raw_counts_layer)
    X_ref = _get_count_matrix(
        adata_ref,
        layer=ref_raw_counts_layer,
        layer_arg="ref_raw_counts_layer",
    )

    # Construct minimal RCTD inputs, retaining all genes for total-count offsets.
    query = AnnData(
        X=X.copy(),
        obs=pd.DataFrame(index=adata.obs_names.copy()),
        var=pd.DataFrame(index=query_genes),
    )
    reference_data = AnnData(
        X=X_ref.copy(),
        obs=adata_ref.obs[[ref_cell_type]].copy(),
        var=pd.DataFrame(index=ref_genes),
    )

    # Configure RCTD and prepare the reference.
    rctd_kwargs = rctd_kwargs or {}

    reference_kwargs = {
        **rctd_kwargs.get("reference", {}),
        "adata": reference_data,
        "cell_type_col": ref_cell_type,
    }
    reference = Reference(**reference_kwargs)

    # Xenium thresholds used by Bilous et al.; user settings take precedence.
    config_kwargs = {
        "UMI_min": 10,
        "UMI_min_sigma": 100,
        **rctd_kwargs.get("config", {}),
    }
    config = RCTDConfig(**config_kwargs)

    # Run full-mode deconvolution.
    run_kwargs = {
        **rctd_kwargs.get("run", {}),
        "spatial": query,
        "reference": reference,
        "mode": "full",
        "config": config,
    }
    fitted = run_rctd(**run_kwargs)

    # Calculate the non-dominant contribution.
    weights = np.asarray(fitted.weights)
    totals = weights.sum(axis=1)
    maximum = weights.max(axis=1)

    valid = (
        np.asarray(fitted.converged, dtype=bool)
        & np.isfinite(weights).all(axis=1)
        & (weights >= 0).all(axis=1)
        & np.isfinite(totals)
        & (totals > 0)
    )

    offtype = np.full(len(weights), np.nan, dtype=float)
    offtype[valid] = 1.0 - maximum[valid] / totals[valid]

    # Map retained cells back to the original table.
    mask = fitted.pixel_mask
    if mask is None:
        mask = np.ones(adata.n_obs, dtype=bool)

    values = np.full(adata.n_obs, np.nan, dtype=float)
    values[mask] = offtype

    result = pd.DataFrame(
        {
            tables_cell_id_key: adata.obs[tables_cell_id_key],
            "rctd_contamination": values,
        },
    )

    if inplace:
        merge_into_obs(
            sdata=sdata,
            tables_key=tables_key,
            df_to_merge=result,
            tables_cell_id_key=tables_cell_id_key,
            df_cell_id_key=tables_cell_id_key,
        )

    return result
