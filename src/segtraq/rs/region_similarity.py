import numpy as np
import pandas as pd
import spatialdata as sd
from joblib import delayed
from pandas import DataFrame
from scipy.sparse import csr_matrix

from .._settings import settings
from ..constants import DEFAULT_EXCLUDE_GENE_PREFIXES, NUCLEUS_MATCHING_PARAMS_KEY
from ..utils import (
    _exclude_genes_by_prefix,
    _get_genes,
    _has_current_nucleus_matching,
    _nucleus_matching_params,
    _Parallel,
    _same_xy_transformations,
    merge_into_obs,
    merge_into_uns,
)
from .utils import (
    _border_admixture_permutation_metrics,
    _get_center_border_counts,
    _get_neighborhood_counts,
    _join_points_regions,
    _match_nucleus_one_cell,
    _two_profile_similarity_metrics,
)


def match_nuclei_to_cells(
    sdata: sd.SpatialData,
    tables_key: str = "table",
    tables_cell_id_key: str = "cell_id",
    shapes_key: str = "cell_boundaries",
    nucleus_shapes_key: str = "nucleus_boundaries",
    select_by: str = "nucleus_fraction",
    min_intersection_area: float = 0.0,
    n_jobs: int | None = None,
    parallel_backend: str = "threading",
    inplace: bool = True,
) -> DataFrame:
    """Match each cell to the nucleus that overlaps it most.

    The overlap is measured as intersection over union (IoU) or as nucleus fraction,
    area(cell ∩ nucleus) / area(nucleus) (`select_by`). Each nucleus is matched to at most one cell.

    Parameters
    ----------
    sdata : SpatialData
        SpatialData object with the transcripts (`points`), the cell boundaries (`shapes`) and the
        cell x gene table (`tables`).
    tables_key : str, default='table'
        Key of the cell x gene table in `sdata.tables`.
    tables_cell_id_key : str, default='cell_id'
        Column in `sdata.tables[tables_key].obs` with the cell IDs.
    shapes_key : str, default='cell_boundaries'
        Key of the cell boundaries in `sdata.shapes`.
    nucleus_shapes_key : str, default='nucleus_boundaries'
        Key in `sdata.shapes` for nucleus boundary polygons, if available.
    select_by : str, default='nucleus_fraction'
        Score used to select the best-matching nucleus per cell: `'iou'` (intersection over union)
        or `'nucleus_fraction'` (area(cell ∩ nucleus) / area(nucleus)). If several nuclei have the
        same score (e.g. fully inside the cell), the larger one is selected.
    min_intersection_area : float, default=0.0
        Minimum area (cell ∩ nucleus) required to consider a nucleus as a candidate.
        Overlaps <= this threshold are ignored.
    n_jobs : int or None, default=None
        Number of CPU cores used to process the cells in parallel. If None,
        `segtraq.settings.n_jobs` is used (default 1); -1 uses all cores.
    parallel_backend : str, default='threading'
        Backend used by joblib for parallelization.
    inplace : bool, default=True
        If True, store the returned columns in `sdata.tables[tables_key].obs`.

    Returns
    -------
    pd.DataFrame
        One row per cell with `nucleus_id`, `iou`, `nucleus_fraction` and the number of overlapping
        nuclei (`num_nuclei`). Cells without a matched nucleus have NaN.
        If `inplace=True`, the columns are also stored in `sdata.tables[tables_key].obs`.
    """
    if n_jobs is None:
        n_jobs = settings.n_jobs

    assert nucleus_shapes_key is not None, (
        "Cannot compute IoUs: `nucleus_shapes_key` is None. "
        "Define a valid nucleus shape layer in the `SegTraQ` constructor before running `rs` metrics."
    )

    T_cells = sdata.shapes[shapes_key].attrs["transform"]
    T_nuclei = sdata.shapes[nucleus_shapes_key].attrs["transform"]

    assert _same_xy_transformations(T_cells, T_nuclei), (
        "Cell and nucleus shapes are not aligned. Please ensure they share the same transformation."
    )

    # Reuse the nucleus spatial index across cells to avoid repeated index construction.
    cell_boundaries = sdata.shapes[shapes_key]
    nuc_boundaries = sdata.shapes[nucleus_shapes_key]
    nuc_sindex = nuc_boundaries.sindex

    # Each cell can be matched independently. Threading avoids repeatedly copying
    # the GeoDataFrames and spatial index to worker processes.
    results = _Parallel(n_jobs=n_jobs, verbose=0, backend=parallel_backend)(
        delayed(_match_nucleus_one_cell)(
            cell_row=cell_row,
            nucleus_shapes=nuc_boundaries,
            id_name=cell_boundaries.index.name,
            nuc_sindex=nuc_sindex,
            select_by=select_by,
            min_intersection_area=min_intersection_area,
        )
        for _, cell_row in cell_boundaries.iterrows()
    )

    match_df = pd.DataFrame(results)

    # Resolve nuclei matched to multiple cells by keeping only the best cell-nucleus
    # match according to the primary overlap score, using the secondary score as a tie-breaker.
    cols = (
        ["nucleus_id", "nucleus_fraction", "iou"]
        if select_by == "nucleus_fraction"
        else ["nucleus_id", "iou", "nucleus_fraction"]
    )

    match_df.loc[match_df.sort_values(cols, ascending=[True, False, False]).duplicated("nucleus_id"), cols] = np.nan

    if inplace:
        merge_into_obs(
            sdata=sdata,
            tables_key=tables_key,
            df_to_merge=match_df,
            tables_cell_id_key=tables_cell_id_key,
            df_cell_id_key=cell_boundaries.index.name,
        )
        merge_into_uns(
            sdata,
            tables_key=tables_key,
            updates={
                NUCLEUS_MATCHING_PARAMS_KEY: _nucleus_matching_params(
                    nucleus_shapes_key, select_by, min_intersection_area
                )
            },
        )

    return match_df


def _rename_similarity_metrics(metrics: dict, prefix: str) -> dict:
    """Rename shared outputs to their public metric names."""
    out = {prefix: metrics["similarity"]}
    if "similarity_p_value" in metrics:
        out[f"{prefix}_p_value"] = metrics["similarity_p_value"]
    return out


def _cell_seeds(n: int, random_state: int | None) -> np.ndarray:
    """Generate deterministic, independent seeds for cell-wise permutations."""
    rng = np.random.default_rng(random_state)
    return rng.integers(0, np.iinfo(np.uint32).max, size=n, dtype=np.uint32)


def similarity_nucleus_cell(
    sdata: sd.SpatialData,
    tables_key: str = "table",
    tables_cell_id_key: str = "cell_id",
    tables_gene_key: str | None = None,
    shapes_key: str = "cell_boundaries",
    nucleus_shapes_key: str = "nucleus_boundaries",
    points_key: str = "transcripts",
    points_cell_id_key: str = "cell_id",
    points_background_id: str | int = "UNASSIGNED",
    points_gene_key: str = "feature_name",
    points_x_key: str = "x",
    points_y_key: str = "y",
    exclude_gene_prefixes: str | list[str] | tuple[str, ...] | None = DEFAULT_EXCLUDE_GENE_PREFIXES,
    min_transcripts: int = 10,
    min_genes: int = 5,
    scale: float = 1e4,
    select_by: str = "nucleus_fraction",
    min_intersection_area: float = 0.0,
    n_jobs: int | None = None,
    parallel_backend: str = "threading",
    inplace: bool = True,
    n_permutations: int = 200,
    random_state: int | None = 42,
) -> pd.DataFrame:
    """Compare the expression of each cell with the expression inside its matched nucleus.

    Both count profiles are transformed with PFlog1pPF and compared by cosine similarity. The score
    is this similarity minus its mean under a permutation null that keeps the numbers of shared and
    region-specific transcripts: 0 means as similar as expected by chance, negative values less
    similar. The lower-tail permutation p-value tests whether the profiles are less similar than
    expected.

    Parameters
    ----------
    sdata : SpatialData
        SpatialData object with the transcripts (`points`), the cell boundaries (`shapes`) and the
        cell x gene table (`tables`).
    tables_key : str, default='table'
        Key of the cell x gene table in `sdata.tables`.
    tables_cell_id_key : str, default='cell_id'
        Column in `sdata.tables[tables_key].obs` with the cell IDs.
    tables_gene_key : str or None, default=None
        Column in `sdata.tables[tables_key].var` with the gene names. If None, `var_names` are used.
    shapes_key : str, default='cell_boundaries'
        Key of the cell boundaries in `sdata.shapes`.
    nucleus_shapes_key : str, default='nucleus_boundaries'
        Key in `sdata.shapes` for nucleus boundary polygons.
    points_key : str, default='transcripts'
        Key of the transcripts in `sdata.points`.
    points_cell_id_key : str, default='cell_id'
        Column in `sdata.points[points_key]` with the ID of the cell that each transcript is
        assigned to.
    points_background_id : str, int or None, default='UNASSIGNED'
        Cell ID of transcripts that are not assigned to a cell. If None, transcripts with a missing
        cell ID are unassigned.
    points_gene_key : str, default='feature_name'
        Column in `sdata.points[points_key]` with the gene name of each transcript.
    points_x_key : str, default='x'
        Column in `sdata.points[points_key]` with the x coordinate of each transcript.
    points_y_key : str, default='y'
        Column in `sdata.points[points_key]` with the y coordinate of each transcript.
    exclude_gene_prefixes : str, list of str, tuple of str, or None, default=('MT-', 'RPL', 'RPS')
        Gene prefixes excluded. By default (``('MT-', 'RPL', 'RPS')``), mitochondrial
        and ribosomal genes are excluded. Set to None to use all genes.
    min_transcripts : int, default=10
        Minimum number of transcripts required in both cell and nucleus.
    min_genes : int, default=5
        Minimum number of non-zero genes required across cell and nucleus.
    scale : float, default=1e4
        Scale factor used for the PFlog1pPF transformation.
    select_by : str, default='nucleus_fraction'
        Score used to select the best-matching nucleus per cell: `'iou'` (intersection over union)
        or `'nucleus_fraction'` (area(cell ∩ nucleus) / area(nucleus)). If several nuclei have the
        same score (e.g. fully inside the cell), the larger one is selected.
    min_intersection_area : float, default=0.0
        Minimum area(cell ∩ nucleus) required to consider a nucleus as a
        candidate. Overlaps <= this threshold are ignored.
    n_jobs : int or None, default=None
        Number of CPU cores used to process the cells in parallel. If None,
        `segtraq.settings.n_jobs` is used (default 1); -1 uses all cores.
    parallel_backend : str, default='threading'
        Backend used by joblib for parallelization.
    inplace : bool, default=True
        If True, store the returned columns and `num_nuclei` in `sdata.tables[tables_key].obs`.
    n_permutations : int, default=200
        Number of conditional permutations per cell. Must be >= 100.
    random_state : int or None, default=42
        Seed for reproducible cell-wise permutations.

    Returns
    -------
    pd.DataFrame
        One row per cell with the nucleus match (`nucleus_id`, `iou`, `nucleus_fraction`),
        `similarity_nucleus_cell` and `similarity_nucleus_cell_p_value`.
        If `inplace=True`, the columns and `num_nuclei` are also stored in
        `sdata.tables[tables_key].obs`.

    References
    ----------
    Booeshaghi et al. (2022), bioRxiv. https://doi.org/10.1101/2022.05.06.490859
    """
    if n_jobs is None:
        n_jobs = settings.n_jobs

    if n_permutations < 100:
        raise ValueError("`n_permutations` must be >= 100.")

    assert nucleus_shapes_key is not None, (
        "Cannot compute nucleus-cell similarity: `nucleus_shapes_key` is None. "
        "Define a valid nucleus shape layer before running this metric."
    )

    T_cells = sdata.shapes[shapes_key].attrs["transform"]
    T_nuclei = sdata.shapes[nucleus_shapes_key].attrs["transform"]
    T_transcripts = sdata.points[points_key].attrs["transform"]

    assert _same_xy_transformations(T_cells, T_nuclei), (
        "Cell and nucleus shapes are not aligned. Please ensure they share the same transformation."
    )
    assert _same_xy_transformations(T_cells, T_transcripts), (
        "Cell shapes and transcript points are not aligned. Please ensure they share the same transformation."
    )

    adata = sdata.tables[tables_key]
    cells_gdf = sdata.shapes[shapes_key]
    shapes_cell_id_key = cells_gdf.index.name

    if not _has_current_nucleus_matching(
        sdata.tables[tables_key], nucleus_shapes_key, select_by, min_intersection_area
    ):
        match_df = match_nuclei_to_cells(
            sdata=sdata,
            tables_key=tables_key,
            tables_cell_id_key=tables_cell_id_key,
            shapes_key=shapes_key,
            nucleus_shapes_key=nucleus_shapes_key,
            min_intersection_area=min_intersection_area,
            select_by=select_by,
            n_jobs=n_jobs,
            parallel_backend=parallel_backend,
            inplace=inplace,
        )
        # The matching covers all cell boundaries; keep only the cells of the table (boundaries can
        # contain cells that are not in the table, e.g. after `SegTraQ.filter_cells`).
        match_df = match_df[match_df[shapes_cell_id_key].isin(adata.obs[tables_cell_id_key])]
    else:
        match_df = sdata.tables[tables_key].obs[[tables_cell_id_key, "nucleus_id", "iou", "nucleus_fraction"]].copy()
        # need to rename the column to the id_key used in shapes for the join later
        match_df = match_df.rename(columns={tables_cell_id_key: shapes_cell_id_key})

    all_count_genes = _get_genes(
        adata=adata,
        gene_key=tables_gene_key,
    )

    count_genes = _exclude_genes_by_prefix(
        all_count_genes,
        exclude_gene_prefixes,
    )

    cell_positions = pd.Series(
        np.arange(adata.n_obs),
        index=adata.obs[tables_cell_id_key],
    )

    # Keep the transcript-level join to identify transcripts shared between
    # the segmentation-assigned cell profile and the matched nucleus profile.
    tx_nuc, expr_nucleus = _join_points_regions(
        sdata=sdata,
        region_key=nucleus_shapes_key,
        tables_key=tables_key,
        tables_cell_id_key=tables_cell_id_key,
        points_key=points_key,
        points_x_key=points_x_key,
        points_y_key=points_y_key,
        points_gene_key=points_gene_key,
        points_cell_id_key=points_cell_id_key,
        points_background_id=points_background_id,
        tables_gene_key=tables_gene_key,
        predicate="intersects",
        require_points_region_ID_match=False,
    )

    # Keep the cell count matrix sparse and materialize only the genes used in the
    # nucleus comparison for one cell at a time.
    common_genes = expr_nucleus.columns.intersection(count_genes)
    expr_nucleus = expr_nucleus[common_genes]

    # Identify transcripts that are both assigned to the focal cell and located
    # inside its matched nucleus, analogous to the intersection used in
    # similarity_nucleus_cytoplasm().
    best_nuc_map = match_df.set_index(shapes_cell_id_key)["nucleus_id"]
    tx_nuc["nucleus_id"] = tx_nuc[points_cell_id_key].map(best_nuc_map)
    tx_nuc["in_intersection"] = tx_nuc["region_id"].eq(tx_nuc["nucleus_id"])

    all_cells = pd.Index(sdata.tables[tables_key].obs[tables_cell_id_key])

    cell_counts = (
        tx_nuc.groupby([points_cell_id_key, points_gene_key], observed=True)
        .size()
        .unstack(fill_value=0)
        .reindex(index=all_cells, columns=common_genes, fill_value=0)
    )
    counts = csr_matrix(cell_counts.to_numpy())

    counts_intersection = (
        tx_nuc[tx_nuc["in_intersection"]]
        .groupby([points_cell_id_key, points_gene_key], observed=True)
        .size()
        .unstack(fill_value=0)
        .reindex(index=all_cells, columns=common_genes, fill_value=0)
    )

    # Materialize the already-dense nucleus/intersection count matrices once so
    # parallel workers do not repeatedly perform pandas row indexing.
    expr_nucleus_values = expr_nucleus.to_numpy(dtype=int, copy=False)
    nucleus_positions = {nid: i for i, nid in enumerate(expr_nucleus.index)}
    counts_intersection_values = counts_intersection.to_numpy(dtype=int, copy=False)
    intersection_positions = {cid: i for i, cid in enumerate(counts_intersection.index)}

    seeds = _cell_seeds(len(match_df), random_state)

    def _cell_count_vector(cid) -> np.ndarray:
        row = counts[cell_positions.loc[cid]]
        if hasattr(row, "toarray"):
            row = row.toarray()
        return np.asarray(row).ravel()

    def _compute_one(row: pd.Series, seed: np.uint32) -> dict:
        cid, nid = row[shapes_cell_id_key], row["nucleus_id"]

        if pd.isna(nid):
            base_metrics = {
                "similarity": np.nan,
                "similarity_p_value": np.nan,
            }
        else:
            base_metrics = _two_profile_similarity_metrics(
                _cell_count_vector(cid),
                expr_nucleus_values[nucleus_positions[nid]],
                x_overlap=counts_intersection_values[intersection_positions[cid]],
                n_permutations=n_permutations,
                min_transcripts=min_transcripts,
                min_genes=min_genes,
                scale=scale,
                rng=np.random.default_rng(int(seed)),
            )

        return {
            tables_cell_id_key: cid,
            "nucleus_id": nid,
            "iou": row.iou,
            "nucleus_fraction": row.nucleus_fraction,
            **_rename_similarity_metrics(
                base_metrics,
                "similarity_nucleus_cell",
            ),
        }

    # Permutations are independent across cells, so parallelize at the cell level.
    rows = _Parallel(n_jobs=n_jobs, backend=parallel_backend)(
        delayed(_compute_one)(row, seed) for (_, row), seed in zip(match_df.iterrows(), seeds, strict=False)
    )

    out = pd.DataFrame(rows)

    if inplace:
        merge_into_obs(
            sdata=sdata,
            tables_key=tables_key,
            df_to_merge=out,
            tables_cell_id_key=tables_cell_id_key,
            df_cell_id_key=tables_cell_id_key,
        )

    return out


def similarity_nucleus_cytoplasm(
    sdata: sd.SpatialData,
    tables_key: str = "table",
    tables_cell_id_key: str = "cell_id",
    tables_gene_key: str | None = None,
    shapes_key: str = "cell_boundaries",
    nucleus_shapes_key: str = "nucleus_boundaries",
    points_key: str = "transcripts",
    points_cell_id_key: str = "cell_id",
    points_background_id: str | int = "UNASSIGNED",
    points_gene_key: str = "feature_name",
    points_x_key: str = "x",
    points_y_key: str = "y",
    exclude_gene_prefixes: str | list[str] | tuple[str, ...] | None = DEFAULT_EXCLUDE_GENE_PREFIXES,
    min_transcripts: int = 10,
    min_genes: int = 5,
    scale: float = 1e4,
    select_by: str = "nucleus_fraction",
    min_intersection_area: float = 0.0,
    n_jobs: int | None = None,
    parallel_backend: str = "threading",
    inplace: bool = True,
    n_permutations: int = 200,
    random_state: int | None = 42,
) -> pd.DataFrame:
    """Compare the expression of the nucleus and the cytoplasm of each cell.

    The transcripts of a cell are split into those inside its matched nucleus and the rest. Both
    count profiles are transformed with PFlog1pPF and compared by cosine similarity. The score is
    this similarity minus its mean under a permutation null that redistributes the pooled transcripts
    between the two regions: 0 means as similar as expected by chance, negative values less similar.
    The lower-tail permutation p-value tests whether the profiles are less similar than expected.

    Parameters
    ----------
    sdata : SpatialData
        SpatialData object with the transcripts (`points`), the cell boundaries (`shapes`) and the
        cell x gene table (`tables`).
    tables_key : str, default='table'
        Key of the cell x gene table in `sdata.tables`.
    tables_cell_id_key : str, default='cell_id'
        Column in `sdata.tables[tables_key].obs` with the cell IDs.
    tables_gene_key : str or None, default=None
        Column in `sdata.tables[tables_key].var` with the gene names. If None, `var_names` are used.
    shapes_key : str, default='cell_boundaries'
        Key of the cell boundaries in `sdata.shapes`.
    nucleus_shapes_key : str, default='nucleus_boundaries'
        Key in `sdata.shapes` for nucleus boundary polygons.
    points_key : str, default='transcripts'
        Key of the transcripts in `sdata.points`.
    points_cell_id_key : str, default='cell_id'
        Column in `sdata.points[points_key]` with the ID of the cell that each transcript is
        assigned to.
    points_background_id : str, int or None, default='UNASSIGNED'
        Cell ID of transcripts that are not assigned to a cell. If None, transcripts with a missing
        cell ID are unassigned.
    points_gene_key : str, default='feature_name'
        Column in `sdata.points[points_key]` with the gene name of each transcript.
    points_x_key : str, default='x'
        Column in `sdata.points[points_key]` with the x coordinate of each transcript.
    points_y_key : str, default='y'
        Column in `sdata.points[points_key]` with the y coordinate of each transcript.
    exclude_gene_prefixes : str, list of str, tuple of str, or None, default=('MT-', 'RPL', 'RPS')
        Gene prefixes excluded. By default (``('MT-', 'RPL', 'RPS')``), mitochondrial
        and ribosomal genes are excluded. Set to None to use all genes.
    min_transcripts : int, default=10
        Minimum number of transcripts required in both nuclear and
        cytoplasmic regions.
    min_genes : int, default=5
        Minimum number of non-zero genes required across nuclear and
        cytoplasmic regions.
    scale : float, default=1e4
        Common target sum used for the first and second proportional-fitting steps.
    select_by : str, default='nucleus_fraction'
        Score used to select the best-matching nucleus per cell: `'iou'` (intersection over union)
        or `'nucleus_fraction'` (area(cell ∩ nucleus) / area(nucleus)). If several nuclei have the
        same score (e.g. fully inside the cell), the larger one is selected.
    min_intersection_area : float, default=0.0
        Minimum area (cell ∩ nucleus) required to consider a nucleus as a
        candidate. Overlaps <= this threshold are ignored.
    n_jobs : int or None, default=None
        Number of CPU cores used to process the cells in parallel. If None,
        `segtraq.settings.n_jobs` is used (default 1); -1 uses all cores.
    parallel_backend : str, default='threading'
        Backend used by joblib for parallelization.
    inplace : bool, default=True
        If True, store the returned columns in `sdata.tables[tables_key].obs`.
    n_permutations : int, default=200
        Number of conditional permutations per cell. Must be >= 100.
    random_state : int or None, default=42
        Seed for reproducible cell-wise permutations.

    Returns
    -------
    pd.DataFrame
        One row per cell with the nucleus match (see :func:`match_nuclei_to_cells`),
        `similarity_nucleus_cytoplasm` and `similarity_nucleus_cytoplasm_p_value`.
        If `inplace=True`, the columns are also stored in `sdata.tables[tables_key].obs`.

    References
    ----------
    Booeshaghi et al. (2022), bioRxiv. https://doi.org/10.1101/2022.05.06.490859
    """
    if n_jobs is None:
        n_jobs = settings.n_jobs

    if n_permutations < 100:
        raise ValueError("`n_permutations` must be >= 100.")

    assert nucleus_shapes_key is not None, (
        "Cannot compute nucleus-cytoplasm similarity: `nucleus_shapes_key` is None. "
        "Define a valid nucleus shape layer before running this metric."
    )

    T_cells = sdata.shapes[shapes_key].attrs["transform"]
    T_nuclei = sdata.shapes[nucleus_shapes_key].attrs["transform"]
    T_transcripts = sdata.points[points_key].attrs["transform"]

    assert _same_xy_transformations(T_cells, T_nuclei), (
        "Cell and nucleus shapes are not aligned. Please ensure they share the same transformation."
    )
    assert _same_xy_transformations(T_cells, T_transcripts), (
        "Cell shapes and transcript points are not aligned. Please ensure they share the same transformation."
    )

    cells_gdf = sdata.shapes[shapes_key]
    id_key = cells_gdf.index.name

    if not _has_current_nucleus_matching(
        sdata.tables[tables_key], nucleus_shapes_key, select_by, min_intersection_area
    ):
        match_df = match_nuclei_to_cells(
            sdata=sdata,
            tables_key=tables_key,
            tables_cell_id_key=tables_cell_id_key,
            shapes_key=shapes_key,
            nucleus_shapes_key=nucleus_shapes_key,
            min_intersection_area=min_intersection_area,
            select_by=select_by,
            n_jobs=n_jobs,
            parallel_backend=parallel_backend,
            inplace=inplace,
        )
    else:
        match_df = sdata.tables[tables_key].obs[[tables_cell_id_key, "nucleus_id", "iou", "nucleus_fraction"]].copy()
        # need to rename the column to the id_key used in shapes for the join later
        match_df = match_df.rename(columns={tables_cell_id_key: id_key})

    best_nuc_map = match_df.set_index(id_key)["nucleus_id"]

    tx_cell, _ = _join_points_regions(
        sdata=sdata,
        region_key=shapes_key,
        tables_key=tables_key,
        tables_cell_id_key=tables_cell_id_key,
        points_key=points_key,
        points_cell_id_key=points_cell_id_key,
        points_background_id=points_background_id,
        points_gene_key=points_gene_key,
        points_x_key=points_x_key,
        points_y_key=points_y_key,
        tables_gene_key=tables_gene_key,
        predicate="within",
        require_points_region_ID_match=True,
    )

    tx_nuc, _ = _join_points_regions(
        sdata=sdata,
        region_key=nucleus_shapes_key,
        tables_key=tables_key,
        tables_cell_id_key=tables_cell_id_key,
        points_key=points_key,
        points_cell_id_key=points_cell_id_key,
        points_background_id=points_background_id,
        points_gene_key=points_gene_key,
        points_x_key=points_x_key,
        points_y_key=points_y_key,
        tables_gene_key=tables_gene_key,
        predicate="within",
        require_points_region_ID_match=False,
    )

    # restrict to transcripts that belong to cells
    valid_point_ids = set(tx_cell["point_id"])
    tx = tx_nuc[tx_nuc["point_id"].isin(valid_point_ids)].copy()

    tx["nucleus_id"] = tx[points_cell_id_key].map(best_nuc_map)
    # flag transcripts inside the matched nucleus
    tx["in_intersection"] = tx["region_id"].eq(tx["nucleus_id"])

    all_cells = pd.Index(sdata.tables[tables_key].obs[tables_cell_id_key])
    all_genes = _exclude_genes_by_prefix(
        _get_genes(
            adata=sdata.tables[tables_key],
            gene_key=tables_gene_key,
        ),
        exclude_gene_prefixes,
    )

    counts_intersection = (
        tx[tx["in_intersection"]]
        .groupby([points_cell_id_key, points_gene_key], observed=True)
        .size()
        .unstack(fill_value=0)
        .reindex(index=all_cells, columns=all_genes, fill_value=0)
    )

    counts_cytoplasm = (
        tx[~tx["in_intersection"]]
        .groupby([points_cell_id_key, points_gene_key], observed=True)
        .size()
        .unstack(fill_value=0)
        .reindex(index=all_cells, columns=all_genes, fill_value=0)
    )

    # Materialize dense count matrices once before entering the parallel loop.
    counts_intersection_values = counts_intersection.to_numpy(dtype=int, copy=False)
    counts_cytoplasm_values = counts_cytoplasm.to_numpy(dtype=int, copy=False)
    has_nucleus = best_nuc_map.reindex(all_cells).notna().to_numpy()

    seeds = _cell_seeds(len(all_cells), random_state)

    def _compute_one(i, cid, seed: np.uint32) -> dict:
        if not has_nucleus[i]:
            base_metrics = {"similarity": np.nan}
            if n_permutations > 0:
                base_metrics["similarity_p_value"] = np.nan
        else:
            base_metrics = _two_profile_similarity_metrics(
                counts_intersection_values[i],
                counts_cytoplasm_values[i],
                n_permutations=n_permutations,
                min_transcripts=min_transcripts,
                min_genes=min_genes,
                scale=scale,
                rng=np.random.default_rng(int(seed)),
            )
        return {
            id_key: cid,
            **_rename_similarity_metrics(base_metrics, "similarity_nucleus_cytoplasm"),
        }

    rows = _Parallel(n_jobs=n_jobs, backend=parallel_backend)(
        delayed(_compute_one)(i, cid, seed) for i, (cid, seed) in enumerate(zip(all_cells, seeds, strict=False))
    )

    sim_df = pd.DataFrame(rows)
    out = match_df.reset_index(drop=True).merge(sim_df, on=id_key, how="left")
    if inplace:
        merge_into_obs(
            sdata=sdata,
            tables_key=tables_key,
            df_to_merge=out,
            tables_cell_id_key=tables_cell_id_key,
            df_cell_id_key=id_key,
        )
    return out


def border_admixture_score(
    sdata: sd.SpatialData,
    tables_key: str = "table",
    tables_cell_id_key: str = "cell_id",
    tables_gene_key: str | None = None,
    shapes_key: str = "cell_boundaries",
    points_key: str = "transcripts",
    points_cell_id_key: str = "cell_id",
    points_background_id: str | int = "UNASSIGNED",
    points_x_key: str = "x",
    points_y_key: str = "y",
    points_gene_key: str = "feature_name",
    exclude_gene_prefixes: str | list[str] | tuple[str, ...] | None = DEFAULT_EXCLUDE_GENE_PREFIXES,
    border_fraction_of_radius: float = 0.2,
    buffer_fraction_of_radius: float = 0.1,
    neighborhood_radius_factor: float = 1.0,
    min_transcripts: int = 10,
    min_genes: int = 5,
    pseudocount: float = 0.5,
    n_permutations: int = 200,
    random_state: int | None = 42,
    n_jobs: int | None = None,
    parallel_backend: str = "threading",
    inplace: bool = True,
) -> pd.DataFrame:
    """Measure how much the border of each cell resembles its neighboring cells.

    Each cell is split into a center and a border region. The border expression is fitted as a
    mixture of the center and the neighborhood expression, and the improvement over a fit with the
    center alone is computed. The score is this improvement minus its mean under a permutation null
    that redistributes the transcripts between center and border: 0 means as much neighbor signal at
    the border as expected by chance, positive values more. The upper-tail permutation p-value tests
    whether the border contains more neighbor signal than expected.

    Parameters
    ----------
    sdata : SpatialData
        SpatialData object with the transcripts (`points`), the cell boundaries (`shapes`) and the
        cell x gene table (`tables`).
    tables_key : str, default='table'
        Key of the cell x gene table in `sdata.tables`.
    tables_cell_id_key : str, default='cell_id'
        Column in `sdata.tables[tables_key].obs` with the cell IDs.
    tables_gene_key : str or None, default=None
        Column in `sdata.tables[tables_key].var` with the gene names. If None, `var_names` are used.
    shapes_key : str, default='cell_boundaries'
        Key of the cell boundaries in `sdata.shapes`.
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
    points_gene_key : str, default='feature_name'
        Column in `sdata.points[points_key]` with the gene name of each transcript.
    exclude_gene_prefixes : str, list of str, tuple of str, or None, default=('MT-', 'RPL', 'RPS')
        Gene prefixes excluded. By default (``('MT-', 'RPL', 'RPS')``), mitochondrial
        and ribosomal genes are excluded. Set to None to use all genes.
    border_fraction_of_radius : float, default=0.2
        Fraction of the equivalent radius used to define the thickness of the
        border region (outer ring).
    buffer_fraction_of_radius : float, default=0.1
        Additional fraction of the equivalent radius used to define the gap
        between the border and center regions.
    neighborhood_radius_factor : float, default=1.0
        Neighbor distance threshold expressed as a multiple of the median
        equivalent cell radius.
    min_transcripts : int, default=10
        Minimum number of transcripts required in each region.
    min_genes : int, default=5
        Minimum number of genes required across the three regions combined.
    pseudocount : float, default=0.5
        Pseudocount used when converting counts to proportions.
    n_permutations : int, default=200
        Number of permutations per cell. Must be >= 100.
    random_state : int or None, default=42
        Seed for reproducible cell-wise permutations.
    n_jobs : int or None, default=None
        Number of CPU cores used to process the cells in parallel. If None,
        `segtraq.settings.n_jobs` is used (default 1); -1 uses all cores.
    parallel_backend : str, default='threading'
        Backend used by joblib for parallelization.
    inplace : bool, default=True
        If True, store the returned columns in `sdata.tables[tables_key].obs`.

    Returns
    -------
    pd.DataFrame
        One row per cell with `border_admixture_score` and `border_admixture_p_value`.
        If `inplace=True`, the columns are also stored in `sdata.tables[tables_key].obs`. In any
        case, the center and border regions of the cells are added as `sdata.shapes['cell_centers']`
        and `sdata.shapes['cell_borders']`.
    """
    if n_jobs is None:
        n_jobs = settings.n_jobs

    if n_permutations < 100:
        raise ValueError("`n_permutations` must be >= 100.")

    id_key = sdata.shapes[shapes_key].index.name

    expr_center, expr_border = _get_center_border_counts(
        sdata=sdata,
        tables_key=tables_key,
        tables_cell_id_key=tables_cell_id_key,
        shapes_key=shapes_key,
        points_key=points_key,
        points_gene_key=points_gene_key,
        points_x_key=points_x_key,
        points_y_key=points_y_key,
        points_cell_id_key=points_cell_id_key,
        points_background_id=points_background_id,
        tables_gene_key=tables_gene_key,
        border_fraction_of_radius=border_fraction_of_radius,
        buffer_fraction_of_radius=buffer_fraction_of_radius,
    )

    # neighborhood expression aggregated from nearby cells
    expr_neighborhood, _n_neighbors = _get_neighborhood_counts(
        sdata=sdata,
        tables_key=tables_key,
        tables_cell_id_key=tables_cell_id_key,
        shapes_key=shapes_key,
        points_key=points_key,
        points_gene_key=points_gene_key,
        points_cell_id_key=points_cell_id_key,
        points_background_id=points_background_id,
        tables_gene_key=tables_gene_key,
        neighborhood_radius_factor=neighborhood_radius_factor,
    )

    # restrict to cells with all three profiles available
    common_cells = expr_center.index.intersection(expr_border.index).intersection(expr_neighborhood.index)
    all_genes = _exclude_genes_by_prefix(
        _get_genes(
            adata=sdata.tables[tables_key],
            gene_key=tables_gene_key,
        ),
        exclude_gene_prefixes,
    )
    expr_center = expr_center.loc[common_cells, all_genes]
    expr_border = expr_border.loc[common_cells, all_genes]
    expr_neighborhood = expr_neighborhood.loc[common_cells, all_genes]

    # Materialize dense matrices once before entering the parallel loop.
    expr_center_values = expr_center.to_numpy(dtype=int, copy=False)
    expr_border_values = expr_border.to_numpy(dtype=int, copy=False)
    expr_neighborhood_values = expr_neighborhood.to_numpy(dtype=int, copy=False)

    seeds = _cell_seeds(len(common_cells), random_state)

    def _one_cell(i, cid, seed):
        result = _border_admixture_permutation_metrics(
            x_center=expr_center_values[i],
            x_border=expr_border_values[i],
            x_neighborhood=expr_neighborhood_values[i],
            n_permutations=n_permutations,
            min_transcripts=min_transcripts,
            min_genes=min_genes,
            pseudocount=pseudocount,
            rng=np.random.default_rng(int(seed)),
        )
        return {id_key: cid, **result}

    rows = _Parallel(n_jobs=n_jobs, backend=parallel_backend)(
        delayed(_one_cell)(i, cid, seed) for i, (cid, seed) in enumerate(zip(common_cells, seeds, strict=False))
    )
    out = pd.DataFrame(rows)
    if out.empty:
        raise ValueError(
            "Could not compute border admixture scores. "
            f"You used {border_fraction_of_radius=} and {neighborhood_radius_factor=}."
        )

    if inplace:
        merge_into_obs(
            sdata=sdata,
            tables_key=tables_key,
            df_to_merge=out,
            tables_cell_id_key=tables_cell_id_key,
            df_cell_id_key=id_key,
        )

    return out
