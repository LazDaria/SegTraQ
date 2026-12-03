from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import polars as pl
import shapely
import spatialdata as sd
from joblib import delayed
from ovrlpy import Ovrlp, cell_integrity_from_transcripts

from .._settings import settings
from ..constants import DEFAULT_EXCLUDE_GENE_PREFIXES
from ..rs.utils import _two_profile_similarity_metrics
from ..utils import _ensure_index, _exclude_genes_by_prefix, _get_genes, _is_background, _Parallel, merge_into_obs
from .utils import _correct_z_drift, _run_ovrlpy


def vertical_signal_integrity_per_cell(
    sdata,
    ovrlp: Ovrlp | None = None,
    points_key: str = "transcripts",
    points_gene_key: str = "feature_name",
    points_cell_id_key: str = "cell_id",
    points_x_key: str = "x",
    points_y_key: str = "y",
    points_z_key: str = "z",
    tables_key: str = "table",
    tables_cell_id_key: str = "cell_id",
    points_background_id: str | int = "UNASSIGNED",
    n_jobs: int | None = None,
    random_state: int = 123,
    ovrlpy_init_kwargs: dict[str, Any] | None = None,
    ovrlpy_analyse_kwargs: dict[str, Any] | None = None,
    inplace: bool = True,
) -> pd.DataFrame:
    """
    Compute the mean vertical signal integrity (VSI) of ovrlpy per cell.

    ovrlpy compares the expression at the top and the bottom of the tissue section at each position;
    a low VSI means that they differ, for example where cells overlap. The VSI is computed from the
    transcripts alone, independent of the segmentation, and averaged over the transcripts of each
    cell. If `ovrlp` is None, ovrlpy is run first; it needs z positions in µm.

    Parameters
    ----------
    sdata : SpatialData
        SpatialData object with the transcripts (`points`), the cell boundaries (`shapes`) and the
        cell x gene table (`tables`).
    ovrlp : ovrlpy.Ovrlp or None, default=None
        Precomputed ovrlpy object with VSI already calculated. If None, ovrlpy is run on the
        transcripts; its number of components can be set with
        `ovrlpy_init_kwargs={"n_components": ...}`.
    points_key : str, default="transcripts"
        Key of the transcripts in `sdata.points`.
    points_gene_key : str, default="feature_name"
        Column in `sdata.points[points_key]` with the gene name of each transcript.
    points_cell_id_key : str, default="cell_id"
        Column in `sdata.points[points_key]` with the ID of the cell that each transcript is
        assigned to.
    points_x_key : str, default="x"
        Column in `sdata.points[points_key]` with the x coordinate of each transcript.
    points_y_key : str, default="y"
        Column in `sdata.points[points_key]` with the y coordinate of each transcript.
    points_z_key : str, default="z"
        Column in `sdata.points[points_key]` with the z coordinate of each transcript.
    tables_key : str, default="table"
        Key of the cell x gene table in `sdata.tables`.
    tables_cell_id_key : str, default="cell_id"
        Column in `sdata.tables[tables_key].obs` with the cell IDs.
    points_background_id : str, int or None, default="UNASSIGNED"
        Cell ID of transcripts that are not assigned to a cell. If None, transcripts with a missing
        cell ID are unassigned.
    n_jobs : int or None, default=None
        Number of workers of ovrlpy (`n_workers` of `ovrlpy.Ovrlp`), used if `ovrlp=None`. If None,
        `segtraq.settings.n_jobs` is used (default 1); -1 uses all cores.
    random_state : int, default=123
        Random seed passed to `ovrlpy.Ovrlp` if `ovrlp=None`.
    ovrlpy_init_kwargs : dict or None, default=None
        Additional keyword arguments passed to `ovrlpy.Ovrlp` if `ovrlp=None`.
    ovrlpy_analyse_kwargs : dict or None, default=None
        Additional keyword arguments passed to `ovrlpy.Ovrlp.analyse` if `ovrlp=None`.
    inplace : bool, default=True
        If True, store `vertical_signal_integrity` in `sdata.tables[tables_key].obs`.

    Returns
    -------
    pd.DataFrame
        One row per cell with `tables_cell_id_key` and `vertical_signal_integrity`.
        If `inplace=True`, `vertical_signal_integrity` is also stored in
        `sdata.tables[tables_key].obs`.

    References
    ----------
    Tiesmeyer et al. (2026), Nat. Biotechnol. https://doi.org/10.1038/s41587-026-03004-8
    """
    if n_jobs is None:
        n_jobs = settings.n_jobs

    if ovrlp is None:
        ovrlp = _run_ovrlpy(
            sdata=sdata,
            n_jobs=n_jobs,
            points_key=points_key,
            points_gene_key=points_gene_key,
            points_cell_id_key=points_cell_id_key,
            points_x_key=points_x_key,
            points_y_key=points_y_key,
            points_z_key=points_z_key,
            random_state=random_state,
            ovrlpy_init_kwargs=ovrlpy_init_kwargs,
            ovrlpy_analyse_kwargs=ovrlpy_analyse_kwargs,
        )

    vsi = cell_integrity_from_transcripts(
        ovrlp,
        cell_id=points_cell_id_key,
        unassigned=points_background_id,
    )

    vsi_per_cell = (
        vsi.group_by(points_cell_id_key)
        .agg(pl.col("vsi").mean())
        .rename({"vsi": "vertical_signal_integrity"})
        .to_pandas()
    )

    if inplace:
        merge_into_obs(
            sdata=sdata,
            tables_key=tables_key,
            df_to_merge=vsi_per_cell,
            tables_cell_id_key=tables_cell_id_key,
            df_cell_id_key=points_cell_id_key,
        )

    return vsi_per_cell


def similarity_top_bottom(
    sdata,
    tables_key: str = "table",
    tables_cell_id_key: str = "cell_id",
    tables_gene_key: str | None = None,
    points_key: str = "transcripts",
    points_cell_id_key: str = "cell_id",
    points_background_id: str | int = "UNASSIGNED",
    points_gene_key: str = "feature_name",
    points_x_key: str = "x",
    points_y_key: str = "y",
    points_z_key: str = "z",
    exclude_gene_prefixes: str | list[str] | tuple[str, ...] | None = DEFAULT_EXCLUDE_GENE_PREFIXES,
    correct_z_drift: bool = True,
    max_points: int = 1_000_000,
    seed: int | None = 0,
    q: float = 0.30,
    scale: float = 1e4,
    min_genes: int = 5,
    min_transcripts: int = 10,
    n_permutations: int = 200,
    random_state: int | None = 42,
    n_jobs: int | None = None,
    parallel_backend: str = "threading",
    inplace: bool = True,
) -> pd.DataFrame:
    """Compare the expression of the top and the bottom of each cell.

    The transcripts in the lowest and highest `q` fraction of each cell's z positions form the
    bottom and top profiles, by default after removing a global z drift of the tissue. Both are
    transformed with PFlog1pPF and compared by cosine similarity. The score is this similarity minus
    its mean under a permutation null that redistributes the pooled transcripts between top and
    bottom: 0 means as similar as expected by chance, negative values less similar, as expected for
    stacked cells. The lower-tail permutation p-value tests whether top and bottom are less similar
    than expected.

    Parameters
    ----------
    sdata : SpatialData
        SpatialData object with the transcripts (`points`), the cell boundaries (`shapes`) and the
        cell x gene table (`tables`).
    tables_key : str, default="table"
        Key of the cell x gene table in `sdata.tables`.
    tables_cell_id_key : str, default="cell_id"
        Column in `sdata.tables[tables_key].obs` with the cell IDs.
    tables_gene_key : str or None, default=None
        Column in `sdata.tables[tables_key].var` with the gene names. If None, `var_names` are used.
    points_key : str, default="transcripts"
        Key of the transcripts in `sdata.points`.
    points_cell_id_key : str, default="cell_id"
        Column in `sdata.points[points_key]` with the ID of the cell that each transcript is
        assigned to.
    points_background_id : str, int or None, default="UNASSIGNED"
        Cell ID of transcripts that are not assigned to a cell. If None, transcripts with a missing
        cell ID are unassigned.
    points_gene_key : str, default="feature_name"
        Column in `sdata.points[points_key]` with the gene name of each transcript.
    points_x_key : str, default="x"
        Column in `sdata.points[points_key]` with the x coordinate of each transcript.
    points_y_key : str, default="y"
        Column in `sdata.points[points_key]` with the y coordinate of each transcript.
    points_z_key : str, default="z"
        Column in `sdata.points[points_key]` with the z coordinate of each transcript.
    exclude_gene_prefixes : str, list of str, tuple of str, or None, default=("MT-", "RPL", "RPS")
        Gene prefixes excluded. By default (``("MT-", "RPL", "RPS")``), mitochondrial
        and ribosomal genes are excluded. Set to None to use all genes.
    correct_z_drift : bool, default=True
        If True, correct global z-drift before computing within-cell z-quantiles.
        The corrected values are used only for defining top/bottom subsets.
    max_points : int, default=1_000_000
        Maximum number of points used to fit the regression for z-drift correction.
    seed : int or None, default=0
        Random seed used for subsampling during z-drift correction. If `None`,
        sampling is not reproducible.
    q : float, default=0.30
        Quantile defining the bottom and top parts: bottom <= q and top >= 1 - q.
    scale : float, default=1e4
        Scale factor used in the PFlog1pPF transformation.
    min_genes : int, default=5
        Minimum number of genes with nonzero counts across bottom and top required
        to score a cell.
    min_transcripts : int, default=10
        Minimum number of transcripts required in each part to score a cell.
    n_permutations : int, default=200
        Number of conditional permutations used to compute the p-value. Must be >= 100.
    random_state : int or None, default=42
        Random seed used to generate reproducible per-cell permutation streams.
    n_jobs : int or None, default=None
        Number of CPU cores used to compare the per-cell profiles in parallel. If None,
        `segtraq.settings.n_jobs` is used (default 1); -1 uses all cores.
    parallel_backend : str, default="threading"
        Backend used by joblib for parallelization.
    inplace : bool, default=True
        If True, store the returned columns in `sdata.tables[tables_key].obs`.

    Returns
    -------
    pd.DataFrame
        One row per cell with `tables_cell_id_key`, `similarity_top_bottom` and
        `similarity_top_bottom_p_value`.
        If `inplace=True`, the columns are also stored in `sdata.tables[tables_key].obs`.

    References
    ----------
    Booeshaghi et al. (2022), bioRxiv. https://doi.org/10.1101/2022.05.06.490859
    """
    if n_jobs is None:
        n_jobs = settings.n_jobs

    if not (0.0 < q < 0.5):
        raise ValueError(f"`q` must be in (0, 0.5). Got {q}.")
    if n_permutations < 100:
        raise ValueError("`n_permutations` must be >= 100.")

    # Subset points and drop rows with missing cell identifiers, genes, or coordinates.
    pts = sdata.points[points_key]
    cols = [points_cell_id_key, points_gene_key, points_x_key, points_y_key, points_z_key]
    tx = pts[cols].dropna(subset=cols)

    # Remove background transcripts and genes that are absent from the cell table.
    is_bg = _is_background(tx[points_cell_id_key], points_background_id)
    tx = tx[~is_bg]
    all_genes = _exclude_genes_by_prefix(
        _get_genes(
            adata=sdata.tables[tables_key],
            gene_key=tables_gene_key,
        ),
        exclude_gene_prefixes,
    )

    tx = tx[tx[points_gene_key].isin(all_genes)]

    tx = tx.compute() if hasattr(tx, "compute") else tx
    tx = tx.reset_index(drop=True)

    # Corrected z values are used only to define the top/bottom subsets.
    if correct_z_drift:
        tx["_z_for_split"] = _correct_z_drift(
            tx=tx,
            points_x_key=points_x_key,
            points_y_key=points_y_key,
            points_z_key=points_z_key,
            max_points=max_points,
            seed=seed,
        )
    else:
        tx["_z_for_split"] = tx[points_z_key].to_numpy(dtype=float)

    # Compute within-cell quantile cutoffs and exclude cells without a valid z range.
    grouped_z = tx.groupby(points_cell_id_key, observed=True)["_z_for_split"]
    tx["_z_bottom"] = grouped_z.transform(lambda s: s.quantile(q))
    tx["_z_top"] = grouped_z.transform(lambda s: s.quantile(1.0 - q))
    valid_split = tx["_z_bottom"] < tx["_z_top"]
    tx["_is_bottom"] = valid_split & (tx["_z_for_split"] <= tx["_z_bottom"])
    tx["_is_top"] = valid_split & (tx["_z_for_split"] >= tx["_z_top"])

    counts_bottom = (
        tx[tx["_is_bottom"]].groupby([points_cell_id_key, points_gene_key], observed=True).size().unstack(fill_value=0)
    )
    counts_top = (
        tx[tx["_is_top"]].groupby([points_cell_id_key, points_gene_key], observed=True).size().unstack(fill_value=0)
    )

    all_cells = pd.Index(sdata.tables[tables_key].obs[tables_cell_id_key])
    counts_bottom = counts_bottom.reindex(index=all_cells, columns=all_genes, fill_value=0)
    counts_top = counts_top.reindex(index=all_cells, columns=all_genes, fill_value=0)

    # Materialize dense count matrices once before entering the parallel loop.
    counts_bottom_values = counts_bottom.to_numpy(dtype=int, copy=False)
    counts_top_values = counts_top.to_numpy(dtype=int, copy=False)

    # Seeds are needed only when a permutation p-value is requested.
    if n_permutations > 0:
        rng = np.random.default_rng(random_state)
        seeds = rng.integers(0, np.iinfo(np.uint32).max, size=len(all_cells), dtype=np.uint32)
    else:
        seeds = [None] * len(all_cells)

    def _score_cell(i, cid, cell_seed):
        metrics = _two_profile_similarity_metrics(
            counts_bottom_values[i],
            counts_top_values[i],
            n_permutations=n_permutations,
            min_transcripts=min_transcripts,
            min_genes=min_genes,
            scale=scale,
            rng=(np.random.default_rng(int(cell_seed)) if cell_seed is not None else None),
        )
        row = {
            tables_cell_id_key: cid,
            "similarity_top_bottom": metrics["similarity"],
        }
        if "similarity_p_value" in metrics:
            row["similarity_top_bottom_p_value"] = metrics["similarity_p_value"]
        return row

    rows = _Parallel(n_jobs=n_jobs, backend=parallel_backend)(
        delayed(_score_cell)(i, cid, cell_seed)
        for i, (cid, cell_seed) in enumerate(zip(all_cells, seeds, strict=False))
    )
    out = pd.DataFrame(rows)

    if out.empty:
        raise ValueError(
            f"Could not compute top-bottom profile similarities. Try a different quantile. You used q={q}."
        )

    if inplace:
        merge_into_obs(
            sdata=sdata,
            tables_key=tables_key,
            df_to_merge=out,
            tables_cell_id_key=tables_cell_id_key,
            df_cell_id_key=tables_cell_id_key,
        )

    return out


def fraction_heterotypic_overlap(
    sdata: sd.SpatialData,
    shapes_key_list: list[str] | None,
    tables_key: str = "table",
    tables_cell_id_key: str = "cell_id",
    cell_type_key: str = "transferred_cell_type",
    shapes_cell_id_key: str = "cell_id",
    unknown_label: str = "Unknown",
    unknown_policy: str = "treat_as_label",
    inplace: bool = True,
) -> pd.DataFrame:
    """
    Compute how much each cell overlaps with cells of another type in other z layers.

    Requires a 3D segmentation with one boundary per cell and z layer (`shapes_key_list`), such as
    Proseg. The largest boundary of each cell is intersected with the boundaries of cells of a
    different type in the other z layers; the overlap area and its fraction of the cell area are
    returned. Cells without a type are excluded (`unknown_policy="exclude"`) or treated as a type of
    their own (`unknown_policy="treat_as_label"`).

    Parameters
    ----------
    sdata : SpatialData
        A `SpatialData` object containing cell boundary polygons in multiple z layers and a
        cell table with transferred cell type labels.
    shapes_key_list : list[str]
        Keys in `sdata.shapes` for per-z-layer cell boundary polygons
        (e.g. ["cell_boundaries_z0", ..., "cell_boundaries_z3"]).
    tables_key : str, default="table"
        Key of the cell x gene table in `sdata.tables`.
    tables_cell_id_key : str, default="cell_id"
        Column in `sdata.tables[tables_key].obs` with the cell IDs.
    cell_type_key : str, default="transferred_cell_type"
        Column in the cell table containing cell-type labels (e.g. transferred from scRNA-seq).
    shapes_cell_id_key : str, default="cell_id"
        Index name of shapes GeoDataFrame linking polygons to cell IDs.
    unknown_label : str, default="Unknown"
        Label name to use when treating NA as a separate category (unknown_policy="treat_as_label").
    unknown_policy : str, default="treat_as_label"
        How to handle Unknown/NA cell types:
          - "exclude": exclude polygons with NA/unknown types from comparisons. If the focal cell
            has NA/unknown type, its overlap fraction is set to NaN.
          - "treat_as_label": convert NA to `unknown_label` and treat it as a valid category.
    inplace : bool, default=True
        If True, store the returned columns in `sdata.tables[tables_key].obs`.

    Returns
    -------
    pd.DataFrame
        One row per cell with `tables_cell_id_key`, `heterotypic_overlap_area` and
        `heterotypic_overlap_fraction`.
        If `inplace=True`, the columns are also stored in `sdata.tables[tables_key].obs`.
    """
    if unknown_policy not in {"exclude", "treat_as_label"}:
        raise ValueError(f"unknown_policy must be one of {{'exclude','treat_as_label'}}. Got: {unknown_policy}")

    # extract meta data of cell observations
    obs = sdata.tables[tables_key].obs
    if cell_type_key not in obs.columns:
        raise KeyError(f"{cell_type_key!r} not found in sdata.tables[{tables_key!r}].obs")

    cell_type_map = obs.set_index(tables_cell_id_key)[cell_type_key].copy()

    gdfs = []
    # loop over the $z$-stacks
    for k, skey in enumerate(shapes_key_list):
        if skey not in sdata.shapes:
            raise KeyError(f"shapes key {skey!r} not found in sdata.shapes")
        # extract geopandas dataframe
        shapes = sdata.shapes[skey].copy()

        gdf = _ensure_index(shapes, shapes_key=skey, id_key=shapes_cell_id_key, id_key_name="shapes_cell_id_key")

        gdf["_cell_id"] = gdf.index
        # assign $z$-layer
        gdf["_z_layer"] = k
        gdf["_cell_type"] = gdf["_cell_id"].map(cell_type_map)

        if unknown_policy == "treat_as_label":
            gdf["_cell_type"] = gdf["_cell_type"].astype("object").where(gdf["_cell_type"].notna(), other=unknown_label)
        # subset geometry to be not NA and not empty
        gdf = gdf[gdf.geometry.notna()].copy()
        gdf = gdf[~gdf.geometry.is_empty].copy()

        gdfs.append(gdf[["_cell_id", "_z_layer", "_cell_type", "geometry"]])

    gdf_all = pd.concat(gdfs, ignore_index=True)
    # making sure the concatenated table is a proper GeoPandas GeoDataFrame
    gdf_all = gpd.GeoDataFrame(gdf_all, geometry="geometry", crs=gdfs[0].crs if len(gdfs) else None)

    if unknown_policy == "exclude":
        gdf_all["_is_unknown"] = gdf_all["_cell_type"].isna() | (
            gdf_all["_cell_type"].astype("object") == unknown_label
        )
    else:
        gdf_all["_is_unknown"] = False

    gdf_all["_area"] = gdf_all.geometry.area.replace(0, np.nan)

    # pick representative polygon per cell: max area across layers
    rep_idx = gdf_all.groupby("_cell_id")["_area"].idxmax()
    # get spatial index for cells in bbox around gdf polygons
    sindex = gdf_all.sindex

    # ------------------------------------------------------------------
    # Precompute plain numpy arrays once so the per-cell loop below never
    # touches pandas/GeoDataFrame indexing machinery.
    # ------------------------------------------------------------------
    cell_id_arr = gdf_all["_cell_id"].to_numpy()
    z_arr = gdf_all["_z_layer"].to_numpy()
    is_unknown_arr = gdf_all["_is_unknown"].to_numpy()
    geom_arr = gdf_all.geometry.to_numpy()

    # factorize cell types to integer codes -> int comparisons instead of
    # object/string comparisons in the hot loop. NaN -> code -1.
    type_codes, _type_uniques = pd.factorize(gdf_all["_cell_type"].to_numpy())

    # positions (integer locations) of representative rows within gdf_all
    rep_positions = gdf_all.index.get_indexer(rep_idx.to_numpy())

    reps_cell_id = cell_id_arr[rep_positions]
    reps_z = z_arr[rep_positions]
    reps_type_code = type_codes[rep_positions]
    reps_geom = geom_arr[rep_positions]
    reps_area = gdf_all["_area"].to_numpy()[rep_positions]
    reps_is_unknown = is_unknown_arr[rep_positions]

    # compute overlap fraction only for representative polygons
    out_rows = []
    for k in range(len(rep_positions)):
        i = rep_positions[k]
        cid = reps_cell_id[k]
        z_i = reps_z[k]
        t_i = reps_type_code[k]
        geom_i = reps_geom[k]
        area_i = reps_area[k]

        # store invalid cell areas
        if area_i is None or np.isnan(area_i) or area_i <= 0:
            out_rows.append((cid, np.nan, np.nan))
            continue

        if unknown_policy == "exclude":
            if bool(reps_is_unknown[k]) or t_i == -1:
                out_rows.append((cid, np.nan, np.nan))
                continue

        # get indices of the intersections of the spatial index with the
        # target cell
        cand_idx = np.fromiter(sindex.intersection(geom_i.bounds), dtype=np.int64, count=-1)
        # exclude itself
        cand_idx = cand_idx[cand_idx != i]
        # if empty add 0.0 - do here to avoid empty indexing
        if cand_idx.size == 0:
            out_rows.append((cid, 0.0, 0.0))
            continue

        # only consider candidates that are not in the same $z$-layer,
        # not the same cell_id (across $z$), and not of the same cell type
        mask = (z_arr[cand_idx] != z_i) & (cell_id_arr[cand_idx] != cid) & (type_codes[cand_idx] != t_i)
        if unknown_policy == "exclude":
            mask &= ~is_unknown_arr[cand_idx]

        cand_idx = cand_idx[mask]

        # if empty add 0.0
        if cand_idx.size == 0:
            out_rows.append((cid, 0.0, 0.0))
            continue

        # compute area intersections between candidate cells and
        # target cell (vectorized over all candidates at once)
        cand_geoms = geom_arr[cand_idx]
        inter = shapely.intersection(geom_i, cand_geoms)
        areas = shapely.area(inter)
        valid = (~shapely.is_empty(inter)) & (areas > 0)
        inter_geoms = inter[valid]

        if inter_geoms.size == 0:
            overlap_area = 0.0
        else:
            overlap_area = float(shapely.union_all(inter_geoms).area)

        out_rows.append((cid, overlap_area, overlap_area / float(area_i)))

    per_cell_overlap_fraction = pd.DataFrame(
        out_rows, columns=[tables_cell_id_key, "heterotypic_overlap_area", "heterotypic_overlap_fraction"]
    )

    if inplace:
        merge_into_obs(
            sdata=sdata,
            tables_key=tables_key,
            df_to_merge=per_cell_overlap_fraction,
            tables_cell_id_key=tables_cell_id_key,
            df_cell_id_key=tables_cell_id_key,
        )

    return per_cell_overlap_fraction
