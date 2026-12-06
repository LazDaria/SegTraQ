import warnings

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
import spatialdata as sd
from geopandas import GeoDataFrame
from pandas import Series
from rtree.index import Index
from scipy.sparse import coo_matrix
from shapely.geometry.base import BaseGeometry

from ..utils import _get_genes, _is_background, filter_cells


def _safe_intersection_area(poly1: BaseGeometry, poly2: BaseGeometry) -> float:
    """Return polygon intersection area, or NaN for invalid geometries."""
    if not (poly1.is_valid and poly2.is_valid):
        return np.nan
    return poly1.intersection(poly2).area


def _compute_iou_from_areas(inter_area: float, area1: float, area2: float) -> float:
    """Compute intersection-over-union from precomputed areas."""
    if np.isnan(inter_area) or area1 <= 0 or area2 <= 0:
        return np.nan
    union = area1 + area2 - inter_area
    return inter_area / union if union > 0 else np.nan


def _compute_nucleus_fraction(inter_area: float, nuc_area: float) -> float:
    """Compute the fraction of nucleus area overlapping a cell."""
    if np.isnan(inter_area) or nuc_area <= 0:
        return np.nan
    return inter_area / nuc_area


def _match_nucleus_one_cell(
    cell_row: Series,
    nucleus_shapes: GeoDataFrame,
    id_name: str,
    nuc_sindex: Index,
    select_by: str = "nucleus_fraction",
    min_intersection_area: float = 0.0,
) -> dict:
    """
    Find the best-matching nucleus for one cell polygon, and count overlapping nuclei.

    The primary score is either IoU or nucleus intersection fraction. Ties are
    resolved by larger nucleus area, then larger intersection area, then nucleus ID.
    Also counts how many nuclei overlap the cell (num_nuclei).
    """
    if select_by not in ("iou", "nucleus_fraction"):
        raise ValueError(f"select_by must be 'iou' or 'nucleus_fraction', got {select_by!r}")

    cell_geom = cell_row.geometry
    cell_id = cell_row.name

    # candidate nuclei based on bounding-box overlap (fast prefilter)
    candidate_idx = list(nuc_sindex.intersection(cell_geom.bounds))

    # No bounding-box candidates means no possible polygon intersection.
    if not candidate_idx:
        return {
            id_name: cell_id,
            "nucleus_id": np.nan,
            "iou": np.nan,
            "nucleus_fraction": np.nan,
            "num_nuclei": np.nan,
        }

    candidates = nucleus_shapes.iloc[candidate_idx]
    cell_area = cell_geom.area if cell_geom.is_valid else np.nan

    best = {
        "score": -np.inf,
        "nucleus_area": -np.inf,
        "intersection_area": -np.inf,
        "nucleus_id": np.nan,
        "iou": np.nan,
        "nucleus_fraction": np.nan,
        "num_nuclei": np.nan,
    }
    num_nuclei = 0  # count of nuclei that pass the overlap threshold

    for nucleus_id, nucleus in candidates.iterrows():
        nucleus_geom = nucleus.geometry
        if not (cell_geom.is_valid and nucleus_geom.is_valid):
            continue

        nucleus_area = nucleus_geom.area
        if nucleus_area <= 0 or cell_area <= 0:
            continue

        intersection_area = _safe_intersection_area(cell_geom, nucleus_geom)
        if np.isnan(intersection_area) or intersection_area <= min_intersection_area:
            continue

        num_nuclei += 1

        iou = _compute_iou_from_areas(intersection_area, cell_area, nucleus_area)
        nucleus_fraction = _compute_nucleus_fraction(intersection_area, nucleus_area)

        score = iou if select_by == "iou" else nucleus_fraction

        # Compare with tie-breaks: score, then nucleus_area, then intersection_area, then nucleus_id
        better = (
            (score > best["score"])
            or (np.isclose(score, best["score"]) and nucleus_area > best["nucleus_area"])
            or (
                np.isclose(score, best["score"])
                and np.isclose(nucleus_area, best["nucleus_area"])
                and intersection_area > best["intersection_area"]
            )
            or (
                np.isclose(score, best["score"])
                and np.isclose(nucleus_area, best["nucleus_area"])
                and np.isclose(intersection_area, best["intersection_area"])
                and nucleus_id < best["nucleus_id"]
            )
        )

        if better:
            best.update(
                score=score,
                nucleus_area=nucleus_area,
                intersection_area=intersection_area,
                nucleus_id=nucleus_id,
                iou=iou,
                nucleus_fraction=nucleus_fraction,
            )

    # No valid candidate survived the geometry/overlap filters
    if best["score"] == -np.inf:
        return {
            id_name: cell_id,
            "nucleus_id": np.nan,
            "iou": np.nan,
            "nucleus_fraction": np.nan,
            "num_nuclei": num_nuclei,
        }

    return {
        id_name: cell_id,
        "nucleus_id": best["nucleus_id"],
        "iou": best["iou"],
        "nucleus_fraction": best["nucleus_fraction"],
        "num_nuclei": num_nuclei,
    }


def _get_center_and_border_shapes(
    sdata: sd.SpatialData,
    shapes_key: str = "cell_boundaries",
    border_fraction_of_radius: float = 0.2,
    buffer_fraction_of_radius: float = 0.1,
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Create center and border shapes with a buffer gap between them.

    Border is the outer ring:
        cell - cell eroded by border_fraction_of_radius

    Center is the inner polygon:
        cell eroded by border_fraction_of_radius + buffer_fraction_of_radius

    The region between border and center is ignored.

    Parameters
    ----------
    sdata : SpatialData
        SpatialData object with cell boundary polygons in `sdata.shapes[shapes_key]`.
    shapes_key : str, default='cell_boundaries'
        Key in `sdata.shapes` for cell boundary polygons.
    border_fraction_of_radius : float, default=0.2
        Fraction of the equivalent radius used to define the thickness of the
        border region (outer ring).
    buffer_fraction_of_radius : float, default=0.1
        Additional fraction of the equivalent radius used to define the gap
        between the border and center regions.

    Returns
    -------
    center_gdf : GeoDataFrame
        GeoDataFrame containing inner 'center' polygons, indexed by cell ID.

    border_gdf : GeoDataFrame
        GeoDataFrame containing outer 'border' polygons (rings), indexed by cell ID.
    """
    cells_gdf = sdata.shapes[shapes_key].copy()
    id_key = cells_gdf.index.name

    if id_key is None:
        id_key = "cell_id"

    center_records = []
    border_records = []

    # avoid zero-area cells to prevent invalid radius computation
    areas = cells_gdf.geometry.area.clip(lower=1e-6)
    radii = np.sqrt(areas / np.pi)

    # distances used for successive erosions defining border and center
    border_dists = radii * border_fraction_of_radius
    center_dists = radii * (border_fraction_of_radius + buffer_fraction_of_radius)

    for cid, row in cells_gdf.iterrows():
        geom = row.geometry

        if geom is None or geom.is_empty or not geom.is_valid:
            continue

        border_dist = border_dists.loc[cid]
        center_dist = center_dists.loc[cid]

        # Inner boundary of the border
        inner_after_border = geom.buffer(-border_dist)

        # Center after border + buffer erosion
        center_geom = geom.buffer(-center_dist)

        if inner_after_border.is_empty:
            continue

        # Border = outer cell minus inner eroded polygon
        border_geom = geom.difference(inner_after_border)

        if center_geom.is_empty:
            center_geom = None

        if border_geom.is_empty:
            border_geom = None

        if center_geom is not None and not center_geom.is_valid:
            center_geom = None

        if border_geom is not None and not border_geom.is_valid:
            border_geom = None

        center_records.append({id_key: cid, "geometry": center_geom})
        border_records.append({id_key: cid, "geometry": border_geom})

    center_gdf = gpd.GeoDataFrame(center_records, geometry="geometry", crs=cells_gdf.crs)
    border_gdf = gpd.GeoDataFrame(border_records, geometry="geometry", crs=cells_gdf.crs)

    center_gdf.set_index(id_key, drop=True, inplace=True)
    border_gdf.set_index(id_key, drop=True, inplace=True)

    return (
        center_gdf[center_gdf.geometry.notna()],
        border_gdf[border_gdf.geometry.notna()],
    )


def _get_filtered_points_df(
    sdata: sd.SpatialData,
    tables_gene_key: str | None,
    genes: str | list[str] | None,
    cell_type_key: str | None,
    cell_type_query: str | list[str] | None,
    tables_key: str,
    tables_cell_id_key: str,
    points_key: str,
    points_cell_id_key: str,
    points_gene_key: str,
    points_background_id: str | int,
) -> pd.DataFrame:
    """Filter transcript points to valid genes, cells, and optional subsets."""
    tbl = sdata.tables[tables_key]
    pts = sdata.points[points_key]

    # subset to genes present in the table
    all_genes = _get_genes(
        adata=sdata.tables[tables_key],
        gene_key=tables_gene_key,
    )
    pts = pts.dropna(subset=[points_gene_key])
    pts = pts[pts[points_gene_key].isin(all_genes)]

    # optionally subset to cell type of interest
    if cell_type_query is not None:
        query_vals = [cell_type_query] if isinstance(cell_type_query, str) else list(cell_type_query)
        adata = filter_cells(adata=tbl, col=cell_type_key, func=lambda x: x.isin(query_vals))
    else:
        adata = tbl
    cell_ids = adata.obs[tables_cell_id_key]

    # Subset points to cells retained after optional cell-type filtering.
    pts = pts[pts[points_cell_id_key].isin(cell_ids)]

    # optionally subset to gene selection
    if genes is not None:
        if isinstance(genes, str):
            pts = pts[pts[points_gene_key] == genes]
        else:
            pts = pts[pts[points_gene_key].isin(list(genes))]

    # remove background
    is_bg = _is_background(pts[points_cell_id_key], points_background_id)
    pts = pts.loc[~is_bg]

    # compute
    df = pts.compute() if hasattr(pts, "compute") else pts
    if df.empty:
        raise ValueError("No transcripts found after filtering.")

    return df


def _join_points_regions(
    sdata: sd.SpatialData,
    region_key: str,
    tables_key: str = "table",
    tables_cell_id_key: str = "cell_id",
    points_key: str = "transcripts",
    points_gene_key: str = "feature_name",
    points_cell_id_key: str = "cell_id",
    points_background_id: str = "UNASSIGNED",
    points_x_key: str = "x",
    points_y_key: str = "y",
    genes: str | list[str] | None = None,
    tables_gene_key: str | None = None,
    cell_type_key: str = "transferred_cell_type",
    cell_type_query: str | list[str] | None = None,
    predicate: str = "intersects",
    require_points_region_ID_match: bool = True,
    random_state: int = 42,
) -> tuple[gpd.GeoDataFrame, pd.DataFrame]:
    """
    Spatially join transcript points to region polygons and return:
      1) per-point region assignments, and
      2) a region x gene count matrix.

    This can be applied for nuclei, cell centers, cell borders, etc.

    The function:
      - filters background points and genes not present in `sdata.tables[tables_key]`
      - converts points to a GeoDataFrame
      - performs a spatial join against `sdata.shapes[region_key]`
      - optionally keeps only matches whose region id equals points_cell_id_key
        (useful when region ids are cell ids, e.g. centers/borders; ensures compatibility
        with transcript assignment methods, where transcripts may be located
        outside of their cell polygon). This happens before deduplicating, so that a
        point in overlapping regions is kept for the region of its own cell.
      - deduplicates points that intersect multiple polygons by keeping one of the matches at
        random (seeded by `random_state`, independent of the order of the join output)

    Parameters
    ----------
    sdata : SpatialData
        SpatialData object with the transcripts (`points`), the cell boundaries (`shapes`) and the
        cell x gene table (`tables`).
    tables_key : str, default='table'
        Key of the cell x gene table in `sdata.tables`.
    region_key : str
        Key in `sdata.shapes` specifying which regions to use (e.g., `'nucleus_boundaries'`,
        `'cell_centers'`, `'cell_borders'`). Must contain a `geometry` column with polygons.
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
    tables_gene_key : str or None, default=None
        Column in `sdata.tables[tables_key].var` with the gene names. If None, `var_names` are used.
    genes : str, list[str] or None, default=None
        String or list of strings indicating the feature/gene(s) to calculate the mean transcript coordinates on.
        If None, all genes are used.
    cell_type_key : str
        Column in `sdata.tables[tables_key].obs` with cell-type labels.
    cell_type_query : str, list[str] or None, default=None
        If provided, compute the metric only for cells whose `cell_type_key` matches these label(s).
    predicate : str, default='intersects'
        Spatial predicate passed to `geopandas.sjoin`.
        Common options: 'intersects' (default), 'within', 'contains'.
        For points-in-polygons, 'within' is often appropriate; 'intersects' includes boundary hits.
    require_points_region_ID_match : bool, default=True
        If not None, keep only points where the joined region id equals the values in this
        points column. Typical use: require_region_id_equals='cell_id' when `region_key`
        contains per-cell regions indexed by cell id (centers/borders).
        Set to None for nuclei (region ids are nucleus ids, not cell ids).
    random_state : int, default=42
        Seed for choosing among multiple regions that contain the same point.

    Returns
    -------
    pts_joined : geopandas.GeoDataFrame
        Points with assigned region ids in column 'region_id' (and geometry).
        Points that do not intersect any region have NA in 'region_id' (because join is left).
    counts : pd.DataFrame
        Region x gene count matrix (rows = all regions from shapes index, columns = all genes).
    """
    transcripts = _get_filtered_points_df(
        sdata=sdata,
        tables_gene_key=tables_gene_key,
        genes=genes,
        cell_type_key=cell_type_key,
        cell_type_query=cell_type_query,
        tables_key=tables_key,
        tables_cell_id_key=tables_cell_id_key,
        points_key=points_key,
        points_cell_id_key=points_cell_id_key,
        points_gene_key=points_gene_key,
        points_background_id=points_background_id,
    )

    cols = [points_cell_id_key, points_gene_key, points_x_key, points_y_key]
    transcripts = transcripts[cols]

    # drop unused gene categories to keep count matrix compact
    if isinstance(transcripts[points_gene_key].dtype, pd.CategoricalDtype):
        transcripts[points_gene_key] = transcripts[points_gene_key].cat.remove_unused_categories()

    # ensure we have a clean, unique point index for deduplication after sjoin
    # Dask indices are often non-unique (each partition starts at 0) - after.compute() duplicate indices persist
    if isinstance(transcripts, pd.DataFrame):
        if transcripts.index.is_unique:
            transcripts = transcripts.reset_index(drop=False).rename(columns={"index": "point_id"})
        else:
            transcripts = transcripts.reset_index(drop=True)
            transcripts["point_id"] = np.arange(len(transcripts), dtype=np.int64)

    pts_gdf = gpd.GeoDataFrame(
        transcripts,
        geometry=gpd.points_from_xy(transcripts[points_x_key], transcripts[points_y_key]),
        crs=sdata.shapes[region_key].crs,  # assume same CRS
    )[["point_id", points_cell_id_key, points_gene_key, "geometry"]]

    # prepare shapes/regions
    region_gdf = sdata.shapes[region_key].copy()
    all_regions = region_gdf.index

    # normalize region id into a plain column for join output clarity
    region_gdf.index.name = "region_id"
    region_gdf.reset_index(inplace=True)
    region_gdf = region_gdf[["region_id", "geometry"]]

    # drop the spatialdata metadata (e.g. transformations) carried over from the points and shapes
    # these cause problems with geopandas 1.2.0+
    pts_gdf.attrs = {}
    region_gdf.attrs = {}

    pts_joined = gpd.sjoin(
        pts_gdf,
        region_gdf,
        how="left",
        predicate=predicate,
    ).drop(columns=["index_right"])

    # optionally restrict to points whose region id matches another point column. this has to happen
    # before the deduplication below: a point in the overlapping regions of two cells must be kept for
    # the cell it is assigned to, not dropped because the other region was picked
    if require_points_region_ID_match:
        pts_joined = pts_joined[pts_joined["region_id"] == pts_joined[points_cell_id_key]]

    # if a point intersects multiple polygons, keep one of them at random. the random priority of each
    # (point, region) pair is a seeded hash of its values, not a random draw per row, so the choice does
    # not depend on the order of the sjoin output (which can differ between CPUs and package versions)
    priority = pd.util.hash_pandas_object(
        pts_joined[["point_id", "region_id"]],
        index=False,
        hash_key=str(random_state).zfill(16)[-16:],
    ).to_numpy()
    pts_joined = (
        pts_joined.assign(_priority=priority)
        .sort_values(["point_id", "_priority"], kind="stable")
        .drop_duplicates(subset="point_id", keep="first")
        .drop(columns="_priority")
    )

    # aggregate into region x gene counts
    all_genes = _get_genes(
        adata=sdata.tables[tables_key],
        gene_key=tables_gene_key,
    )

    counts = (
        pts_joined[["region_id", points_gene_key]]
        .groupby(["region_id", points_gene_key], observed=True)
        .size()
        .unstack(fill_value=0)
        .reindex(index=all_regions, columns=all_genes, fill_value=0)
    )

    return pts_joined, counts


def _ensure_center_border_shapes_exists(
    sdata: sd.SpatialData,
    shapes_key: str = "cell_boundaries",
    border_fraction_of_radius: float = 0.2,
    buffer_fraction_of_radius: float = 0.1,
) -> None:
    """
    Ensure that `cell_centers` and `cell_borders` exist in `sdata.shapes`.

    If either layer is missing, both are recomputed from `shapes_key` using
    `_get_center_and_border_shapes` and stored in `sdata.shapes`.
    """
    params = {
        "shapes_key": shapes_key,
        "border_fraction_of_radius": border_fraction_of_radius,
        "buffer_fraction_of_radius": buffer_fraction_of_radius,
    }

    if "cell_centers" in sdata.shapes and "cell_borders" in sdata.shapes:
        # check whether existing shapes were computed with the same parameters
        old_params = sdata.shapes["cell_centers"].attrs.get("segtraq_center_border_params")
        if old_params == params:
            return

    center_gdf, border_gdf = _get_center_and_border_shapes(
        sdata=sdata,
        shapes_key=shapes_key,
        border_fraction_of_radius=border_fraction_of_radius,
        buffer_fraction_of_radius=buffer_fraction_of_radius,
    )

    cell_shape_transformation = sdata.shapes[shapes_key].attrs["transform"]

    sdata.shapes["cell_centers"] = sd.models.ShapesModel.parse(
        center_gdf,
        transformations=cell_shape_transformation,
    )
    sdata.shapes["cell_borders"] = sd.models.ShapesModel.parse(
        border_gdf,
        transformations=cell_shape_transformation,
    )

    sdata.shapes["cell_centers"].attrs["segtraq_center_border_params"] = params
    sdata.shapes["cell_borders"].attrs["segtraq_center_border_params"] = params


def _get_center_border_counts(
    sdata: sd.SpatialData,
    tables_key: str = "table",
    tables_cell_id_key: str = "cell_id",
    shapes_key: str = "cell_boundaries",
    points_key: str = "transcripts",
    points_gene_key: str = "feature_name",
    points_x_key: str = "x",
    points_y_key: str = "y",
    points_cell_id_key: str = "cell_id",
    points_background_id: str = "UNASSIGNED",
    tables_gene_key: str | None = None,
    border_fraction_of_radius: float = 0.2,
    buffer_fraction_of_radius: float = 0.1,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return gene-count matrices for non-overlapping cell centers and borders."""
    _ensure_center_border_shapes_exists(
        sdata=sdata,
        shapes_key=shapes_key,
        border_fraction_of_radius=border_fraction_of_radius,
        buffer_fraction_of_radius=buffer_fraction_of_radius,
    )

    tx_assigned_to_center, expr_center = _join_points_regions(
        sdata=sdata,
        region_key="cell_centers",
        tables_key=tables_key,
        tables_cell_id_key=tables_cell_id_key,
        points_key=points_key,
        points_gene_key=points_gene_key,
        points_x_key=points_x_key,
        points_y_key=points_y_key,
        points_cell_id_key=points_cell_id_key,
        points_background_id=points_background_id,
        tables_gene_key=tables_gene_key,
        predicate="within",
    )

    tx_assigned_to_border, expr_border = _join_points_regions(
        sdata=sdata,
        region_key="cell_borders",
        tables_key=tables_key,
        tables_cell_id_key=tables_cell_id_key,
        points_key=points_key,
        points_gene_key=points_gene_key,
        points_x_key=points_x_key,
        points_y_key=points_y_key,
        points_cell_id_key=points_cell_id_key,
        points_background_id=points_background_id,
        tables_gene_key=tables_gene_key,
        predicate="within",
    )

    # Center and border are constructed to be disjoint; flag any unexpected double counts.
    center_transcripts = pd.Index(tx_assigned_to_center["point_id"])
    border_transcripts = pd.Index(tx_assigned_to_border["point_id"])
    intersecting_transcripts = center_transcripts.intersection(border_transcripts)
    if len(intersecting_transcripts) > 0:
        warnings.warn(
            f"{len(intersecting_transcripts)} transcripts were counted in both center and border regions. "
            f"Please report this issue to the SegTraQ developers.",
            UserWarning,
            stacklevel=2,
        )

    return expr_center, expr_border


# Absolute tolerance for treating a null statistic as tied with the observed one.
# Mathematically identical statistics can differ by a few ULPs depending on array
# shape, memory alignment and the CPU's SIMD code path, which would otherwise make
# permutation p-values flip by one count between runs or machines.
_PERMUTATION_TIE_ATOL = 1e-10


def _permutation_p_value(null: np.ndarray, observed: float, *, tail: str) -> float:
    """Permutation p-value with ties (within floating-point noise) counted as extreme.

    Parameters
    ----------
    null : np.ndarray
        Finite null statistics.
    observed : float
        Observed statistic.
    tail : {'lower', 'upper'}
        'lower' counts null values <= observed, 'upper' counts null values >= observed.
    """
    null = np.asarray(null, dtype=float)
    if tail == "lower":
        n_extreme = np.count_nonzero(null <= observed + _PERMUTATION_TIE_ATOL)
    elif tail == "upper":
        n_extreme = np.count_nonzero(null >= observed - _PERMUTATION_TIE_ATOL)
    else:
        raise ValueError("`tail` must be 'lower' or 'upper'.")
    return (1 + n_extreme) / (len(null) + 1)


def _cosine_similarity_rows(
    x_a: np.ndarray,
    x_b: np.ndarray,
    *,
    scale: float,
    n_features_total: int,
) -> np.ndarray:
    """Compute the Pearson correlation of log1p(scale * x / total) profiles row-wise.

    `x_a` and `x_b` contain only genes with non-zero pooled counts. The contribution
    of genes that are zero in both profiles is included analytically so the result is
    identical to transforming and comparing the complete feature vectors.
    """
    x_a = np.asarray(x_a, dtype=float)
    x_b = np.asarray(x_b, dtype=float)

    total_a = x_a.sum(axis=1, keepdims=True)
    total_b = x_b.sum(axis=1, keepdims=True)

    log_a = np.log1p(scale * x_a / total_a)
    log_b = np.log1p(scale * x_b / total_b)

    # Center across the complete feature panel, including common zeros, so that the cosine
    # similarity of the centered vectors equals the Pearson correlation.
    mean_a = log_a.sum(axis=1, keepdims=True) / n_features_total
    mean_b = log_b.sum(axis=1, keepdims=True) / n_features_total

    centered_a = log_a - mean_a
    centered_b = log_b - mean_b

    n_common_zero = n_features_total - x_a.shape[1]

    dot = np.sum(centered_a * centered_b, axis=1)
    norm_a_sq = np.sum(centered_a**2, axis=1)
    norm_b_sq = np.sum(centered_b**2, axis=1)

    if n_common_zero:
        mean_a = mean_a[:, 0]
        mean_b = mean_b[:, 0]
        dot += n_common_zero * mean_a * mean_b
        norm_a_sq += n_common_zero * mean_a**2
        norm_b_sq += n_common_zero * mean_b**2

    denom = np.sqrt(norm_a_sq * norm_b_sq)
    return np.divide(
        dot,
        denom,
        out=np.full_like(dot, np.nan, dtype=float),
        where=denom > 0,
    )


def _two_profile_similarity_metrics(
    x_a: np.ndarray,
    x_b: np.ndarray,
    *,
    x_overlap: np.ndarray | None = None,
    n_permutations: int = 200,
    min_transcripts: int = 10,
    min_genes: int = 5,
    scale: float = 1e4,
    rng: np.random.Generator | None = None,
) -> dict:
    """Compute the permutation-corrected Pearson correlation of log-normalized profiles.

    For disjoint profiles (`x_overlap=None`), the null randomly repartitions the
    pooled transcripts between the two profiles while preserving their observed
    transcript totals.

    If `x_overlap` is provided, it represents transcripts shared by both profiles.
    The null preserves the observed numbers of shared, A-only, and B-only
    transcripts while randomly reallocating gene identities across their union.

    The reported similarity is the observed cosine similarity minus the mean
    cosine similarity under the corresponding null. The lower-tail permutation
    p-value tests whether the observed profiles are less similar than expected.
    """
    if n_permutations < 100:
        raise ValueError("`n_permutations` must be >= 100.")

    x_a = np.rint(np.asarray(x_a)).astype(int)
    x_b = np.rint(np.asarray(x_b)).astype(int)

    if x_overlap is not None:
        x_overlap = np.rint(np.asarray(x_overlap)).astype(int)

    # Use expressed genes only for QC. Permutations are also restricted to these
    # active genes for speed, while common-zero genes are retained analytically in
    # the correlation calculation below.
    mask = (x_a + x_b) > 0

    n_a = int(x_a.sum())
    n_b = int(x_b.sum())
    k = int(mask.sum())

    empty = {
        "similarity": np.nan,
        "similarity_p_value": np.nan,
    }

    if k < min_genes or n_a < min_transcripts or n_b < min_transcripts:
        return empty

    n_features_total = len(x_a)
    x_a = x_a[mask]
    x_b = x_b[mask]

    if x_overlap is not None:
        x_overlap = x_overlap[mask]

    similarity_observed = _cosine_similarity_rows(
        x_a[None, :],
        x_b[None, :],
        scale=scale,
        n_features_total=n_features_total,
    )[0]

    if not np.isfinite(similarity_observed):
        return empty

    if rng is None:
        rng = np.random.default_rng()

    if x_overlap is None:
        # Disjoint profiles: repartition pooled transcripts. Generate all draws at
        # once to avoid Python overhead across permutations.
        pooled = x_a + x_b
        x_a_null = rng.multivariate_hypergeometric(pooled, n_a, size=n_permutations, method="count")
        x_b_null = pooled[None, :] - x_a_null

    else:
        # Overlapping profiles:
        # x_a = A-only + overlap
        # x_b = B-only + overlap
        x_a_only = x_a - x_overlap
        x_b_only = x_b - x_overlap

        n_overlap = int(x_overlap.sum())
        n_a_only = int(x_a_only.sum())

        pooled = x_a_only + x_overlap + x_b_only

        # The overlap draws can be generated as a batch. The second draw is
        # conditional on the remaining counts of each permutation and therefore
        # still needs to be sampled once per permutation.
        overlap_null = rng.multivariate_hypergeometric(pooled, n_overlap, size=n_permutations, method="count")
        remaining = pooled[None, :] - overlap_null

        x_a_only_null = np.empty_like(remaining)
        for i in range(n_permutations):
            x_a_only_null[i] = rng.multivariate_hypergeometric(remaining[i], n_a_only, method="count")

        x_b_only_null = remaining - x_a_only_null
        x_a_null = x_a_only_null + overlap_null
        x_b_null = x_b_only_null + overlap_null

    # Transform and compare all null profiles in one vectorized operation.
    similarity_null = _cosine_similarity_rows(
        x_a_null,
        x_b_null,
        scale=scale,
        n_features_total=n_features_total,
    )

    valid = np.isfinite(similarity_null)

    if not valid.any():
        return empty

    similarity_null = similarity_null[valid]

    similarity_residual = similarity_observed - similarity_null.mean()

    similarity_p_value = _permutation_p_value(similarity_null, similarity_observed, tail="lower")

    return {
        "similarity": float(similarity_residual),
        "similarity_p_value": float(similarity_p_value),
    }


def _get_neighborhood_counts(
    sdata: sd.SpatialData,
    tables_key: str = "table",
    tables_cell_id_key: str = "cell_id",
    shapes_key: str = "cell_boundaries",
    points_key: str = "transcripts",
    points_gene_key: str = "feature_name",
    points_cell_id_key: str = "cell_id",
    points_background_id: str = "UNASSIGNED",
    neighborhood_radius_factor: float = 1.0,
    tables_gene_key: str | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """Compute neighborhood transcript count vectors for each focal cell.

    Neighbors are cells within `neighborhood_radius_factor` times the median
    equivalent cell radius from the focal cell boundary. Neighborhood counts
    are obtained by summing the count vectors of those neighboring cells.

    Returns
    -------
    pd.DataFrame
        Cell x gene count matrix for neighborhood transcripts.
    pd.Series
        Number of neighbors for each focal cell.
    """
    pts = _get_filtered_points_df(
        sdata=sdata,
        genes=None,
        tables_gene_key=tables_gene_key,
        cell_type_key=None,
        cell_type_query=None,
        tables_key=tables_key,
        tables_cell_id_key=tables_cell_id_key,
        points_key=points_key,
        points_cell_id_key=points_cell_id_key,
        points_gene_key=points_gene_key,
        points_background_id=points_background_id,
    )

    all_cells = pd.Index(sdata.tables[tables_key].obs[tables_cell_id_key])
    all_genes = _get_genes(
        adata=sdata.tables[tables_key],
        gene_key=tables_gene_key,
    )

    # base cell-level expression used to aggregate neighborhoods
    counts_cells = (
        pts[[points_cell_id_key, points_gene_key]]
        .groupby([points_cell_id_key, points_gene_key], observed=True)
        .size()
        .unstack(fill_value=0)
        .reindex(index=all_cells, columns=all_genes, fill_value=0)
    )

    neighbor_map = _find_neighbors_by_distance(
        sdata=sdata,
        tables_key=tables_key,
        tables_cell_id_key=tables_cell_id_key,
        shapes_key=shapes_key,
        radius_factor=neighborhood_radius_factor,
    )

    # build a sparse focal-by-neighbor adjacency matrix and get every cell's
    # neighborhood sum in one sparse-dense matrix multiply against `counts_cells`
    id_to_pos = {cid: pos for pos, cid in enumerate(all_cells)}

    n_neighbors_raw = {}
    focal_pos_list = []
    neighbor_pos_list = []
    for focal_id, nbrs in neighbor_map.items():
        n_neighbors_raw[focal_id] = len(nbrs)
        f_pos = id_to_pos.get(focal_id)
        if f_pos is None or not nbrs:
            continue
        for nbr in nbrs:
            n_pos = id_to_pos.get(nbr)  # mirrors the original's nbrs.isin(counts_cells.index) filter
            if n_pos is not None:
                focal_pos_list.append(f_pos)
                neighbor_pos_list.append(n_pos)

    n_neighbors = pd.Series(n_neighbors_raw, dtype=np.int64, name="n_neighbors").reindex(all_cells, fill_value=0)

    if focal_pos_list:
        n = len(all_cells)
        adjacency = coo_matrix(
            (np.ones(len(focal_pos_list), dtype=np.float64), (focal_pos_list, neighbor_pos_list)),
            shape=(n, n),
        ).tocsr()
        summed = adjacency @ counts_cells.to_numpy(dtype=np.float64)
        expr_neighborhood = pd.DataFrame(
            np.rint(summed).astype(np.int64),
            index=all_cells,
            columns=all_genes,
        )
    else:
        expr_neighborhood = pd.DataFrame(0, index=all_cells, columns=all_genes, dtype=np.int64)

    return expr_neighborhood, n_neighbors


def _find_neighbors_by_distance(
    sdata: sd.SpatialData,
    tables_key: str = "table",
    tables_cell_id_key: str = "cell_id",
    shapes_key: str = "cell_boundaries",
    radius_factor: float = 1.0,
) -> dict:
    """
    Find neighboring cells based on minimum polygon-to-polygon distance.

    A cell `j` is considered a neighbor of focal cell `i` if the minimum
    Euclidean distance between their geometries is less than or equal to:

        radius_factor * median equivalent radius across cells

    where equivalent radius is computed from the area of a cell.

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
    radius_factor : float, default=1.0
        Distance threshold expressed as a multiple of the median equivalent
        cell radius.

    Returns
    -------
    dict
        Mapping from focal cell id to a list of neighboring cell ids.
    """
    if radius_factor < 0:
        raise ValueError("`radius_factor` must be >= 0.")

    cells_gdf = sdata.shapes[shapes_key].copy()
    ad = sdata.tables[tables_key]

    cell_ids = pd.Index(ad.obs[tables_cell_id_key]).unique()
    cell_ids = cell_ids[cell_ids.isin(cells_gdf.index)]
    cells_gdf = cells_gdf.loc[cell_ids]

    areas = cells_gdf.geometry.area.clip(lower=1e-6)
    radii = np.sqrt(areas / np.pi)
    # Use one global distance threshold so neighborhood definitions are comparable across cells.
    max_dist = float(np.median(radii)) * radius_factor

    index_arr = cells_gdf.index.to_numpy()
    neighbors = {cid: [] for cid in index_arr}

    geoms = cells_gdf.geometry.to_numpy()
    valid = shapely.is_valid(geoms) & ~shapely.is_empty(geoms)
    valid_pos = np.flatnonzero(valid)

    if len(valid_pos) == 0:
        return neighbors

    sindex = cells_gdf.sindex
    bounds = cells_gdf.geometry.bounds.to_numpy()  # columns: minx, miny, maxx, maxy
    boxes = shapely.box(
        bounds[valid_pos, 0] - max_dist,
        bounds[valid_pos, 1] - max_dist,
        bounds[valid_pos, 2] + max_dist,
        bounds[valid_pos, 3] + max_dist,
    )

    query_pos, cand_pos = sindex.query(boxes, predicate=None)
    focal_pos = valid_pos[query_pos]

    # drop self-matches and candidates with invalid/empty geometry (same
    # checks the original applied per-candidate inside the loop)
    keep = (focal_pos != cand_pos) & valid[cand_pos]
    focal_pos, cand_pos = focal_pos[keep], cand_pos[keep]

    d = shapely.distance(geoms[focal_pos], geoms[cand_pos])
    within = d <= max_dist
    focal_pos, cand_pos = focal_pos[within], cand_pos[within]

    for f_pos, c_pos in zip(focal_pos.tolist(), cand_pos.tolist(), strict=True):
        neighbors[index_arr[f_pos]].append(index_arr[c_pos])

    return neighbors


def _normalize_to_proportions(
    x: np.ndarray,
    pseudocount: float = 0.0,
) -> np.ndarray:
    """
    Normalize a 1D nonnegative count vector to proportions.

    Parameters
    ----------
    x : np.ndarray
        One-dimensional nonnegative count vector.
    pseudocount : float, default=0.0
        Value added to all entries before normalization.

    Returns
    -------
    np.ndarray
        Proportion vector with the same shape as `x`.
    """
    x = np.asarray(x, dtype=float).ravel()

    if np.any(x < 0):
        raise ValueError("Counts must be nonnegative.")
    if pseudocount < 0:
        raise ValueError("`pseudocount` must be >= 0.")

    x = x + pseudocount
    total = x.sum()

    if total <= 0:
        return np.zeros_like(x, dtype=float)

    return x / total


def _estimate_mixture_alpha_least_squares(
    p_border: np.ndarray,
    p_center: np.ndarray,
    p_neighborhood: np.ndarray,
) -> float:
    """
    Estimate the neighborhood mixture weight in proportion space.

    The model is:

        p_border ~ (1 - alpha) * p_center + alpha * p_neighborhood

    Alpha is estimated by least squares and clipped to [0, 1].

    Parameters
    ----------
    p_border : np.ndarray
        Border gene proportions.
    p_center : np.ndarray
        Center gene proportions.
    p_neighborhood : np.ndarray
        Neighborhood gene proportions.

    Returns
    -------
    float
        Estimated mixture weight in [0, 1].
    """
    d = p_neighborhood - p_center
    denom = float(np.dot(d, d))

    if np.isclose(denom, 0.0):
        return 0.0

    alpha = float(np.dot(p_border - p_center, d) / denom)
    return float(np.clip(alpha, 0.0, 1.0))


def _border_admixture_score_one_cell(
    x_center: np.ndarray,
    x_border: np.ndarray,
    x_neighborhood: np.ndarray,
    min_transcripts: int = 10,
    min_genes: int = 5,
    pseudocount: float = 0.5,
) -> float:
    """
    Compute the border admixture score for one cell.

    The border profile is modeled as a mixture of the center and neighborhood
    profiles in gene-proportion space:

        p_border ~ (1 - alpha) * p_center + alpha * p_neighborhood

    The returned score is the relative reduction in squared L2 error obtained
    by the fitted mixture compared with the center-only fit.

    Parameters
    ----------
    x_center, x_border, x_neighborhood : np.ndarray
        Gene count vectors for the center, border, and neighborhood regions.
    min_transcripts : int, default=10
        Minimum number of transcripts required in each region.
    min_genes : int, default=5
        Minimum number of genes present across the three regions combined.
    pseudocount : float, default=0.5
        Pseudocount used when converting counts to proportions.
        A value of 0.5 applies milder smoothing than 1, reducing bias in sparse
        or low-count data while stabilizing estimates.

    Returns
    -------
    float
        Border admixture score, or `np.nan` if the cell does not meet the
        minimum requirements or if the center-only error is zero.
    """
    x_center = np.rint(np.asarray(x_center)).astype(int)
    x_border = np.rint(np.asarray(x_border)).astype(int)
    x_neighborhood = np.rint(np.asarray(x_neighborhood)).astype(int)

    # restrict to genes observed in at least one region
    mask = (x_center + x_border + x_neighborhood) > 0
    x_center = x_center[mask]
    x_border = x_border[mask]
    x_neighborhood = x_neighborhood[mask]

    n_genes_used = int(mask.sum())
    n_center = int(x_center.sum())
    n_border = int(x_border.sum())
    n_neighborhood = int(x_neighborhood.sum())

    if (
        n_genes_used < min_genes
        or n_center < min_transcripts
        or n_border < min_transcripts
        or n_neighborhood < min_transcripts
    ):
        return np.nan

    p_center = _normalize_to_proportions(x_center, pseudocount=pseudocount)
    p_border = _normalize_to_proportions(x_border, pseudocount=pseudocount)
    p_neighborhood = _normalize_to_proportions(x_neighborhood, pseudocount=pseudocount)

    alpha_hat = _estimate_mixture_alpha_least_squares(
        p_border=p_border,
        p_center=p_center,
        p_neighborhood=p_neighborhood,
    )

    p_mix = (1.0 - alpha_hat) * p_center + alpha_hat * p_neighborhood

    err_center_only = float(np.sum((p_border - p_center) ** 2))
    err_mixture = float(np.sum((p_border - p_mix) ** 2))

    if np.isclose(err_center_only, 0.0):
        return np.nan

    return float((err_center_only - err_mixture) / err_center_only)


def _border_admixture_permutation_metrics(
    x_center: np.ndarray,
    x_border: np.ndarray,
    x_neighborhood: np.ndarray,
    *,
    n_permutations: int = 200,
    min_transcripts: int = 10,
    min_genes: int = 5,
    pseudocount: float = 0.5,
    rng: np.random.Generator | None = None,
) -> dict:
    """Return null-corrected admixture improvement and its permutation p-value."""
    if n_permutations <= 0:
        raise ValueError("`n_permutations` must be > 0.")
    if rng is None:
        rng = np.random.default_rng()

    x_center = np.rint(np.asarray(x_center)).astype(int)
    x_border = np.rint(np.asarray(x_border)).astype(int)
    x_neighborhood = np.rint(np.asarray(x_neighborhood)).astype(int)

    observed = _border_admixture_score_one_cell(
        x_center=x_center,
        x_border=x_border,
        x_neighborhood=x_neighborhood,
        min_transcripts=min_transcripts,
        min_genes=min_genes,
        pseudocount=pseudocount,
    )
    empty = {
        "border_admixture_score": np.nan,
        "border_admixture_p_value": np.nan,
    }
    if not np.isfinite(observed):
        return empty

    # The set of genes used by the score is fixed by the observed center, border,
    # and neighborhood profiles, so reuse it for all null permutations.
    mask = (x_center + x_border + x_neighborhood) > 0
    x_center = x_center[mask]
    x_border = x_border[mask]
    x_neighborhood = x_neighborhood[mask]

    pooled = x_center + x_border
    n_center = int(x_center.sum())

    # Sample all center-border reallocations at once to avoid Python overhead
    # across permutations. Genes present only in the neighborhood have zero pooled
    # counts and therefore do not need to be included in the hypergeometric draw.
    pooled_mask = pooled > 0
    center_null = np.zeros((n_permutations, len(pooled)), dtype=int)
    center_null[:, pooled_mask] = rng.multivariate_hypergeometric(
        pooled[pooled_mask], n_center, size=n_permutations, method="count"
    )
    border_null = pooled[None, :] - center_null

    # Vectorized version of _border_admixture_score_one_cell() for the null draws.
    k = len(pooled)
    p_center = (center_null + pseudocount) / (center_null.sum(axis=1, keepdims=True) + pseudocount * k)
    p_border = (border_null + pseudocount) / (border_null.sum(axis=1, keepdims=True) + pseudocount * k)
    p_neighborhood = (x_neighborhood + pseudocount) / (x_neighborhood.sum() + pseudocount * k)

    d = p_neighborhood[None, :] - p_center
    denom = np.sum(d * d, axis=1)
    numer = np.sum((p_border - p_center) * d, axis=1)
    alpha = np.divide(
        numer,
        denom,
        out=np.zeros_like(numer, dtype=float),
        where=~np.isclose(denom, 0.0),
    )
    alpha = np.clip(alpha, 0.0, 1.0)

    p_mix = p_center + alpha[:, None] * d
    err_center_only = np.sum((p_border - p_center) ** 2, axis=1)
    err_mixture = np.sum((p_border - p_mix) ** 2, axis=1)
    null_scores = np.divide(
        err_center_only - err_mixture,
        err_center_only,
        out=np.full(n_permutations, np.nan, dtype=float),
        where=~np.isclose(err_center_only, 0.0),
    )

    null_scores = null_scores[np.isfinite(null_scores)]
    if len(null_scores) == 0:
        return empty

    residual = observed - float(null_scores.mean())
    p_value = _permutation_p_value(null_scores, observed, tail="upper")
    return {
        "border_admixture_score": float(residual),
        "border_admixture_p_value": float(p_value),
    }
