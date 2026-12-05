from typing import Literal

import geopandas as gpd
import numpy as np
import pandas as pd
import spatialdata as sd

from .._settings import settings
from ..constants import DEFAULT_EXCLUDE_GENE_PREFIXES
from ..rs.region_similarity import match_nuclei_to_cells
from ..rs.utils import _get_filtered_points_df, _join_points_regions
from ..utils import (
    _exclude_genes_by_prefix,
    _get_genes,
    _has_current_nucleus_matching,
    _same_xy_transformations,
    merge_into_obs,
)
from .utils import _fisher_pearson_sample_skew, _get_cell_geometry_lookup


def percentage_transcripts_in_compartments(
    sdata: sd.SpatialData,
    genes: str | list[str] | None = None,
    exclude_gene_prefixes: str | list[str] | tuple[str, ...] | None = DEFAULT_EXCLUDE_GENE_PREFIXES,
    cell_type_key: str = "transferred_cell_type",
    cell_type_query: str | list[str] | None = None,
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
    select_by: Literal["iou", "nucleus_fraction"] = "nucleus_fraction",
    min_intersection_area: float = 0.0,
    n_jobs: int | None = None,
    parallel_backend: str = "threading",
    predicate: str = "intersects",
    inplace: bool = True,
) -> pd.DataFrame:
    """
    Compute the percentage of each cell's transcripts in its nucleus, its cytoplasm and outside it.

    The nucleus is the part of the cell that overlaps its matched nucleus, the cytoplasm the rest of
    the cell. Outside counts the transcripts assigned to the cell that lie outside its boundary.

    Parameters
    ----------
    sdata : SpatialData
        SpatialData object with the transcripts (`points`), the cell boundaries (`shapes`) and the
        cell x gene table (`tables`).
    genes : str, list[str] or None, default=None
        String or list of strings indicating the feature/gene(s) to calculate the mean transcript coordinates on.
        If None, all genes except those matching `exclude_gene_prefixes`
        are used.
    exclude_gene_prefixes : str, list of str, tuple of str, or None, default=('MT-', 'RPL', 'RPS')
        Gene prefixes excluded when `genes=None`. By default (``('MT-', 'RPL', 'RPS')``), mitochondrial
        and ribosomal genes are excluded. Has no effect when `genes` is
        explicitly specified. Set to None to use all genes.
    cell_type_key : str, default='transferred_cell_type'
        Column in `sdata.tables[tables_key].obs` with cell-type labels.
    cell_type_query : str, list[str] or None, default=None
        If provided, compute the metric only for cells whose `cell_type_key` matches these label(s).
    tables_key : str, default='table'
        Key of the cell x gene table in `sdata.tables`.
    tables_cell_id_key : str, default='cell_id'
        Column in `sdata.tables[tables_key].obs` with the cell IDs.
    tables_gene_key : str or None, default=None
        Column in `sdata.tables[tables_key].var` with the gene names. If None, `var_names` are used.
    shapes_key : str, default='cell_boundaries'
        Key of the cell boundaries in `sdata.shapes`.
    nucleus_shapes_key : str or None, default='nucleus_boundaries'
        Key in `sdata.shapes` for nucleus boundary polygons (required if `centroid_region='nucleus'`).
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
    select_by : {'iou','nucleus_fraction'}, default='nucleus_fraction'
        Criterion to choose the best nucleus for each cell when `centroid_region='nucleus'`.
    min_intersection_area : float, default=0.0
        Minimum overlap area required to consider a nucleus a candidate for a cell.
    n_jobs : int or None, default=None
        Number of CPU cores used to match cells and nuclei (if needed). If None,
        `segtraq.settings.n_jobs` is used (default 1); -1 uses all cores.
    parallel_backend : str, default='threading'
        Backend used by joblib for parallelization.
    predicate : str, default='intersects'
        Geometric predicate used to assign transcripts to cell or nucleus polygons during
        spatial joins (e.g. 'covers' includes boundary points, 'intersects' is more permissive).
    inplace : bool, default=True
        If True, store the returned columns except `num_total_<feature>` in `sdata.tables[tables_key].obs`.

    Returns
    -------
    pd.DataFrame
        One row per cell with the numbers `num_total_<feature>`, `num_outside_cell_<feature>`,
        `num_in_nucleus_overlap_<feature>` and `num_in_cytoplasm_<feature>` and the percentages
        `perc_outside_cell_<feature>`, `perc_nucleus_<feature>` and `perc_cytoplasm_<feature>`,
        where `<feature>` is `all_genes`, the gene name, or `<k>_genes` (see `genes`).
        If `inplace=True`, the columns except `num_total_<feature>` are also stored in
        `sdata.tables[tables_key].obs`, together with the nucleus match (`nucleus_id`, `iou`,
        `nucleus_fraction`, `num_nuclei`) if it is computed.

    Notes
    -----
    - Nuclei are matched to cells with :func:`segtraq.rs.match_nuclei_to_cells`.
    - A transcript is inside its cell only if it lies in the boundary of the cell it is assigned to.
    - If no nucleus is matched to a cell, all its transcripts inside the cell count as cytoplasm.
    """
    if n_jobs is None:
        n_jobs = settings.n_jobs

    # transformations alignment check
    T_transcripts = sdata.points[points_key].attrs["transform"]
    T_shapes = sdata.shapes[shapes_key].attrs["transform"]

    assert _same_xy_transformations(T_transcripts, T_shapes), (
        "Cell shapes and transcripts are not aligned. Please ensure they share the same transformation."
    )
    T_nuclei = sdata.shapes[nucleus_shapes_key].attrs["transform"]
    assert _same_xy_transformations(T_transcripts, T_nuclei), (
        "Nucleus shapes and transcripts are not aligned. Please ensure they share the same transformation."
    )

    use_all_genes = genes is None

    if genes is None:
        genes = _exclude_genes_by_prefix(
            _get_genes(sdata.tables[tables_key], tables_gene_key),
            exclude_gene_prefixes,
        ).tolist()

    tbl = sdata.tables[tables_key]

    # spatial join points -> cells, keeping ALL points for denominators
    pts_cells, _ = _join_points_regions(
        sdata=sdata,
        region_key=shapes_key,
        tables_key=tables_key,
        tables_gene_key=tables_gene_key,
        tables_cell_id_key=tables_cell_id_key,
        points_key=points_key,
        points_gene_key=points_gene_key,
        points_cell_id_key=points_cell_id_key,
        points_background_id=points_background_id,
        points_x_key=points_x_key,
        points_y_key=points_y_key,
        genes=genes,
        cell_type_key=cell_type_key,
        cell_type_query=cell_type_query,
        predicate=predicate,
        require_points_region_ID_match=False,  # keep all points; define "inside assigned" afterwards
    )

    # inside the assigned cell polygon
    inside_cell = pts_cells["region_id"].notna() & (pts_cells["region_id"] == pts_cells[points_cell_id_key])

    # denominator: transcripts assigned to each cell (regardless of where they landed spatially)
    total = pts_cells.groupby(points_cell_id_key, observed=True).size().rename("num_total")

    # inside counts
    n_in_cell = pts_cells.loc[inside_cell].groupby(points_cell_id_key, observed=True).size().rename("num_in_cell")

    # ensure we have cell -> best nucleus id mapping
    if _has_current_nucleus_matching(tbl, nucleus_shapes_key, select_by, min_intersection_area):
        cell_to_nuc = tbl.obs[[tables_cell_id_key, "nucleus_id"]].copy()
    else:
        # computed matching; stored in obs only with inplace=True
        cell_to_nuc = match_nuclei_to_cells(
            sdata=sdata,
            tables_key=tables_key,
            tables_cell_id_key=tables_cell_id_key,
            shapes_key=shapes_key,
            nucleus_shapes_key=nucleus_shapes_key,
            select_by=select_by,
            min_intersection_area=min_intersection_area,
            n_jobs=n_jobs,
            parallel_backend=parallel_backend,
            inplace=inplace,
        ).rename(columns={sdata.shapes[shapes_key].index.name: tables_cell_id_key})[[tables_cell_id_key, "nucleus_id"]]
        cell_to_nuc = cell_to_nuc[cell_to_nuc[tables_cell_id_key].isin(tbl.obs[tables_cell_id_key])]

    # refetching the table after a possible in-place modification
    tbl = sdata.tables[tables_key]

    # map each cell_id to its best nucleus id
    cell_to_nuc = cell_to_nuc.dropna(subset=["nucleus_id"])

    # spatial join points -> nuclei (we need per-point nucleus id)
    pts_nuc, _ = _join_points_regions(
        sdata=sdata,
        region_key=nucleus_shapes_key,
        tables_key=tables_key,
        tables_cell_id_key=tables_cell_id_key,
        points_key=points_key,
        points_gene_key=points_gene_key,
        points_cell_id_key=points_cell_id_key,
        points_background_id=points_background_id,
        points_x_key=points_x_key,
        points_y_key=points_y_key,
        genes=genes,
        cell_type_key=cell_type_key,
        cell_type_query=cell_type_query,
        predicate=predicate,
        require_points_region_ID_match=False,  # nucleus ids != cell ids
    )
    # pts_nuc has column "region_id" meaning nucleus id

    # combine per-point cell-join + nucleus-join on point_id
    # both join outputs contain point_id (from _join_points_regions)
    pts = (
        pts_cells[["point_id", points_cell_id_key, "region_id"]].rename(columns={"region_id": "cell_region_id"}).copy()
    )

    # Add the nucleus polygon id that the point fell into (region_id -> nuc_region_id)
    pts = pts.merge(
        pts_nuc[["point_id", "region_id"]].rename(columns={"region_id": "nuc_region_id"}),
        on="point_id",
        how="left",
    )

    # annotate best nucleus id per point (based on its assigned cell)
    pts = pts.merge(
        cell_to_nuc.rename(columns={tables_cell_id_key: points_cell_id_key}).reset_index(drop=True),
        on=points_cell_id_key,
        how="left",
    )

    # nuclear overlap: point must be inside its assigned cell AND inside the matched nucleus
    in_nucleus_overlap = inside_cell & pts["nuc_region_id"].notna() & (pts["nuc_region_id"] == pts["nucleus_id"])

    n_in_nucleus = (
        pts.loc[in_nucleus_overlap].groupby(points_cell_id_key, observed=True).size().rename("num_in_nucleus_overlap")
    )

    # cytoplasm: inside cell but not in nucleus overlap
    in_cytoplasm = inside_cell & (~in_nucleus_overlap)
    n_in_cyto = pts.loc[in_cytoplasm].groupby(points_cell_id_key, observed=True).size().rename("num_in_cytoplasm")

    # outside cell: assigned to cell but not inside assigned cell polygon
    n_outside = total.sub(n_in_cell, fill_value=0).rename("num_outside_cell")  # no transcripts inside: all outside

    # assemble output
    out = pd.concat([total, n_in_cell, n_outside, n_in_nucleus, n_in_cyto], axis=1).fillna(0)
    for c in ["num_total", "num_in_cell", "num_outside_cell", "num_in_nucleus_overlap", "num_in_cytoplasm"]:
        out[c] = out[c].astype(int)

    out["perc_outside_cell"] = np.where(
        out["num_total"] > 0, 100.0 * out["num_outside_cell"] / out["num_total"], np.nan
    )
    out["perc_nucleus"] = np.where(
        out["num_total"] > 0, 100.0 * out["num_in_nucleus_overlap"] / out["num_total"], np.nan
    )
    out["perc_cytoplasm"] = np.where(out["num_total"] > 0, 100.0 * out["num_in_cytoplasm"] / out["num_total"], np.nan)

    # generate column names
    if use_all_genes:
        feature = "all_genes"
    elif isinstance(genes, str):
        feature = genes
    else:
        feature = genes[0] if len(genes) == 1 else f"{len(genes)}_genes"

    out = out[
        [
            "num_total",
            "num_outside_cell",
            "num_in_nucleus_overlap",
            "num_in_cytoplasm",
            "perc_outside_cell",
            "perc_nucleus",
            "perc_cytoplasm",
        ]
    ]

    # writing the cell ID (currently index) into its own column
    out[points_cell_id_key] = out.index.values
    out = out.rename(
        columns={
            "num_total": f"num_total_{feature}",
            "num_outside_cell": f"num_outside_cell_{feature}",
            "num_in_nucleus_overlap": f"num_in_nucleus_overlap_{feature}",
            "num_in_cytoplasm": f"num_in_cytoplasm_{feature}",
            "perc_outside_cell": f"perc_outside_cell_{feature}",
            "perc_nucleus": f"perc_nucleus_{feature}",
            "perc_cytoplasm": f"perc_cytoplasm_{feature}",
        }
    )

    if inplace:
        merge_into_obs(
            sdata=sdata,
            tables_key=tables_key,
            df_to_merge=out.drop(columns=f"num_total_{feature}"),
            tables_cell_id_key=tables_cell_id_key,
            df_cell_id_key=points_cell_id_key,
        )

    return out


def centroid_offset(
    sdata: sd.SpatialData,
    genes: str | list[str] | None = None,
    exclude_gene_prefixes: str | list[str] | tuple[str, ...] | None = DEFAULT_EXCLUDE_GENE_PREFIXES,
    cell_type_key: str = "transferred_cell_type",
    cell_type_query: str | list[str] | None = None,
    tables_key: str = "table",
    tables_cell_id_key: str = "cell_id",
    tables_area_key: str = "cell_area",
    tables_gene_key: str | None = None,
    points_gene_key: str = "feature_name",
    points_key: str = "transcripts",
    points_cell_id_key: str = "cell_id",
    points_background_id: str | int = "UNASSIGNED",
    points_x_key: str = "x",
    points_y_key: str = "y",
    shapes_key: str = "cell_boundaries",
    nucleus_shapes_key: str | None = "nucleus_boundaries",
    centroid_region: Literal["cell", "nucleus"] = "cell",
    restrict_to_within_boundary: bool = False,
    select_by: Literal["iou", "nucleus_fraction"] = "nucleus_fraction",
    min_intersection_area: float = 0.0,
    n_jobs: int | None = None,
    parallel_backend: str = "threading",
    inplace: bool = True,
) -> pd.DataFrame:
    """
    Compute the centroid offset: the distance between the mean position of a cell's transcripts and a centroid.

    The centroid is that of the cell or of its matched nucleus (`centroid_region`). Transcripts spread
    evenly around the centroid give a small offset, even if they lie far from it; a large offset
    means that the transcripts are concentrated in one part of the cell. The offset is divided by the
    square root of the cell area, so that cells of different sizes can be compared; only this
    normalized offset is stored in `obs`.

    Parameters
    ----------
    sdata : SpatialData
        SpatialData object with the transcripts (`points`), the cell boundaries (`shapes`) and the
        cell x gene table (`tables`).
    genes : str, list[str] or None, default=None
        String or list of strings indicating the feature/gene(s) to calculate the mean transcript coordinates on.
        If None, all genes except those matching `exclude_gene_prefixes`
        are used.
    exclude_gene_prefixes : str, list of str, tuple of str, or None, default=('MT-', 'RPL', 'RPS')
        Gene prefixes excluded. By default (``('MT-', 'RPL', 'RPS')``), mitochondrial
        and ribosomal genes are excluded.
    cell_type_key : str, default='transferred_cell_type'
        Column in `sdata.tables[tables_key].obs` with cell-type labels.
    cell_type_query : str, list[str] or None, default=None
        If provided, compute the metric only for cells whose `cell_type_key` matches these label(s).
    tables_key : str, default='table'
        Key of the cell x gene table in `sdata.tables`.
    tables_cell_id_key : str, default='cell_id'
        Column in `sdata.tables[tables_key].obs` with the cell IDs.
    tables_area_key : str, default='cell_area'
        Column in the table with cell area (used for normalization).
    tables_gene_key : str or None, default=None
        Column in `sdata.tables[tables_key].var` with the gene names. If None, `var_names` are used.
    points_gene_key : str, default='feature_name'
        Column in `sdata.points[points_key]` with the gene name of each transcript.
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
    shapes_key : str, default='cell_boundaries'
        Key of the cell boundaries in `sdata.shapes`.
    nucleus_shapes_key : str or None, default='nucleus_boundaries'
        Key in `sdata.shapes` for nucleus boundary polygons (required if `centroid_region='nucleus'`).
    centroid_region : {'cell','nucleus'}, default='cell'
        Which shape centroid to use as the reference for distances.
    restrict_to_within_boundary : bool, default=False
        If True, keep only transcripts that fall within the cell boundary.
        Uses `covers`, so points on the boundary are included.
    select_by : {'iou','nucleus_fraction'}, default='nucleus_fraction'
        Criterion to choose the best nucleus for each cell when `centroid_region='nucleus'`.
    min_intersection_area : float, default=0.0
        Minimum overlap area required to consider a nucleus a candidate for a cell.
    n_jobs : int or None, default=None
        Number of CPU cores used to match cells and nuclei (if needed). If None,
        `segtraq.settings.n_jobs` is used (default 1); -1 uses all cores.
    parallel_backend : str, default='threading'
        Backend used by joblib for parallelization.
    inplace : bool, default=True
        If True, store the normalized offset in `sdata.tables[tables_key].obs`.

    Returns
    -------
    pd.DataFrame
        If `inplace=False`, one row per cell with the mean transcript position, the centroid, the
        cell area, `centroid_offset_<centroid_region>_<feature>` and the normalized
        `centroid_offset_<centroid_region>_norm_<feature>`. If `inplace=True`, only the cell ID
        and the normalized offset, which is also stored in `sdata.tables[tables_key].obs`. `<feature>` is
        `all_genes`, the gene name, or `<k>_genes` (see `genes`).
    """
    if n_jobs is None:
        n_jobs = settings.n_jobs

    # validate inputs
    if centroid_region not in ("cell", "nucleus"):
        raise ValueError(f"centroid_region={centroid_region!r} not supported. Use 'cell' or 'nucleus'.")
    if centroid_region == "nucleus" and not nucleus_shapes_key:
        raise ValueError("centroid_region='nucleus' requires `nucleus_shapes_key` to be not None.")

    # transformations alignment check (only for the shapes actually used)
    T_transcripts = sdata.points[points_key].attrs["transform"]

    T_shapes = sdata.shapes[shapes_key].attrs["transform"]
    assert _same_xy_transformations(T_transcripts, T_shapes), (
        "Cell shapes and transcripts are not aligned. Please ensure they share the same transformation."
    )
    if centroid_region == "nucleus":
        T_shapes = sdata.shapes[nucleus_shapes_key].attrs["transform"]
        assert _same_xy_transformations(T_transcripts, T_shapes), (
            "Nucleus shapes and transcripts are not aligned. Please ensure they share the same transformation."
        )

    use_all_genes = genes is None

    if genes is None:
        genes = _exclude_genes_by_prefix(
            _get_genes(sdata.tables[tables_key], tables_gene_key),
            exclude_gene_prefixes,
        ).tolist()

    tbl = sdata.tables[tables_key]

    transcript_df = _get_filtered_points_df(
        sdata=sdata,
        genes=genes,
        cell_type_key=cell_type_key,
        cell_type_query=cell_type_query,
        tables_key=tables_key,
        tables_cell_id_key=tables_cell_id_key,
        tables_gene_key=tables_gene_key,
        points_key=points_key,
        points_cell_id_key=points_cell_id_key,
        points_gene_key=points_gene_key,
        points_background_id=points_background_id,
    )

    centroids, _ = _get_cell_geometry_lookup(
        sdata=sdata,
        region=centroid_region,
        shapes_key=shapes_key,
        nucleus_shapes_key=nucleus_shapes_key,
        tables_key=tables_key,
        tables_cell_id_key=tables_cell_id_key,
        points_x_key=points_x_key,
        points_y_key=points_y_key,
        select_by=select_by,
        min_intersection_area=min_intersection_area,
        n_jobs=n_jobs,
        parallel_backend=parallel_backend,
        inplace=inplace,
    )

    # optionally restrict transcripts to be inside cell
    if restrict_to_within_boundary:
        cell_boundary = sdata.shapes[shapes_key][["geometry"]]
        # join cell geometry onto each transcript by cell id
        tmp = transcript_df.merge(
            cell_boundary,
            left_on=points_cell_id_key,
            right_index=True,
            how="inner",
        )
        if not tmp.empty:
            pts_geom = gpd.points_from_xy(tmp[points_x_key], tmp[points_y_key])
            poly = gpd.GeoSeries(tmp["geometry"], index=tmp.index)
            pt = gpd.GeoSeries(pts_geom, index=tmp.index)
            within = poly.covers(pt)
            transcript_df = tmp.loc[within, transcript_df.columns]
        else:
            raise ValueError(
                "No transcripts remain after restrict_to_within_boundary=True. "
                "Consider disabling it or verifying shapes/transforms."
            )

    # mean transcript coordinate per cell
    cell_means = (
        transcript_df.groupby(points_cell_id_key, sort=False)[[points_x_key, points_y_key]]
        .mean()
        .reset_index(drop=False)
    )

    # merge centroids (some cells may lack transcripts; inner keeps only cells with both)
    df_total = centroids.merge(
        cell_means,
        left_index=True,
        right_on=points_cell_id_key,
        how="inner",
    )

    if use_all_genes:
        feature = "all_genes"
    elif isinstance(genes, str):
        feature = genes
    else:
        feature = genes[0] if len(genes) == 1 else f"{len(genes)}_genes"

    # euclidean distance (vectorized to reduce overhead)
    dxy = (
        df_total[[f"{points_x_key}_centroid", f"{points_y_key}_centroid"]].to_numpy()
        - df_total[[points_x_key, points_y_key]].to_numpy()
    )
    df_total[f"centroid_offset_{centroid_region}_{feature}"] = np.sqrt((dxy * dxy).sum(axis=1))

    # add cell area + normalize
    area_df = tbl.obs[[tables_cell_id_key, tables_area_key]].reset_index(drop=True)
    df_total = df_total.merge(area_df, left_on=points_cell_id_key, right_on=tables_cell_id_key, how="left")

    df_total[f"centroid_offset_{centroid_region}_norm_{feature}"] = df_total[
        f"centroid_offset_{centroid_region}_{feature}"
    ] / np.sqrt(df_total[tables_area_key])  # length scale
    df_total = df_total.reset_index(drop=True)

    if inplace:
        out = df_total[[tables_cell_id_key, f"centroid_offset_{centroid_region}_norm_{feature}"]].copy()
        merge_into_obs(
            sdata=sdata,
            tables_key=tables_key,
            df_to_merge=out,
            tables_cell_id_key=tables_cell_id_key,
            df_cell_id_key=tables_cell_id_key,
        )
        return out

    return df_total


def distance_to_membrane(
    sdata: sd.SpatialData,
    genes: str | list[str] | None = None,
    exclude_gene_prefixes: str | list[str] | tuple[str, ...] | None = DEFAULT_EXCLUDE_GENE_PREFIXES,
    cell_type_key: str = "transferred_cell_type",
    cell_type_query: str | list[str] | None = None,
    tables_key: str = "table",
    tables_cell_id_key: str = "cell_id",
    tables_area_key: str = "cell_area",
    tables_gene_key: str | None = None,
    points_gene_key: str = "feature_name",
    points_key: str = "transcripts",
    points_cell_id_key: str = "cell_id",
    points_background_id: str | int = "UNASSIGNED",
    points_x_key: str = "x",
    points_y_key: str = "y",
    shapes_key: str = "cell_boundaries",
    nucleus_shapes_key: str | None = "nucleus_boundaries",
    membrane_region: Literal["cell", "nucleus"] = "cell",
    restrict_to_within_boundary: bool = False,
    select_by: Literal["iou", "nucleus_fraction"] = "nucleus_fraction",
    min_intersection_area: float = 0.0,
    n_jobs: int | None = None,
    parallel_backend: str = "threading",
    signed: bool = True,
    inplace: bool = True,
) -> pd.DataFrame:
    """
    Compute the mean distance of each cell's transcripts to a boundary.

    The boundary is that of the cell or of its matched nucleus (`membrane_region`). With
    `signed=True`, distances are positive inside and negative outside the boundary. The mean
    distance is divided by the square root of the cell area, so that cells of different sizes can be
    compared; only this normalized distance is stored in `obs`.

    Parameters
    ----------
    sdata : SpatialData
        SpatialData object with the transcripts (`points`), the cell boundaries (`shapes`) and the
        cell x gene table (`tables`).
    genes : str, list[str] or None, default=None
        String or list of strings indicating the feature/gene(s) to calculate the mean transcript distances on.
        If None, all genes except those matching `exclude_gene_prefixes`
        are used.
    exclude_gene_prefixes : str, list of str, tuple of str, or None, default=('MT-', 'RPL', 'RPS')
        Gene prefixes excluded. By default (``('MT-', 'RPL', 'RPS')``), mitochondrial
        and ribosomal genes are excluded.
    cell_type_key : str, default='transferred_cell_type'
        Column in `sdata.tables[tables_key].obs` with cell-type labels.
    cell_type_query : str, list[str] or None, default=None
        If provided, compute the metric only for cells whose `cell_type_key` matches these label(s).
    tables_key : str, default='table'
        Key of the cell x gene table in `sdata.tables`.
    tables_cell_id_key : str, default='cell_id'
        Column in `sdata.tables[tables_key].obs` with the cell IDs.
    tables_area_key : str, default='cell_area'
        Column in the table with cell area (used for normalization).
    tables_gene_key : str or None, default=None
        Column in `sdata.tables[tables_key].var` with the gene names. If None, `var_names` are used.
    points_gene_key : str, default='feature_name'
        Column in `sdata.points[points_key]` with the gene name of each transcript.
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
    shapes_key : str, default='cell_boundaries'
        Key of the cell boundaries in `sdata.shapes`.
    nucleus_shapes_key : str or None, default='nucleus_boundaries'
        Key in `sdata.shapes` for nucleus boundary polygons (required if `membrane_region='nucleus'`).
    membrane_region : {'cell','nucleus'}, default='cell'
        Which boundary to use when computing distances.
    restrict_to_within_boundary : bool, default=False
        If True, keep only transcripts that fall within the cell boundary (uses `covers`,
        so boundary points are included).
    select_by : {'iou','nucleus_fraction'}, default='nucleus_fraction'
        Criterion to choose the best nucleus for each cell when `membrane_region='nucleus'`.
    min_intersection_area : float, default=0.0
        Minimum overlap area required to consider a nucleus a candidate for a cell.
    n_jobs : int or None, default=None
        Number of CPU cores used to match cells and nuclei (if needed). If None,
        `segtraq.settings.n_jobs` is used (default 1); -1 uses all cores.
    parallel_backend : str, default='threading'
        Backend used by joblib for parallelization.
    signed : bool, default=True
        If True, returns signed distances (positive if transcript is inside/on the polygon,
        negative if outside). If False, returns unsigned distances to the boundary.
    inplace : bool, default=True
        If True, store the normalized distance in `sdata.tables[tables_key].obs`.

    Returns
    -------
    pd.DataFrame
        If `inplace=False`, one row per cell with `distance_to_<membrane_region>_membrane_<feature>`,
        the cell area and the normalized `distance_to_<membrane_region>_membrane_norm_<feature>`. If
        `inplace=True`, only the cell ID and the normalized distance, which is also stored in
        `sdata.tables[tables_key].obs`. `<feature>` is `all_genes`, the gene name, or `<k>_genes` (see `genes`).
    """
    if n_jobs is None:
        n_jobs = settings.n_jobs

    # validate inputs
    if membrane_region not in ("cell", "nucleus"):
        raise ValueError(f"membrane_region={membrane_region!r} not supported. Use 'cell' or 'nucleus'.")
    if membrane_region == "nucleus" and not nucleus_shapes_key:
        raise ValueError("membrane_region='nucleus' requires `nucleus_shapes_key` to be not None.")

    # transformations alignment check (only for the shapes actually used)
    T_transcripts = sdata.points[points_key].attrs["transform"]

    T_shapes = sdata.shapes[shapes_key].attrs["transform"]
    assert _same_xy_transformations(T_transcripts, T_shapes), (
        "Cell shapes and transcripts are not aligned. Please ensure they share the same transformation."
    )
    if membrane_region == "nucleus":
        T_shapes = sdata.shapes[nucleus_shapes_key].attrs["transform"]
        assert _same_xy_transformations(T_transcripts, T_shapes), (
            "Nucleus shapes and transcripts are not aligned. Please ensure they share the same transformation."
        )

    use_all_genes = genes is None

    if genes is None:
        genes = _exclude_genes_by_prefix(
            _get_genes(sdata.tables[tables_key], tables_gene_key),
            exclude_gene_prefixes,
        ).tolist()

    tbl = sdata.tables[tables_key]

    # filter transcripts
    transcript_df = _get_filtered_points_df(
        sdata=sdata,
        genes=genes,
        cell_type_key=cell_type_key,
        cell_type_query=cell_type_query,
        tables_key=tables_key,
        tables_cell_id_key=tables_cell_id_key,
        tables_gene_key=tables_gene_key,
        points_key=points_key,
        points_cell_id_key=points_cell_id_key,
        points_gene_key=points_gene_key,
        points_background_id=points_background_id,
    )

    # get selected boundary geometry per cell (cell polygons or matched nucleus polygons)
    _, boundary_gdf = _get_cell_geometry_lookup(
        sdata=sdata,
        region=membrane_region,
        shapes_key=shapes_key,
        nucleus_shapes_key=nucleus_shapes_key,
        tables_key=tables_key,
        tables_cell_id_key=tables_cell_id_key,
        points_x_key=points_x_key,
        points_y_key=points_y_key,
        select_by=select_by,
        min_intersection_area=min_intersection_area,
        n_jobs=n_jobs,
        parallel_backend=parallel_backend,
        inplace=inplace,
    )

    boundary_gdf = boundary_gdf[["geometry"]].copy()

    # optionally restrict transcripts to be inside the CELL boundary (independent of membrane_region)
    if restrict_to_within_boundary:
        cell_boundary = sdata.shapes[shapes_key][["geometry"]].copy()
        cell_boundary = gpd.GeoDataFrame(cell_boundary, geometry="geometry").rename(
            columns={"geometry": "cell_geometry"}
        )

        tmp_cell = transcript_df.merge(
            cell_boundary,
            left_on=points_cell_id_key,
            right_index=True,
            how="inner",
        )
        if tmp_cell.empty:
            raise ValueError(
                "No transcripts remained after joining transcripts to cell boundaries. "
                "Check that points_cell_id_key matches the cell boundary index."
            )

        pt_cell = gpd.GeoSeries(
            gpd.points_from_xy(tmp_cell[points_x_key], tmp_cell[points_y_key]), index=tmp_cell.index
        )
        poly_cell = gpd.GeoSeries(tmp_cell["cell_geometry"], index=tmp_cell.index)
        within_cell = poly_cell.covers(pt_cell)

        tmp_cell = tmp_cell.loc[within_cell].copy()
        transcript_df = tmp_cell.loc[:, transcript_df.columns]
        pt_cell = pt_cell.loc[within_cell]  # keep aligned points

        if transcript_df.empty:
            raise ValueError(
                "No transcripts remain after restrict_to_within_boundary=True. "
                "Consider disabling it or verifying boundaries/transforms."
            )

    # Attach geometry to compute distances to membranes
    if membrane_region == "cell" and restrict_to_within_boundary:
        # reuse the already merged cell geometry (avoid extra merge)
        tmp = tmp_cell.rename(columns={"cell_geometry": "geometry"}).copy()
        pt = pt_cell  # reuse points, no recompute
    else:
        tmp = transcript_df.merge(boundary_gdf, left_on=points_cell_id_key, right_index=True, how="inner")
        pt = gpd.GeoSeries(gpd.points_from_xy(tmp[points_x_key], tmp[points_y_key]), index=tmp.index)

        if tmp.empty:
            raise ValueError(
                "No transcripts remained after joining transcripts to selected boundaries. "
                "Check that points_cell_id_key matches the boundary index."
            )

    poly = gpd.GeoSeries(tmp["geometry"], index=tmp.index)
    dist = pt.distance(poly.boundary)

    # signed distance if requested
    if signed:
        is_within = poly.covers(pt)  # includes boundary points
        dist = dist.where(is_within, -dist)

    # decide feature label
    if use_all_genes:
        feature = "all_genes"
    elif isinstance(genes, str):
        feature = genes
    else:
        feature = genes[0] if len(genes) == 1 else f"{len(genes)}_genes"

    tmp[f"distance_to_{membrane_region}_membrane_{feature}"] = np.asarray(dist)

    # aggregate per cell (mean)
    mean_df = (
        tmp.groupby(points_cell_id_key, sort=False)[[f"distance_to_{membrane_region}_membrane_{feature}"]]
        .mean()
        .reset_index()
    )

    # add cell area and normalize by cell length scale sqrt(cell_area), independent of membrane_region
    area_df = tbl.obs[[tables_cell_id_key, tables_area_key]].reset_index(drop=True)
    mean_df = mean_df.merge(area_df, left_on=points_cell_id_key, right_on=tables_cell_id_key, how="left")

    mean_df[f"distance_to_{membrane_region}_membrane_norm_{feature}"] = mean_df[
        f"distance_to_{membrane_region}_membrane_{feature}"
    ] / np.sqrt(mean_df[tables_area_key])

    mean_df = mean_df.reset_index(drop=True)

    if inplace:
        cols = [tables_cell_id_key, f"distance_to_{membrane_region}_membrane_norm_{feature}"]

        out = mean_df[cols].copy()

        merge_into_obs(
            sdata=sdata,
            tables_key=tables_key,
            df_to_merge=out,
            tables_cell_id_key=tables_cell_id_key,
            df_cell_id_key=tables_cell_id_key,
        )
        return out

    return mean_df


def membrane_distance_skewness(
    sdata: sd.SpatialData,
    genes: str | list[str] | None = None,
    exclude_gene_prefixes: str | list[str] | tuple[str, ...] | None = DEFAULT_EXCLUDE_GENE_PREFIXES,
    cell_type_key: str = "transferred_cell_type",
    cell_type_query: str | list[str] | None = None,
    tables_key: str = "table",
    tables_cell_id_key: str = "cell_id",
    tables_gene_key: str | None = None,
    points_gene_key: str = "feature_name",
    points_key: str = "transcripts",
    points_cell_id_key: str = "cell_id",
    points_background_id: str | int = "UNASSIGNED",
    points_x_key: str = "x",
    points_y_key: str = "y",
    shapes_key: str = "cell_boundaries",
    min_transcripts: int = 5,
    inplace: bool = True,
) -> pd.DataFrame:
    """
    Compute the skewness of the distances of each cell's transcripts to its boundary.

    Only transcripts inside the cell are used. Cells with fewer than `min_transcripts` transcripts
    get NaN.

    Parameters
    ----------
    sdata : SpatialData
        SpatialData object with the transcripts (`points`), the cell boundaries (`shapes`) and the
        cell x gene table (`tables`).
    genes : str, list[str] or None, default=None
        String or list of strings indicating the feature/gene(s) to calculate the mean transcript distances on.
        If None, all genes except those matching `exclude_gene_prefixes`
        are used.
    exclude_gene_prefixes : str, list of str, tuple of str, or None, default=('MT-', 'RPL', 'RPS')
        Gene prefixes excluded. By default (``('MT-', 'RPL', 'RPS')``), mitochondrial
        and ribosomal genes are excluded.
    cell_type_key : str, default='transferred_cell_type'
        Column in `sdata.tables[tables_key].obs` with cell-type labels.
    cell_type_query : str, list[str] or None, default=None
        If provided, compute the metric only for cells whose `cell_type_key` matches these label(s).
    tables_key : str, default='table'
        Key of the cell x gene table in `sdata.tables`.
    tables_cell_id_key : str, default='cell_id'
        Column in `sdata.tables[tables_key].obs` with the cell IDs.
    tables_gene_key : str or None, default=None
        Column in `sdata.tables[tables_key].var` with the gene names. If None, `var_names` are used.
    points_gene_key : str, default='feature_name'
        Column in `sdata.points[points_key]` with the gene name of each transcript.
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
    shapes_key : str, default='cell_boundaries'
        Key of the cell boundaries in `sdata.shapes`.
    min_transcripts : int, default=5
        Minimum number of transcripts required to compute a skewness.
    inplace : bool, default=True
        If True, store `skew_dist_to_cell_membrane_<feature>` in `sdata.tables[tables_key].obs`.

    Returns
    -------
    pd.DataFrame
        One row per cell with `points_cell_id_key` and `skew_dist_to_cell_membrane_<feature>`.
        `<feature>` is `all_genes`, the gene name, or `<k>_genes` (see `genes`).
        If `inplace=True`, the skewness is also stored in `sdata.tables[tables_key].obs`.

    Raises
    ------
    ValueError
        If no transcripts remain after filtering/joining/within-cell restriction.
    """
    use_all_genes = genes is None

    if genes is None:
        genes = _exclude_genes_by_prefix(
            _get_genes(sdata.tables[tables_key], tables_gene_key),
            exclude_gene_prefixes,
        ).tolist()

    # decide feature label for column naming
    if use_all_genes:
        feature = "all_genes"
    elif isinstance(genes, str):
        feature = genes
    else:
        feature = genes[0] if len(genes) == 1 else f"{len(genes)}_genes"

    # filter transcripts by cell type + genes + background
    transcript_df = _get_filtered_points_df(
        sdata=sdata,
        genes=genes,
        cell_type_key=cell_type_key,
        cell_type_query=cell_type_query,
        tables_key=tables_key,
        tables_cell_id_key=tables_cell_id_key,
        tables_gene_key=tables_gene_key,
        points_key=points_key,
        points_cell_id_key=points_cell_id_key,
        points_gene_key=points_gene_key,
        points_background_id=points_background_id,
    )

    # load cell boundary polygons
    cells_gdf = sdata.shapes[shapes_key]

    # keep only transcripts whose cell_id exists in shapes index
    transcript_df = transcript_df[transcript_df[points_cell_id_key].isin(cells_gdf.index)].copy()
    if transcript_df.empty:
        raise ValueError(
            "No transcripts remained after filtering to cells present in shapes. "
            "Check that sdata.shapes[shapes_key].index matches transcript cell IDs."
        )

    # join polygon geometry to each transcript
    tmp = transcript_df.join(cells_gdf.geometry.rename("cell_geometry"), on=points_cell_id_key, how="inner")
    if tmp.empty:
        raise ValueError(
            "Transcript-to-cell geometry join produced no rows. Check `points_cell_id_key` and shapes index."
        )

    # build transcript point geometries
    points = gpd.GeoSeries(
        gpd.points_from_xy(tmp[points_x_key].to_numpy(), tmp[points_y_key].to_numpy()),
        index=tmp.index,
    )
    polys = gpd.GeoSeries(tmp["cell_geometry"].to_numpy(), index=tmp.index)

    # restrict to inside/on boundary
    inside = polys.covers(points)
    tmp = tmp.loc[inside].copy()
    points = points.loc[inside]
    polys = polys.loc[inside]
    if tmp.empty:
        raise ValueError("No transcripts remain after restricting to transcripts geometrically within cells. ")

    # Distance to cell boundary (unsigned)
    dist = points.distance(polys.boundary)
    tmp[f"dist_to_cell_membrane_{feature}"] = dist.to_numpy()

    # Aggregate per cell
    grouped = tmp.groupby(points_cell_id_key, sort=False)[f"dist_to_cell_membrane_{feature}"]

    out = pd.DataFrame(
        {
            points_cell_id_key: grouped.mean().index,
            f"skew_dist_to_cell_membrane_{feature}": grouped.apply(
                lambda s: _fisher_pearson_sample_skew(s.to_numpy())
            ).values,
            f"n_transcripts_used_{feature}": grouped.size().values,
        }
    )

    # Mask low-count cells
    low = out[f"n_transcripts_used_{feature}"] < min_transcripts
    out.loc[low, [f"skew_dist_to_cell_membrane_{feature}"]] = np.nan
    out = out[[points_cell_id_key, f"skew_dist_to_cell_membrane_{feature}"]]

    # Merge into obs if requested
    if inplace:
        merge_into_obs(
            sdata=sdata,
            tables_key=tables_key,
            df_to_merge=out,
            tables_cell_id_key=tables_cell_id_key,
            df_cell_id_key=points_cell_id_key,
        )

    return out
