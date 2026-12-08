import warnings

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
import spatialdata as sd
import xarray as xr
from joblib import delayed
from rasterio.features import rasterize
from rasterio.transform import Affine

from .._settings import settings
from ..utils import _get_genes, _is_background, _Parallel, merge_into_obs, merge_into_uns, merge_into_var
from .utils import _safe_divide, count_polygons, shapes_to_pixel_grid


def num_cells(sdata: sd.SpatialData, tables_key: str = "table", inplace: bool = True) -> int:
    """
    Count the cells in the cell x gene table.

    Parameters
    ----------
    sdata : SpatialData
        SpatialData object with the transcripts (`points`), the cell boundaries (`shapes`) and the
        cell x gene table (`tables`).
    tables_key : str, default='table'
        Key of the cell x gene table in `sdata.tables`.
    inplace : bool, default=True
        If True, store the number in `sdata.tables[tables_key].uns['num_cells']`.

    Returns
    -------
    int
        Number of cells.
        If `inplace=True`, also stored in `sdata.tables[tables_key].uns['num_cells']`.
    """
    num_cells = len(sdata.tables[tables_key])
    if inplace:
        merge_into_uns(sdata, tables_key=tables_key, updates={"num_cells": num_cells})
    return num_cells


def num_transcripts(
    sdata: sd.SpatialData, points_key: str = "transcripts", tables_key: str = "table", inplace: bool = True
) -> int:
    """
    Count all transcripts, assigned and unassigned.

    Parameters
    ----------
    sdata : SpatialData
        SpatialData object with the transcripts (`points`), the cell boundaries (`shapes`) and the
        cell x gene table (`tables`).
    points_key : str, default='transcripts'
        Key of the transcripts in `sdata.points`.
    tables_key : str, default='table'
        Key of the cell x gene table in `sdata.tables`.
    inplace : bool, default=True
        If True, store the number in `sdata.tables[tables_key].uns['num_transcripts']`.

    Returns
    -------
    int
        Number of transcripts.
        If `inplace=True`, also stored in `sdata.tables[tables_key].uns['num_transcripts']`.
    """
    points = sdata.points[points_key]
    points = points.compute() if hasattr(points, "compute") else points
    num_transcripts = len(points)
    if inplace:
        merge_into_uns(sdata, tables_key=tables_key, updates={"num_transcripts": num_transcripts})

    return num_transcripts


def num_genes(
    sdata: sd.SpatialData,
    points_key: str = "transcripts",
    points_gene_key: str = "feature_name",
    tables_key: str = "table",
    tables_gene_key: str | None = None,
    inplace: bool = True,
) -> int:
    """
    Count the genes of the transcripts.

    A warning is raised if the cell x gene table contains a different number of genes, for example
    because control probes were removed from only one of them.

    Parameters
    ----------
    sdata : SpatialData
        SpatialData object with the transcripts (`points`), the cell boundaries (`shapes`) and the
        cell x gene table (`tables`).
    points_key : str, default='transcripts'
        Key of the transcripts in `sdata.points`.
    points_gene_key : str, default='feature_name'
        Column in `sdata.points[points_key]` with the gene name of each transcript.
    tables_key : str, default='table'
        Key of the cell x gene table in `sdata.tables`.
    tables_gene_key : str or None, default=None
        Column in `sdata.tables[tables_key].var` with the gene names. If None, `var_names` are used.
    inplace : bool, default=True
        If True, store the number in `sdata.tables[tables_key].uns['num_genes']`.

    Returns
    -------
    int
        Number of genes in the transcripts.
        If `inplace=True`, also stored in `sdata.tables[tables_key].uns['num_genes']`.
    """
    # === in the points ===
    # converting from np.int64 to int for consistency
    points = sdata.points[points_key]
    points = points.compute() if hasattr(points, "compute") else points
    num_genes_points = int(points[points_gene_key].nunique())

    # === in the tables ===
    genes_adata = _get_genes(sdata.tables[tables_key], tables_gene_key)
    num_genes_adata = len(genes_adata)

    # check for consistency between layers
    if num_genes_points != num_genes_adata:
        genes_not_in_points = set(genes_adata) - set(points[points_gene_key].unique())
        genes_not_in_adata = set(points[points_gene_key].unique()) - set(genes_adata)
        genes_not_in_both = list(genes_not_in_points.union(genes_not_in_adata))
        warnings.warn(
            f"The number of genes differs between points ({num_genes_points}) and tables ({num_genes_adata}). "
            f"Example genes that are missed: {genes_not_in_both[: min(5, len(genes_not_in_both))]}. "
            f"If these are control probes, add their prefixes to the filter of the SegTraQ object. "
            "For example: SegTraQ(filter_kwargs={'extra_control_prefixes': [...]}). "
            f"Storing the number of genes from the points layer.",
            stacklevel=2,
        )

    if inplace:
        merge_into_uns(sdata, tables_key=tables_key, updates={"num_genes": num_genes_points})

    return num_genes_points


def perc_unassigned_transcripts(
    sdata: sd.SpatialData,
    points_key: str = "transcripts",
    points_cell_id_key: str = "cell_id",
    points_background_id: str | int | None = "UNASSIGNED",
    tables_key: str = "table",
    inplace: bool = True,
) -> float:
    """
    Compute the percentage of transcripts that are not assigned to a cell.

    Parameters
    ----------
    sdata : SpatialData
        SpatialData object with the transcripts (`points`), the cell boundaries (`shapes`) and the
        cell x gene table (`tables`).
    points_key : str, default='transcripts'
        Key of the transcripts in `sdata.points`.
    points_cell_id_key : str, default='cell_id'
        Column in `sdata.points[points_key]` with the ID of the cell that each transcript is
        assigned to.
    points_background_id : str, int or None, default='UNASSIGNED'
        Cell ID of transcripts that are not assigned to a cell. If None, transcripts with a missing
        cell ID are unassigned.
    tables_key : str, default='table'
        Key of the cell x gene table in `sdata.tables`.
    inplace : bool, default=True
        If True, store the percentage in
        `sdata.tables[tables_key].uns['perc_unassigned_transcripts']`.

    Returns
    -------
    float
        Percentage of transcripts that are not assigned to a cell (0-100).
        If `inplace=True`, also stored in
        `sdata.tables[tables_key].uns['perc_unassigned_transcripts']`.
    """
    points = sdata.points[points_key][points_cell_id_key]
    is_background = _is_background(points, points_background_id)
    is_background = is_background.compute() if hasattr(is_background, "compute") else is_background
    perc_unassigned_transcripts = is_background.mean() * 100

    if inplace:
        merge_into_uns(
            sdata, tables_key=tables_key, updates={"perc_unassigned_transcripts": perc_unassigned_transcripts}
        )

    # converting from np.float to float
    return float(perc_unassigned_transcripts)


def perc_unassigned_transcripts_per_gene(
    sdata: sd.SpatialData,
    points_key: str = "transcripts",
    points_gene_key: str = "feature_name",
    points_cell_id_key: str = "cell_id",
    points_background_id: str | int | None = "UNASSIGNED",
    tables_key: str = "table",
    tables_gene_key: str | None = None,
    inplace: bool = True,
) -> pd.DataFrame:
    """
    Compute the number and percentage of unassigned transcripts per gene.

    Parameters
    ----------
    sdata : SpatialData
        SpatialData object with the transcripts (`points`), the cell boundaries (`shapes`) and the
        cell x gene table (`tables`).
    points_key : str, default='transcripts'
        Key of the transcripts in `sdata.points`.
    points_gene_key : str, default='feature_name'
        Column in `sdata.points[points_key]` with the gene name of each transcript.
    points_cell_id_key : str, default='cell_id'
        Column in `sdata.points[points_key]` with the ID of the cell that each transcript is
        assigned to.
    points_background_id : str, int or None, default='UNASSIGNED'
        Cell ID of transcripts that are not assigned to a cell. If None, transcripts with a missing
        cell ID are unassigned.
    tables_key : str, default='table'
        Key of the cell x gene table in `sdata.tables`.
    tables_gene_key : str or None, default=None
        Column in `sdata.tables[tables_key].var` with the gene names. If None, `var_names` are used.
    inplace : bool, default=True
        If True, store `total`, `unassigned` and `perc_unassigned` in
        `sdata.tables[tables_key].var`.

    Returns
    -------
    pd.DataFrame
        One row per gene (index) with the number of transcripts (`total`), the number of
        unassigned transcripts (`unassigned`) and their percentage (`perc_unassigned`).
        If `inplace=True`, the columns are also stored in `sdata.tables[tables_key].var`.
    """
    points = sdata.points[points_key]

    # Compute only necessary columns
    df = points[[points_gene_key, points_cell_id_key]].compute()

    # Aggregate total and unassigned counts efficiently
    result = (
        df.groupby(points_gene_key, observed=True)[points_cell_id_key]
        .agg(
            total="size",
            unassigned=lambda x: _is_background(x, points_background_id).sum(),
        )
        .astype(int)
    )

    # Compute percentage
    result["perc_unassigned"] = result["unassigned"] / result["total"] * 100

    # Store and return: `result` is indexed by gene name, `var` by `var_names`
    if inplace:
        genes = _get_genes(sdata.tables[tables_key], tables_gene_key)
        to_var = result.reindex(genes.to_numpy())
        to_var.index = sdata.tables[tables_key].var_names
        merge_into_var(sdata, tables_key, to_var)

    return result


def transcripts_per_cell(
    sdata: sd.SpatialData,
    tables_cell_id_key: str = "cell_id",
    points_key: str = "transcripts",
    points_cell_id_key: str = "cell_id",
    points_background_id: str | int | None = "UNASSIGNED",
    tables_key: str = "table",
    inplace: bool = True,
) -> pd.DataFrame:
    """
    Count the transcripts assigned to each cell.

    Parameters
    ----------
    sdata : SpatialData
        SpatialData object with the transcripts (`points`), the cell boundaries (`shapes`) and the
        cell x gene table (`tables`).
    tables_cell_id_key : str, default='cell_id'
        Column in `sdata.tables[tables_key].obs` with the cell IDs.
    points_key : str, default='transcripts'
        Key of the transcripts in `sdata.points`.
    points_cell_id_key : str, default='cell_id'
        Column in `sdata.points[points_key]` with the ID of the cell that each transcript is
        assigned to.
    points_background_id : str, int or None, default='UNASSIGNED'
        Cell ID of transcripts that are not assigned to a cell. If None, transcripts with a missing
        cell ID are unassigned.
    tables_key : str, default='table'
        Key of the cell x gene table in `sdata.tables`.
    inplace : bool, default=True
        If True, store `transcript_count` in `sdata.tables[tables_key].obs`.

    Returns
    -------
    pd.DataFrame
        One row per cell with transcripts, with `points_cell_id_key` and `transcript_count`.
        If `inplace=True`, `transcript_count` is also stored in `sdata.tables[tables_key].obs`, with
        0 for cells without transcripts.
    """
    counts = sdata.points[points_key][points_cell_id_key]
    counts = counts.compute() if hasattr(counts, "compute") else counts
    counts = counts[~_is_background(counts, points_background_id)].value_counts().astype("int64")
    counts_df = counts.reset_index()
    counts_df.columns = [points_cell_id_key, "transcript_count"]

    if inplace:
        merge_into_obs(
            sdata, tables_key, counts_df, tables_cell_id_key, points_cell_id_key, fillna_cols=["transcript_count"]
        )

    return counts_df


def genes_per_cell(
    sdata,
    tables_cell_id_key: str = "cell_id",
    points_key: str = "transcripts",
    points_cell_id_key: str = "cell_id",
    points_gene_key: str = "feature_name",
    points_background_id: str | int | None = "UNASSIGNED",
    tables_key: str = "table",
    inplace: bool = True,
) -> pd.DataFrame:
    """
    Count the genes detected in each cell.

    Parameters
    ----------
    sdata : SpatialData
        SpatialData object with the transcripts (`points`), the cell boundaries (`shapes`) and the
        cell x gene table (`tables`).
    tables_cell_id_key : str, default='cell_id'
        Column in `sdata.tables[tables_key].obs` with the cell IDs.
    points_key : str, default='transcripts'
        Key of the transcripts in `sdata.points`.
    points_cell_id_key : str, default='cell_id'
        Column in `sdata.points[points_key]` with the ID of the cell that each transcript is
        assigned to.
    points_gene_key : str, default='feature_name'
        Column in `sdata.points[points_key]` with the gene name of each transcript.
    points_background_id : str, int or None, default='UNASSIGNED'
        Cell ID of transcripts that are not assigned to a cell. If None, transcripts with a missing
        cell ID are unassigned.
    tables_key : str, default='table'
        Key of the cell x gene table in `sdata.tables`.
    inplace : bool, default=True
        If True, store `gene_count` in `sdata.tables[tables_key].obs`.

    Returns
    -------
    pd.DataFrame
        One row per cell with transcripts, with `points_cell_id_key` and `gene_count`.
        If `inplace=True`, `gene_count` is also stored in `sdata.tables[tables_key].obs`, with 0 for
        cells without transcripts.
    """
    df = sdata.points[points_key].compute()
    # Exclude unassigned transcripts
    df = df[~_is_background(df[points_cell_id_key], points_background_id)]

    # Group by cell and count unique genes
    gene_counts = df.groupby(points_cell_id_key, observed=True)[points_gene_key].nunique().reset_index()
    gene_counts.columns = [points_cell_id_key, "gene_count"]
    if inplace:
        merge_into_obs(
            sdata, tables_key, gene_counts, tables_cell_id_key, points_cell_id_key, fillna_cols=["gene_count"]
        )

    return gene_counts


def mean_transcripts_per_gene_per_cell(
    sdata: sd.SpatialData,
    tables_cell_id_key: str = "cell_id",
    points_key: str = "transcripts",
    points_cell_id_key: str = "cell_id",
    points_gene_key: str = "feature_name",
    points_background_id: str | int | None = "UNASSIGNED",
    tables_key: str = "table",
    inplace: bool = True,
) -> pd.DataFrame:
    """
    Compute the mean number of transcripts per detected gene in each cell.

    Only genes with at least one transcript in the cell are counted, so the value equals the
    transcripts per cell divided by the genes per cell.

    Parameters
    ----------
    sdata : SpatialData
        SpatialData object with the transcripts (`points`), the cell boundaries (`shapes`) and the
        cell x gene table (`tables`).
    tables_cell_id_key : str, default='cell_id'
        Column in `sdata.tables[tables_key].obs` with the cell IDs.
    points_key : str, default='transcripts'
        Key of the transcripts in `sdata.points`.
    points_cell_id_key : str, default='cell_id'
        Column in `sdata.points[points_key]` with the ID of the cell that each transcript is
        assigned to.
    points_gene_key : str, default='feature_name'
        Column in `sdata.points[points_key]` with the gene name of each transcript.
    points_background_id : str, int or None, default='UNASSIGNED'
        Cell ID of transcripts that are not assigned to a cell. If None, transcripts with a missing
        cell ID are unassigned.
    tables_key : str, default='table'
        Key of the cell x gene table in `sdata.tables`.
    inplace : bool, default=True
        If True, store `mean_transcripts_per_gene` in `sdata.tables[tables_key].obs`.

    Returns
    -------
    pd.DataFrame
        One row per cell with transcripts, with `points_cell_id_key` and `mean_transcripts_per_gene`.
        If `inplace=True`, `mean_transcripts_per_gene` is also stored in
        `sdata.tables[tables_key].obs`, with 0 for cells without transcripts.
    """
    df = sdata.points[points_key].compute()
    # Exclude unassigned transcripts
    df = df[~_is_background(df[points_cell_id_key], points_background_id)]

    # Count transcripts per (cell, gene)
    per_gene_counts = (
        df.groupby([points_cell_id_key, points_gene_key], observed=True).size().reset_index(name="transcript_count")
    )

    # For each cell, compute mean transcripts across detected genes
    per_cell_mean = (
        per_gene_counts.groupby(points_cell_id_key, observed=True)["transcript_count"]
        .mean()
        .reset_index(name="mean_transcripts_per_gene")
    )

    if inplace:
        merge_into_obs(
            sdata,
            tables_key,
            per_cell_mean,
            tables_cell_id_key,
            points_cell_id_key,
            fillna_cols=["mean_transcripts_per_gene"],
        )

    return per_cell_mean


def transcript_density(
    sdata: sd.SpatialData,
    tables_key: str = "table",
    tables_cell_id_key: str = "cell_id",
    tables_area_key: str = "cell_area",
    points_key: str = "transcripts",
    points_cell_id_key: str = "cell_id",
    points_background_id: str | int | None = "UNASSIGNED",
    inplace: bool = True,
) -> pd.DataFrame:
    """
    Compute the number of transcripts per unit cell area for each cell.

    The transcripts per cell are computed first.

    Parameters
    ----------
    sdata : SpatialData
        SpatialData object with the transcripts (`points`), the cell boundaries (`shapes`) and the
        cell x gene table (`tables`).
    tables_key : str, default='table'
        Key of the cell x gene table in `sdata.tables`.
    tables_cell_id_key : str, default='cell_id'
        Column in `sdata.tables[tables_key].obs` with the cell IDs.
    tables_area_key : str, default='cell_area'
        The key in the table indicating the cell area.
    points_key : str, default='transcripts'
        Key of the transcripts in `sdata.points`.
    points_cell_id_key : str, default='cell_id'
        Column in `sdata.points[points_key]` with the ID of the cell that each transcript is
        assigned to.
    points_background_id : str, int or None, default='UNASSIGNED'
        Cell ID of transcripts that are not assigned to a cell. If None, transcripts with a missing
        cell ID are unassigned.
    inplace : bool, default=True
        If True, store `transcript_density` in `sdata.tables[tables_key].obs`.

    Returns
    -------
    pd.DataFrame
        One row per cell with an area, with `tables_cell_id_key` and `transcript_density`.
        If `inplace=True`, `transcript_density` and the transcripts per cell (`transcript_count`) are
        also stored in `sdata.tables[tables_key].obs`.
    """
    # the transcript counts are needed for the density; they are stored in obs only with inplace=True
    counts = transcripts_per_cell(
        sdata,
        points_key=points_key,
        tables_cell_id_key=tables_cell_id_key,
        points_background_id=points_background_id,
        points_cell_id_key=points_cell_id_key,
        tables_key=tables_key,
        inplace=inplace,
    ).set_index(points_cell_id_key)["transcript_count"]

    adata = sdata.tables[tables_key]
    df = adata.obs[[tables_cell_id_key, tables_area_key]].copy()
    df["transcript_count"] = df[tables_cell_id_key].map(counts).fillna(0).astype(float)
    df["transcript_density"] = df["transcript_count"] / df[tables_area_key]

    if inplace:
        merge_into_obs(
            sdata,
            tables_key,
            df[[tables_cell_id_key, "transcript_density"]],
            tables_cell_id_key,
            tables_cell_id_key,
            fillna_cols=["transcript_density"],
        )

    return df[[tables_cell_id_key, "transcript_density"]].dropna()


def morphological_features(
    sdata: sd.SpatialData,
    tables_cell_id_key: str = "cell_id",
    tables_centroid_x_key: str | None = "x_centroid",
    tables_centroid_y_key: str | None = "y_centroid",
    shapes_key: str = "cell_boundaries",
    features_to_compute: list | None = None,
    n_jobs: int | None = None,  # number of parallel jobs, -1 uses all CPUs
    parallel_backend: str = "threading",
    tables_key: str = "table",
    inplace: bool = True,
):
    """
    Compute shape features of each cell from its boundary.

    The features are area, perimeter, circularity, solidity, convexity, elongation, eccentricity,
    compactness, the number of polygons and, if needed, the centroid (see `features_to_compute`).

    Parameters
    ----------
    sdata : SpatialData
        SpatialData object with the transcripts (`points`), the cell boundaries (`shapes`) and the
        cell x gene table (`tables`).
    tables_cell_id_key : str, default='cell_id'
        Column in `sdata.tables[tables_key].obs` with the cell IDs.
    tables_centroid_x_key : str or None, default='x_centroid'
        Column in `sdata.tables[tables_key].obs` with the x coordinate of the cell centroids. If
        this or `tables_centroid_y_key` is None and `features_to_compute` is None, the centroids
        are computed from the cell boundaries and stored as `centroid_x` and `centroid_y`.
    tables_centroid_y_key : str or None, default='y_centroid'
        Column in `sdata.tables[tables_key].obs` with the y coordinate of the cell centroids. See
        `tables_centroid_x_key`.
    shapes_key : str, default='cell_boundaries'
        Key of the cell boundaries in `sdata.shapes`.
    features_to_compute : list of str or None, default=None
        List of morphological features to compute. If None, all available features are computed.
        Available features: 'centroid', 'num_polygons', 'cell_area', 'perimeter', 'circularity',
        'solidity', 'convexity', 'elongation', 'eccentricity', 'compactness'. With
        `features_to_compute=None`, centroids are only computed if a centroid key is None.
    n_jobs : int or None, default=None
        Number of CPU cores used to compute the features of the cells in parallel. If None,
        `segtraq.settings.n_jobs` is used (default 1); -1 uses all cores.
    parallel_backend : str, default='threading'
        Backend used by joblib for parallelization.
    tables_key : str, default='table'
        Key of the cell x gene table in `sdata.tables`.
    inplace : bool, default=True
        If True, store the features in `sdata.tables[tables_key].obs`.

    Returns
    -------
    pd.DataFrame
        One row per cell with the cell ID (named like the index of `sdata.shapes[shapes_key]`) and
        one column per feature (`centroid_x` and `centroid_y` for the centroid).
        If `inplace=True`, the features are also stored in `sdata.tables[tables_key].obs`.

    Raises
    ------
    ValueError
        If any requested feature in `features_to_compute` is not recognized.

    Notes
    -----
    - For multi-part geometries (MultiPolygon), 'solidity', 'convexity', 'elongation', and
      'eccentricity' are computed on the convex hull of the *entire* geometry.
    - Invalid or null geometries are filtered out before computation.
    - Ratio features ('circularity', 'solidity', 'convexity', 'compactness') are set to NaN
      for cells where the denominator is zero (e.g. zero perimeter, area, or convex hull area).
    """
    if n_jobs is None:
        n_jobs = settings.n_jobs

    # Define all possible features
    all_features = [
        "centroid",
        "num_polygons",
        "cell_area",
        "perimeter",
        "circularity",
        "solidity",
        "convexity",
        "elongation",
        "eccentricity",
        "compactness",
    ]
    # if we already have centroids in the table, we do not compute them here
    if features_to_compute is None and (tables_centroid_x_key is not None and tables_centroid_y_key is not None):
        all_features.remove("centroid")

    # If no features specified, compute all
    if features_to_compute is None:
        features_to_compute = all_features
    else:
        # Validate features requested
        invalid_feats = set(features_to_compute) - set(all_features)
        if invalid_feats:
            raise ValueError(f"Unknown features requested: {invalid_feats}")

    cells = sdata.shapes[shapes_key]
    if not isinstance(cells, gpd.GeoDataFrame):
        cells = cells.to_gdf()

    features = pd.DataFrame()

    # in validate_spatialdata(), we ensure that the index of the shapes table is the cell_id
    features[cells.index.name] = cells.index.values

    geom = cells.geometry

    if "centroid" in features_to_compute:
        centroids = geom.centroid
        features["centroid_x"] = centroids.x.values
        features["centroid_y"] = centroids.y.values

    if "num_polygons" in features_to_compute:
        features["num_polygons"] = geom.apply(count_polygons).values

    # Compute features conditionally
    if "cell_area" in features_to_compute or any(
        f in features_to_compute for f in ["circularity", "solidity", "compactness", "sphericity"]
    ):
        areas = geom.area.values
        if "cell_area" in features_to_compute:
            features["cell_area"] = areas
    else:
        areas = None

    if "perimeter" in features_to_compute or any(
        f in features_to_compute
        for f in [
            "circularity",
            "compactness",
            "convexity",
            "sphericity",
        ]
    ):
        perimeters = geom.length.values
        if "perimeter" in features_to_compute:
            features["perimeter"] = perimeters
    else:
        perimeters = None

    if "circularity" in features_to_compute:
        if areas is None:
            areas = geom.area.values
        if perimeters is None:
            perimeters = geom.length.values
        features["circularity"] = _safe_divide(4 * np.pi * areas, perimeters**2)

    # convex hull is shared across solidity, convexity, elongation, and eccentricity,
    # so it's computed once here if any of those features are requested
    convex_hull = None
    if any(f in features_to_compute for f in ["solidity", "convexity", "elongation", "eccentricity"]):
        convex_hull = geom.convex_hull

    if "solidity" in features_to_compute or "convexity" in features_to_compute:
        if "solidity" in features_to_compute:
            convex_areas = convex_hull.area.values
            if areas is None:
                areas = geom.area.values
            features["solidity"] = _safe_divide(areas, convex_areas)
        if "convexity" in features_to_compute:
            convex_perimeters = convex_hull.length
            if perimeters is None:
                perimeters = geom.length.values
            features["convexity"] = _safe_divide(convex_perimeters.values, perimeters)

    # Parallelized elongation and eccentricity calculation, based on the convex hull of the
    # (possibly multi-part) geometry, so fragmented cells aren't reduced to a single sub-polygon
    def compute_elong_ecc(hull):
        if hull.is_empty or hull.area == 0:
            return np.nan, np.nan

        # Compute minimum rotated rectangle
        min_rect = hull.minimum_rotated_rectangle
        coords = list(min_rect.exterior.coords)

        if len(coords) < 4:
            return np.nan, np.nan

        # Compute edge lengths
        edges = [np.linalg.norm(np.array(coords[i]) - np.array(coords[i + 1])) for i in range(4)]
        edges = sorted(edges)
        if edges[1] == 0:
            return np.nan, np.nan

        # Elongation and eccentricity
        elongation = edges[2] / edges[1]
        a = edges[2] / 2
        b = edges[1] / 2
        eccentricity = np.sqrt(a**2 - b**2) / a if a > 0 else np.nan

        return elongation, eccentricity

    if "elongation" in features_to_compute or "eccentricity" in features_to_compute:
        results = _Parallel(n_jobs=n_jobs, backend=parallel_backend)(
            delayed(compute_elong_ecc)(hull) for hull in convex_hull
        )
        elongations, eccentricities = zip(*results, strict=False)
        if "elongation" in features_to_compute:
            features["elongation"] = elongations
        if "eccentricity" in features_to_compute:
            features["eccentricity"] = eccentricities

    if "compactness" in features_to_compute:
        if perimeters is None:
            perimeters = geom.length.values
        if areas is None:
            areas = geom.area.values
        features["compactness"] = _safe_divide(perimeters**2, areas)

    if inplace:
        merge_into_obs(
            sdata,
            tables_key=tables_key,
            df_to_merge=features,
            tables_cell_id_key=tables_cell_id_key,
            df_cell_id_key=cells.index.name,
        )
    return features


SUPPORTED_IMAGE_FEATURES = ("mean", "std", "median", "min", "max")


def image_features(
    sdata: sd.SpatialData,
    images_key: str = "morphology_focus",
    shapes_key: str = "cell_boundaries",
    channel_names: list[str] | None = None,
    features: list[str] | tuple[str, ...] = SUPPORTED_IMAGE_FEATURES,
    scale: str | None = None,
    coordinate_system: str = "global",
    band_height: int | None = None,
    tables_key: str = "table",
    tables_cell_id_key: str = "cell_id",
    inplace: bool = True,
) -> pd.DataFrame:
    r"""
    Summarize the image intensities within each cell, per channel.

    For each cell in `sdata.shapes[shapes_key]` and each channel of `sdata.images[images_key]`, the pixels
    whose centers lie inside the cell boundary are summarized by their mean, standard deviation (`ddof=0`),
    median, minimum and maximum, e.g. to compare the DAPI or membrane-stain signal of cells across
    segmentation methods.

    The cell boundaries are mapped into the image's pixel grid with the coordinate transformations of the image and
    the shapes (any affine transformation, including scaling, translation and rotation), so the image's own pixels
    are used, without resampling. Pixel [i, j] covers [j, j + 1) x [i, i + 1) of the image's intrinsic coordinates,
    as in spatialdata's image coordinates and `spatialdata.rasterize()`; 10x Xenium cell boundaries follow the same
    grid (their vertices lie on pixel corners). Where cell boundaries overlap, a pixel is counted for one cell only.
    The image is read in full-width bands of rows, so whole-slide images need not fit into memory and each stored
    chunk is read once. Each cell is summarized in the band that contains its top edge, read with a margin as tall
    as the largest cell, so the results do not depend on `band_height`.

    Parameters
    ----------
    sdata : SpatialData
        SpatialData object with the image (`images`), the cell boundaries (`shapes`) and, if `inplace=True`,
        the cell x gene table (`tables`).
    images_key : str, default='morphology_focus'
        Key of the image in `sdata.images`, a 2D image with dimensions (c, y, x), single- or multiscale.
    shapes_key : str, default='cell_boundaries'
        Key of the cell boundaries (polygons or multipolygons) in `sdata.shapes`.
    channel_names : list of str or None, default=None
        Names of the image channels, used in the column names. If None, the names stored in the image.
    features : list of str, default=('mean', 'std', 'median', 'min', 'max')
        Summaries to compute per cell and channel.
    scale : str or None, default=None
        Resolution level of a multiscale image, e.g. 'scale1'. If None, the full resolution ('scale0').
    coordinate_system : str, default='global'
        Coordinate system that links the image and the shapes.
    band_height : int or None, default=None
        Number of image rows read at a time (over the full width). If None, the height of the image's
        storage chunks, so that each chunk is read once.
    tables_key : str, default='table'
        Key of the table in `sdata.tables` to store the results in if `inplace=True`.
    tables_cell_id_key : str, default='cell_id'
        Column in `sdata.tables[tables_key].obs` with the cell IDs.
    inplace : bool, default=True
        If True, also add the columns to `sdata.tables[tables_key].obs`, matched by cell ID (as for the other
        baseline functions, the results are returned in both cases).

    Returns
    -------
    pd.DataFrame
        One row per cell, with the cell ID column (named like the index of the shapes), the column
        `'{images_key}_num_pixels'` and one column `'{channel}_{feature}'` per channel and feature. Cells
        without any pixel center inside them (e.g. outside the image) get 0 pixels and NaN summaries.

    Examples
    --------
    >>> df = image_features(sdata, images_key="morphology_focus", features=["mean", "std"])
    >>> df["DAPI_mean"].hist()
    """
    if images_key is None:
        raise ValueError("images_key must be provided to compute image features (set it in the SegTraQ object).")
    if set(features) - set(SUPPORTED_IMAGE_FEATURES):
        raise ValueError(f"Unsupported features: {features}. Choose from {list(SUPPORTED_IMAGE_FEATURES)}.")
    image = sdata.images[images_key]
    if isinstance(image, xr.DataTree):
        image = next(iter(image[scale or "scale0"].values()))
    channel_names = list(channel_names or map(str, image.coords["c"].values))
    if len(channel_names) != image.sizes["c"]:
        raise ValueError(f"channel_names has {len(channel_names)} entries, the image {image.sizes['c']} channels.")

    shapes = sdata.shapes[shapes_key]
    geoms = shapes_to_pixel_grid(shapes, image, coordinate_system)
    bounds = shapely.bounds(geoms)  # NaN for empty geometries
    if np.isnan(bounds).all():
        raise ValueError(f"sdata.shapes['{shapes_key}'] contains no non-empty cell boundaries.")
    margin = int(np.ceil(np.nanmax(bounds[:, 2:] - bounds[:, :2]))) + 1
    # full-width bands of rows, by default one row of storage chunks, so that each chunk is read once
    height = max(band_height or image.data.chunksize[1], margin)
    band_of_cell = pd.Series(np.floor(bounds[:, 1] / height).clip(0, (image.shape[1] - 1) // height))
    cells_in_band = band_of_cell.groupby(band_of_cell).indices  # empty geometries (NaN) are left out

    stats, counts = [], []
    following = np.asarray(image.data[:, :height])
    for r0 in range(0, image.shape[1], height):
        band, following = following, np.asarray(image.data[:, r0 + height : r0 + 2 * height])
        if (idx := cells_in_band.get(r0 // height)) is None:
            continue
        # each cell is in the band containing its top edge, plus a margin taken from the band below
        window = np.concatenate([band, following[:, :margin]], axis=1)
        labels = rasterize(
            zip(geoms[idx], idx + 1, strict=True),
            out_shape=window.shape[1:],
            transform=Affine.translation(0, r0),
            dtype="int32",
        )
        mask = labels > 0
        groups = pd.DataFrame(window[:, mask].T, columns=channel_names).groupby(labels[mask] - 1)
        stats.append(pd.concat({f: groups.std(ddof=0) if f == "std" else groups.agg(f) for f in features}, axis=1))
        counts.append(groups.size())

    cells = range(len(shapes))
    stats = pd.concat(stats).reindex(cells)
    result_df = pd.DataFrame({shapes.index.name or "cell_id": shapes.index.values})
    result_df[f"{images_key}_num_pixels"] = pd.concat(counts).reindex(cells, fill_value=0).to_numpy()
    for ch in channel_names:
        for f in features:
            result_df[f"{ch}_{f}"] = stats[(f, ch)].to_numpy(dtype=float)

    if inplace:
        merge_into_obs(sdata, tables_key, result_df, tables_cell_id_key, result_df.columns[0])
    return result_df
