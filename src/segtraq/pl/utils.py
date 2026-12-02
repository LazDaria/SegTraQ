from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd

from .._settings import settings


def _fill_celltype(s: pd.Series, missing_label: str = "None") -> pd.Series:
    """
    Fill missing cell type labels in a Series. Required for spatialdata-plot to work.
    """
    # Categorical needs category added before fillna; otherwise cast to string then fill.
    if pd.api.types.is_categorical_dtype(s):
        if missing_label not in s.cat.categories:
            s = s.cat.add_categories([missing_label])
        return s.fillna(missing_label)
    else:
        return s.astype("string").fillna(missing_label)


def build_celltype_composition_df(
    method_to_adata: dict[str, ad.AnnData],
    celltype_col: str,
    include_zeros: bool = True,
    missing_label: str = "None",
) -> pd.DataFrame:
    frames = []
    for method, adata in method_to_adata.items():
        ct = _fill_celltype(adata.obs[celltype_col], missing_label)
        vc = ct.value_counts(dropna=False)  # counts
        props = ct.value_counts(normalize=True, dropna=False)  # proportions
        df = (
            pd.DataFrame({"Count": vc, "Proportion": props})
            .rename_axis("Cell Type")
            .reset_index()
            .assign(**{"Segmentation Method": method})
        )
        frames.append(df)

    out = pd.concat(frames, ignore_index=True)

    if include_zeros:
        methods = sorted(method_to_adata.keys())
        celltypes = sorted(out["Cell Type"].unique().tolist())
        full = pd.MultiIndex.from_product([methods, celltypes], names=["Segmentation Method", "Cell Type"]).to_frame(
            index=False
        )
        out = full.merge(out, how="left", on=["Segmentation Method", "Cell Type"]).fillna(
            {"Count": 0, "Proportion": 0.0}
        )
    return out


def build_umap_df(
    method_to_adata: dict[str, ad.AnnData],
    feature_col: str,
    umap_key: str = "X_umap",
) -> pd.DataFrame:
    rows = []
    for method, adata in method_to_adata.items():
        if umap_key not in adata.obsm:
            raise KeyError(f"{method}: adata.obsm['{umap_key}'] not found.")
        umap = np.asarray(adata.obsm[umap_key])
        if umap.shape[1] != 2:
            raise ValueError(f"{method}: {umap_key} must be n_cells x 2.")

        feature = adata.obs[feature_col]
        rows.append(
            pd.DataFrame(
                {
                    "x": umap[:, 0],
                    "y": umap[:, 1],
                    feature_col: feature.values,
                    "Segmentation Method": method,
                }
            )
        )

    return pd.concat(rows, ignore_index=True)


def build_obs_box_df(
    method_to_adata: dict[str, ad.AnnData],
    celltype_col: str,
    value_key: str,
    dropna: bool = True,
    missing_label: str = "None",
) -> pd.DataFrame:
    frames = []
    for method, adata in method_to_adata.items():
        if value_key not in adata.obs:
            raise KeyError(f"{method}: adata.obs['{value_key}'] not found. Available keys: {list(adata.obs.columns)}")
        ct = _fill_celltype(adata.obs[celltype_col], missing_label)
        d = pd.DataFrame({"Cell Type": ct, "value": adata.obs[value_key]})
        d["Segmentation Method"] = method
        d["variable"] = value_key
        if dropna:
            d = d.dropna(subset=["value"])
        frames.append(d)
    return (
        pd.concat(frames, ignore_index=True)
        if frames
        else pd.DataFrame(columns=["Segmentation Method", "Cell Type", "value", "variable"])
    )


def _sample_anomaly_scores(
    metrics: pd.DataFrame,
    directions: dict[str, int],
    n_seeds: int = 200,
    n_trees: int = 300,
    clip_good: float | None = 0.0,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Rank samples by how much their summary metrics deviate towards poor quality.

    Computation behind :func:`segtraq.pl.sample_anomaly_scores`.

    Each metric is converted to a robust z-score, (x - median) / MAD across samples, with the MAD
    scaled to the standard deviation of a normal distribution, and multiplied by its direction, so
    that positive values are better than the median. Missing values are set to 0 (the median). Values
    above ``clip_good`` are set to ``clip_good``, so that only poor quality counts. An isolation
    forest then scores how isolated each sample is; scores are averaged over ``n_seeds`` forests.

    The isolation forest assumes that most samples are typical. Use it on many samples (tens or
    more), after removing samples that fail a basic filter such as too few transcripts per cell.

    Parameters
    ----------
    metrics : pandas.DataFrame
        One row per sample, one column per summary metric (e.g. sample-level values from
        ``table.uns`` or medians of per-cell values from ``table.obs``).
    directions : dict of str to int
        Metrics to use (columns of ``metrics``) and their direction: +1 if higher is better, -1 if
        lower is better.
    n_seeds : int, optional, default=200
        Number of isolation forests with different random seeds.
    n_trees : int, optional, default=300
        Number of trees per forest.
    clip_good : float or None, optional, default=0.0
        Upper limit of the z-scores passed to the isolation forest. None keeps deviations in both
        directions.

    Returns
    -------
    z : pandas.DataFrame
        Direction-corrected z-scores (samples x metrics), before clipping and filling.
    anomaly_score : pandas.Series
        Mean anomaly score per sample; higher is more anomalous (about 0.5 is typical).
    """
    from scipy.stats import median_abs_deviation
    from sklearn.ensemble import IsolationForest

    missing = [m for m in directions if m not in metrics.columns]
    if missing:
        raise KeyError(f"Metrics not in the table: {missing}")
    bad = {m: d for m, d in directions.items() if d not in (1, -1)}
    if bad:
        raise ValueError(f"Directions must be +1 or -1, got {bad}")

    X = metrics[list(directions)].apply(pd.to_numeric, errors="coerce")
    mad = X.apply(median_abs_deviation, scale="normal", nan_policy="omit")
    z = (X - X.median()) / mad.replace(0, np.nan) * pd.Series(directions)

    features = z.fillna(0)
    if clip_good is not None:
        features = features.clip(upper=clip_good)
    scores = np.zeros(len(features))
    for seed in range(n_seeds):
        forest = IsolationForest(n_estimators=n_trees, random_state=seed, n_jobs=settings.n_jobs)
        scores -= forest.fit(features).score_samples(features)
    return z, pd.Series(scores / n_seeds, index=metrics.index, name="anomaly_score")
