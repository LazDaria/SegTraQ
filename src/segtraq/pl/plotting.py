from __future__ import annotations

import warnings
from collections.abc import Mapping
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import spatialdata as sd
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
from scipy.ndimage import uniform_filter1d

from .utils import (
    _sample_anomaly_scores,
    build_celltype_composition_df,
    build_obs_box_df,
    build_umap_df,
)


def celltype_proportions(
    method_to_segtraq: dict[str, object],
    celltype_col: str,
    ct_palette: Mapping[str, str] | None = None,
    title: str = "Cell-type proportions",
    table_key: str = "table",
    include_zeros: bool = True,
    missing_label: str = "None",
    save: str | None = None,
) -> pd.DataFrame:
    """
    Plot the cell-type composition of each segmentation method as stacked bars.

    Parameters
    ----------
    method_to_segtraq : dict of str to SegTraQ
        Segmentation methods to plot, mapping each method name to its SegTraQ object.
    celltype_col : str
        Column of `obs` with the cell types.
    ct_palette : dict of str to str or None, default=None
        Colors of the cell types. If None, a default palette is used.
    title : str, default='Cell-type proportions'
        Title of the plot.
    table_key : str, default='table'
        Key of the cell x gene table in `sdata.tables`.
    include_zeros : bool, default=True
        Whether to include cell types without cells.
    missing_label : str, default='None'
        Label of cells without a cell type.
    save : str or None, default=None
        Path of the file to save the figure to. If None, the figure is shown.

    Returns
    -------
    pd.DataFrame
        Number of cells per cell type and method, with the columns `Segmentation Method`,
        `Cell Type` and `Count`.
    """
    # converting the dictionary of SegTraQ objects to a dictionary of AnnData objects
    method_to_adata = {method: stq.sdata.tables[table_key] for method, stq in method_to_segtraq.items()}

    # creating a dataframe that contains cell type proportions per method
    comp_df = build_celltype_composition_df(method_to_adata, celltype_col, include_zeros, missing_label)

    methods = comp_df["Segmentation Method"].unique().tolist()
    celltypes = sorted(comp_df["Cell Type"].unique().tolist(), key=str)

    # creating a palette, either from the one provided or a default
    if ct_palette is None:
        ct_palette = {ct: plt.get_cmap("tab20")(i % 20) for i, ct in enumerate(celltypes)}
    color_list = [ct_palette.get(ct, "#aaaaaa") for ct in celltypes]

    # reshape to (celltype x method) for proportions
    pivot = comp_df.pivot_table(
        index="Cell Type", columns="Segmentation Method", values="Proportion", fill_value=0.0
    ).reindex(celltypes)

    x = np.arange(len(methods))
    width = 0.7
    bottoms = np.zeros(len(methods), dtype=float)

    fig, ax = plt.subplots(figsize=(max(4, 1.2 * len(methods)), 5))
    for ct, color in zip(celltypes, color_list, strict=False):
        heights = np.array([pivot.loc[ct, m] if m in pivot.columns else 0.0 for m in methods], dtype=float)
        ax.bar(x, heights, width, bottom=bottoms, color=color, edgecolor="white", label=ct)
        bottoms += heights  # stack (Matplotlib stacking uses 'bottom')  :contentReference[oaicite:1]{index=1}

    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=0)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Proportion")
    ax.set_title(title)
    ax.legend(title="Cell Type", bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False)
    fig.tight_layout()

    if save is not None:
        output_path = Path(save)
        output_path.parent.mkdir(parents=True, exist_ok=True)  # create the folder of the file, not the file path
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
    else:
        plt.show()

    # also return/save counts table for convenience
    counts_df = comp_df[["Segmentation Method", "Cell Type", "Count"]].copy()
    return counts_df


def umap(
    method_to_segtraq: dict[str, object],
    color: str,
    palette: Mapping[str, str] | None = None,
    table_key: str = "table",
    umap_key: str = "X_umap",
    point_size: float = 6.0,
    figsize: tuple[float, float] | None = None,
    cols: int = 3,
    legend: bool = False,
    cmap: str = "viridis",
    save: str | None = None,
) -> pd.DataFrame:
    """
    Plot a UMAP per segmentation method, colored by a column of `obs`.

    All panels share one legend or colorbar. The UMAP coordinates have to be computed beforehand, for
    example with `scanpy.tl.umap`.

    Parameters
    ----------
    method_to_segtraq : dict of str to SegTraQ
        Segmentation methods to plot, mapping each method name to its SegTraQ object.
    color : str
        Column of `obs` used to color the cells. Categorical columns get one color per category,
        numeric columns a shared color scale.
    palette : dict of str to str or None, default=None
        Colors of the categories. If None, the `tab20` colormap is used. Categories that are not
        in `palette` are shown in gray.
    table_key : str, default='table'
        Key of the cell x gene table in `sdata.tables`.
    umap_key : str, default='X_umap'
        Key of the UMAP coordinates in `.obsm`.
    point_size : float, default=6.0
        Size of the points.
    figsize : tuple of float or None, default=None
        Size of the figure. If None, 6 x 7 inches per panel.
    cols : int, default=3
        Number of panels per row.
    legend : bool, default=False
        Whether to show a legend (categorical columns) or a colorbar (numeric columns).
    cmap : str, default='viridis'
        Colormap for numeric columns.
    save : str or None, default=None
        Path of the file to save the figure to. If None, the figure is shown.

    Returns
    -------
    pd.DataFrame
        UMAP coordinates (`x`, `y`) and `color` of all cells, with the method in the column
        `Segmentation Method`.
    """
    # convert SegTraQ → AnnData
    method_to_adata = {method: stq.sdata.tables[table_key] for method, stq in method_to_segtraq.items()}

    # build UMAP dataframe
    umap_df = build_umap_df(
        method_to_adata,
        feature_col=color,
        umap_key=umap_key,
    )

    # validate color column
    if color not in umap_df.columns:
        raise ValueError(f"Column '{color}' not found in UMAP dataframe. Available columns: {list(umap_df.columns)}")

    methods = umap_df["Segmentation Method"].unique().tolist()
    n = len(methods)
    rows = int(np.ceil(n / cols))

    if figsize is None:
        figsize = (6 * cols, 7 * rows)

    fig, axes = plt.subplots(rows, cols, figsize=figsize, squeeze=False)

    # determine feature type
    is_categorical = umap_df[color].dtype == "object" or isinstance(umap_df[color].dtype, pd.CategoricalDtype)

    # categorical palette handling
    if is_categorical:
        values = sorted(umap_df[color].dropna().unique().tolist())
        if palette is None:
            palette = {v: plt.get_cmap("tab20")(i % 20) for i, v in enumerate(values)}
        else:
            # ensure all categories are covered
            palette = {v: palette.get(v, "#aaaaaa") for v in values}
    else:
        # continuous: define a shared normalization
        vmin, vmax = umap_df[color].min(), umap_df[color].max()
        norm = plt.Normalize(vmin=vmin, vmax=vmax)

    # plot each method
    for i, method in enumerate(methods):
        ax = axes[i // cols, i % cols]
        df_m = umap_df[umap_df["Segmentation Method"] == method]

        if is_categorical:
            sns.scatterplot(
                data=df_m,
                x="x",
                y="y",
                hue=color,
                palette=palette,
                s=point_size,
                linewidth=0,
                ax=ax,
                legend=False,  # suppress per-axis legend
            )
        else:
            sc = ax.scatter(
                df_m["x"],
                df_m["y"],
                c=df_m[color],
                cmap=cmap,
                s=point_size,
                linewidth=0,
                norm=norm,
            )

        ax.set_title(method)
        ax.set_xlabel("UMAP 1")
        ax.set_ylabel("UMAP 2")

    # hide unused axes
    for j in range(n, rows * cols):
        axes[j // cols, j % cols].axis("off")

    # global legend / colorbar
    if legend:
        if is_categorical:
            handles = [Patch(color=palette[v], label=v) for v in palette]
            fig.legend(
                handles=handles,
                title=color,
                bbox_to_anchor=(1.02, 1),
                loc="upper left",
                frameon=False,
            )
        else:
            # cbar for continuous
            _ = fig.colorbar(sc, ax=axes, label=color, shrink=0.8)

    fig.suptitle(f"UMAP colored by {color}", y=0.995, fontsize=14)
    # we do not use tight_layout here to avoid messing with the position of the legend/colorbar

    if save is not None:
        output_path = Path(save)
        output_path.parent.mkdir(parents=True, exist_ok=True)  # create the folder of the file, not the file path
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
    else:
        plt.show()

    return umap_df


# Currently not used in the tutorials (docs/notebooks); keep or remove is still to be decided.
def boxplot_combined(
    method_to_segtraq: dict[str, object],
    celltype_col: str,
    value_key: str,
    method_palette: Mapping[str, str] | None = None,
    table_key: str = "table",
    x_order: list[str] | None = None,
    title: str | None = None,
    dropna: bool = True,
    missing_label: str = "None",
    save: str | None = None,
) -> pd.DataFrame:
    """
    Plot a metric per cell type as boxplots, with all segmentation methods in one panel.

    Parameters
    ----------
    method_to_segtraq : dict of str to SegTraQ
        Segmentation methods to plot, mapping each method name to its SegTraQ object.
    celltype_col : str
        Column of `obs` with the cell types.
    value_key : str
        Column of `obs` with the values to plot.
    method_palette : dict of str to str or None, default=None
        Colors of the segmentation methods. If None, a default palette is used.
    table_key : str, default='table'
        Key of the cell x gene table in `sdata.tables`.
    x_order : list of str or None, default=None
        Order of the cell types on the x-axis. If None, they are sorted alphabetically.
    title : str or None, default=None
        Title of the plot. If None, `'<value_key> by Cell Type'` is used.
    dropna : bool, default=True
        Whether to drop cells without a value.
    missing_label : str, default='None'
        Label of cells without a cell type.
    save : str or None, default=None
        Path of the file to save the figure to. If None, the figure is shown.

    Returns
    -------
    pd.DataFrame
        Plotted values, with the columns `Segmentation Method`, `Cell Type`, `value` and
        `variable`.
    """
    method_to_adata = {method: stq.sdata.tables[table_key] for method, stq in method_to_segtraq.items()}

    box_df = build_obs_box_df(method_to_adata, celltype_col, value_key, dropna, missing_label)

    if box_df.empty:
        raise ValueError("box_df is empty.")

    if x_order is None:
        x_order = sorted(box_df["Cell Type"].unique().tolist())

    value_key = box_df["variable"].iloc[0] if "variable" in box_df.columns else "value"

    if method_palette is None:
        methods = box_df["Segmentation Method"].unique().tolist()
        method_palette = {m: plt.get_cmap("tab10")(i % 10) for i, m in enumerate(methods)}

    fig, ax = plt.subplots(figsize=(max(10, 0.8 * len(x_order)), 5))

    sns.boxplot(
        data=box_df,
        x="Cell Type",
        y="value",
        hue="Segmentation Method",
        order=x_order,
        palette=method_palette,
        ax=ax,
    )  # grouped boxplot via hue :contentReference[oaicite:3]{index=3}

    ax.set_xlabel("Cell Type")
    ax.set_ylabel(value_key)
    ax.set_title(title or f"{value_key} by Cell Type")
    ax.legend(title="", bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False)

    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    fig.tight_layout()

    if save is not None:
        output_path = Path(save)
        output_path.parent.mkdir(parents=True, exist_ok=True)  # create the folder of the file, not the file path
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
    else:
        plt.show()

    # return the dataframe for convenience
    return box_df


def boxplot(
    method_to_segtraq: dict[str, object],
    celltype_col: str,
    value_key: str,
    method_palette: Mapping[str, str] | None = None,
    x_order: list[str] | None = None,
    table_key: str = "table",
    title: str | None = None,
    dropna: bool = True,
    missing_label: str = "None",
    save: str | None = None,
) -> pd.DataFrame:
    """
    Plot a metric per cell type as boxplots, with one panel per segmentation method.

    Parameters
    ----------
    method_to_segtraq : dict of str to SegTraQ
        Segmentation methods to plot, mapping each method name to its SegTraQ object.
    celltype_col : str
        Column of `obs` with the cell types.
    value_key : str
        Column of `obs` with the values to plot.
    method_palette : dict of str to str or None, default=None
        Colors of the segmentation methods. If None, a default palette is used.
    x_order : list of str or None, default=None
        Order of the cell types on the x-axis. If None, they are sorted alphabetically.
    table_key : str, default='table'
        Key of the cell x gene table in `sdata.tables`.
    title : str or None, default=None
        Title of the figure. If None, no title is set.
    dropna : bool, default=True
        Whether to drop cells without a value.
    missing_label : str, default='None'
        Label of cells without a cell type.
    save : str or None, default=None
        Path of the file to save the figure to. If None, the figure is shown.

    Returns
    -------
    pd.DataFrame
        Plotted values, with the columns `Segmentation Method`, `Cell Type`, `value` and
        `variable`.
    """
    method_to_adata = {method: stq.sdata.tables[table_key] for method, stq in method_to_segtraq.items()}

    box_df = build_obs_box_df(method_to_adata, celltype_col, value_key, dropna, missing_label)
    if box_df.empty:
        raise ValueError("box_df is empty.")

    if x_order is None:
        x_order = sorted(box_df["Cell Type"].unique().tolist())

    value_key = box_df["variable"].iloc[0] if "variable" in box_df.columns else "value"

    method_order = [m for m in method_to_adata.keys() if m in box_df["Segmentation Method"].unique()]
    method_order += [m for m in box_df["Segmentation Method"].unique() if m not in method_order]
    n_methods = len(method_order)
    if n_methods == 0:
        raise ValueError("No methods found in box_df.")

    if method_palette is None:
        method_palette = {m: plt.get_cmap("tab10")(i % 10) for i, m in enumerate(method_order)}

    fig_width = max(10, 0.8 * len(x_order))
    height_per_row = 4
    fig, axes = plt.subplots(
        nrows=n_methods,
        ncols=1,
        figsize=(fig_width, height_per_row * n_methods),
        sharex=True,  # shared categories across panels
        sharey=False,  # independent y-axes
    )
    if n_methods == 1:
        axes = [axes]

    for ax, method in zip(axes, method_order, strict=False):
        df_m = box_df[box_df["Segmentation Method"] == method]
        if df_m.empty:
            ax.axis("off")
            ax.set_title(f"{method} (no data)")
            continue

        color = method_palette.get(method, None) if method_palette is not None else None

        sns.boxplot(data=df_m, x="Cell Type", y="value", order=x_order, color=color, ax=ax)

        ax.set_ylabel(value_key)
        ax.set_title(method)

    # Hide x tick labels on all but the bottom axis *without* clearing shared labels
    for ax in axes[:-1]:
        ax.tick_params(axis="x", which="both", labelbottom=False)
        ax.set_xlabel("")

    # Format bottom axis labels
    axes[-1].set_xlabel("Cell Type")
    plt.setp(axes[-1].get_xticklabels(), rotation=45, ha="right")

    if title:
        fig.suptitle(title, y=0.995)
        fig.subplots_adjust(top=0.93)

    fig.tight_layout()

    if save is not None:
        output_path = Path(save)
        output_path.parent.mkdir(parents=True, exist_ok=True)  # create the folder of the file, not the file path
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
    else:
        plt.show()

    # return the dataframe for convenience
    return box_df


def contamination_matrix(
    segtraq_obj,
    table_key: str = "table",
    min_evaluable_cells: int = 10,
    sizes: tuple[float, float] = (5, 150),
    cmap: str = "viridis",
    vmax: float | None = None,
    title: str | None = None,
    ax: plt.Axes | None = None,
    save: str | None = None,
) -> pd.DataFrame:
    """
    Bubble plot of the contamination strength between cell types.

    Each bubble is a source-target pair of cell types. The color shows the mean contamination
    strength of target cells by the source cell type, and the size the number of target cells
    for which this contamination could be evaluated. Pairs with fewer than `min_evaluable_cells`
    evaluable target cells, or without a value, are not shown.

    Requires the matrices `contamination_strength_matrix` and `contamination_evaluable_cells_matrix`
    in `uns`, which `contamination_strength` (or `run_supervised`) stores.

    Parameters
    ----------
    segtraq_obj : SegTraQ or SpatialData
        SegTraQ object (or SpatialData object) on which `contamination_strength` was run.
    table_key : str, default='table'
        Key of the cell x gene table in `sdata.tables`.
    min_evaluable_cells : int, default=10
        Pairs with fewer evaluable target cells are not shown.
    sizes : tuple of float, default=(5, 150)
        Bubble area (in points^2) for the smallest and the largest number of evaluable cells, with
        linear scaling in between.
    cmap : str, default='viridis'
        Colormap of the contamination strength.
    vmax : float or None, default=None
        Upper limit of the color scale. If None, the largest shown value is used.
    title : str or None, default=None
        Title of the plot.
    ax : matplotlib.axes.Axes or None, default=None
        Axes to draw on. If None, a new figure is created and shown (or saved).
    save : str or None, default=None
        Path of the file to save the figure to. If None and `ax` is None, the figure is shown.

    Returns
    -------
    pd.DataFrame
        One row per shown pair with the columns `source`, `target`, `contamination_strength` and
        `evaluable_cells`.
    """
    sdata = segtraq_obj.sdata if hasattr(segtraq_obj, "sdata") else segtraq_obj
    uns = sdata.tables[table_key].uns
    missing = [k for k in ("contamination_strength_matrix", "contamination_evaluable_cells_matrix") if k not in uns]
    if missing:
        raise ValueError(f"{missing} not found in `uns`. Run `contamination_strength` (or `run_supervised`) first.")

    strength = pd.DataFrame(uns["contamination_strength_matrix"])
    n_eval = pd.DataFrame(uns["contamination_evaluable_cells_matrix"]).reindex(
        index=strength.index, columns=strength.columns
    )
    sources, targets = list(strength.index), list(strength.columns)

    df = pd.DataFrame(
        {
            "source": np.repeat(sources, len(targets)),
            "target": np.tile(targets, len(sources)),
            "contamination_strength": strength.to_numpy(float).ravel(),
            "evaluable_cells": n_eval.to_numpy(float).ravel(),
        }
    )
    df = df[(df["evaluable_cells"] >= min_evaluable_cells) & df["contamination_strength"].notna()]
    df = df.reset_index(drop=True)
    if df.empty:
        warnings.warn(f"No source-target pair has at least {min_evaluable_cells} evaluable target cells.", stacklevel=2)

    own_figure = ax is None
    if own_figure:
        fig, ax = plt.subplots(figsize=(0.35 * len(targets) + 3.5, 0.35 * len(sources) + 1.5))
    else:
        fig = ax.figure

    color_norm = plt.Normalize(0, vmax if vmax is not None else (df["contamination_strength"].max() if len(df) else 1))
    n_min = df["evaluable_cells"].min() if len(df) else 0
    n_max = df["evaluable_cells"].max() if len(df) else 1

    def area(n):
        frac = (np.asarray(n, float) - n_min) / (n_max - n_min) if n_max > n_min else np.ones_like(n, float)
        return sizes[0] + frac * (sizes[1] - sizes[0])

    x = df["target"].map({t: i for i, t in enumerate(targets)})
    y = df["source"].map({s: i for i, s in enumerate(sources)})
    points = ax.scatter(
        x,
        y,
        s=area(df["evaluable_cells"]),
        c=df["contamination_strength"],
        cmap=cmap,
        norm=color_norm,
        edgecolors="black",
        linewidths=0.4,
    )

    # keep the full grid of cell types, sources from top to bottom
    ax.set_xticks(range(len(targets)), targets, rotation=90)
    ax.set_yticks(range(len(sources)), sources)
    ax.set_xlim(-0.5, len(targets) - 0.5)
    ax.set_ylim(len(sources) - 0.5, -0.5)
    ax.set_xlabel("Target cell type")
    ax.set_ylabel("Source cell type")
    if title is not None:
        ax.set_title(title)

    fig.colorbar(points, ax=ax, label="Contamination strength", shrink=0.6, anchor=(0, 1))

    # legend for the bubble sizes
    if len(df):
        levels = MaxNLocator(3, integer=True).tick_values(n_min, n_max)
        levels = np.unique(np.r_[n_min, levels[(levels > n_min) & (levels <= n_max)]])
        handles = [
            plt.scatter([], [], s=area(v), c="white", edgecolors="black", linewidths=0.4, label=f"{v:g}")
            for v in levels
        ]
        ax.legend(
            handles=handles,
            title="Evaluable cells",
            loc="lower left",
            bbox_to_anchor=(1.02, 0),
            frameon=False,
            labelspacing=1.0,
        )

    if save is not None:
        fig.savefig(save, dpi=300, bbox_inches="tight")
    elif own_figure:
        plt.show()

    return df


def metric_by_depth(
    method_to_segtraq: dict[str, object],
    metrics: Mapping[str, str] | list[str],
    directions: Mapping[str, int] | None = None,
    n_bins: int = 8,
    min_cells: int = 30,
    depth_key: str = "transcript_count",
    table_key: str = "table",
    save: str | None = None,
) -> pd.DataFrame:
    """
    Compare per-cell metrics between segmentation methods at matched numbers of transcripts per cell.

    Many metrics depend on the number of transcripts per cell, so a method with larger cells can look
    worse only because its cells contain more transcripts. The cells of all methods are pooled and
    split into `n_bins` bins with the same number of cells (quantiles of `depth_key`). Within each
    bin, the mean of each metric is shown per method, with a 95 % confidence interval. The size of
    each dot shows the percentage of the method's cells in that bin.

    Parameters
    ----------
    method_to_segtraq : dict of str to SegTraQ
        Segmentation methods to plot, mapping each method name to its SegTraQ object.
    metrics : dict of str to str, or list of str
        Columns of `obs` to plot, optionally mapped to a label for the panel title.
    directions : dict of str to int or None, default=None
        +1 if higher is better, -1 if lower is better, per metric; shown as an arrow in the title.
    n_bins : int, default=8
        Number of depth bins (quantiles of the pooled cells).
    min_cells : int, default=30
        Bins in which a method has fewer cells with a value are not shown.
    depth_key : str, default='transcript_count'
        Column of `obs` with the number of transcripts per cell.
    table_key : str, default='table'
        Key of the cell x gene table in `sdata.tables`.
    save : str or None, default=None
        Path of the file to save the figure to. If None, the figure is shown.

    Returns
    -------
    pd.DataFrame
        One row per method, metric and bin with the columns `method`, `metric`, `bin`,
        `transcripts_per_cell` (median of the bin), `mean`, `sem`, `n_values` and `percent_of_cells`.
    """
    labels = dict(metrics) if isinstance(metrics, Mapping) else {m: m for m in metrics}
    directions = dict(directions or {})
    cells = []
    for method, stq in method_to_segtraq.items():
        obs = stq.sdata.tables[table_key].obs
        missing = [k for k in [depth_key, *labels] if k not in obs]
        if missing:
            raise KeyError(f"Columns {missing} not found in obs of {method!r}.")
        cells.append(obs[[depth_key, *labels]].apply(pd.to_numeric, errors="coerce").assign(method=method))
    cells = pd.concat(cells, ignore_index=True)

    edges = np.unique(np.quantile(cells[depth_key].dropna(), np.linspace(0, 1, n_bins + 1)))
    cells["bin"] = pd.cut(cells[depth_key], edges, include_lowest=True)
    bin_center = cells.groupby("bin", observed=True)[depth_key].median()
    share = cells.groupby(["method", "bin"], observed=True).size() / cells.groupby("method").size()

    rows = []
    for column in labels:
        stats = cells.groupby(["method", "bin"], observed=True)[column].agg(["mean", "sem", "count"]).reset_index()
        stats = stats[stats["count"] >= min_cells]
        stats["metric"] = column
        stats["transcripts_per_cell"] = stats["bin"].map(bin_center).astype(float)
        stats["percent_of_cells"] = [
            100 * share.loc[(m, b)] for m, b in zip(stats["method"], stats["bin"], strict=True)
        ]
        rows.append(stats.rename(columns={"count": "n_values"}))
    result = pd.concat(rows, ignore_index=True)[
        ["method", "metric", "bin", "transcripts_per_cell", "mean", "sem", "n_values", "percent_of_cells"]
    ]

    fig, axes = plt.subplots(1, len(labels), figsize=(3.4 * len(labels), 3.2), sharex=True, squeeze=False)
    colors = {m: plt.get_cmap("tab10")(i % 10) for i, m in enumerate(method_to_segtraq)}
    dot_area = lambda percent: 8 * np.asarray(percent, float)  # noqa: E731  (area in points^2)
    for ax, (column, label) in zip(axes[0], labels.items(), strict=True):
        for method in method_to_segtraq:
            df = result[(result["metric"] == column) & (result["method"] == method)]
            x, y, ci = df["transcripts_per_cell"], df["mean"], 1.96 * df["sem"]
            ax.plot(x, y, color=colors[method], lw=1, label=method)
            ax.fill_between(x, y - ci, y + ci, color=colors[method], alpha=0.2, lw=0)
            ax.scatter(x, y, s=dot_area(df["percent_of_cells"]), color=colors[method], zorder=3, lw=0)
        arrow = {1: " ↑", -1: " ↓"}.get(directions.get(column), "")
        ax.set(xscale="log", xlabel="Transcripts per cell", title=f"{label}{arrow}")
        ax.spines[["top", "right"]].set_visible(False)

    method_legend = axes[0][0].legend(frameon=False, loc="best")
    levels = [p for p in (5, 15, 30) if p <= result["percent_of_cells"].max() + 5]
    size_handles = [plt.scatter([], [], s=dot_area(p), color="0.5", lw=0, label=f"{p} %") for p in levels]
    axes[0][-1].legend(
        handles=size_handles, title="Cells of the method", frameon=False, loc="upper left", bbox_to_anchor=(1.02, 1)
    )
    axes[0][0].add_artist(method_legend)
    fig.tight_layout()

    if save is not None:
        output_path = Path(save)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
    else:
        plt.show()
    return result


def sample_anomaly_scores(
    metrics: pd.DataFrame,
    directions: dict[str, int],
    labels: Mapping[str, str] | None = None,
    n_seeds: int = 200,
    n_trees: int = 300,
    clip_good: float | None = 0.0,
    z_lim: float = 2.5,
    sample_label: str = "Sample",
    save: str | None = None,
) -> tuple[pd.DataFrame, pd.Series, plt.Figure]:
    """
    Rank samples by how much their summary metrics deviate towards poor quality, and plot the result.

    Each metric is converted to a robust z-score, (x - median) / MAD across samples, with the MAD
    scaled to the standard deviation of a normal distribution, and multiplied by its direction, so
    that positive values are better than the median. Missing values are set to 0 (the median). Values
    above `clip_good` are set to `clip_good`, so that only poor quality counts. An isolation forest
    then scores how isolated each sample is; scores are averaged over `n_seeds` forests.

    The figure shows the z-scores of each sample (columns) as a heatmap, sorted by the anomaly score
    (bars above).

    The isolation forest assumes that most samples are typical. Use it on many samples (tens or
    more), after removing samples that fail a basic filter such as too few transcripts per cell.

    Parameters
    ----------
    metrics : pd.DataFrame
        One row per sample, one column per summary metric (e.g. sample-level values from
        `table.uns` or means of per-cell values from `table.obs`).
    directions : dict of str to int
        Metrics to use (columns of `metrics`) and their direction: +1 if higher is better, -1 if
        lower is better.
    labels : dict of str to str or None, default=None
        Row labels of the heatmap per metric. If None, the column names are used.
    n_seeds : int, default=200
        Number of isolation forests with different random seeds.
    n_trees : int, default=300
        Number of trees per forest.
    clip_good : float or None, default=0.0
        Upper limit of the z-scores passed to the isolation forest. None keeps
        deviations in both directions.
    z_lim : float, default=2.5
        The color scale of the heatmap is clipped at +-`z_lim`.
    sample_label : str, default='Sample'
        Label of the x-axis.
    save : str or None, default=None
        Path of the file to save the figure to. If None, the figure is shown.

    Returns
    -------
    z : pd.DataFrame
        Direction-corrected z-scores (samples x metrics), before clipping and filling.
    anomaly_score : pd.Series
        Mean anomaly score per sample; higher is more anomalous (about 0.5 is typical).
    fig : matplotlib.figure.Figure
        The figure.
    """
    z, anomaly = _sample_anomaly_scores(metrics, directions, n_seeds=n_seeds, n_trees=n_trees, clip_good=clip_good)
    labels = dict(labels or {})
    order = anomaly.sort_values(ascending=False).index

    fig, (ax_bar, ax_heat) = plt.subplots(
        2,
        1,
        figsize=(max(5, 0.3 * len(order) + 2), 1.2 + 0.3 * len(directions)),
        sharex=True,
        gridspec_kw={"height_ratios": [1, max(1, 0.3 * len(directions))], "hspace": 0.05},
    )
    ax_bar.bar(range(len(order)), anomaly[order], color="#99a3b5")
    ax_bar.set_ylabel("Anomaly\nscore")
    ax_bar.spines[["top", "right"]].set_visible(False)
    im = ax_heat.imshow(z.loc[order].T.to_numpy(float), aspect="auto", cmap="PiYG", vmin=-z_lim, vmax=z_lim)
    ax_heat.set_xticks(range(len(order)), [str(s) for s in order], rotation=90)
    ax_heat.set_yticks(range(len(directions)), [labels.get(m, m) for m in directions])
    ax_heat.set_xlabel(sample_label)
    fig.colorbar(im, ax=[ax_bar, ax_heat], shrink=0.6, label="z-score (+ = better)")

    if save is not None:
        output_path = Path(save)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
    else:
        plt.show()
    return z, anomaly, fig


# Currently not used in the tutorials (docs/notebooks); keep or remove is still to be decided.
def transcript_distribution_across_space(
    sdata: sd.SpatialData,
    axes: str | tuple[str] | list[str] = ("x", "y"),
    filter_size: int = 21,
    points_key: str = "transcripts",
) -> plt.Axes | list[plt.Axes]:
    """
    Plot the number of transcripts along one or more spatial axes.

    The transcripts are counted in bins of one coordinate unit, and the counts are smoothed with a
    moving average of `filter_size` bins.

    Parameters
    ----------
    sdata : SpatialData
        SpatialData object with the transcripts (`points`), the cell boundaries (`shapes`) and the
        cell x gene table (`tables`).
    axes : str, list of str or tuple of str, default=('x', 'y')
        Columns of `sdata.points[points_key]` to use as spatial axes.
    filter_size : int, default=21
        Width of the moving average in bins. Must be odd.
    points_key : str, default='transcripts'
        Key of the transcripts in `sdata.points`.

    Returns
    -------
    matplotlib.axes.Axes or list of matplotlib.axes.Axes
        The Axes containing the plot(s). Returns a single Axes if a single
        axis string was passed, otherwise a list.

    Raises
    ------
    ValueError
        If an axis is not a column of `sdata.points[points_key]`.
    """
    # ── 0. Handle inputs ─────────────────────────────────────────────────────
    single = isinstance(axes, str)
    axes = [axes] if single else list(axes)

    # ── 1. Validate axes ─────────────────────────────────────────────────────
    points_df = sdata.points[points_key]
    available = list(points_df.columns)
    missing = [a for a in axes if a not in available]
    if missing:
        raise ValueError(
            f"Requested axis/axes {missing} not found in '{points_key}'. "
            f"Available columns are: {available}. Please set the axes parameter accordingly."
        )

    # ── 2. Create subplots ───────────────────────────────────────────────────
    n = len(axes)
    fig, ax_list = plt.subplots(n, 1, figsize=(9, 4 * n), squeeze=False)
    ax_list = ax_list[:, 0]  # shape (n,)

    # ── 3. Plot each axis ────────────────────────────────────────────────────
    assert filter_size > 0, "Filter size must be positive."
    assert filter_size % 2 == 1, "Filter size should be odd for symmetric smoothing."

    for ax, axis in zip(ax_list, axes, strict=False):
        coords = points_df[axis].compute()

        n_bins = int(coords.max() - coords.min()) + 1
        counts, bin_edges = np.histogram(coords, bins=n_bins)
        bin_centres = 0.5 * (bin_edges[:-1] + bin_edges[1:])

        smoothed = uniform_filter1d(counts.astype(float), size=filter_size)

        ax.plot(bin_centres, smoothed, color="steelblue", linewidth=1.4, label=f"Smoothed (filter={filter_size})")
        ax.set_xlabel(axis)
        ax.set_ylabel("Transcript count")
        ax.set_title(f"Transcript distribution along {axis}")
        ax.legend(fontsize=8)
        ax.set_xlim(bin_centres[0], bin_centres[-1])

    plt.tight_layout()
    return ax_list[0] if single else list(ax_list)


# Currently not used in the tutorials (docs/notebooks); keep or remove is still to be decided.
def feature_distribution_across_space(
    sdata: sd.SpatialData,
    features: str | tuple[str] | list[str],
    axes: tuple[str] | list[str] = ("centroid_x", "centroid_y"),
    filter_size: int = 21,
    tables_key: str = "table",
) -> list[list[plt.Axes]]:
    """
    Plot one or more columns of `obs` along one or more spatial axes.

    For each column and axis, the mean value of the cells is computed in bins of one coordinate unit
    and smoothed with a moving average of `filter_size` bins. One subplot is drawn per column and
    axis.

    Parameters
    ----------
    sdata : SpatialData
        SpatialData object with the transcripts (`points`), the cell boundaries (`shapes`) and the
        cell x gene table (`tables`).
    features : str, list of str or tuple of str
        Columns of `obs` to plot.
    axes : list of str or tuple of str, default=('centroid_x', 'centroid_y')
        Columns of `obs` to use as spatial axes.
    filter_size : int, default=21
        Width of the moving average in bins. Must be odd.
    tables_key : str, default='table'
        Key of the cell x gene table in `sdata.tables`.

    Returns
    -------
    list of list of matplotlib.axes.Axes
        Nested list of shape [n_features][n_axes].

    Raises
    ------
    ValueError
        If a feature or axis is not a column of `obs`.
    """
    # ── 0. Handle inputs ─────────────────────────────────────────────────────
    features = [features] if isinstance(features, str) else list(features)
    axes = list(axes)

    # ── 1. Validate ──────────────────────────────────────────────────────────
    adata = sdata.tables[tables_key]
    obs_cols = list(adata.obs.columns)

    missing_axes = [a for a in axes if a not in obs_cols]
    if missing_axes:
        raise ValueError(
            f"Axis column(s) {missing_axes} not found in obs. "
            f"Available columns are: {obs_cols}. "
            f"Please set the axes parameter accordingly."
        )

    missing_features = [f for f in features if f not in obs_cols]
    if missing_features:
        raise ValueError(
            f"Feature(s) {missing_features} not found in obs. "
            f"Available columns are: {obs_cols}. "
            f"Please set the features parameter accordingly."
        )

    # we want to only plot numeric features,
    # but we allow automatic conversion of non-numeric columns that can be converted to numeric
    # (e.g. categorical columns with numeric categories, such as FOV labels '1', '2', '3' etc.)
    non_numeric = [f for f in features if not pd.api.types.is_numeric_dtype(adata.obs[f])]

    if non_numeric:
        non_convertible = []
        for f in non_numeric:
            try:
                pd.to_numeric(adata.obs[f])
            except (ValueError, TypeError):
                non_convertible.append(f)

        if non_convertible:
            raise ValueError(
                f"Feature(s) {non_convertible} are not numeric and could not be converted. "
                f"Please provide only numerical features."
            )

    # convert locally, so that `obs` of the user is not changed
    values = {f: pd.to_numeric(adata.obs[f]).to_numpy(dtype=float) for f in features}

    # ── 2. Create subplot grid (n_features rows × n_axes cols) ───────────────
    n_feat = len(features)
    n_axes = len(axes)
    fig, ax_grid = plt.subplots(
        n_feat,
        n_axes,
        figsize=(6 * n_axes, 4 * n_feat),
        squeeze=False,
    )

    assert filter_size > 0, "Filter size must be positive."
    assert filter_size % 2 == 1, "Filter size should be odd for symmetric smoothing."

    # ── 3. Fill grid ─────────────────────────────────────────────────────────
    for row, feature in enumerate(features):
        feature_vals = values[feature]
        if np.isnan(feature_vals).all():
            raise ValueError(f"Feature '{feature}' has no values (all NaN).")

        for col, axis in enumerate(axes):
            ax = ax_grid[row, col]
            coords = adata.obs[axis].to_numpy(dtype=float)

            # Drop NaN centroids
            n_invalid = np.isnan(coords).sum()
            if n_invalid > 0:
                warnings.warn(
                    f"{n_invalid}/{len(coords)} cells have NaN coordinates in "
                    f"'{axis}' and will be excluded from plotting.",
                    stacklevel=2,
                )
            # Cells without a value of the feature (common for SegTraQ metrics) are left out; a single
            # NaN would otherwise make the mean of its whole bin NaN.
            valid_mask = ~np.isnan(coords) & ~np.isnan(feature_vals)
            coords = coords[valid_mask]
            feature_vals_ax = feature_vals[valid_mask]

            n_bins = int(coords.max() - coords.min()) + 1
            bin_edges = np.linspace(coords.min(), coords.max(), n_bins + 1)
            bin_centres = 0.5 * (bin_edges[:-1] + bin_edges[1:])

            bin_indices = np.clip(np.digitize(coords, bin_edges[:-1]) - 1, 0, n_bins - 1)
            bin_sums = np.bincount(bin_indices, weights=feature_vals_ax, minlength=n_bins)
            bin_counts = np.bincount(bin_indices, minlength=n_bins)

            with np.errstate(invalid="ignore"):
                bin_means = np.where(bin_counts > 0, bin_sums / bin_counts, np.nan)

            nans = np.isnan(bin_means)
            if nans.any():
                bin_means[nans] = np.interp(
                    np.flatnonzero(nans),
                    np.flatnonzero(~nans),
                    bin_means[~nans],
                )

            smoothed = uniform_filter1d(bin_means, size=filter_size)

            ax.plot(bin_centres, smoothed, color="steelblue", linewidth=1.4, label=f"Smoothed (filter={filter_size})")
            ax.set_xlabel(axis)
            ax.set_ylabel(feature)
            ax.set_title(f"{feature} along {axis}")
            ax.legend(fontsize=8)
            ax.set_xlim(bin_centres[0], bin_centres[-1])

    plt.tight_layout()
    return ax_grid.tolist()
