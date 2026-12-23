import warnings
from collections.abc import Callable
from typing import Any, Literal

import numpy as np
import ovrlpy
import spatialdata as sd
from anndata import AnnData

from . import bl, cs, pl, ps, rs, sp, vl
from ._progress import _StepProgress
from .constants import (
    DEFAULT_CONTROL_PREFIXES,
    DEFAULT_EXCLUDE_GENE_PREFIXES,
    DEFAULT_FILTER_KWARGS,
    SEGTRAQ_CELL_ID_KEY,
    SUPPORTED_IMAGE_FEATURES,
)
from .utils import (
    _check_reserved_kwargs,
    _filter_control_and_low_quality_transcripts,
    _get_segtraq_markers,
    _nucleus_shapes_status,
    _require_reference,
    _store_segtraq_markers,
    validate_spatialdata,
)
from .utils import filter_cells as _filter_cells
from .utils import markers_from_reference as _markers_from_reference
from .utils import run_label_transfer as _run_label_transfer


class SegTraQ:
    def __init__(
        self,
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
        points_qv_key: str | None = "qv",
        points_background_id: str | int | None = "UNASSIGNED",
        points_x_key: str = "x",
        points_y_key: str = "y",
        points_z_key: str | None = "z",
        points_gene_key: str = "feature_name",
        shapes_key: str = "cell_boundaries",
        shapes_cell_id_key: str | None = "cell_id",
        nucleus_shapes_key: str | None = "nucleus_boundaries",
        nucleus_shapes_cell_id_key: str | None = "cell_id",
        filter_low_quality_transcripts: bool = True,
        filter_kwargs: dict | None = None,  # setting this to None avoids having mutable default arguments
    ):
        """
        Create a SegTraQ object, the main interface for computing the metrics.

        The default keys match Xenium output; pass other keys for other technologies. Control probes and
        low-quality transcripts are removed when the object is created (see
        `filter_low_quality_transcripts` and `filter_kwargs`).

        Parameters
        ----------
        sdata : SpatialData
            SpatialData object with the transcripts (`points`), the cell boundaries (`shapes`) and
            the cell x gene table (`tables`).
        images_key : str or None, default='morphology_focus'
            Key in `sdata.images` of a nuclear or morphology image (e.g., DAPI). No metric needs an
            image; it is used for plots and to segment nuclei with `segtraq.cellpose` if no
            nucleus boundaries are available. If None, no image is expected.
        tables_key : str, default='table'
            Key of the cell x gene table in `sdata.tables`.
        tables_cell_id_key : str, default='cell_id'
            Column in `sdata.tables[tables_key].obs` with the cell IDs.
        tables_area_key : str or None, default='cell_area'
            Column in `sdata.tables[tables_key].obs` with the cell areas. If None, the areas are
            computed from the cell boundaries and stored as `cell_area`.
        tables_centroid_x_key : str or None, default='x_centroid'
            Column in `sdata.tables[tables_key].obs` with the x coordinate of the cell centroids. If
            this or `tables_centroid_y_key` is None, the centroids are computed from the cell
            boundaries and stored as `centroid_x` and `centroid_y`.
        tables_centroid_y_key : str or None, default='y_centroid'
            Column in `sdata.tables[tables_key].obs` with the y coordinate of the cell centroids. See
            `tables_centroid_x_key`.
        tables_gene_key : str or None, default=None
            Column in `sdata.tables[tables_key].var` with the gene names. If None, `var_names` are
            used.
        tables_raw_counts_layer : str or None, default=None
            Layer of `sdata.tables[tables_key]` with the raw counts. If None, `X` is used if it
            contains counts.
        points_key : str, default='transcripts'
            Key of the transcripts in `sdata.points`.
        points_cell_id_key : str, default='cell_id'
            Column in `sdata.points[points_key]` with the ID of the cell that each transcript is
            assigned to.
        points_qv_key : str or None, default='qv'
            Column in `sdata.points[points_key]` with the quality value of each transcript.
            Ignored if `filter_low_quality_transcripts` is False or `min_qv` is None.
        points_background_id : str, int or None, default='UNASSIGNED'
            Cell ID of transcripts that are not assigned to a cell. If None, transcripts with a
            missing cell ID are unassigned.
        points_x_key : str, default='x'
            Column in `sdata.points[points_key]` with the x coordinate of each transcript.
        points_y_key : str, default='y'
            Column in `sdata.points[points_key]` with the y coordinate of each transcript.
        points_z_key : str or None, default='z'
            Column in `sdata.points[points_key]` with the z coordinate of each transcript. If None,
            the data are treated as 2D.
        points_gene_key : str, default='feature_name'
            Column in `sdata.points[points_key]` with the gene name of each transcript.
        shapes_key : str, default='cell_boundaries'
            Key of the cell boundaries in `sdata.shapes`.
        shapes_cell_id_key : str or None, default='cell_id'
            Index name or column of `sdata.shapes[shapes_key]` with the cell IDs (a column is set as
            the index). If None, the index is assumed to contain the cell IDs and is renamed to
            `segtraq_id`.
        nucleus_shapes_key : str or None, default='nucleus_boundaries'
            Key of the nucleus boundaries in `sdata.shapes`. If None, the metrics that need nuclei
            are skipped; nuclei can be segmented with `segtraq.cellpose`.
        nucleus_shapes_cell_id_key : str or None, default='cell_id'
            Index name or column of `sdata.shapes[nucleus_shapes_key]` with the cell IDs (a column is
            set as the index). If None, as for `shapes_cell_id_key`.
        filter_low_quality_transcripts : bool, default=True
            Whether to filter out low-quality and control transcripts that would otherwise skew metrics.
        filter_kwargs : dict or None, default=None
            If `filter_low_quality_transcripts` is True, these keyword arguments are forwarded
            to the filtering function.
            Possible keys are `min_qv`, `control_prefixes`, `extra_control_prefixes` and `inplace`
            (see :meth:`filter_control_and_low_quality_transcripts`); other keys raise an error. To
            remove further control probes, add their prefixes, e.g.
            ``filter_kwargs={'extra_control_prefixes': ['SystemControl']}``.

        Notes
        -----
        The functions of each module can be called from the object with its keys, e.g.
        `st.bl.num_cells()`. `run_baseline`, `run_region_similarity`, `run_volume`,
        `run_cluster_separability`, `run_supervised` and `run_point_statistics` run all metrics of a
        module, and `run_all` runs all modules.
        """

        # Validate spatialdata object
        validate_spatialdata(
            sdata,
            images_key=images_key,
            tables_key=tables_key,
            tables_cell_id_key=tables_cell_id_key,
            tables_area_key=tables_area_key,
            tables_centroid_x_key=tables_centroid_x_key,
            tables_centroid_y_key=tables_centroid_y_key,
            tables_gene_key=tables_gene_key,
            tables_raw_counts_layer=tables_raw_counts_layer,
            points_key=points_key,
            points_cell_id_key=points_cell_id_key,
            points_background_id=points_background_id,
            points_x_key=points_x_key,
            points_y_key=points_y_key,
            points_z_key=points_z_key,
            points_gene_key=points_gene_key,
            shapes_key=shapes_key,
            shapes_cell_id_key=shapes_cell_id_key,
            nucleus_shapes_key=nucleus_shapes_key,
            nucleus_shapes_cell_id_key=nucleus_shapes_cell_id_key,
        )

        # optionally filter out low-quality and control transcripts that would otherwise skew metrics
        if filter_low_quality_transcripts:
            unknown = set(filter_kwargs or {}) - set(DEFAULT_FILTER_KWARGS)
            if unknown:
                raise ValueError(
                    f"Unknown key(s) in filter_kwargs: {sorted(unknown)}. "
                    f"Possible keys: {sorted(DEFAULT_FILTER_KWARGS)}."
                )
            resolved_kwargs = {**DEFAULT_FILTER_KWARGS, **(filter_kwargs or {})}
            # by default, this modifies the input SpatialData object in-place and
            # issues a warning about this
            sdata_new = _filter_control_and_low_quality_transcripts(
                sdata,
                min_qv=resolved_kwargs["min_qv"],
                control_prefixes=resolved_kwargs["control_prefixes"],
                extra_control_prefixes=resolved_kwargs["extra_control_prefixes"],
                points_key=points_key,
                points_gene_key=points_gene_key,
                points_qv_key=points_qv_key,
                points_cell_id_key=points_cell_id_key,
                points_background_id=points_background_id,
                tables_key=tables_key,
                tables_cell_id_key=tables_cell_id_key,
                tables_gene_key=tables_gene_key,
                inplace=resolved_kwargs["inplace"],
            )
        else:
            sdata_new = sdata

        self.sdata = sdata_new

        self.images_key = images_key

        self.tables_key = tables_key
        self.tables_cell_id_key = tables_cell_id_key

        # if these are set to None, the validate_spatialdata automatically computes them
        self.tables_area_key = tables_area_key if tables_area_key is not None else "cell_area"
        self.tables_centroid_x_key = tables_centroid_x_key if tables_centroid_x_key is not None else "centroid_x"
        self.tables_centroid_y_key = tables_centroid_y_key if tables_centroid_y_key is not None else "centroid_y"

        self.tables_gene_key = tables_gene_key
        self.tables_raw_counts_layer = tables_raw_counts_layer

        self.points_key = points_key
        self.points_cell_id_key = points_cell_id_key
        self.points_qv_key = points_qv_key
        self.points_background_id = points_background_id
        self.points_x_key = points_x_key
        self.points_y_key = points_y_key
        self.points_z_key = points_z_key
        self.points_gene_key = points_gene_key

        self.shapes_key = shapes_key
        self.nucleus_shapes_key = nucleus_shapes_key
        self.shapes_cell_id_key = shapes_cell_id_key if shapes_cell_id_key is not None else SEGTRAQ_CELL_ID_KEY
        self.nucleus_shapes_cell_id_key = (
            nucleus_shapes_cell_id_key if nucleus_shapes_cell_id_key is not None else SEGTRAQ_CELL_ID_KEY
        )

        self.bl = _BLFacade(self)
        self.rs = _RSFacade(self)
        self.cs = _CSFacade(self)
        self.vl = _VLFacade(self)
        self.sp = _SPFacade(self)
        self.ps = _PSFacade(self)
        self.pl = _PLFacade(self)

    def run_baseline(
        self,
        inplace: bool = True,
        *,
        morphological_kwargs: dict | None = None,
        _leave: bool = True,
    ):
        """
        Run baseline (bl) metrics.

        Runs, in order:

        1) number of cells
        2) number of transcripts
        3) number of genes
        4) % unassigned transcripts
        5) % unassigned transcripts per gene
        6) transcripts per cell
        7) genes per cell
        8) mean transcripts per detected gene per cell
        9) morphological features
        10) transcript density

        Progress is reported via tqdm unless disabled through `segtraq.settings.progress`.

        Parameters
        ----------
        inplace : bool, default=True
            If True, store the results in `uns` (sample-level metrics), `obs` (per cell) and `var`
            (per gene) of `sdata.tables[tables_key]` (see the module functions) and return None. If
            False, return them in a dict.
        morphological_kwargs : dict or None, default=None
            Extra keyword arguments for :func:`segtraq.bl.morphological_features`.

        Returns
        -------
        None or dict
            If `inplace=True`, returns None; the results are stored in `uns` (sample-level metrics),
            `obs` (per cell) and `var` (per gene) of `sdata.tables[tables_key]`.
            If `inplace=False`, returns a dict with keys:

            - `'num_cells'`
            - `'num_transcripts'`
            - `'num_genes'`
            - `'perc_unassigned_transcripts'`
            - `'perc_unassigned_transcripts_per_gene'`
            - `'transcripts_per_cell'`
            - `'genes_per_cell'`
            - `'mean_transcripts_per_gene_per_cell'`
            - `'morphological_features'`
            - `'transcript_density'`
        """
        morphological_kwargs = {} if morphological_kwargs is None else dict(morphological_kwargs)

        _check_reserved_kwargs("morphological_kwargs", morphological_kwargs, {"inplace"})

        with _StepProgress(total=10, desc="Baseline", leave=_leave) as p:
            with p.step("number of cells"):
                nc = self.bl.num_cells(inplace=inplace)
            with p.step("number of transcripts"):
                nt = self.bl.num_transcripts(inplace=inplace)
            with p.step("number of genes"):
                ng = self.bl.num_genes(inplace=inplace)
            with p.step("% unassigned transcripts"):
                pu = self.bl.perc_unassigned_transcripts(inplace=inplace)

            with p.step("% unassigned transcripts per gene"):
                pu_pg = self.bl.perc_unassigned_transcripts_per_gene(inplace=inplace)

            with p.step("transcripts per cell"):
                tpc = self.bl.transcripts_per_cell(inplace=inplace)
            with p.step("genes per cell"):
                gpc = self.bl.genes_per_cell(inplace=inplace)
            with p.step("mean transcripts per gene per cell"):
                mtg = self.bl.mean_transcripts_per_gene_per_cell(inplace=inplace)
            with p.step("transcript density"):
                dens = self.bl.transcript_density(inplace=inplace)

            with p.step("morphological features"):
                morph = self.bl.morphological_features(inplace=inplace, **morphological_kwargs)

        if inplace:
            return None

        return {
            "num_cells": nc,
            "num_transcripts": nt,
            "num_genes": ng,
            "perc_unassigned_transcripts": pu,
            "perc_unassigned_transcripts_per_gene": pu_pg,
            "transcripts_per_cell": tpc,
            "genes_per_cell": gpc,
            "mean_transcripts_per_gene_per_cell": mtg,
            "morphological_features": morph,
            "transcript_density": dens,
        }

    def run_region_similarity(
        self,
        n_jobs: int | None = None,
        parallel_backend: str = "threading",
        inplace: bool = True,
        iou_kwargs: dict | None = None,
        similarity_nucleus_cell_kwargs: dict | None = None,
        similarity_nucleus_cytoplasm_kwargs: dict | None = None,
        border_admixture_score_kwargs: dict | None = None,
        _leave: bool = True,
    ):
        """
        Compute region similarity metrics and optionally merge them into the cell table.

        This runs, in order:

        1) matching between each cell and its best-matching nucleus
        2) similarity between per-cell expression and its matched nucleus
        3) similarity between the cell's nucleus-overlapping and cytoplasmic expression
        4) border admixture score

        Steps 1-3 require nucleus shapes. If `nucleus_shapes_key` is `None` or does not
        exist in `sdata.shapes`, a warning is raised, these steps are skipped, and only
        the border admixture score is computed.

        Progress is reported via tqdm unless disabled through `segtraq.settings.progress`.

        Parameters
        ----------
        n_jobs : int or None, default=None
            Number of CPU cores. If None, `segtraq.settings.n_jobs` is used (default 1); -1 uses all
            cores.
        parallel_backend : str, default='threading'
            Backend used by joblib for parallelization.
        inplace : bool, default=True
            If True, store the results in `sdata.tables[tables_key].obs` (see the module functions)
            and return None. If False, return them in a dict.
        iou_kwargs : dict or None, default=None
            Extra keyword arguments for :func:`segtraq.rs.match_nuclei_to_cells`.
        similarity_nucleus_cell_kwargs : dict or None, default=None
            Extra keyword arguments for :func:`segtraq.rs.similarity_nucleus_cell`.
        similarity_nucleus_cytoplasm_kwargs : dict or None, default=None
            Extra keyword arguments for :func:`segtraq.rs.similarity_nucleus_cytoplasm`.
        border_admixture_score_kwargs : dict or None, default=None
            Extra keyword arguments for :func:`segtraq.rs.border_admixture_score`.

        Returns
        -------
        None or dict
            If `inplace=True`, returns None; the results are stored in `sdata.tables[tables_key].obs`.
            If `inplace=False`, returns a dict of DataFrames with keys:

            - `'ious'` (nucleus matching)
            - `'similarity_nucleus_cell'`
            - `'similarity_nucleus_cytoplasm'`
            - `'border_admixture_score'`

            The first three are None without nucleus shapes.
        """
        iou_kwargs = {} if iou_kwargs is None else dict(iou_kwargs)
        similarity_nucleus_cell_kwargs = (
            {} if similarity_nucleus_cell_kwargs is None else dict(similarity_nucleus_cell_kwargs)
        )
        similarity_nucleus_cytoplasm_kwargs = (
            {} if similarity_nucleus_cytoplasm_kwargs is None else dict(similarity_nucleus_cytoplasm_kwargs)
        )
        border_admixture_score_kwargs = (
            {} if border_admixture_score_kwargs is None else dict(border_admixture_score_kwargs)
        )

        common = dict(n_jobs=n_jobs, parallel_backend=parallel_backend, inplace=inplace)

        _check_reserved_kwargs("iou_kwargs", iou_kwargs, common.keys())
        _check_reserved_kwargs("similarity_nucleus_cell_kwargs", similarity_nucleus_cell_kwargs, common.keys())
        _check_reserved_kwargs(
            "similarity_nucleus_cytoplasm_kwargs", similarity_nucleus_cytoplasm_kwargs, common.keys()
        )
        _check_reserved_kwargs("border_admixture_score_kwargs", border_admixture_score_kwargs, common.keys())

        has_nuclei, reason = _nucleus_shapes_status(self.sdata, self.nucleus_shapes_key)

        if not has_nuclei:
            warnings.warn(
                f"No nucleus shapes available ({reason}). Skipping nucleus-dependent region "
                "similarity metrics (nucleus-cell matching, nucleus-cell similarity, "
                "nucleus-cytoplasm similarity). Only the border admixture score will be computed.",
                UserWarning,
                stacklevel=2,
            )

        ious = None
        similarity_nucleus_cell = None
        similarity_nucleus_cytoplasm = None

        with _StepProgress(total=4 if has_nuclei else 1, desc="Region similarity", leave=_leave) as p:
            if has_nuclei:
                with p.step("nucleus-cell matching"):
                    ious = self.rs.match_nuclei_to_cells(**common, **iou_kwargs)

                with p.step("nucleus-cell similarity"):
                    similarity_nucleus_cell = self.rs.similarity_nucleus_cell(
                        **common, **similarity_nucleus_cell_kwargs
                    )

                with p.step("nucleus-cytoplasm similarity"):
                    similarity_nucleus_cytoplasm = self.rs.similarity_nucleus_cytoplasm(
                        **common, **similarity_nucleus_cytoplasm_kwargs
                    )

            with p.step("border admixture score"):
                border_admixture_score = self.rs.border_admixture_score(**common, **border_admixture_score_kwargs)

        if inplace:
            return None

        return {
            "ious": ious,
            "similarity_nucleus_cell": similarity_nucleus_cell,
            "similarity_nucleus_cytoplasm": similarity_nucleus_cytoplasm,
            "border_admixture_score": border_admixture_score,
        }

    def run_volume(
        self,
        *,
        adata_ref: AnnData | None = None,
        ref_cell_type: str | None = None,
        ref_gene_key: str | None = None,
        query_gene_key: str | None = None,
        ref_raw_counts_layer: str | None = None,
        cell_type_key: str | None = None,
        run_ovrlpy: bool = False,
        inplace: bool = True,
        label_transfer_kwargs: dict[str, Any] | None = None,
        similarity_kwargs: dict[str, Any] | None = None,
        heterotypic_overlap_kwargs: dict[str, Any] | None = None,
        vsi_kwargs: dict[str, Any] | None = None,
        _leave: bool = True,
    ):
        """
        Run volume (vl) metrics.

        If `cell_type_key` is provided, it is used for cell-type-aware metrics and to infer
        the number of ovrlpy components from `sdata.tables[tables_key].obs[cell_type_key]`.

        If `cell_type_key` is `None` and `adata_ref` is provided, label transfer is run first
        via `self.run_label_transfer()` using `adata_ref` and `ref_cell_type`. The resulting
        labels are stored under `'transferred_cell_type'`.

        If neither `cell_type_key` nor `adata_ref` is provided, cell-type-aware metrics are
        skipped and ovrlpy is run with its default number of components.

        A precomputed `ovrlpy.Ovrlp` object can be passed via `vsi_kwargs={'ovrlp': ovrlp}`.
        In that case, ovrlpy is not run internally and `n_components` is not inferred.

        Runs, in order:

        1) similarity_top_bottom
        2) label transfer, if needed and possible
        3) vertical_signal_integrity_per_cell (disabled by default, use run_ovrlpy=True)
        4) fraction_heterotypic_overlap, only if cell-type labels and valid shapes are available

        Progress is reported via tqdm unless disabled through `segtraq.settings.progress`.
        Only the steps that will actually run are counted.

        Parameters
        ----------
        adata_ref : AnnData or None, default=None
            Reference AnnData object used for label transfer and/or to infer the number of
            ovrlpy components from reference cell-type labels.
        ref_cell_type : str or None, default=None
            Column in `adata_ref.obs` containing reference cell-type labels. Required if
            `cell_type_key=None` and label transfer should be run, or if `adata_ref` is used
            to infer `n_components`.
        ref_gene_key : str or None, default=None
            Column in `adata_ref.var` with the gene names. If None, `adata_ref.var_names` are used.
        query_gene_key : str or None, default=None
            Column in `sdata.tables[tables_key].var` with the gene names that match the reference
            genes. If None, `tables_gene_key` is used.
        ref_raw_counts_layer : str or None, default=None
            Layer of `adata_ref` with the raw counts. If None, `adata_ref.X` is used.
        cell_type_key : str or None, default=None
            Column in `sdata.tables[tables_key].obs` containing cell-type labels. If provided,
            this column is used for `fraction_heterotypic_overlap` and to infer ovrlpy
            `n_components`. If `None` and `adata_ref` is provided, label transfer is run first
            and labels are stored under `'transferred_cell_type'`.
        run_ovrlpy : bool, default=False
            If `True`, runs ovrlpy to compute vertical signal integrity per cell. If `False`,
            this step is skipped and `vsi_kwargs` are ignored.
        inplace : bool, default=True
            If True, store the results in `sdata.tables[tables_key].obs` (see the module functions)
            and return None. If False, return them in a dict.
        label_transfer_kwargs : dict or None, default=None
            Extra keyword arguments for `self.run_label_transfer()`. Do not include
            `adata_ref` or `ref_cell_type` here; pass them directly to `run_volume`.
        similarity_kwargs : dict or None, default=None
            Extra keyword arguments for :func:`segtraq.vl.similarity_top_bottom`.
        heterotypic_overlap_kwargs : dict or None, default=None
            Extra keyword arguments for :func:`segtraq.vl.fraction_heterotypic_overlap`.
        vsi_kwargs : dict or None, default=None
            Extra keyword arguments for :func:`segtraq.vl.vertical_signal_integrity_per_cell`.
            To use a precomputed ovrlpy object, pass it here as `{'ovrlp': ovrlp}`.

        Returns
        -------
        None or dict
            If `inplace=True`, returns None; the results are stored in `sdata.tables[tables_key].obs`.
            If `inplace=False`, returns a dict of DataFrames with keys:

            - `'similarity_top_bottom'`
            - `'vertical_signal_integrity_per_cell'` (None unless `run_ovrlpy=True`)
            - `'label_transfer'`, only if label transfer was run
            - `'fraction_heterotypic_overlap'`, only if it was computed
        """
        assert self.points_z_key is not None, (
            "Cannot run volume metrics for 2D data: `points_z_key` is None. "
            "If available, define the column for z-coordinate of transcripts when initializing SegTraQ."
        )

        if adata_ref is not None and ref_cell_type is None:
            _require_reference(
                adata_ref,
                ref_cell_type,
                condition="`adata_ref` is provided",
            )

        label_transfer_kwargs = {} if label_transfer_kwargs is None else dict(label_transfer_kwargs)
        similarity_kwargs = {} if similarity_kwargs is None else dict(similarity_kwargs)
        heterotypic_overlap_kwargs = {} if heterotypic_overlap_kwargs is None else dict(heterotypic_overlap_kwargs)
        vsi_kwargs = {} if vsi_kwargs is None else dict(vsi_kwargs)

        reference_kwargs = dict(
            adata_ref=adata_ref,
            ref_cell_type=ref_cell_type,
            ref_gene_key=ref_gene_key,
            query_gene_key=query_gene_key,
            ref_raw_counts_layer=ref_raw_counts_layer,
        )

        _check_reserved_kwargs(
            "label_transfer_kwargs", label_transfer_kwargs, reference_kwargs.keys() | {"cell_type_key", "inplace"}
        )
        _check_reserved_kwargs("similarity_kwargs", similarity_kwargs, {"inplace"})
        _check_reserved_kwargs("heterotypic_overlap_kwargs", heterotypic_overlap_kwargs, {"cell_type_key", "inplace"})
        _check_reserved_kwargs("vsi_kwargs", vsi_kwargs, {"inplace"})

        # Work out upfront which optional steps will run, so the progress bar total is correct.
        shapes_key_list = heterotypic_overlap_kwargs.pop("shapes_key_list", None)
        do_label_transfer = cell_type_key is None and adata_ref is not None
        do_heterotypic_overlap = (
            (cell_type_key is not None or do_label_transfer)
            and shapes_key_list is not None
            and len(shapes_key_list) > 0
        )
        n_steps = 1 + int(do_label_transfer) + int(run_ovrlpy) + int(do_heterotypic_overlap)

        label_transfer_result = None
        vsi = None
        het = None

        with _StepProgress(total=n_steps, desc="Volume", leave=_leave) as p:
            # similarity_top_bottom
            with p.step("similarity top/bottom"):
                sim = self.vl.similarity_top_bottom(
                    inplace=inplace,
                    **similarity_kwargs,
                )

            # label transfer, if needed and possible
            if do_label_transfer:
                with p.step("label transfer"):
                    cell_type_key = "transferred_cell_type"

                    label_transfer_result = self.run_label_transfer(
                        **reference_kwargs,
                        cell_type_key=cell_type_key,
                        inplace=True,
                        **label_transfer_kwargs,
                    )

            # vertical_signal_integrity_per_cell
            if run_ovrlpy:
                with p.step("vertical signal integrity (ovrlpy)"):
                    ovrlp = vsi_kwargs.get("ovrlp")

                    ovrlpy_init_kwargs = dict(vsi_kwargs.get("ovrlpy_init_kwargs") or {})

                    if ovrlp is None and "n_components" not in ovrlpy_init_kwargs:
                        if cell_type_key is not None:
                            if cell_type_key not in self.sdata.tables[self.tables_key].obs:
                                raise KeyError(
                                    f"cell type key {cell_type_key!r} not found in "
                                    f"sdata.tables[{self.tables_key!r}].obs"
                                )

                            ovrlpy_init_kwargs["n_components"] = (
                                self.sdata.tables[self.tables_key].obs[cell_type_key].dropna().nunique()
                            )

                        elif adata_ref is not None:
                            if ref_cell_type is None:
                                raise ValueError(
                                    "`ref_cell_type` is required when `adata_ref` is provided to infer `n_components`."
                                )

                            if ref_cell_type not in adata_ref.obs:
                                raise KeyError(f"ref cell type key {ref_cell_type!r} not found in `adata_ref.obs`.")

                            ovrlpy_init_kwargs["n_components"] = adata_ref.obs[ref_cell_type].dropna().nunique()

                    if ovrlpy_init_kwargs:
                        vsi_kwargs["ovrlpy_init_kwargs"] = ovrlpy_init_kwargs

                    vsi = self.vl.vertical_signal_integrity_per_cell(
                        inplace=inplace,
                        **vsi_kwargs,
                    )

            # fraction_heterotypic_overlap, only if cell-type labels and valid shapes are available
            if do_heterotypic_overlap:
                with p.step("fraction heterotypic overlap"):
                    if cell_type_key not in self.sdata.tables[self.tables_key].obs:
                        raise KeyError(
                            f"cell type key {cell_type_key!r} not found in sdata.tables[{self.tables_key!r}].obs"
                        )

                    for skey in shapes_key_list:
                        if skey not in self.sdata.shapes:
                            raise KeyError(f"shapes key {skey!r} not found in sdata.shapes")

                    het = self.vl.fraction_heterotypic_overlap(
                        cell_type_key=cell_type_key,
                        shapes_key_list=shapes_key_list,
                        inplace=inplace,
                        **heterotypic_overlap_kwargs,
                    )

        if inplace:
            return None

        out = {
            "similarity_top_bottom": sim,
            "vertical_signal_integrity_per_cell": vsi,
        }

        if label_transfer_result is not None:
            out["label_transfer"] = label_transfer_result

        if het is not None:
            out["fraction_heterotypic_overlap"] = het

        return out

    def run_cluster_separability(
        self,
        key_prefix: str = "leiden",
        cell_type_key: str | None = None,
        adata_ref: AnnData | None = None,
        ref_cell_type: str | None = None,
        ref_gene_key: str | None = None,
        query_gene_key: str | None = None,
        ref_raw_counts_layer: str | None = None,
        use_hvg: bool | None = None,
        inplace: bool = True,
        label_transfer_kwargs: dict[str, Any] | None = None,
        connectedness_kwargs: dict | None = None,
        silhouette_kwargs: dict | None = None,
        leiden_kwargs: dict | None = None,
        n_jobs: int | None = None,
        _leave: bool = True,
    ):
        """
        Run cluster separability (cs) metrics.

        If `cell_type_key` is provided, it is used to compute connectedness and silhouette score
        based on existing cell-type annotations.

        If `cell_type_key` is `None` and `adata_ref` is provided, label transfer is run first
        via `self.run_label_transfer()` using `adata_ref` and `ref_cell_type`. The resulting
        labels are stored under `'transferred_cell_type'`.

        If neither `cell_type_key` nor `adata_ref` is provided, connectedness and silhouette score
        are computed using Leiden clustering.

        Runs, in order:

        1) label transfer, if needed
        2) connectedness (cell-type labels or Leiden clustering)
        3) silhouette score (cell-type labels or Leiden clustering)

        Progress is reported via tqdm unless disabled through `segtraq.settings.progress`.
        Only the steps that will actually run are counted.

        Parameters
        ----------
        key_prefix : str, default='leiden'
            Prefix of the Leiden cluster columns written to `sdata.tables[tables_key].obs` when
            no cell types are used.
        cell_type_key : str or None, default=None
            Column in `sdata.tables[tables_key].obs` containing cell-type labels.
            If provided, connectedness and silhouette score are computed using
            these labels. If None and `adata_ref` is provided, label transfer
            is run first and labels are stored under `'transferred_cell_type'`.
            If neither is provided, Leiden clustering is used.
        adata_ref : AnnData or None, default=None
            Reference AnnData object used for label transfer when
            `cell_type_key` is None.
        ref_cell_type : str or None, default=None
            Column in `adata_ref.obs` containing reference cell-type labels.
            Required if `cell_type_key=None` and label transfer should be run.
        ref_gene_key : str or None, default=None
            Column in `adata_ref.var` with the gene names. If None, `adata_ref.var_names` are used.
        query_gene_key : str or None, default=None
            Column in `sdata.tables[tables_key].var` with the gene names that match the reference
            genes. If None, `tables_gene_key` is used.
        ref_raw_counts_layer : str or None, default=None
            Layer of `adata_ref` with the raw counts. If None, `adata_ref.X` is used.
        use_hvg : bool or None, default=None
            If `None`, use 2,000 HVGs for PCA when the panel contains more than
            8,000 genes. If `True`, always use HVGs. If `False`, use all genes
            remaining after `exclude_gene_prefixes` filtering.
        inplace : bool, default=True
            If True, store the results in `sdata.tables[tables_key].uns` (see the module functions)
            and return None. If False, return them in a dict.
        label_transfer_kwargs : dict or None, default=None
            Extra keyword arguments for `self.run_label_transfer()`.
            Do not include reference parameters, `cell_type_key`, or `inplace`.
        connectedness_kwargs : dict or None, default=None
            Extra keyword arguments for :func:`segtraq.cs.connectedness`.
        silhouette_kwargs : dict or None, default=None
            Extra keyword arguments for :func:`segtraq.cs.silhouette_score`.
        leiden_kwargs : dict or None, default=None
            Extra keyword arguments for `scanpy.tl.leiden`, used by both metrics.
            For example, `flavor='igraph'` can be used to specify the Leiden implementation.
        n_jobs : int or None, default=None
            Number of threads used by numba, BLAS and OpenMP for PCA, neighbor
            graph construction and clustering. If None, uses `segtraq.settings.n_jobs` (default: 1).
            Set to -1 to use all CPUs available to the current process.
            Results are only reproducible for a fixed number of threads.

        Returns
        -------
        None or dict
            If `inplace=True`, returns None; the results are stored in `sdata.tables[tables_key].uns`.
            If `inplace=False`, returns a dict with keys:

            - `'connectedness_leiden'` or `'connectedness_{cell_type_key}'` : float
            - `'silhouette_score_leiden'` or `'silhouette_score_{cell_type_key}'` : float
            - `'label_transfer'` : pd.DataFrame, only if label transfer was run
        """
        do_label_transfer = cell_type_key is None and adata_ref is not None

        if do_label_transfer:
            _require_reference(
                adata_ref,
                ref_cell_type,
                condition="label transfer for cluster separability",
            )

        label_transfer_kwargs = {} if label_transfer_kwargs is None else dict(label_transfer_kwargs)
        connectedness_kwargs = {} if connectedness_kwargs is None else dict(connectedness_kwargs)
        silhouette_kwargs = {} if silhouette_kwargs is None else dict(silhouette_kwargs)

        reference_kwargs = dict(
            adata_ref=adata_ref,
            ref_cell_type=ref_cell_type,
            ref_gene_key=ref_gene_key,
            query_gene_key=query_gene_key,
            ref_raw_counts_layer=ref_raw_counts_layer,
        )

        _check_reserved_kwargs(
            "label_transfer_kwargs",
            label_transfer_kwargs,
            reference_kwargs.keys() | {"cell_type_key", "inplace"},
        )
        reserved = {"key_prefix", "cell_type_key", "use_hvg", "inplace", "leiden_kwargs", "n_jobs"}
        _check_reserved_kwargs("connectedness_kwargs", connectedness_kwargs, reserved)
        _check_reserved_kwargs("silhouette_kwargs", silhouette_kwargs, reserved)

        label_transfer_result = None

        with _StepProgress(
            total=2 + int(do_label_transfer),
            desc="Cluster separability",
            leave=_leave,
        ) as p:
            if do_label_transfer:
                with p.step("label transfer"):
                    cell_type_key = "transferred_cell_type"

                    label_transfer_result = self.run_label_transfer(
                        **reference_kwargs,
                        cell_type_key="transferred_cell_type",
                        inplace=True,
                        **label_transfer_kwargs,
                    )

            with p.step("connectedness"):
                cc = self.cs.connectedness(
                    key_prefix=key_prefix,
                    cell_type_key=cell_type_key,
                    use_hvg=use_hvg,
                    inplace=inplace,
                    **connectedness_kwargs,
                    leiden_kwargs=leiden_kwargs,
                    n_jobs=n_jobs,
                )

            with p.step("silhouette score"):
                sil = self.cs.silhouette_score(
                    key_prefix=key_prefix,
                    cell_type_key=cell_type_key,
                    use_hvg=use_hvg,
                    inplace=inplace,
                    **silhouette_kwargs,
                    leiden_kwargs=leiden_kwargs,
                    n_jobs=n_jobs,
                )

        if inplace:
            return None

        suffix = "leiden" if cell_type_key is None else cell_type_key
        result = {
            f"connectedness_{suffix}": cc,
            f"silhouette_score_{suffix}": sil,
        }

        if do_label_transfer:
            result["label_transfer"] = label_transfer_result

        return result

    def run_supervised(
        self,
        *,
        adata_ref: AnnData | None = None,
        ref_cell_type: str | None = None,
        ref_gene_key: str | None = None,
        query_gene_key: str | None = None,
        ref_raw_counts_layer: str | None = None,
        markers: dict[str, dict[str, list[str]]] | None = None,
        cell_type_key: str | None = None,
        inplace: bool = True,
        label_transfer_kwargs: dict | None = None,
        markers_from_reference_kwargs: dict | None = None,
        mba_kwargs: dict | None = None,
        contamination_kwargs: dict | None = None,
        mecr_kwargs: dict | None = None,
        run_rctd: bool = False,
        rctd_kwargs: dict | None = None,
        _leave: bool = True,
    ):
        """
        Run supervised (sp) metrics.

        If `markers` is `None`, stored SegTraQ markers are used if available;
        otherwise they are generated from `adata_ref`.

        If `cell_type_key` is `None`, label transfer is run first via
        `self.run_label_transfer()` using `adata_ref` and `ref_cell_type`.
        The resulting labels are stored under `'transferred_cell_type'`.

        Runs, in order:

        1) label transfer
        2) marker generation from reference
        3) marker_balanced_accuracy
        4) contamination_strength
        5) mutually_exclusive_coexpression_rate
        6) rctd_contamination (only with `run_rctd=True`)

        Progress is reported via tqdm unless disabled through `segtraq.settings.progress`.
        Only the steps that will actually run are counted.

        Parameters
        ----------
        adata_ref : AnnData or None, default=None
            Reference AnnData object used for mutually_exclusive_coexpression_rate
            and rctd_contamination, and when needed, label transfer and marker generation.
        ref_cell_type : str or None, default=None
            Column in `adata_ref.obs` with the reference cell types.
        ref_gene_key : str or None, default=None
            Column in `adata_ref.var` with the gene names. If None, `adata_ref.var_names` are used.
        query_gene_key : str or None, default=None
            Column in `sdata.tables[tables_key].var` with the gene names that match the reference
            genes. If None, `tables_gene_key` is used.
        ref_raw_counts_layer : str or None, default=None
            Layer of `adata_ref` with the raw counts. If None, `adata_ref.X` is used.
        markers : dict or None, default=None
            Marker genes forwarded to `run_supervised`, in the form
            `{cell_type: {'positive': list[str], 'negative': list[str]}}`.
            If `None`, markers stored in
            `sdata.tables[tables_key].uns['segtraq_markers']` are used if available.
            Otherwise, markers are derived from `adata_ref`.
        cell_type_key : str or None, default=None
            Column in `sdata.tables[tables_key].obs` with the cell types.
            If `None`, label transfer is run first using `adata_ref` and
            `ref_cell_type`, and the transferred labels are stored under
            `'transferred_cell_type'`.
        inplace : bool, default=True
            If True, store the results in `obs` (per cell) and `uns` of `sdata.tables[tables_key]`
            (see the module functions) and return None. If False, return them in a dict.
        label_transfer_kwargs : dict or None, default=None
            Extra keyword arguments for `self.run_label_transfer()`.
            Must not contain arguments that `run_supervised` passes explicitly
            (the reference arguments, `cell_type_key`, `inplace`); pass the
            reference arguments directly to `run_supervised` instead.
        markers_from_reference_kwargs : dict or None, default=None
            Extra keyword arguments for `self.markers_from_reference()`.
            Must not contain the reference arguments (`adata_ref`, `ref_cell_type`,
            `ref_gene_key`, `query_gene_key`, `ref_raw_counts_layer`); pass them
            directly to `run_supervised`.
        mba_kwargs : dict or None, default=None
            Extra keyword arguments for :func:`segtraq.sp.marker_balanced_accuracy`.
        contamination_kwargs : dict or None, default=None
            Extra keyword arguments for :func:`segtraq.sp.contamination_strength`.
        mecr_kwargs : dict or None, default=None
            Extra keyword arguments for :func:`segtraq.sp.mutually_exclusive_coexpression_rate`.
        run_rctd : bool, default=False
            If True, compute RCTD contamination. Requires the optional RCTD
            dependency installed with ``pip install 'segtraq[rctd]'``.
            If False, this step is skipped and `rctd_kwargs` are ignored.
        rctd_kwargs : dict or None, default=None
            Nested RCTD arguments with sections 'reference', 'config', and
            'run', e.g. {'config': {'device': 'cuda'}}.

        Returns
        -------
        None or dict
            If `inplace=True`, returns None; the results are stored in `obs` (per cell) and `uns` of
            `sdata.tables[tables_key]`.
            If `inplace=False`, returns a dict with keys:

            - `'label_transfer'` (None if `cell_type_key` was given)
            - `'markers'`
            - `'marker_balanced_accuracy'`
            - `'contamination_strength'`: dict with `'per_cell'` and the two matrices of `sp.contamination_strength`
            - `'mutually_exclusive_coexpression_rate'`
            - `'rctd_contamination'` (None unless `run_rctd=True`)
        """
        label_transfer_kwargs = {} if label_transfer_kwargs is None else dict(label_transfer_kwargs)
        markers_from_reference_kwargs = (
            {} if markers_from_reference_kwargs is None else dict(markers_from_reference_kwargs)
        )
        mba_kwargs = {} if mba_kwargs is None else dict(mba_kwargs)
        contamination_kwargs = {} if contamination_kwargs is None else dict(contamination_kwargs)
        mecr_kwargs = {} if mecr_kwargs is None else dict(mecr_kwargs)
        rctd_kwargs = {} if rctd_kwargs is None else dict(rctd_kwargs)

        reference_kwargs = dict(
            adata_ref=adata_ref,
            ref_cell_type=ref_cell_type,
            ref_gene_key=ref_gene_key,
            query_gene_key=query_gene_key,
            ref_raw_counts_layer=ref_raw_counts_layer,
        )

        _check_reserved_kwargs(
            "label_transfer_kwargs", label_transfer_kwargs, reference_kwargs.keys() | {"cell_type_key", "inplace"}
        )
        _check_reserved_kwargs("markers_from_reference_kwargs", markers_from_reference_kwargs, reference_kwargs.keys())
        _check_reserved_kwargs("mba_kwargs", mba_kwargs, {"cell_type_key", "markers", "inplace"})
        _check_reserved_kwargs("contamination_kwargs", contamination_kwargs, {"cell_type_key", "markers", "inplace"})
        _check_reserved_kwargs("mecr_kwargs", mecr_kwargs, reference_kwargs.keys() | {"markers", "inplace"})
        label_transfer_result = None

        adata = self.sdata.tables[self.tables_key]
        has_stored_markers = "segtraq_markers" in adata.uns

        _require_reference(
            adata_ref,
            ref_cell_type,
            condition="running supervised module",
        )

        # Work out upfront which optional steps will run, so the progress bar total is correct.
        do_label_transfer = cell_type_key is None
        do_markers = markers is None
        n_steps = 3 + int(do_label_transfer) + int(do_markers) + int(run_rctd)
        rctd_df = None

        with _StepProgress(total=n_steps, desc="Supervised", leave=_leave) as p:
            if do_label_transfer:
                with p.step("label transfer"):
                    cell_type_key = "transferred_cell_type"

                    label_transfer_result = self.run_label_transfer(
                        **reference_kwargs,
                        cell_type_key=cell_type_key,
                        inplace=True,
                        **label_transfer_kwargs,
                    )

            if do_markers:
                with p.step("get markers"):
                    if has_stored_markers:
                        markers = _get_segtraq_markers(
                            adata,
                            markers=markers,
                            tables_gene_key=self.tables_gene_key,
                        )
                    else:
                        markers = self.markers_from_reference(
                            **reference_kwargs,
                            **markers_from_reference_kwargs,
                        )

            with p.step("marker balanced accuracy"):
                mba_df = self.sp.marker_balanced_accuracy(
                    cell_type_key=cell_type_key,
                    markers=markers,
                    inplace=inplace,
                    **mba_kwargs,
                )

            with p.step("contamination strength"):
                per_cell_cont_df, cont_strength_mat, cont_n = self.sp.contamination_strength(
                    cell_type_key=cell_type_key,
                    markers=markers,
                    inplace=inplace,
                    **contamination_kwargs,
                )

            with p.step("mutually exclusive co-expression rate"):
                mecr_df = self.sp.mutually_exclusive_coexpression_rate(
                    **reference_kwargs,
                    markers=markers,
                    inplace=inplace,
                    **mecr_kwargs,
                )

            if run_rctd:
                with p.step("RCTD contamination"):
                    rctd_df = self.sp.rctd_contamination(
                        **reference_kwargs,
                        rctd_kwargs=rctd_kwargs,
                        inplace=inplace,
                    )

        if inplace:
            return None

        return {
            "label_transfer": label_transfer_result,
            "markers": markers,
            "marker_balanced_accuracy": mba_df,
            "contamination_strength": {
                "per_cell": per_cell_cont_df,
                "contamination_strength_matrix": cont_strength_mat,
                "contamination_evaluable_cells_matrix": cont_n,
            },
            "mutually_exclusive_coexpression_rate": mecr_df,
            "rctd_contamination": rctd_df,
        }

    def run_point_statistics(
        self,
        genes: str | list[str] | None = None,
        cell_type_key: str = "transferred_cell_type",
        cell_type_query: str | list[str] | None = None,
        inplace: bool = True,
        *,
        centroid_kwargs: dict | None = None,
        membrane_kwargs: dict | None = None,
        skew_kwargs: dict | None = None,
        compartments_kwargs: dict | None = None,
        _leave: bool = True,
    ):
        """
        Run point-statistics (ps) metrics.

        Applies shared transcript and cell filtering (by gene(s) and cell type) and runs, in order:

        1) percentage of transcripts in compartments (nucleus overlap, cytoplasm, outside)
        2) centroid offset (cell or nucleus)
        3) distance to membrane (cell or nucleus)
        4) membrane-distance skewness

        Step 1 requires nucleus shapes. If `nucleus_shapes_key` is `None` or does not
        exist in `sdata.shapes`, a warning is raised and step 1 is skipped.

        Parameters
        ----------
        genes : str, list of str or None, default=None
            Gene(s) whose transcripts are used. If None, all genes except those matching
            `exclude_gene_prefixes` of the underlying functions are used.
        cell_type_key : str, default='transferred_cell_type'
            Column in `sdata.tables[tables_key].obs` with the cell types. Only used with
            `cell_type_query`.
        cell_type_query : str, list of str or None, default=None
            If provided, the metrics are only computed for cells of these cell type(s).
        inplace : bool, default=True
            If True, store the results in `sdata.tables[tables_key].obs` (see the module functions)
            and return None. If False, return them in a dict.
        centroid_kwargs : dict or None, default=None
            Extra keyword arguments for :func:`segtraq.ps.centroid_offset`.
        membrane_kwargs : dict or None, default=None
            Extra keyword arguments for :func:`segtraq.ps.distance_to_membrane`.
        skew_kwargs : dict or None, default=None
            Extra keyword arguments for :func:`segtraq.ps.membrane_distance_skewness`.
        compartments_kwargs : dict or None, default=None
            Extra keyword arguments for :func:`segtraq.ps.percentage_transcripts_in_compartments`.

        Returns
        -------
        None or dict
            If `inplace=True`, returns None; the results are stored in `sdata.tables[tables_key].obs`.
            If `inplace=False`, returns a dict with keys:

            - `'percentage_transcripts_in_compartments'` (`None` if skipped)
            - `'centroid_offset'`
            - `'distance_to_membrane'`
            - `'membrane_distance_skewness'`
        """
        common = dict(
            genes=genes,
            cell_type_key=cell_type_key,
            cell_type_query=cell_type_query,
            inplace=inplace,
        )

        centroid_kwargs = {} if centroid_kwargs is None else dict(centroid_kwargs)
        membrane_kwargs = {} if membrane_kwargs is None else dict(membrane_kwargs)
        skew_kwargs = {} if skew_kwargs is None else dict(skew_kwargs)
        compartments_kwargs = {} if compartments_kwargs is None else dict(compartments_kwargs)

        _check_reserved_kwargs("centroid_kwargs", centroid_kwargs, common.keys())
        _check_reserved_kwargs("membrane_kwargs", membrane_kwargs, common.keys())
        _check_reserved_kwargs("skew_kwargs", skew_kwargs, common.keys())
        _check_reserved_kwargs("compartments_kwargs", compartments_kwargs, common.keys())

        has_nuclei, reason = _nucleus_shapes_status(self.sdata, self.nucleus_shapes_key)
        if not has_nuclei:
            warnings.warn(
                f"No nucleus shapes available ({reason}). Skipping "
                "`percentage_transcripts_in_compartments`; the remaining point statistics "
                "will be computed.",
                UserWarning,
                stacklevel=2,
            )

        perc_cp_df = None

        with _StepProgress(total=4 if has_nuclei else 3, desc="Point statistics", leave=_leave) as p:
            if has_nuclei:
                with p.step("transcripts in compartments"):
                    perc_cp_df = self.ps.percentage_transcripts_in_compartments(**common, **compartments_kwargs)

            with p.step("distance to centroid"):
                cmd_df = self.ps.centroid_offset(**common, **centroid_kwargs)

            with p.step("distance to membrane"):
                dtm_df = self.ps.distance_to_membrane(**common, **membrane_kwargs)

            with p.step("membrane-distance skewness"):
                mb_skw = self.ps.membrane_distance_skewness(**common, **skew_kwargs)

        if inplace:
            return None

        return {
            "percentage_transcripts_in_compartments": perc_cp_df,
            "centroid_offset": cmd_df,
            "distance_to_membrane": dtm_df,
            "membrane_distance_skewness": mb_skw,
        }

    def run_all(
        self,
        *,
        adata_ref: AnnData | None = None,
        ref_cell_type: str | None = None,
        ref_gene_key: str | None = None,
        query_gene_key: str | None = None,
        ref_raw_counts_layer: str | None = None,
        cell_type_key: str | None = None,
        markers: dict[str, dict[str, list[str]]] | None = None,
        inplace: bool = True,
        label_transfer_kwargs: dict[str, Any] | None = None,
        baseline_kwargs: dict[str, Any] | None = None,
        region_similarity_kwargs: dict[str, Any] | None = None,
        volume_kwargs: dict[str, Any] | None = None,
        cluster_separability_kwargs: dict[str, Any] | None = None,
        supervised_kwargs: dict[str, Any] | None = None,
        point_statistics_kwargs: dict[str, Any] | None = None,
    ):
        """
        Run all SegTraQ metrics across all modules.

        Calls, in order, `run_baseline`, `run_region_similarity`, `run_volume`,
        `run_cluster_separability`, `run_supervised` and `run_point_statistics`.

        If `cell_type_key` is `None` and both `adata_ref` and `ref_cell_type` are provided,
        label transfer is run once upfront via `self.run_label_transfer()`, and the resulting
        labels (stored under `'transferred_cell_type'`) are reused by every module that
        accepts a `cell_type_key`, instead of each module running its own label transfer.

        A module whose prerequisites are not met (e.g. `run_volume` on 2D data, or
        `run_supervised` without a reference dataset) is skipped with
        a warning instead of aborting the whole call. Pass `inplace=False` to see exactly which
        modules ran and why any others were skipped.

        Arguments that `run_all` passes to the modules itself (`inplace`, `cell_type_key`,
        `markers`, and the reference arguments `adata_ref`, `ref_cell_type`, `ref_gene_key`,
        `query_gene_key`, `ref_raw_counts_layer`) must be passed directly to `run_all`, not via
        the module `*_kwargs`; a `ValueError` is raised before any module runs otherwise.

        Progress is reported via tqdm unless disabled through `segtraq.settings.progress`.
        An overall bar tracks the modules, and each module shows its own bar for the
        duration of its run.

        Parameters
        ----------
        adata_ref : AnnData or None, default=None
            Reference AnnData object used for `mutually_exclusive_coexpression_rate`,
            and when needed, label transfer and/or marker extraction.
            Forwarded to `run_volume` and `run_supervised`.
        ref_cell_type : str or None, default=None
            Column in `adata_ref.obs` with the reference cell types.
        ref_gene_key : str or None, default=None
            Column in `adata_ref.var` with the gene names. If None, `adata_ref.var_names` are used.
        query_gene_key : str or None, default=None
            Column in `sdata.tables[tables_key].var` with the gene names that match the reference
            genes. If None, `tables_gene_key` is used.
        ref_raw_counts_layer : str or None, default=None
            Layer of `adata_ref` with the raw counts. If None, `adata_ref.X` is used.
        cell_type_key : str or None, default=None
            Column in `sdata.tables[tables_key].obs` containing cell-type labels, reused by every
            module that accepts one (including cluster connectedness and silhouette score in
            `run_cluster_separability`). If `None` and `adata_ref`/`ref_cell_type` are provided,
            label transfer is run once upfront and its result is used instead.
        markers : dict or None, default=None
            Marker genes forwarded to `run_supervised`, in the form
            `{cell_type: {'positive': list[str], 'negative': list[str]}}`.
            If `None`, markers stored in
            `sdata.tables[tables_key].uns['segtraq_markers']` are used if available.
            Otherwise, markers are derived from `adata_ref`.
        inplace : bool, default=True
            If True, store the results in the SpatialData object (see the module functions) and
            return None. If False, return them in a dict.
        label_transfer_kwargs : dict or None, default=None
            Extra keyword arguments for the single, shared `self.run_label_transfer()` call.
        baseline_kwargs : dict or None, default=None
            Extra keyword arguments for `run_baseline`.
        region_similarity_kwargs : dict or None, default=None
            Extra keyword arguments for `run_region_similarity`.
        volume_kwargs : dict or None, default=None
            Extra keyword arguments for `run_volume`.
        cluster_separability_kwargs : dict or None, default=None
            Extra keyword arguments for `run_cluster_separability`.
        supervised_kwargs : dict or None, default=None
            Extra keyword arguments for `run_supervised`.
        point_statistics_kwargs : dict or None, default=None
            Extra keyword arguments for `run_point_statistics`.

        Returns
        -------
        None or dict
            If `inplace=True`, returns None; the results are stored in the SpatialData object.
            If `inplace=False`, returns a dict with keys `'baseline'`, `'region_similarity'`,
            `'volume'`, `'cluster_separability'`, `'supervised'`, and `'point_statistics'`
            (each `None` for a module that was skipped), plus a `'skipped'` dict mapping the
            name of every skipped module to the reason it could not be computed.
        """
        label_transfer_kwargs = {} if label_transfer_kwargs is None else dict(label_transfer_kwargs)
        baseline_kwargs = {} if baseline_kwargs is None else dict(baseline_kwargs)
        region_similarity_kwargs = {} if region_similarity_kwargs is None else dict(region_similarity_kwargs)
        volume_kwargs = {} if volume_kwargs is None else dict(volume_kwargs)
        cluster_separability_kwargs = {} if cluster_separability_kwargs is None else dict(cluster_separability_kwargs)
        supervised_kwargs = {} if supervised_kwargs is None else dict(supervised_kwargs)
        point_statistics_kwargs = {} if point_statistics_kwargs is None else dict(point_statistics_kwargs)

        reference_kwargs = dict(
            adata_ref=adata_ref,
            ref_cell_type=ref_cell_type,
            ref_gene_key=ref_gene_key,
            query_gene_key=query_gene_key,
            ref_raw_counts_layer=ref_raw_counts_layer,
        )

        # Reject keys that are also passed explicitly below. Without this check, such a collision
        # raises a TypeError inside the runner, which is caught and turned into a skipped module.
        _check_reserved_kwargs(
            "label_transfer_kwargs", label_transfer_kwargs, reference_kwargs.keys() | {"cell_type_key", "inplace"}
        )
        _check_reserved_kwargs("baseline_kwargs", baseline_kwargs, {"inplace"})
        _check_reserved_kwargs("region_similarity_kwargs", region_similarity_kwargs, {"inplace"})
        _check_reserved_kwargs("volume_kwargs", volume_kwargs, reference_kwargs.keys() | {"cell_type_key", "inplace"})
        _check_reserved_kwargs("cluster_separability_kwargs", cluster_separability_kwargs, {"cell_type_key", "inplace"})
        _check_reserved_kwargs(
            "supervised_kwargs", supervised_kwargs, reference_kwargs.keys() | {"cell_type_key", "markers", "inplace"}
        )
        _check_reserved_kwargs("point_statistics_kwargs", point_statistics_kwargs, {"cell_type_key", "inplace"})

        # The runners are defined before label transfer so that the progress bar total can be
        # derived from `len(runners)`. The lambdas read `cell_type_key` when they are called (not
        # when they are defined), so they pick up the value set by the label transfer below.
        # Nested runners get `_leave=False` so their bars are cleared once they finish and only
        # the overall bar remains.
        runners: dict[str, Callable[[], Any]] = {
            "baseline": lambda: self.run_baseline(inplace=inplace, _leave=False, **baseline_kwargs),
            "region_similarity": lambda: self.run_region_similarity(
                inplace=inplace, _leave=False, **region_similarity_kwargs
            ),
            "volume": lambda: self.run_volume(
                cell_type_key=cell_type_key,
                inplace=inplace,
                _leave=False,
                **reference_kwargs,
                **volume_kwargs,
            ),
            "cluster_separability": lambda: self.run_cluster_separability(
                cell_type_key=cell_type_key,
                inplace=inplace,
                _leave=False,
                **cluster_separability_kwargs,
            ),
            "supervised": lambda: self.run_supervised(
                cell_type_key=cell_type_key,
                markers=markers,
                inplace=inplace,
                _leave=False,
                **reference_kwargs,
                **supervised_kwargs,
            ),
            "point_statistics": lambda: self.run_point_statistics(
                inplace=inplace,
                _leave=False,
                **({"cell_type_key": cell_type_key} if cell_type_key is not None else {}),
                **point_statistics_kwargs,
            ),
        }

        do_label_transfer = cell_type_key is None and adata_ref is not None and ref_cell_type is not None

        results: dict[str, Any] = {}
        skipped: dict[str, str] = {}

        with _StepProgress(total=len(runners) + int(do_label_transfer), desc="SegTraQ") as p:
            # Run label transfer once upfront (if possible), so every module below that accepts a
            # `cell_type_key` can reuse the same labels instead of each recomputing them independently.
            if do_label_transfer:
                with p.step("label transfer"):
                    try:
                        self.run_label_transfer(
                            **reference_kwargs,
                            cell_type_key="transferred_cell_type",
                            inplace=True,
                            **label_transfer_kwargs,
                        )
                        cell_type_key = "transferred_cell_type"
                    except Exception as exc:
                        warnings.warn(
                            f"Could not run label transfer ({exc}). Cell-type-aware metrics will not be computed.",
                            UserWarning,
                            stacklevel=2,
                        )

            for name, runner in runners.items():
                with p.step(name.replace("_", " ")):
                    try:
                        results[name] = runner()
                    except Exception as exc:
                        warnings.warn(
                            f"Skipping `run_{name}`: metric(s) could not be computed ({exc}).",
                            UserWarning,
                            stacklevel=2,
                        )
                        skipped[name] = str(exc)
                        results[name] = None

        if inplace:
            return None

        results["skipped"] = skipped
        return results

    def markers_from_reference(
        self,
        adata_ref: AnnData,
        ref_cell_type: str,
        ref_gene_key: str | None = None,
        query_gene_key: str | None = None,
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
        n_jobs: int | None = None,
        inplace: bool = True,
    ):
        """
        Derive positive and negative marker genes for each cell type from a reference.

        Wrapper around :func:`segtraq.markers_from_reference` that uses the keys of this object;
        see there for all other parameters.

        Parameters
        ----------
        inplace : bool, default=True
            If True, store the markers (gene names) in `sdata.tables[tables_key].uns['segtraq_markers']`,
            where the supervised metrics find them.

        Returns
        -------
        dict
            Positive and negative markers per cell type:
            `{cell_type: {'positive': [genes], 'negative': [genes]}}`. If `inplace=True`, also stored
            in `sdata.tables[tables_key].uns['segtraq_markers']`.
        """
        markers = _markers_from_reference(
            sdata=self.sdata,
            adata_ref=adata_ref,
            ref_cell_type=ref_cell_type,
            tables_key=self.tables_key,
            tables_gene_key=self.tables_gene_key,
            query_gene_key=query_gene_key,
            ref_gene_key=ref_gene_key,
            ref_raw_counts_layer=ref_raw_counts_layer,
            exclude_gene_prefixes=exclude_gene_prefixes,
            mode=mode,
            max_fpr=max_fpr,
            auc_pos_thresh=auc_pos_thresh,
            method=method,
            pval_adj_thresh=pval_adj_thresh,
            logfc_pos_thresh=logfc_pos_thresh,
            vote_fraction_pos=vote_fraction_pos,
            min_pos_frac=min_pos_frac,
            max_neg_frac=max_neg_frac,
            t_pos=t_pos,
            t_neg=t_neg,
            min_cells_per_celltype=min_cells_per_celltype,
            n_jobs=n_jobs,
        )

        if inplace:
            _store_segtraq_markers(
                sdata=self.sdata,
                tables_key=self.tables_key,
                tables_gene_key=self.tables_gene_key,
                markers=markers,
            )

        return markers

    def run_label_transfer(
        self,
        adata_ref: AnnData,
        ref_cell_type: str,
        ref_gene_key: str | None = None,
        query_gene_key: str | None = None,
        ref_raw_counts_layer: str | None = None,
        tx_min: float = 10.0,
        tx_max: float = float("inf"),
        gn_min: float = 5.0,
        gn_max: float = np.inf,
        cell_type_key: str = "transferred_cell_type",
        use_hvg: bool | None = None,
        exclude_gene_prefixes: str | list[str] | tuple[str, ...] | None = DEFAULT_EXCLUDE_GENE_PREFIXES,
        inplace: bool = True,
    ):
        """
        Transfer cell types from a reference to the cells by correlation.

        The counts of the reference and of the cells are normalized (`sc.pp.normalize_total`) and
        log-transformed. Each cell gets the cell type whose mean reference profile has the highest Pearson
        correlation with its profile. Only cells with `tx_min` to `tx_max` transcripts and `gn_min` to
        `gn_max` genes are labelled.

        Uses the keys of this object; see :func:`segtraq.run_label_transfer`.

        Parameters
        ----------
        adata_ref : AnnData
            Reference AnnData object containing annotated cells.
        ref_cell_type : str
            Column in `adata_ref.obs` with the reference cell types.
        ref_gene_key : str or None, default=None
            Column in `adata_ref.var` with the gene names. If None, `adata_ref.var_names` are used.
        query_gene_key : str or None, default=None
            Column in `sdata.tables[tables_key].var` with the gene names that match the reference genes.
            If None, `tables_gene_key` is used.
        ref_raw_counts_layer : str or None, default=None
            Layer of `adata_ref` with the raw counts. If None, `adata_ref.X` is used.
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
            `gene_count` are not in `obs`, they are computed for the QC filter and, with `inplace=True`,
            also stored there.
        """

        # Delegate to utility (aliased to avoid name confusion)
        result = _run_label_transfer(
            sdata=self.sdata,
            adata_ref=adata_ref,
            ref_cell_type=ref_cell_type,
            ref_raw_counts_layer=ref_raw_counts_layer,
            ref_gene_key=ref_gene_key,
            query_gene_key=query_gene_key,
            tables_key=self.tables_key,
            tables_gene_key=self.tables_gene_key,
            tables_cell_id_key=self.tables_cell_id_key,
            tables_raw_counts_layer=self.tables_raw_counts_layer,
            points_key=self.points_key,
            points_cell_id_key=self.points_cell_id_key,
            points_gene_key=self.points_gene_key,
            tx_min=tx_min,
            tx_max=tx_max,
            gn_min=gn_min,
            gn_max=gn_max,
            cell_type_key=cell_type_key,
            use_hvg=use_hvg,
            exclude_gene_prefixes=exclude_gene_prefixes,
            inplace=inplace,
        )

        return result

    def filter_cells(
        self,
        col: str,
        func: Callable,
        inplace: bool = True,
    ):
        """
        Keep the cells for which `func(obs[col])` is True.

        Parameters
        ----------
        col : str
            Column in the cell table to apply the filtering function on.
        func : Callable
            Function that takes the column (a pandas Series) and returns a boolean mask of the
            cells to keep, for example `lambda x: x > 100`.
        inplace : bool, default=True
            If True, replace the cell x gene table of `self.sdata` by the filtered one. If False,
            return a filtered copy.

        Returns
        -------
        None or SpatialData
            If `inplace=True`, returns None; the cell x gene table of `self.sdata` is replaced by the
            filtered one. If `inplace=False`, a copy with the filtered table. Only the table is
            filtered, not the shapes and transcripts.

        Examples
        --------
        >>> st.filter_cells(col='cell_area', func=lambda x: x > 100)
        """
        adata = _filter_cells(
            adata=self.sdata.tables[self.tables_key],
            col=col,
            func=func,
        )

        # synchronizing the rest of the sdata object to the now filtered table
        # (removes e.g. shapes whose cell_id is gone after filtering)
        if not inplace:
            sdata = sd.deepcopy(self.sdata)
        else:
            sdata = self.sdata

        assert adata.n_obs > 0, "Filtering removed all cells; no cells remain after filtering."

        sdata.tables[self.tables_key] = adata
        # sdata = sd.match_sdata_to_table(sdata, "table")
        # SpatialData currently only allows syncing one layer to tables, will be fixed in future release.
        # For now, we only filter the cells in the table.

        if inplace:
            self.sdata = sdata
            return None
        return sdata

    def filter_control_and_low_quality_transcripts(
        self,
        min_qv: float | None = 20.0,
        control_prefixes: tuple | list | None = DEFAULT_CONTROL_PREFIXES,
        extra_control_prefixes: str | list | tuple | None = None,
        inplace: bool = True,
    ):
        """
        Remove control probes and low-quality transcripts.

        Control probes are removed from the transcripts and the cell x gene table, low-quality
        transcripts only from the transcripts.

        Parameters
        ----------
        min_qv : float or None, default=20.0
            Minimum quality value (QV) of the transcripts to keep. If None, transcripts are not
            filtered by quality.
        control_prefixes : tuple, list or None, default=DEFAULT_CONTROL_PREFIXES
            Gene-name prefixes identifying control probes to remove; replaces the default list. The
            default covers the control probes of Xenium, CosMx and MERSCOPE and the deprecated probes of
            Visium HD: ``('NegControlProbe_', 'antisense_', 'NegControlCodeword', 'BLANK_', 'Blank-',
            'NegPrb', 'DeprecatedCodeword_', 'UnassignedCodeword_', 'Intergenic_Region_', 'DEPRECATED_')``.
            If None, no control probes are removed (except `extra_control_prefixes`).
        extra_control_prefixes : str, list, tuple or None, default=None
            Further gene-name prefixes of control probes, added to `control_prefixes`, e.g.
            ``['SystemControl']``.
        inplace : bool, default=True
            If True, filter the transcripts (`points`) and the cell x gene table of `self.sdata`. If
            False, return a filtered copy.

        Returns
        -------
        None or SpatialData
            If `inplace=True`, returns None; the transcripts (`points`) and the cell x gene table of
            `self.sdata` are filtered. If `inplace=False`, a filtered copy.
        """
        sdata = _filter_control_and_low_quality_transcripts(
            sdata=self.sdata,
            min_qv=min_qv,
            control_prefixes=control_prefixes,
            extra_control_prefixes=extra_control_prefixes,
            points_key=self.points_key,
            points_gene_key=self.points_gene_key,
            points_cell_id_key=self.points_cell_id_key,
            points_qv_key=self.points_qv_key,
            points_background_id=self.points_background_id,
            tables_key=self.tables_key,
            tables_cell_id_key=self.tables_cell_id_key,
            tables_gene_key=self.tables_gene_key,
            inplace=inplace,
        )
        return None if inplace else sdata


class _BLFacade:
    """
    Thin facade over segtraq.bl bound to a SegTraQ instance.
    Methods use the parent's sdata and configured keys exclusively.
    No per-call overrides are allowed.
    """

    def __init__(self, parent: "SegTraQ") -> None:
        self._p = parent

    # ---- Global counts / summaries ----
    def num_cells(self, inplace: bool = True):
        return bl.num_cells(
            sdata=self._p.sdata,
            tables_key=self._p.tables_key,
            inplace=inplace,
        )

    num_cells.__doc__ = bl.num_cells.__doc__

    def num_genes(self, inplace: bool = True):
        return bl.num_genes(
            sdata=self._p.sdata,
            points_key=self._p.points_key,
            points_gene_key=self._p.points_gene_key,
            tables_key=self._p.tables_key,
            tables_gene_key=self._p.tables_gene_key,
            inplace=inplace,
        )

    num_genes.__doc__ = bl.num_genes.__doc__

    def num_transcripts(self, inplace: bool = True):
        return bl.num_transcripts(
            sdata=self._p.sdata,
            points_key=self._p.points_key,
            tables_key=self._p.tables_key,
            inplace=inplace,
        )

    num_transcripts.__doc__ = bl.num_transcripts.__doc__

    def perc_unassigned_transcripts(self, inplace: bool = True):
        return bl.perc_unassigned_transcripts(
            sdata=self._p.sdata,
            points_key=self._p.points_key,
            points_cell_id_key=self._p.points_cell_id_key,
            points_background_id=self._p.points_background_id,
            tables_key=self._p.tables_key,
            inplace=inplace,
        )

    perc_unassigned_transcripts.__doc__ = bl.perc_unassigned_transcripts.__doc__

    def genes_per_cell(self, inplace: bool = True):
        return bl.genes_per_cell(
            sdata=self._p.sdata,
            tables_cell_id_key=self._p.tables_cell_id_key,
            points_key=self._p.points_key,
            points_cell_id_key=self._p.points_cell_id_key,
            points_gene_key=self._p.points_gene_key,
            tables_key=self._p.tables_key,
            points_background_id=self._p.points_background_id,
            inplace=inplace,
        )

    genes_per_cell.__doc__ = bl.genes_per_cell.__doc__

    def mean_transcripts_per_gene_per_cell(self, inplace: bool = True):
        return bl.mean_transcripts_per_gene_per_cell(
            sdata=self._p.sdata,
            tables_cell_id_key=self._p.tables_cell_id_key,
            points_key=self._p.points_key,
            points_cell_id_key=self._p.points_cell_id_key,
            points_gene_key=self._p.points_gene_key,
            tables_key=self._p.tables_key,
            points_background_id=self._p.points_background_id,
            inplace=inplace,
        )

    mean_transcripts_per_gene_per_cell.__doc__ = bl.mean_transcripts_per_gene_per_cell.__doc__

    def perc_unassigned_transcripts_per_gene(self, inplace: bool = True):
        return bl.perc_unassigned_transcripts_per_gene(
            sdata=self._p.sdata,
            points_key=self._p.points_key,
            points_cell_id_key=self._p.points_cell_id_key,
            points_background_id=self._p.points_background_id,
            points_gene_key=self._p.points_gene_key,
            tables_key=self._p.tables_key,
            tables_gene_key=self._p.tables_gene_key,
            inplace=inplace,
        )

    perc_unassigned_transcripts_per_gene.__doc__ = bl.perc_unassigned_transcripts_per_gene.__doc__

    def transcripts_per_cell(self, inplace: bool = True):
        return bl.transcripts_per_cell(
            sdata=self._p.sdata,
            tables_cell_id_key=self._p.tables_cell_id_key,
            points_key=self._p.points_key,
            points_cell_id_key=self._p.points_cell_id_key,
            tables_key=self._p.tables_key,
            points_background_id=self._p.points_background_id,
            inplace=inplace,
        )

    transcripts_per_cell.__doc__ = bl.transcripts_per_cell.__doc__

    def morphological_features(
        self,
        features_to_compute: list | None = None,
        n_jobs: int | None = None,
        parallel_backend: str = "threading",
        inplace: bool = True,
    ):
        return bl.morphological_features(
            sdata=self._p.sdata,
            tables_cell_id_key=self._p.tables_cell_id_key,
            tables_centroid_x_key=self._p.tables_centroid_x_key,
            tables_centroid_y_key=self._p.tables_centroid_y_key,
            shapes_key=self._p.shapes_key,
            features_to_compute=features_to_compute,
            n_jobs=n_jobs,
            parallel_backend=parallel_backend,
            tables_key=self._p.tables_key,
            inplace=inplace,
        )

    morphological_features.__doc__ = bl.morphological_features.__doc__

    def transcript_density(self, inplace: bool = True):
        return bl.transcript_density(
            sdata=self._p.sdata,
            tables_key=self._p.tables_key,
            tables_cell_id_key=self._p.tables_cell_id_key,
            tables_area_key=self._p.tables_area_key,
            points_key=self._p.points_key,
            points_cell_id_key=self._p.points_cell_id_key,
            points_background_id=self._p.points_background_id,
            inplace=inplace,
        )

    transcript_density.__doc__ = bl.transcript_density.__doc__

    def image_features(
        self,
        channel_names: list[str] | None = None,
        features: list[str] | tuple[str, ...] = SUPPORTED_IMAGE_FEATURES,
        scale: str | None = None,
        band_height: int | None = None,
        inplace: bool = True,
    ):
        return bl.image_features(
            sdata=self._p.sdata,
            images_key=self._p.images_key,
            shapes_key=self._p.shapes_key,
            channel_names=channel_names,
            features=features,
            scale=scale,
            band_height=band_height,
            tables_key=self._p.tables_key,
            tables_cell_id_key=self._p.tables_cell_id_key,
            inplace=inplace,
        )

    image_features.__doc__ = bl.image_features.__doc__


class _RSFacade:
    """
    Bound region-difference (rd) metrics interface for a SegTraQ instance.
    Methods use the parent's `sdata` and configured keys.
    No per-call overrides are allowed.
    """

    def __init__(self, parent: "SegTraQ") -> None:
        self._p = parent

    def match_nuclei_to_cells(
        self,
        select_by: str = "nucleus_fraction",
        min_intersection_area: float = 0.0,
        n_jobs: int | None = None,
        parallel_backend: str = "threading",
        inplace: bool = True,
    ):
        return rs.match_nuclei_to_cells(
            sdata=self._p.sdata,
            tables_key=self._p.tables_key,
            tables_cell_id_key=self._p.tables_cell_id_key,
            shapes_key=self._p.shapes_key,
            nucleus_shapes_key=self._p.nucleus_shapes_key,
            select_by=select_by,
            min_intersection_area=min_intersection_area,
            n_jobs=n_jobs,
            parallel_backend=parallel_backend,
            inplace=inplace,
        )

    match_nuclei_to_cells.__doc__ = rs.match_nuclei_to_cells.__doc__

    def similarity_nucleus_cell(
        self,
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
    ):
        return rs.similarity_nucleus_cell(
            sdata=self._p.sdata,
            tables_key=self._p.tables_key,
            tables_cell_id_key=self._p.tables_cell_id_key,
            tables_gene_key=self._p.tables_gene_key,
            shapes_key=self._p.shapes_key,
            nucleus_shapes_key=self._p.nucleus_shapes_key,
            points_key=self._p.points_key,
            points_cell_id_key=self._p.points_cell_id_key,
            points_background_id=self._p.points_background_id,
            points_x_key=self._p.points_x_key,
            points_y_key=self._p.points_y_key,
            points_gene_key=self._p.points_gene_key,
            exclude_gene_prefixes=exclude_gene_prefixes,
            min_transcripts=min_transcripts,
            min_genes=min_genes,
            scale=scale,
            select_by=select_by,
            min_intersection_area=min_intersection_area,
            n_jobs=n_jobs,
            parallel_backend=parallel_backend,
            inplace=inplace,
            n_permutations=n_permutations,
            random_state=random_state,
        )

    similarity_nucleus_cell.__doc__ = rs.similarity_nucleus_cell.__doc__

    def similarity_nucleus_cytoplasm(
        self,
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
    ):
        return rs.similarity_nucleus_cytoplasm(
            sdata=self._p.sdata,
            tables_key=self._p.tables_key,
            tables_cell_id_key=self._p.tables_cell_id_key,
            tables_gene_key=self._p.tables_gene_key,
            shapes_key=self._p.shapes_key,
            nucleus_shapes_key=self._p.nucleus_shapes_key,
            points_key=self._p.points_key,
            points_cell_id_key=self._p.points_cell_id_key,
            points_background_id=self._p.points_background_id,
            points_gene_key=self._p.points_gene_key,
            points_x_key=self._p.points_x_key,
            points_y_key=self._p.points_y_key,
            exclude_gene_prefixes=exclude_gene_prefixes,
            min_transcripts=min_transcripts,
            min_genes=min_genes,
            scale=scale,
            select_by=select_by,
            min_intersection_area=min_intersection_area,
            n_jobs=n_jobs,
            parallel_backend=parallel_backend,
            inplace=inplace,
            n_permutations=n_permutations,
            random_state=random_state,
        )

    similarity_nucleus_cytoplasm.__doc__ = rs.similarity_nucleus_cytoplasm.__doc__

    def border_admixture_score(
        self,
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
    ):
        return rs.border_admixture_score(
            sdata=self._p.sdata,
            tables_key=self._p.tables_key,
            tables_cell_id_key=self._p.tables_cell_id_key,
            tables_gene_key=self._p.tables_gene_key,
            shapes_key=self._p.shapes_key,
            points_key=self._p.points_key,
            points_cell_id_key=self._p.points_cell_id_key,
            points_background_id=self._p.points_background_id,
            points_x_key=self._p.points_x_key,
            points_y_key=self._p.points_y_key,
            points_gene_key=self._p.points_gene_key,
            exclude_gene_prefixes=exclude_gene_prefixes,
            border_fraction_of_radius=border_fraction_of_radius,
            buffer_fraction_of_radius=buffer_fraction_of_radius,
            neighborhood_radius_factor=neighborhood_radius_factor,
            min_transcripts=min_transcripts,
            min_genes=min_genes,
            pseudocount=pseudocount,
            n_permutations=n_permutations,
            random_state=random_state,
            n_jobs=n_jobs,
            parallel_backend=parallel_backend,
            inplace=inplace,
        )

    border_admixture_score.__doc__ = rs.border_admixture_score.__doc__


class _SPFacade:
    """
    Bound supervised (sp) interface for a SegTraQ instance.
    Methods use the parent's `sdata` and configured `tables_key`.
    No per-call overrides are allowed.
    """

    def __init__(self, parent: "SegTraQ") -> None:
        self._p = parent

    def mutually_exclusive_coexpression_rate(
        self,
        adata_ref: AnnData,
        ref_cell_type: str,
        markers: dict[str, dict[str, list[str]]] | None = None,
        ref_raw_counts_layer: str | None = None,
        ref_gene_key: str | None = None,
        query_gene_key: str | None = None,
        min_pos_frac: float = 0.25,
        max_ref_coexpression_ratio: float = 0.75,
        inplace: bool = True,
    ):
        return sp.mutually_exclusive_coexpression_rate(
            sdata=self._p.sdata,
            adata_ref=adata_ref,
            ref_cell_type=ref_cell_type,
            markers=markers,
            tables_key=self._p.tables_key,
            tables_gene_key=self._p.tables_gene_key,
            tables_raw_counts_layer=self._p.tables_raw_counts_layer,
            ref_raw_counts_layer=ref_raw_counts_layer,
            ref_gene_key=ref_gene_key,
            query_gene_key=query_gene_key,
            min_pos_frac=min_pos_frac,
            max_ref_coexpression_ratio=max_ref_coexpression_ratio,
            inplace=inplace,
        )

    mutually_exclusive_coexpression_rate.__doc__ = sp.mutually_exclusive_coexpression_rate.__doc__

    def marker_balanced_accuracy(
        self,
        cell_type_key: str,
        markers: dict[str, dict[str, list[str]]] | None = None,
        require_neighbor_expression: bool = True,
        neighbors_key: str = "spatial_connectivities",
        inplace: bool = True,
    ):
        return sp.marker_balanced_accuracy(
            sdata=self._p.sdata,
            cell_type_key=cell_type_key,
            markers=markers,
            require_neighbor_expression=require_neighbor_expression,
            tables_key=self._p.tables_key,
            tables_cell_id_key=self._p.tables_cell_id_key,
            tables_centroid_x_key=self._p.tables_centroid_x_key,
            tables_centroid_y_key=self._p.tables_centroid_y_key,
            tables_gene_key=self._p.tables_gene_key,
            tables_raw_counts_layer=self._p.tables_raw_counts_layer,
            neighbors_key=neighbors_key,
            inplace=inplace,
        )

    marker_balanced_accuracy.__doc__ = sp.marker_balanced_accuracy.__doc__

    def contamination_strength(
        self,
        cell_type_key: str,
        markers: dict[str, dict[str, list[str]]] | None = None,
        require_neighbor_expression: bool = True,
        neighbors_key: str | None = "spatial_connectivities",
        inplace: bool = True,
    ):
        return sp.contamination_strength(
            sdata=self._p.sdata,
            cell_type_key=cell_type_key,
            markers=markers,
            tables_key=self._p.tables_key,
            tables_cell_id_key=self._p.tables_cell_id_key,
            tables_centroid_x_key=self._p.tables_centroid_x_key,
            tables_centroid_y_key=self._p.tables_centroid_y_key,
            tables_gene_key=self._p.tables_gene_key,
            tables_raw_counts_layer=self._p.tables_raw_counts_layer,
            require_neighbor_expression=require_neighbor_expression,
            neighbors_key=neighbors_key,
            inplace=inplace,
        )

    contamination_strength.__doc__ = sp.contamination_strength.__doc__

    def rctd_contamination(
        self,
        adata_ref: AnnData,
        ref_cell_type: str,
        ref_gene_key: str | None = None,
        query_gene_key: str | None = None,
        ref_raw_counts_layer: str | None = None,
        rctd_kwargs: dict | None = None,
        inplace: bool = True,
    ):
        return sp.rctd_contamination(
            sdata=self._p.sdata,
            adata_ref=adata_ref,
            ref_cell_type=ref_cell_type,
            tables_key=self._p.tables_key,
            tables_cell_id_key=self._p.tables_cell_id_key,
            tables_gene_key=self._p.tables_gene_key,
            query_gene_key=query_gene_key,
            tables_raw_counts_layer=self._p.tables_raw_counts_layer,
            ref_gene_key=ref_gene_key,
            ref_raw_counts_layer=ref_raw_counts_layer,
            rctd_kwargs=rctd_kwargs,
            inplace=inplace,
        )

    rctd_contamination.__doc__ = sp.rctd_contamination.__doc__


class _PSFacade:
    """
    Bound points-statistics (ps) interface for a SegTraQ instance.
    Methods use the parent's `sdata` and configured keys.
    No per-call overrides are allowed.
    """

    def __init__(self, parent: "SegTraQ") -> None:
        self._p = parent

    def percentage_transcripts_in_compartments(
        self,
        genes: str | list[str] = None,
        exclude_gene_prefixes: str | list[str] | tuple[str, ...] | None = DEFAULT_EXCLUDE_GENE_PREFIXES,
        cell_type_key: str | None = "transferred_cell_type",
        cell_type_query: str | list[str] | None = None,
        select_by: Literal["iou", "nucleus_fraction"] = "nucleus_fraction",
        min_intersection_area: float = 0.0,
        n_jobs: int | None = None,
        parallel_backend: str = "threading",
        predicate: str = "intersects",
        inplace: bool = True,
    ):
        return ps.percentage_transcripts_in_compartments(
            sdata=self._p.sdata,
            genes=genes,
            exclude_gene_prefixes=exclude_gene_prefixes,
            cell_type_key=cell_type_key,
            cell_type_query=cell_type_query,
            tables_key=self._p.tables_key,
            tables_cell_id_key=self._p.tables_cell_id_key,
            tables_gene_key=self._p.tables_gene_key,
            shapes_key=self._p.shapes_key,
            nucleus_shapes_key=self._p.nucleus_shapes_key,
            points_key=self._p.points_key,
            points_cell_id_key=self._p.points_cell_id_key,
            points_background_id=self._p.points_background_id,
            points_gene_key=self._p.points_gene_key,
            points_x_key=self._p.points_x_key,
            points_y_key=self._p.points_y_key,
            select_by=select_by,
            min_intersection_area=min_intersection_area,
            n_jobs=n_jobs,
            parallel_backend=parallel_backend,
            predicate=predicate,
            inplace=inplace,
        )

    percentage_transcripts_in_compartments.__doc__ = ps.percentage_transcripts_in_compartments.__doc__

    def centroid_offset(
        self,
        genes: str | list[str] = None,
        exclude_gene_prefixes: str | list[str] | tuple[str, ...] | None = DEFAULT_EXCLUDE_GENE_PREFIXES,
        cell_type_key: str | None = "transferred_cell_type",
        cell_type_query: str | list[str] | None = None,
        centroid_region: Literal["cell", "nucleus"] = "cell",
        restrict_to_within_boundary: bool = False,
        select_by: Literal["iou", "nucleus_fraction"] = "nucleus_fraction",
        min_intersection_area: float = 0.0,
        n_jobs: int | None = None,
        parallel_backend: str = "threading",
        inplace: bool = True,
    ):
        return ps.centroid_offset(
            sdata=self._p.sdata,
            genes=genes,
            exclude_gene_prefixes=exclude_gene_prefixes,
            cell_type_key=cell_type_key,
            cell_type_query=cell_type_query,
            tables_key=self._p.tables_key,
            tables_cell_id_key=self._p.tables_cell_id_key,
            tables_area_key=self._p.tables_area_key,
            tables_gene_key=self._p.tables_gene_key,
            points_gene_key=self._p.points_gene_key,
            points_key=self._p.points_key,
            points_cell_id_key=self._p.points_cell_id_key,
            points_background_id=self._p.points_background_id,
            points_x_key=self._p.points_x_key,
            points_y_key=self._p.points_y_key,
            shapes_key=self._p.shapes_key,
            nucleus_shapes_key=self._p.nucleus_shapes_key,
            centroid_region=centroid_region,
            restrict_to_within_boundary=restrict_to_within_boundary,
            select_by=select_by,
            min_intersection_area=min_intersection_area,
            n_jobs=n_jobs,
            parallel_backend=parallel_backend,
            inplace=inplace,
        )

    centroid_offset.__doc__ = ps.centroid_offset.__doc__

    def distance_to_membrane(
        self,
        genes: str | list[str] | None = None,
        exclude_gene_prefixes: str | list[str] | tuple[str, ...] | None = DEFAULT_EXCLUDE_GENE_PREFIXES,
        cell_type_key: str | None = "transferred_cell_type",
        cell_type_query: str | list[str] | None = None,
        restrict_to_within_boundary: bool = False,
        membrane_region: Literal["cell", "nucleus"] = "cell",
        select_by: Literal["iou", "nucleus_fraction"] = "nucleus_fraction",
        min_intersection_area: float = 0.0,
        n_jobs: int | None = None,
        parallel_backend: str = "threading",
        signed: bool = True,
        inplace: bool = True,
    ):
        return ps.distance_to_membrane(
            sdata=self._p.sdata,
            genes=genes,
            exclude_gene_prefixes=exclude_gene_prefixes,
            cell_type_key=cell_type_key,
            cell_type_query=cell_type_query,
            tables_key=self._p.tables_key,
            tables_cell_id_key=self._p.tables_cell_id_key,
            tables_area_key=self._p.tables_area_key,
            tables_gene_key=self._p.tables_gene_key,
            points_gene_key=self._p.points_gene_key,
            points_key=self._p.points_key,
            points_cell_id_key=self._p.points_cell_id_key,
            points_background_id=self._p.points_background_id,
            points_x_key=self._p.points_x_key,
            points_y_key=self._p.points_y_key,
            shapes_key=self._p.shapes_key,
            nucleus_shapes_key=self._p.nucleus_shapes_key,
            membrane_region=membrane_region,
            restrict_to_within_boundary=restrict_to_within_boundary,
            select_by=select_by,
            min_intersection_area=min_intersection_area,
            n_jobs=n_jobs,
            parallel_backend=parallel_backend,
            signed=signed,
            inplace=inplace,
        )

    distance_to_membrane.__doc__ = ps.distance_to_membrane.__doc__

    def membrane_distance_skewness(
        self,
        genes: str | list[str] | None = None,
        exclude_gene_prefixes: str | list[str] | tuple[str, ...] | None = DEFAULT_EXCLUDE_GENE_PREFIXES,
        cell_type_key: str = "transferred_cell_type",
        cell_type_query: str | list[str] | None = None,
        min_transcripts: int = 5,
        inplace: bool = True,
    ):
        return ps.membrane_distance_skewness(
            sdata=self._p.sdata,
            genes=genes,
            exclude_gene_prefixes=exclude_gene_prefixes,
            cell_type_key=cell_type_key,
            cell_type_query=cell_type_query,
            tables_key=self._p.tables_key,
            tables_cell_id_key=self._p.tables_cell_id_key,
            tables_gene_key=self._p.tables_gene_key,
            points_gene_key=self._p.points_gene_key,
            points_key=self._p.points_key,
            points_cell_id_key=self._p.points_cell_id_key,
            points_background_id=self._p.points_background_id,
            points_x_key=self._p.points_x_key,
            points_y_key=self._p.points_y_key,
            shapes_key=self._p.shapes_key,
            min_transcripts=min_transcripts,
            inplace=inplace,
        )

    membrane_distance_skewness.__doc__ = ps.membrane_distance_skewness.__doc__


class _CSFacade:
    """
    Thin facade over segtraq.cs bound to a SegTraQ instance.
    Methods use the parent's sdata and configured keys exclusively.
    No per-call overrides are allowed.
    """

    def __init__(self, parent: "SegTraQ") -> None:
        self._p = parent

    def silhouette_score(
        self,
        resolution: float | list[float] = 0.2,
        metric: str = "euclidean",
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
        return cs.silhouette_score(
            sdata=self._p.sdata,
            tables_key=self._p.tables_key,
            tables_gene_key=self._p.tables_gene_key,
            tables_raw_counts_layer=self._p.tables_raw_counts_layer,
            resolution=resolution,
            metric=metric,
            key_prefix=key_prefix,
            cell_type_key=cell_type_key,
            use_hvg=use_hvg,
            exclude_gene_prefixes=exclude_gene_prefixes,
            n_neighbors=n_neighbors,
            n_pcs=n_pcs,
            target_sum=target_sum,
            inplace=inplace,
            leiden_kwargs=leiden_kwargs,
            n_jobs=n_jobs,
        )

    silhouette_score.__doc__ = cs.silhouette_score.__doc__

    def connectedness(
        self,
        resolution: float | list[float] = 0.2,
        use_weights: bool = False,
        min_cluster_size: int = 10,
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
    ):
        return cs.connectedness(
            sdata=self._p.sdata,
            tables_key=self._p.tables_key,
            tables_gene_key=self._p.tables_gene_key,
            tables_raw_counts_layer=self._p.tables_raw_counts_layer,
            resolution=resolution,
            use_weights=use_weights,
            min_cluster_size=min_cluster_size,
            key_prefix=key_prefix,
            cell_type_key=cell_type_key,
            use_hvg=use_hvg,
            exclude_gene_prefixes=exclude_gene_prefixes,
            n_neighbors=n_neighbors,
            n_pcs=n_pcs,
            target_sum=target_sum,
            inplace=inplace,
            leiden_kwargs=leiden_kwargs,
            n_jobs=n_jobs,
        )

    connectedness.__doc__ = cs.connectedness.__doc__


class _VLFacade:
    """
    Thin facade over segtraq.vl bound to a SegTraQ instance.
    Methods use the parent's sdata and configured keys exclusively.
    No per-call overrides are allowed.
    """

    def __init__(self, parent: "SegTraQ") -> None:
        self._p = parent

    def similarity_top_bottom(
        self,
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
    ):
        return vl.similarity_top_bottom(
            self._p.sdata,
            tables_key=self._p.tables_key,
            tables_cell_id_key=self._p.tables_cell_id_key,
            tables_gene_key=self._p.tables_gene_key,
            points_key=self._p.points_key,
            points_cell_id_key=self._p.points_cell_id_key,
            points_background_id=self._p.points_background_id,
            points_gene_key=self._p.points_gene_key,
            points_x_key=self._p.points_x_key,
            points_y_key=self._p.points_y_key,
            points_z_key=self._p.points_z_key,
            exclude_gene_prefixes=exclude_gene_prefixes,
            correct_z_drift=correct_z_drift,
            max_points=max_points,
            seed=seed,
            q=q,
            scale=scale,
            min_genes=min_genes,
            min_transcripts=min_transcripts,
            n_permutations=n_permutations,
            random_state=random_state,
            n_jobs=n_jobs,
            parallel_backend=parallel_backend,
            inplace=inplace,
        )

    similarity_top_bottom.__doc__ = vl.similarity_top_bottom.__doc__

    def fraction_heterotypic_overlap(
        self,
        shapes_key_list: list[str] | None,
        cell_type_key: str = "transferred_cell_type",
        unknown_label: str = "Unknown",
        unknown_policy: str = "treat_as_label",
        inplace: bool = True,
    ):
        return vl.fraction_heterotypic_overlap(
            sdata=self._p.sdata,
            shapes_key_list=shapes_key_list,
            tables_key=self._p.tables_key,
            tables_cell_id_key=self._p.tables_cell_id_key,
            shapes_cell_id_key=self._p.shapes_cell_id_key,
            cell_type_key=cell_type_key,
            unknown_label=unknown_label,
            unknown_policy=unknown_policy,
            inplace=inplace,
        )

    fraction_heterotypic_overlap.__doc__ = vl.fraction_heterotypic_overlap.__doc__

    def vertical_signal_integrity_per_cell(
        self,
        ovrlp: ovrlpy.Ovrlp | None = None,
        n_jobs: int | None = None,
        random_state: int = 123,
        ovrlpy_init_kwargs: dict[str, Any] | None = None,
        ovrlpy_analyse_kwargs: dict[str, Any] | None = None,
        inplace: bool = True,
    ):
        return vl.vertical_signal_integrity_per_cell(
            sdata=self._p.sdata,
            ovrlp=ovrlp,
            points_key=self._p.points_key,
            points_gene_key=self._p.points_gene_key,
            points_cell_id_key=self._p.points_cell_id_key,
            points_x_key=self._p.points_x_key,
            points_y_key=self._p.points_y_key,
            points_z_key=self._p.points_z_key,
            tables_key=self._p.tables_key,
            tables_cell_id_key=self._p.tables_cell_id_key,
            points_background_id=self._p.points_background_id,
            n_jobs=n_jobs,
            random_state=random_state,
            ovrlpy_init_kwargs=ovrlpy_init_kwargs,
            ovrlpy_analyse_kwargs=ovrlpy_analyse_kwargs,
            inplace=inplace,
        )

    vertical_signal_integrity_per_cell.__doc__ = vl.vertical_signal_integrity_per_cell.__doc__


class _PLFacade:
    """
    Thin facade over segtraq.pl bound to a SegTraQ instance.
    Methods use the parent's sdata and configured keys exclusively.
    No per-call overrides are allowed.
    """

    def __init__(self, parent: "SegTraQ") -> None:
        self._p = parent

    def transcript_distribution_across_space(self, filter_size: int = 21):
        return pl.transcript_distribution_across_space(
            sdata=self._p.sdata,
            axes=(self._p.points_x_key, self._p.points_y_key),
            filter_size=filter_size,
            points_key=self._p.points_key,
        )

    transcript_distribution_across_space.__doc__ = pl.transcript_distribution_across_space.__doc__

    def feature_distribution_across_space(self, features: list[str], filter_size: int = 21):
        return pl.feature_distribution_across_space(
            sdata=self._p.sdata,
            features=features,
            axes=(self._p.tables_centroid_x_key, self._p.tables_centroid_y_key),
            filter_size=filter_size,
            tables_key=self._p.tables_key,
        )

    feature_distribution_across_space.__doc__ = pl.feature_distribution_across_space.__doc__
