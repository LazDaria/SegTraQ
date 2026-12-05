# AGENTS.md

Guidance for AI coding agents that **use** SegTraQ in an analysis or **work on** the SegTraQ code base.

SegTraQ (**Seg**mentation and **Tra**nscript Assignment **Q**uality) computes quality metrics for cell
segmentation and transcript assignment in spatial transcriptomics data (Xenium, CosMx, Proseg, Visium HD
and others). It works on [SpatialData](https://spatialdata.scverse.org) objects.

- Documentation: https://lazdaria.github.io/SegTraQ
- Text-only documentation for LLMs: https://lazdaria.github.io/SegTraQ/llms.txt (index) and
  https://lazdaria.github.io/SegTraQ/llms-full.txt (all pages, including the full API reference)
- Tutorials (jupytext source in `docs/notebooks/*.py`): read these before writing analysis code.

---

## Part 1: Using SegTraQ

### Core workflow

```python
import segtraq

segtraq.settings.n_jobs = -1           # CPU cores (default 1)

sdata = segtraq.datasets.xenium_breast()   # or your own SpatialData object
st = segtraq.SegTraQ(sdata)                # defaults match Xenium; pass keys for other data
adata_ref = segtraq.datasets.reference("breast")  # scRNA-seq reference with cell types
st.run_all(adata_ref=adata_ref, ref_cell_type="celltype_major")

table = st.sdata.tables["table"]
table.obs   # per-cell metrics, e.g. transcript_count, marker_balanced_accuracy, border_admixture_score
table.uns   # sample-level metrics, e.g. num_cells, perc_unassigned_transcripts
table.var   # per-gene metrics
```

Key facts:

- **The SpatialData object needs** transcripts (`points`), cell boundaries (`shapes`) and a cell x gene
  table (`tables`). Nucleus boundaries and an image are optional; metrics that need them are skipped.
  `segtraq.cellpose` can segment nuclei from an image.
- **Constructor keys.** `segtraq.SegTraQ(sdata, ...)` takes the names of elements and columns
  (`points_cell_id_key`, `points_gene_key`, `points_background_id`, `shapes_key`, `tables_cell_id_key`,
  `nucleus_shapes_key`, ...). Set a key to `None` when the data lack it (e.g. `points_z_key=None` for 2D,
  `tables_area_key=None` to compute areas from the boundaries, `nucleus_shapes_key=None`). A wrong key
  raises an error that names it. `segtraq.validate_spatialdata` runs the same check on its own.
- **Filtering happens in the constructor**, in place on `sdata` by default: control probes and
  transcripts with quality value < 20 are removed. Use `filter_kwargs={"min_qv": None}` if there are no
  quality values (CosMx, Visium HD), `{"extra_control_prefixes": [...]}` to remove further probes.
- **`run_all`** runs `run_baseline`, `run_region_similarity`, `run_volume`, `run_cluster_separability`,
  `run_supervised` and `run_point_statistics`. A module whose inputs are missing (no reference, 2D data,
  no nuclei) is skipped with a warning. With a reference, label transfer runs once and its labels
  (`obs["transferred_cell_type"]`) are reused by all modules. Slow metrics are off by default:
  `supervised_kwargs={"run_rctd": True}` (needs `pip install 'segtraq[rctd]'`) and
  `volume_kwargs={"run_ovrlpy": True}`.
- **`inplace`.** Functions store results in the table and return `None` by default. With
  `inplace=False` they return the results and leave the object unchanged.
- **Single metrics**: `st.bl.num_cells()`, `st.rs.border_admixture_score()`, `st.sp.contamination_strength(...)`.
  The same functions exist module-level (`segtraq.bl.num_cells(sdata, ...)`), taking the keys explicitly.

### Modules

| Accessor | Module | What it measures |
|---|---|---|
| `bl` | baseline | counts of cells, transcripts and genes; unassigned transcripts; transcripts/genes per cell; cell shape |
| `rs` | region similarity | agreement between nucleus and cell (IoU, nucleus fraction); expression similarity of nucleus vs. cytoplasm; border admixture |
| `vl` | volume | 3D distribution of transcripts; top-bottom similarity; vertical signal integrity (ovrlpy) |
| `cs` | cluster separability | how well cell types / Leiden clusters separate in expression space (silhouette, connectedness) |
| `sp` | supervised | comparison with a scRNA-seq reference: marker balanced accuracy, contamination strength, mutually exclusive co-expression, RCTD contamination |
| `ps` | point statistics | distribution of transcripts relative to the cell centroid and boundary |
| `pl` | plotting | method comparison and sample QC plots (see below) |

### Loading other technologies

The defaults are Xenium names. Examples for other data (from the tutorials):

```python
# CosMx
st = segtraq.SegTraQ(
    sdata, images_key=None,
    tables_cell_id_key="cell_ID", tables_area_key=None,
    tables_centroid_x_key=None, tables_centroid_y_key=None,
    points_cell_id_key="cell_ID", points_gene_key="target", points_z_key="z_raw",
    points_background_id=0, shapes_cell_id_key="cellID",
    nucleus_shapes_key=None, filter_kwargs={"min_qv": None},
)

# Proseg (as Proseg writes it)
st = segtraq.SegTraQ(
    proseg, images_key=None,
    tables_cell_id_key="cell", tables_area_key=None,
    tables_centroid_x_key="centroid_x", tables_centroid_y_key="centroid_y",
    points_cell_id_key="assignment", points_gene_key="gene", points_background_id=None,
    points_x_key="observed_x", points_y_key="observed_y", points_z_key="observed_z",
    shapes_cell_id_key="cell", nucleus_shapes_cell_id_key="cell_id",
)

# Visium HD: first turn 2 µm bins into transcripts (one per count, at the bin centre)
sdata = segtraq.bins_to_transcripts(sdata, bins_tables_key="square_002um", cells_tables_key="cell_segmentations", ...)
st = segtraq.SegTraQ(
    sdata, images_key=f"{DATASET}_hires_image", tables_key="cell_segmentations",
    tables_area_key=None, tables_centroid_x_key=None, tables_centroid_y_key=None,
    points_z_key=None, shapes_key=f"{DATASET}_cell_segmentations",
    nucleus_shapes_key=f"{DATASET}_nucleus_segmentations",
    filter_kwargs={"min_qv": None, "control_prefixes": ["DEPRECATED_"]},
)
```

See `docs/notebooks/io.py` (Loading data) for reading raw outputs with `spatialdata-io`.

### Application 1: Comparing segmentation methods

Tutorial: `docs/notebooks/segmentation_comparison.py`
([rendered](https://lazdaria.github.io/SegTraQ/notebooks/segmentation_comparison.html)).
Goal: decide which segmentation of the **same sample** is better.

**Step 0: make the objects comparable.** This is the step most often missed. Segmentation methods
change the data, so their objects often do not contain the same transcripts at the same positions.
Metrics such as the percentage of unassigned transcripts or z-based metrics are then not comparable.
The appendix tutorial `docs/notebooks/harmonising_methods.py`
([rendered](https://lazdaria.github.io/SegTraQ/notebooks/harmonising_methods.html)) shows the fixes.
In short, for a method (here Proseg) run on the output of a platform (here Xenium):

1. **True positions.** Proseg moves transcripts towards their cell (`x`, `y`, `z`) and keeps the
   measured positions in `observed_x/y/z`. Use the measured positions: rename them to `x`, `y`, `z`
   (keep the moved ones as `repositioned_*`), or pass `points_x_key="observed_x"` etc.
2. **True z.** Proseg rescales z to [0, 1]. Take the z in µm from the platform object, matched by
   `transcript_id`, so that volume metrics are comparable.
3. **Same transcripts.** Proseg drops low-quality transcripts, control probes and transcripts far from
   cells. Add the left-out platform transcripts back as unassigned (`assignment=NaN`), so both objects
   start from the same transcripts.
4. **Nuclei and image.** Proseg writes no nucleus boundaries. Copy `nucleus_boundaries` (and the image)
   from the platform object and give all elements the same coordinate transformation.
   Optionally add the per-z-layer cell boundaries (`--output-cell-polygon-layers`) as
   `cell_boundaries_z{layer}` for the heterotypic overlap fraction (volume module).

```python
import pandas as pd
from spatialdata.models import PointsModel
from spatialdata.transformations import get_transformation, set_transformation

tx = proseg.points["transcripts"].compute().rename(columns={
    "x": "repositioned_x", "y": "repositioned_y", "z": "repositioned_z",
    "observed_x": "x", "observed_y": "y", "observed_z": "z"})
ref = xenium.points["transcripts"][["transcript_id", "x", "y", "z", "feature_name", "qv"]].compute()
tx["z"] = tx["transcript_id"].map(ref.set_index("transcript_id")["z"])               # 2. true z
tx = tx[tx["z"].notna()]
left_out = ref[~ref["transcript_id"].isin(tx["transcript_id"])]                     # 3. dropped
left_out = left_out.rename(columns={"feature_name": "gene"}).assign(assignment=float("nan"), background=True)
tx = pd.concat([tx, left_out], ignore_index=True)
tx["gene"] = tx["gene"].astype("category")

transformation = get_transformation(xenium.shapes["cell_boundaries"], get_all=True)
proseg.points["transcripts"] = PointsModel.parse(
    tx, coordinates={"x": "x", "y": "y", "z": "z"}, feature_key="gene",
    instance_key="assignment", transformations=transformation)
set_transformation(proseg.shapes["cell_boundaries"], transformation, set_all=True)
proseg.shapes["nucleus_boundaries"] = xenium.shapes["nucleus_boundaries"]            # 4. nuclei
proseg.images["morphology_focus"] = xenium.images["morphology_focus"]
```

For Visium HD, read **all** bins (`filtered_counts_file=False` in `spatialdata_io.visium_hd`) so that
every method starts from the same bins, convert with `segtraq.bins_to_transcripts`, and remove the
`DEPRECATED_` probes with the control-probe filter for every method alike.

**Step 1: run SegTraQ on every method** with the same reference and settings:

```python
st = {"Xenium": segtraq.SegTraQ(xenium), "Proseg": segtraq.SegTraQ(proseg, ...)}
for s in st.values():
    s.run_all(adata_ref=adata_ref, ref_cell_type="celltype_major")
```

**Step 2: compare.**

- `segtraq.pl.celltype_proportions(st, celltype_col="transferred_cell_type")`: cell-type composition per method.
- `segtraq.pl.metric_by_depth(st, metrics=[...], directions={...})`: compares per-cell metrics **at
  matched numbers of transcripts per cell**. Always do this: larger cells contain more transcripts and
  therefore look more contaminated, so raw means favour methods with small cells.
- A summary table: mean of per-cell metrics from `obs`, sample-level values from `uns`, with a direction
  per metric. Higher is better for `marker_balanced_accuracy`, `similarity_top_bottom`,
  `nucleus_fraction`, `iou`, `connectedness_transferred_cell_type`,
  `silhouette_score_transferred_cell_type`; lower is better for `contamination_strength`,
  `border_admixture_score`, `perc_unassigned_transcripts`.

There is no single winner: purity (cell typing) and transcript coverage trade off, so report both.

### Application 2: Identifying low-quality (spurious) samples

Tutorial: `docs/notebooks/multi_sample.py`
([rendered](https://lazdaria.github.io/SegTraQ/notebooks/multi_sample.html)).
Goal: in a study with many samples (FOVs, cores, slides), flag those with poor segmentation quality.

1. **Run SegTraQ on each sample** with the same keys, reference and settings (`run_all`).
2. **Summarise each sample** with one number per metric: sample-level values from `table.uns`,
   medians or means of per-cell values from `table.obs`. Use `NaN` when a module was skipped.
3. **Remove low-coverage samples first** with a baseline metric, e.g. median `transcript_count` below
   100 transcripts per cell. Few transcripts make most other metrics unreliable.
4. **Rank the remaining samples** on the expression-purity metrics with
   `segtraq.pl.sample_anomaly_scores`. Each metric becomes a robust z-score (median/MAD) multiplied by its
   direction; positive (better than median) values are clipped to 0 so only poor quality counts; an
   isolation forest scores how unusual each sample is.

```python
DIRECTIONS = {
    "border_admixture_score_mean": -1,
    "similarity_top_bottom_mean": +1,
    "contamination_strength_mean": -1,
    "rctd_contamination_med": -1,
    "marker_balanced_accuracy_med": +1,
    "silhouette_score_transferred_cell_type": +1,
    "connectedness_transferred_cell_type": +1,
}
z, anomaly, fig = segtraq.pl.sample_anomaly_scores(metrics_without_low_coverage, DIRECTIONS, sample_label="FOV")
anomaly.sort_values(ascending=False)   # highest = most likely problematic
```

The isolation forest assumes most samples are typical: use it with tens of samples or more. With few
samples, inspect the z-scores directly.

### Example data

`segtraq.datasets` downloads small, cached crops: `xenium_breast()`, `proseg_breast(raw=...)`,
`proseg_breast_cell_layers()`, `visium_hd_ovarian(raw=...)`, `cosmx_lung_fov()`, `cosmx_lung_tma()` (36
FOVs with precomputed metrics, ~710 MB) and `reference("breast" | "lung" | "ovarian")`.

### Pitfalls

- The constructor filters `sdata` **in place**; use `filter_kwargs={"inplace": False}` to keep the input.
- Compare methods only on harmonised objects (see Step 0 above) and at matched transcripts per cell.
- Reference genes must match the spatial gene names; set `ref_gene_key` / `query_gene_key` if they are in
  `var` columns rather than `var_names`.
- Cells with fewer than 10 transcripts or 5 genes are not labelled by label transfer.
- Visium HD transcripts share their bin centre, so distances below 2 µm are meaningless.

---

## Part 2: Working on SegTraQ

### Layout

- `src/segtraq/SegTraQ.py`: the `SegTraQ` class, its `run_*` methods and thin accessor facades
  (`_BLFacade`, `_RSFacade`, ...) that bind the module functions to the object's keys.
- `src/segtraq/<module>/`: `bl`, `rs`, `vl`, `cs`, `sp`, `ps`, `pl`; each has the public functions in
  one file and helpers in `utils.py`. A new public function needs: the function, its facade method in
  `SegTraQ.py`, an entry in `docs/modules/<module>.rst` and a test.
- `src/segtraq/utils.py`: shared helpers and the top-level utilities (`validate_spatialdata`,
  `bins_to_transcripts`, `run_label_transfer`, `markers_from_reference`, `cellpose`, `filter_cells`).
- `src/segtraq/datasets.py`: tutorial data (pooch, Zenodo).
- `docs/`: Sphinx. Tutorials are jupytext percent-format `.py` files in `docs/notebooks/`; API pages are
  generated from docstrings via autosummary in `docs/modules/*.rst`.
- `tests/`: pytest; needs the test data in `tests/data/`.

### Setup and commands

```bash
uv venv && source .venv/bin/activate
uv pip install -e ".[test]"
mkdir -p tests/data
curl -L --fail --retry 3 -o test_data.tar.gz "https://zenodo.org/records/24835739/files/segtraq_test_data_v22.tar.gz?download=1"
tar -xzf test_data.tar.gz -C tests
```

- `make qa`: black, ruff (lint with fixes, import sorting) and ruff format.
- `make test` or `pytest --import-mode=importlib`: tests.
- `make docs`: executes the changed notebooks and builds the HTML docs plus `llms.txt` /
  `llms-full.txt` in `docs/_build/html`. `make docs NOTEBOOK=quickstart` rebuilds one notebook.

### Conventions

- Python >= 3.12, line length 120, ruff rules E, W, F, I, B, UP.
- NumPy-style docstrings with `Parameters`, `Returns` (and `Notes` where useful). Types go in the
  docstring (`autodoc_typehints = "none"`), defaults as `default=...`. Docstrings are the API reference
  for both humans and agents, so state units, where results are stored and when `None` is returned.
- Functions that compute metrics take `inplace: bool = True`: store results (`obs`, `uns`, `var`) and
  return `None`, or return them without modifying the object when `inplace=False`.
- Missing optional inputs should skip a metric with a clear message, not crash `run_all`.
- When the public API or the recommended workflows change, update this file and the tutorials.
