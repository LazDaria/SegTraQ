# SegTraQ

[![PyPI version](https://badge.fury.io/py/segtraq.svg)](https://badge.fury.io/py/segtraq)

> ⚠️ Note: SegTraQ is under active development. 
> Features, interfaces, and functionality may change in upcoming releases. 
> SegTraQ currently supports imaging-based spatial transcriptomics data only. 
> Support for sequencing-based spatial transcriptomics is in development and will be included in a future release.
> To install the latest development version, run `pip install git+https://github.com/LazDaria/SegTraQ`.

SegTraQ (**Seg**mentation and **Tra**nscript Assignment **Q**uality Assessment) is a Python toolkit for quantitative and visual quality assessment of segmentation and transcript assignment in spatial omics data.

<p align="center" width="100%">
    <img src="docs/_static/img/segtraq.png" alt="SegTraQ provides six modules that assess different aspects of segmentation quality in spatial transcriptomics data." style="width:100%;">
</p>

## Getting Started
Please refer to the [documentation](https://lazdaria.github.io/SegTraQ) for details on the API and tutorials.

## Installation

To install `SegTraQ`, first create a python environment and install the package using 

```
pip install segtraq
```

The installation of the package should take less than a minute.

## Configuration

The number of CPU cores used by SegTraQ can be set globally via `segtraq.settings.n_jobs` or individually for each metric using the `n_jobs` parameter. By default, SegTraQ uses one core (`n_jobs=1`).

```python
import segtraq as st

st.settings.n_jobs -1  # Use all available CPU cores
```

## Using SegTraQ with AI agents

[`AGENTS.md`](AGENTS.md) is a condensed guide for AI coding agents, covering the main workflows
(comparing segmentation methods, identifying low-quality samples) and how to develop SegTraQ.
A plain-text version of the documentation is available at
[llms.txt](https://lazdaria.github.io/SegTraQ/llms.txt) (index) and
[llms-full.txt](https://lazdaria.github.io/SegTraQ/llms-full.txt) (all pages and the API reference).


## System Requirements
### Hardware Requirements
`SegTraQ` requires only a standard computer with enough RAM to support the in-memory operations.

### Software Requirements
`SegTraQ` depends on the following packages:
```
spatialdata
spatialdata-plot
anndata
scanpy
squidpy
ovrlpy
ome_zarr
geopandas
rtree
rasterio
tqdm
joblib
ipywidgets
rctd-py (optional)
```