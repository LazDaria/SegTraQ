.. highlight:: python

========
Datasets
========

Example data used in the tutorials: crops of the datasets analysed in the SegTraQ manuscript and
subsampled single-cell RNA-seq references. The files are stored in the Zenodo record
`SegTraQ tutorial data <https://doi.org/10.5281/zenodo.24757299>`_ and downloaded once and cached.
The sources of the original data are listed :ref:`below <data-sources>`.

.. currentmodule:: segtraq.datasets

.. autosummary::
   :toctree: generated
   :nosignatures:

   xenium_breast
   proseg_breast
   proseg_breast_cell_layers
   visium_hd_ovarian
   cosmx_lung_fov
   cosmx_lung_tma
   reference
   fetch
   cache_dir

.. _data-sources:

Data sources
============

.. list-table::
   :header-rows: 1
   :widths: 30 35 35

   * - Dataset
     - Original data
     - Publication
   * - :func:`xenium_breast`, :func:`proseg_breast`, :func:`proseg_breast_cell_layers`
     - Xenium human breast cancer, sample B2, `GEO GSM9509160 <https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM9509160>`_
     - Bilous et al. (2026), Nat. Methods, `doi:10.1038/s41592-026-03089-8 <https://doi.org/10.1038/s41592-026-03089-8>`_
   * - :func:`visium_hd_ovarian`
     - 10x Genomics, `Visium HD human ovarian cancer (fresh frozen) <https://www.10xgenomics.com/datasets/visium-hd-cytassist-gene-expression-ovarian-cancer-discovery-fresh-frozen>`_
     - –
   * - :func:`cosmx_lung_fov`, :func:`cosmx_lung_tma`
     - CosMx lung adenocarcinoma tissue microarray 1, `GEO GSM9046088 <https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM9046088>`_
     - Ozirmak Lermi et al. (2025), Nat. Commun., `doi:10.1038/s41467-025-63414-1 <https://doi.org/10.1038/s41467-025-63414-1>`_
   * - :func:`reference('breast') <reference>`
     - Breast cancer scFFPE (Flex), `GEO GSM7782698 <https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM7782698>`_; cell types from `Zenodo 10076046 <https://zenodo.org/records/10076046>`_
     - Janesick et al. (2023), Nat. Commun., `doi:10.1038/s41467-023-43458-x <https://doi.org/10.1038/s41467-023-43458-x>`_
   * - :func:`reference('lung') <reference>`
     - Lung adenocarcinoma, `CZ CELLxGENE Discover <https://cellxgene.cziscience.com/collections/0bebef1a-4607-4584-9070-dacf89a0d635>`_
     - Lee et al. (2026), Exp. Hematol. Oncol., `doi:10.1186/s40164-025-00740-6 <https://doi.org/10.1186/s40164-025-00740-6>`_
   * - :func:`reference('ovarian') <reference>`
     - 10x Genomics, `17k Human Ovarian Cancer scFFPE <https://www.10xgenomics.com/datasets/17k-human-ovarian-cancer-scFFPE>`_
     - –

The original data remain under their original licences.
