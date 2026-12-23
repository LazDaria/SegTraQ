.. highlight:: python

==================================
The baseline (:code:`bl`) accessor
==================================

The baseline accessor provides basic quality metrics such as the number of cells, the number of genes, the number of detected genes per cell, cell shape and image intensities per cell.

.. currentmodule:: segtraq.bl

.. autosummary::
   :toctree: generated
   :nosignatures:

   num_cells
   num_transcripts
   num_genes
   perc_unassigned_transcripts
   perc_unassigned_transcripts_per_gene
   transcripts_per_cell
   genes_per_cell
   mean_transcripts_per_gene_per_cell
   transcript_density
   morphological_features
   image_features
