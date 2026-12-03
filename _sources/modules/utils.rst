.. highlight:: python

=================
Utility functions
=================

The utility functions prepare data for SegTraQ (converting Visium HD bins to transcripts,
validating a SpatialData object, segmenting nuclei, filtering cells) and provide helpers for the
supervised metrics (label transfer and marker genes from a reference).

.. currentmodule:: segtraq

.. autosummary::
   :toctree: generated
   :nosignatures:

   bins_to_transcripts
   validate_spatialdata
   cellpose
   filter_cells
   run_label_transfer
   markers_from_reference
