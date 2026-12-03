.. highlight:: python

=================
Utility functions
=================

The utility functions prepare data for SegTraQ (converting Visium HD bins to transcripts,
validating a SpatialData object, segmenting nuclei, filtering cells) and provide helpers for the
supervised metrics (label transfer and marker genes from a reference).

.. autofunction:: segtraq.bins_to_transcripts
.. autofunction:: segtraq.validate_spatialdata
.. autofunction:: segtraq.cellpose
.. autofunction:: segtraq.filter_cells
.. autofunction:: segtraq.run_label_transfer
.. autofunction:: segtraq.markers_from_reference
