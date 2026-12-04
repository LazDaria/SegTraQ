import anndata as ad
import numpy as np
import pandas as pd
import spatialdata as sd
from spatialdata.models import TableModel

from segtraq.utils import _get_norm_log, _get_segtraq_markers, _store_segtraq_markers


def _sdata(genes):
    table = ad.AnnData(np.ones((3, len(genes))), var=pd.DataFrame(index=genes))
    return sd.SpatialData(tables={"table": TableModel.parse(table)})


def test_stored_markers_survive_removed_genes():
    """Markers are stored as gene names, so removing other genes afterwards does not shift them."""
    sdata = _sdata([f"g{i}" for i in range(10)])
    markers = {"A": {"positive": ["g5", "g6"], "negative": ["g8"]}, "B": {"positive": ["g8"], "negative": []}}
    _store_segtraq_markers(sdata, markers)

    table = sdata.tables["table"]
    sdata.tables["table"] = table[:, table.var_names != "g1"].copy()  # e.g. a control probe removed later

    assert _get_segtraq_markers(sdata.tables["table"], None) == markers


def test_markers_stored_as_positions_are_still_read():
    """Objects saved by older SegTraQ versions store the markers as positions in the gene list."""
    sdata = _sdata([f"g{i}" for i in range(10)])
    sdata.tables["table"].uns["segtraq_markers"] = {
        "A": {"positive": np.array([5, 6], dtype=np.int32), "negative": np.array([8], dtype=np.int32)}
    }

    assert _get_segtraq_markers(sdata.tables["table"], None) == {"A": {"positive": ["g5", "g6"], "negative": ["g8"]}}


def test_normalized_layer_keeps_log1p_note_of_the_user():
    """Only a layer is log-transformed, so SegTraQ must not mark X as log-transformed (scanpy < 1.13)."""
    counts = ad.AnnData(np.random.default_rng(0).poisson(3, size=(20, 5)).astype(float))
    assert "log1p" not in _get_norm_log(counts.copy()).uns

    counts.uns["log1p"] = {"base": 2}  # the user's own note for X
    assert _get_norm_log(counts).uns["log1p"] == {"base": 2}
