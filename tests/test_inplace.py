import pytest
import spatialdata as sd

import segtraq as st

# results that functions compute for themselves (Leiden labels, transcripts and genes per cell, nucleus
# matching); with inplace=False they must not be written to obs. Intermediate results that are reused
# by later calls (normalized layer, PCA, kNN graph, Delaunay graph, center/border shapes) are documented
# as stored also with inplace=False.
CALLS = {
    "connectedness (Leiden)": lambda s, ref: st.cs.connectedness(s, inplace=False),
    "transcript_density": lambda s, ref: st.bl.transcript_density(s, inplace=False),
    "run_label_transfer": lambda s, ref: st.run_label_transfer(
        s, ref, ref_cell_type="celltype", ref_raw_counts_layer="raw", inplace=False
    ),
    "percentage_transcripts_in_compartments": lambda s, ref: st.ps.percentage_transcripts_in_compartments(
        s, inplace=False
    ),
}


@pytest.mark.parametrize("name", CALLS)
def test_inplace_false_does_not_change_obs(sdata_new, adata_ref, name):
    sdata = sd.deepcopy(sdata_new)
    table = sdata.tables["table"]
    computed = ["transcript_count", "gene_count", "nucleus_id", "iou", "nucleus_fraction", "num_nuclei"]
    table.obs = table.obs.drop(columns=[c for c in computed if c in table.obs.columns])
    before = list(sdata.tables["table"].obs.columns)

    CALLS[name](sdata, adata_ref)

    assert list(sdata.tables["table"].obs.columns) == before
