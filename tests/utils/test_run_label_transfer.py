import numpy as np
import spatialdata as sd

import segtraq as st


def test_label_transfer_independent_of_cluster_separability_layer(sdata_new, adata_ref):
    """The normalized layer of the cluster metrics (other target_sum) must not be reused by label transfer."""

    def transfer(sdata):
        return st.run_label_transfer(
            sdata, adata_ref, ref_cell_type="celltype", ref_raw_counts_layer="raw", inplace=False
        ).set_index("cell_id")["transferred_cell_type"]

    def with_counts():
        # only cells with counts, so that the cluster metrics store their layer in the table
        sdata = sd.deepcopy(sdata_new)
        table = sdata.tables["table"]
        sdata.tables["table"] = table[np.asarray(table.X.sum(axis=1)).ravel() > 0].copy()
        return sdata

    expected = transfer(with_counts())
    sdata = with_counts()
    st.cs.connectedness(sdata, inplace=False)

    assert transfer(sdata).loc[expected.index].astype(str).equals(expected.astype(str))
