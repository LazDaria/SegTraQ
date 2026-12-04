import numpy as np
import pytest
import spatialdata as sd

import segtraq as st


def test_perc_unassigned_transcripts_per_gene(sdata_new):
    perc_unassigned = st.bl.perc_unassigned_transcripts_per_gene(sdata_new)
    arr = perc_unassigned["perc_unassigned"].values
    assert np.all((arr >= 0) & (arr <= 100)), "Percentage of unassigned transcripts should be between 0 and 100"
    assert "perc_unassigned" in sdata_new.tables["table"].var.columns, "'perc_unassigned' should be present in var"


def test_perc_unassigned_transcripts_per_gene_invalid_key(sdata_new):
    with pytest.raises(KeyError):
        st.bl.perc_unassigned_transcripts_per_gene(sdata_new, points_key="invalid_key")
    with pytest.raises(KeyError):
        st.bl.perc_unassigned_transcripts_per_gene(sdata_new, points_cell_id_key="invalid_key")
    with pytest.raises(KeyError):
        st.bl.perc_unassigned_transcripts_per_gene(sdata_new, points_gene_key="invalid_key")


def test_perc_unassigned_transcripts_per_gene_tables_gene_key(sdata_new):
    """With gene names in a var column (var_names are IDs), the values are matched via that column."""
    table = sdata_new.tables["table"].copy()
    table.var["gene_symbol"] = table.var_names.to_numpy()
    table.var_names = [f"ID{i}" for i in range(table.n_vars)]
    sdata = sd.SpatialData(points={"transcripts": sdata_new.points["transcripts"]}, tables={"table": table})

    result = st.bl.perc_unassigned_transcripts_per_gene(sdata, tables_gene_key="gene_symbol")

    var = sdata.tables["table"].var.set_index("gene_symbol")
    genes = var.index.intersection(result.index)
    assert len(genes) > 0
    assert np.allclose(var.loc[genes, "perc_unassigned"], result.loc[genes, "perc_unassigned"])
