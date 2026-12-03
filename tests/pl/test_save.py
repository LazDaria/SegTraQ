import matplotlib

matplotlib.use("Agg")

import segtraq


def test_save_to_file_in_new_folder(segtraq_obj, tmp_path):
    """`save` writes the figure to the given file, creating missing folders."""
    st_dict = {"test1": segtraq_obj, "test2": segtraq_obj}
    calls = {
        "celltype_proportions.png": lambda p: segtraq.pl.celltype_proportions(
            st_dict, celltype_col="transferred_cell_type", save=p
        ),
        "boxplot.png": lambda p: segtraq.pl.boxplot(
            st_dict, celltype_col="transferred_cell_type", value_key="transcript_count", save=p
        ),
        "boxplot_combined.png": lambda p: segtraq.pl.boxplot_combined(
            st_dict, celltype_col="transferred_cell_type", value_key="transcript_count", save=p
        ),
    }
    for name, plot in calls.items():
        path = tmp_path / "figures" / name
        plot(str(path))
        assert path.is_file(), f"{name} was not written"
