# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.5
#   kernelspec:
#     display_name: segtraq2_env
#     language: python
#     name: segtraq2_env
# ---

# %% [markdown]
# # Module: Clustering Stability
#
# When analyzing (spatial) transcriptomics data, cells are typically clustered
# into cell types based on their RNA expression. If the segmentation of a spatial transcriptomics
# dataset went well, we would assume that the resulting clusters are well separated. The `clustering stability` (`cs`)
# module includes some functions to apply clustering and assess its robustness.
# The figure below shows a bad clustering (lots of overlap) vs. a good clustering.
#
# <center>
#  <img src='../_static/img/docs/clustering_stability.png' width='90%' />
# </center>
#
# To follow along with this tutorial, you can download the data from
# [here](https://oc.embl.de/index.php/s/YSvZTt8AArh4c5a).

# %%
# %load_ext autoreload
# %autoreload 2

import warnings

warnings.simplefilter(action="ignore", category=FutureWarning)

# %%
import importlib

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
import seaborn as sns
import spatialdata as sd
import spatialdata_plot  # noqa: F401

import segtraq

segtraq.settings.n_jobs = 8  # Use 8 CPU cores (-1 for all available cores)


# %%
def filter_zero_count_cells(adata: ad.AnnData) -> ad.AnnData:
    """
    Return a view of adata excluding cells with zero total counts.
    Does NOT modify the original object.
    """
    if sp.issparse(adata.X):
        total_counts = np.array(adata.X.sum(axis=1)).flatten()
    else:
        total_counts = adata.X.sum(axis=1)

    mask = total_counts > 0
    return adata[mask, :]


# %%
# example datasets on which we can compare performance
st_bidcell = segtraq.SegTraQ(
    sd.read_zarr("../../data/xenium_5K_data/bidcell.zarr"),
    images_key="image",
    points_background_id=0,
    tables_area_key=None,
    tables_centroid_x_key="cell_centroid_x",
    tables_centroid_y_key="cell_centroid_y",
)

st_segger = segtraq.SegTraQ(
    sd.read_zarr("../../data/xenium_5K_data/segger.zarr"),
    images_key="image",
    tables_centroid_x_key="cell_centroid_x",
    tables_centroid_y_key="cell_centroid_y",
)

st_xenium = segtraq.SegTraQ(
    sd.read_zarr("../../data/xenium_5K_data/xenium.zarr"),
    images_key="image",
    tables_centroid_x_key="x_centroid",
    tables_centroid_y_key="x_centroid",
)

st_proseg2 = segtraq.SegTraQ(
    sd.read_zarr("../../data/xenium_5K_data/proseg2.zarr"),
    images_key="image",
    points_cell_id_key="assignment",
    points_background_id=2**32 - 1,
    points_gene_key="gene",
    tables_area_key=None,
    tables_cell_id_key="cell",
    shapes_cell_id_key="cell",
    tables_centroid_x_key="centroid_x",
    tables_centroid_y_key="centroid_y",
)

st_dict = {"bidcell": st_bidcell, "segger": st_segger, "xenium": st_xenium, "proseg2": st_proseg2}

# %% [markdown]
# ## The problem
# Segmentation errors affect downstream analysis in spatial transcriptomics datasets.
# For example, let's consider the UMAPs of four different segmentations.
# You can see below that they differ substantially.

# %%
fig, axs = plt.subplots(1, 4, figsize=(8, 2))

# Flatten axs in case of single row/column
axs = axs.flatten()

for i, (method, st) in enumerate(st_dict.items()):
    # here, we do not want to alter the original data, so we create a deep copy
    sdata = st.sdata
    adata = sd.deepcopy(sdata.tables["table"])

    # this is all done internally by SegTraQ as well before computing the cs metrics,
    # so you are not required to run this manually
    # normalizing and log-transforming the counts
    sc.pp.normalize_total(adata, inplace=True)
    sc.pp.log1p(adata)
    # computing a PCA and neighbors
    sc.pp.pca(adata)
    sc.pp.neighbors(adata)

    adata = filter_zero_count_cells(adata)

    sc.tl.umap(adata)
    sc.tl.leiden(adata, flavor="igraph", n_iterations=2)

    sc.pl.umap(
        adata,
        color="leiden",
        ax=axs[i],
        show=False,
        title=method,
        legend_loc=None,
    )

plt.tight_layout()
plt.show()

# %% [markdown]
# ## Cluster Connectedness
#
# Cluster connectedness (CC) measures how well cells with the same cluster
# assignment are connected in the expression-based neighborhood graph.
# For every cell, it computes the fraction of neighbors sharing the same cluster label.
# These fractions are first averaged within each cluster, and then across clusters,
# so that every cluster counts equally and one large cluster cannot dominate the score.
# Clusters with fewer than 10 cells (adjustable with `min_cluster_size`) are left out.
# Finally, the score is corrected for chance: 1 means that all neighbors share the
# cell's label, 0 means that the labels are no better than randomly assigned ones.
# In general, the higher this value is, the better.
#
# By default, we compute this metric using Leiden clustering at resolution 0.2.
# You can adjust this with the `resolution` parameter.
# Alternatively, connectedness can be computed using existing cell-type annotations
# by specifying `cell_type_key`.

# %%
ccs = {}
for method, st in st_dict.items():
    ccs[method] = st.cs.connectedness(leiden_kwargs={"flavor": "igraph"})
ccs

# %% [markdown]
# ## Silhouette Score
#
# A slightly more elaborate metric is the silhouette score.
# It measures how similar an object is to its own cluster (cohesion) compared to other clusters (separation).
# Values range from −1 to +1, where a high value indicates that the object is well matched to its
# own cluster and poorly matched to neighboring clusters.
#
# By default, we compute this metric using Leiden clustering at resolution 0.2.
# You can adjust this with the `resolution` parameter.
# As for connectedness, the silhouette score can also be computed using existing
# cell-type annotations by specifying `cell_type_key`.

# %%
silhouette_scores = {}
for method, st in st_dict.items():
    silhouette_scores[method] = st.cs.silhouette_score(leiden_kwargs={"flavor": "igraph"})
silhouette_scores

# %% [markdown]
# At the end, all of our metrics are stored in the `spatialdata` object.

# %%
st_dict["proseg2"].sdata.tables["table"]

# %% [markdown]
# ## Visualization
#
# Looking at numbers is one thing, but interpretation will be a lot easier if we visualize our results.
# The following code block demonstrates how the four methods compare.

# %%
# putting everything into a dataframe for easier plotting
results_df = pd.DataFrame(
    {
        "Method": list(ccs.keys()),
        "Connectedness": list(ccs.values()),
        "Silhouette Score": list(silhouette_scores.values()),
    }
)

# %%
# plotting the connectedness vs. silhouette score
plt.figure(figsize=(4, 3))
sns.scatterplot(data=results_df, x="Connectedness", y="Silhouette Score", hue="Method", style="Method", s=100)
plt.xlabel("Connectedness (↑)")
plt.ylabel("Silhouette Score (↑)")
plt.title("Connectedness vs. Silhouette Score")
plt.xlim(0, 1)
plt.ylim(-1, 1)
plt.legend(title="Method")
plt.show()

# %% [markdown]
# ## Clustering quality using transferred cell-type labels
#
# Besides Leiden clusters, connectedness and silhouette score can also be
# computed using cell-type annotations. This allows us to assess how well
# biologically defined cell types are separated in expression space.
#
# Here, we first perform label transfer from an scRNA-seq reference dataset
# and then compute both metrics using the transferred cell-type labels.

# %%
# Running label transfer from an scRNA-seq dataset
adata_ref = ad.read_h5ad("../../data/xenium_5K_data/BC_scRNAseq_Janesick.h5ad")

for _method, st in st_dict.items():
    st.run_label_transfer(
        adata_ref,
        ref_cell_type="celltype_major",
        ref_raw_counts_layer="raw",
        inplace=True,
    )

# %% [markdown]
# We can now compute connectedness and silhouette score using the transferred
# cell-type annotations instead of Leiden clusters by specifying `cell_type_key`.

# %%
ccs_labels = {}
silhouette_scores_labels = {}

for method, st in st_dict.items():
    ccs_labels[method] = st.cs.connectedness(cell_type_key="transferred_cell_type")
    silhouette_scores_labels[method] = st.cs.silhouette_score(cell_type_key="transferred_cell_type")

# %%
results_labels_df = pd.DataFrame(
    {
        "Method": list(ccs_labels.keys()),
        "Connectedness": list(ccs_labels.values()),
        "Silhouette Score": list(silhouette_scores_labels.values()),
    }
)

results_labels_df

# %% [markdown]
# ## Session Info

# %%
print(importlib.metadata.version("spatialdata"))
print(importlib.metadata.version("spatialdata_plot"))
print(importlib.metadata.version("scanpy"))
