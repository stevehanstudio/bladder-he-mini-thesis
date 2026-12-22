# Computational Analysis of Nuclear Morphology and Spatial Heterogeneity in H&E-Stained Bladder Tissue

This working title is provisional. Diagnosis, grade, and tissue-compartment identities have not been confirmed by a pathologist.

The detailed notebooks are the local research record. A simplified Colab submission notebook and the final mini-thesis document have not been created yet.

## Scientific question

Can two tissue regions with similar nuclear density and nuclear size still differ in morphological populations, texture, and spatial organization?

## Workflow

1. Resolution comparison
2. Stain comparison
3. Native 40x nuclear segmentation
4. Feature extraction
5. Unsupervised PCA / UMAP / Leiden clustering
6. Cluster interpretation
7. Random Forest classification, planned
8. Spatial analysis, planned

## Completed notebooks

- [01_resolution_comparison.ipynb](notebooks/01_resolution_comparison.ipynb)
- [02_stain_comparison.ipynb](notebooks/02_stain_comparison.ipynb)
- [03_nuclear_segmentation.ipynb](notebooks/03_nuclear_segmentation.ipynb)
- [04_feature_extraction.ipynb](notebooks/04_feature_extraction.ipynb)
- [05_umap_leiden_clustering.ipynb](notebooks/05_umap_leiden_clustering.ipynb)
- [06_cluster_interpretation.ipynb](notebooks/06_cluster_interpretation.ipynb)

## Current observations

- ROI 1 and ROI 2 have similar density and median nuclear diameter near 4.19 µm. Nuclear area is about 13.8 µm², not 4.2 µm.
- Shared Haralick quantization reduced, but did not remove, the ROI contrast difference. Median contrast remains about 21% higher in ROI 1 after several QC exclusions.
- Leiden experiment C produced 7 morphological clusters. These are descriptive groups, not confirmed cell types.
- Cluster 1 is more common in ROI 1. Clusters 2, 4, and 5 are more common in ROI 2.
- Experiment C seed stability is moderate: mean ARI 0.43 across 10 seeds. Some clusters rematch poorly across seeds.

## Representative figures

H&E and segmentation:

![ROI 1 boundaries](figures/03_nuclear_segmentation/full_resolution/ROI_1_cellpose_boundaries_40x.png)

Cluster heatmap:

![Experiment C heatmap](figures/06_cluster_interpretation/previews/experiment_C_pooled_heatmap.png)

Cluster dot plot:

![Experiment C dot plot](figures/06_cluster_interpretation/previews/experiment_C_upper_quartile_dotplot.png)

Cluster composition:

![Cluster composition](figures/06_cluster_interpretation/previews/experiment_C_grouped_percentages.png)

Nuclear gallery:

![Cluster 0 gallery](figures/06_cluster_interpretation/previews/cluster_0_pca_representative.png)

Full-resolution versions are linked from the same folders without `previews/`.

## Viewers

Jupyter viewer:

```python
from he_mini.viewer import HEViewer
```

Click **Activate viewer** before using the mouse wheel. Escape restores notebook scrolling. Shift+wheel also zooms.

Napari viewer, optional:

```bash
conda activate napari-env
python scripts/launch_napari.py --roi ROI_1 --experiment C
```

The Napari layer list includes the tissue mask, yellow and black nuclear outlines, and one colored channel per Leiden cluster.

See [docs/napari_viewer.md](docs/napari_viewer.md) and [docs/data_model.md](docs/data_model.md).

## Limitations

No pathologist annotations are available. The two ROIs come from one specimen and are not independent biological replicates. The source SVS, masks, feature matrices, and AnnData objects remain local.

## Local requirements

- `comp_path_workshop` for notebooks
- `cellpose_arm64` for GPU segmentation
- `napari-env` for the optional desktop viewer
- local slide path and cached 40x ROIs
