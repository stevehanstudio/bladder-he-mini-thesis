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
6. Random Forest classification, planned
7. Spatial analysis, planned

## Completed notebooks

- [01_resolution_comparison.ipynb](notebooks/01_resolution_comparison.ipynb)
- [02_stain_comparison.ipynb](notebooks/02_stain_comparison.ipynb)
- [03_nuclear_segmentation.ipynb](notebooks/03_nuclear_segmentation.ipynb)
- [04_feature_extraction.ipynb](notebooks/04_feature_extraction.ipynb)
- [05_umap_leiden_clustering.ipynb](notebooks/05_umap_leiden_clustering.ipynb)

## Current observations

- ROI 1 and ROI 2 have similar density and median nuclear diameter near 4.19 µm.
- Shared Haralick quantization reduced, but did not remove, the ROI contrast difference.
- Leiden experiment C produced 7 morphological clusters. These are descriptive groups, not confirmed cell types.
- Cluster proportions differ between ROIs even though aggregate size and density are similar.

## Representative figures

H&E and segmentation:

![ROI 1 boundaries](figures/03_nuclear_segmentation/full_resolution/ROI_1_cellpose_boundaries_40x.png)

RGB versus hematoxylin vessel comparison:

![RBC comparison](figures/02_stain_comparison/previews/rbc_lumen_segmentation_comparison.png)

UMAP comparison:

![UMAP ABC](figures/05_umap_leiden_clustering/previews/umap_ABC.png)

Cluster map:

![ROI 1 clusters](figures/05_umap_leiden_clustering/previews/ROI_1_leiden_C_centroids.png)

## Interactive viewer

```python
from he_mini.viewer import MultiROIViewer, LinkedUMAPViewer
```

Set `SHOW_INTERACTIVE_VIEWER = True` in a live Jupyter session. Use the mouse wheel to zoom and drag to pan. GitHub readers should use the static figures.

## Limitations

No pathologist annotations are available. Manual review candidates are in `results/validation/`. The source SVS, masks, feature matrices, and AnnData objects remain local.

## Local requirements

- `comp_path_workshop` for notebooks
- `cellpose_arm64` for GPU segmentation
- local slide path and cached 40x ROIs
