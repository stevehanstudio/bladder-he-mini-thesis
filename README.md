# Computational Analysis of Nuclear Morphology and Spatial Heterogeneity in H&E-Stained Bladder Tissue

This working title is provisional. Diagnosis, grade, and tissue-compartment identities have not been confirmed by a pathologist.

The detailed notebooks are the local research record. A simplified Colab submission notebook and the final mini-thesis document have not been created yet.

## Scientific question

Can two tissue regions with similar nuclear density and nuclear size still differ in morphological populations, texture, and spatial organization?

## Experimental design

Two native 40x H&E regions of interest were cropped from one bladder specimen. Each ROI is 4096 x 4096 pixels. The native pixel size is 0.263012 µm, so each field is about 1077 µm wide.

ROI 1 was selected from a tumor-immune margin with vessels and dense lymphocytic infiltrate. ROI 2 is a separate field with lymphoid aggregates, mixed stroma, and a tissue fold. These notes are provisional and have not been confirmed by a pathologist.

## Workflow

1. Resolution comparison
2. Stain comparison
3. Native 40x nuclear segmentation with Cellpose
4. Feature extraction: nuclear morphology, stain optical density, and Haralick texture
5. Unsupervised PCA / UMAP / Leiden clustering
6. Cluster interpretation
7. Stability and validation
8. Random Forest classification, planned
9. Spatial analysis, planned

## Completed notebooks

- [01_resolution_comparison.ipynb](notebooks/01_resolution_comparison.ipynb)
- [02_stain_comparison.ipynb](notebooks/02_stain_comparison.ipynb)
- [03_nuclear_segmentation.ipynb](notebooks/03_nuclear_segmentation.ipynb)
- [04_feature_extraction.ipynb](notebooks/04_feature_extraction.ipynb)
- [05_umap_leiden_clustering.ipynb](notebooks/05_umap_leiden_clustering.ipynb)
- [06_cluster_interpretation.ipynb](notebooks/06_cluster_interpretation.ipynb)
- [07_stability_and_validation.ipynb](notebooks/07_stability_and_validation.ipynb)

## Current observations

- ROI 1 and ROI 2 have similar density and median nuclear diameter near 4.19 µm. Nuclear area is about 13.8 µm².
- Shared Haralick quantization reduced, but did not remove, the ROI contrast difference. Median contrast remains about 21% higher in ROI 1. The difference remains after matching on area and hematoxylin quartiles.
- Leiden experiment C produced 7 morphological clusters. These are descriptive groups, not confirmed cell types.
- Cluster 1 is more common in ROI 1. Clusters 2, 4, and 5 are more common in ROI 2 at baseline. The cluster 1, 2, and 4 directions persist across adequately matched seeds. Clusters 5 and 6 rematch poorly.
- Experiment C seed stability is moderate: mean ARI 0.43 across 10 seeds on a verified fixed neighborhood graph.
- ROI 1 contains a higher fraction of elongated nuclei independently of Leiden clustering.

## Evidence categories

| Directly measured observation | Computational interpretation | Biological hypothesis requiring validation | Alternative explanations |
|---|---|---|---|
| ROI 1 median Haralick contrast is higher than ROI 2 | The current analysis detects regional differences in within-mask intensity variation | Differences in nuclear chromatin appearance or cell composition may contribute | Staining variation, tissue processing, segmentation quality, residual confounding |
| Median nuclear diameter is similar in the two ROIs | Size alone does not separate the fields | The ROIs may still differ in cell-population mixture | Sectioning plane and partial segmentation affect apparent size |
| Cluster 1 is more common in ROI 1 at baseline | The elongated morphological group is unevenly distributed in these fields | ROI 1 may contain more elongated stromal or other elongated nuclear profiles | Cluster instability, merged masks, regional architecture |
| ROI 1 has more nuclei above the pooled eccentricity 75th percentile | Elongation differs even without Leiden IDs | A higher proportion of elongated nuclei may be present in ROI 1 | Segmentation merges and sectioning angle |

No biological hypothesis in this table has been established by the current analysis.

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

Matched texture comparison:

![Matched contrast](figures/07_stability_and_validation/previews/matched_contrast_heatmaps.png)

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
python scripts/launch_napari.py --both --check
```

The Napari layer list includes the tissue mask, yellow and black nuclear outlines, and one colored channel per Leiden cluster. Mouse selection uses the segmentation layer transform.

See [docs/napari_viewer.md](docs/napari_viewer.md), [docs/data_model.md](docs/data_model.md), [docs/glossary.md](docs/glossary.md), and [docs/references.md](docs/references.md).

## Limitations

No pathologist annotations are available. The two ROIs come from one specimen and are not independent biological replicates. The 21,613 eligible nuclei are spatially correlated measurements, not 21,613 independent samples. A reviewed tissue-fold mask is not yet available. The source SVS, masks, feature matrices, and AnnData objects remain local.

## Future directions

Supervised classification should wait for reviewed labels. Leiden cluster IDs are not ground truth.

A later comparison with CellDIVE spatial proteomics may be informative. H&E and CellDIVE may represent adjacent or nearby tissue sections, so region-level comparisons may be more realistic than exact individual-cell correspondence.

## Local requirements

- `comp_path_workshop` for notebooks
- `cellpose_arm64` for GPU segmentation
- `napari-env` for the optional desktop viewer
- local slide path and cached 40x ROIs
