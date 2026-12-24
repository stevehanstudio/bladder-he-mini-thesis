# Computational Analysis of Nuclear Morphology and Spatial Heterogeneity in H&E-Stained Bladder Tissue

This working title is provisional. Diagnosis, grade, and tissue-compartment identities have not been confirmed by a pathologist.

The H&E images used in this project are confidential unpublished research images from ongoing work in the Peng He Lab CellDIVE bladder project at UCSF. They are not to be shared, redistributed, or uploaded.

## Mini-thesis and computational notebook

The primary illustrated mini-thesis is retained locally. Public sharing of that microscopy report is not authorized.

Computational companion notebook:

- [Steve_Han_Computational_Pathology_Mini_Thesis.ipynb](submission/Steve_Han_Computational_Pathology_Mini_Thesis.ipynb)
- [Open in Colab](https://colab.research.google.com/github/stevehanstudio/bladder-he-mini-thesis/blob/main/submission/Steve_Han_Computational_Pathology_Mini_Thesis.ipynb)
- GitHub repository: [stevehanstudio/bladder-he-mini-thesis](https://github.com/stevehanstudio/bladder-he-mini-thesis)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/stevehanstudio/bladder-he-mini-thesis/blob/main/submission/Steve_Han_Computational_Pathology_Mini_Thesis.ipynb)

The companion notebook is a streamlined submission document. By default it uses permitted aggregate numerical results and saved summary tables. It does not load original H&E images, nuclear thumbnails, segmentation masks, or individual nuclear measurements. Optional image analysis remains disabled unless an authorized user supplies an RGB H&E image.

The detailed notebooks in `notebooks/` are the local research record. They document the full native 40x workflow and are distinct from the companion notebook.

Current status:

- The computational companion notebook has been created.
- The illustrated mini-thesis document has been created locally.
- 21 unique pilot annotations have been collected from one ROI 1 review pass.
- Supervised Random Forest classification remains future work.

## Scientific question

Can two tissue regions with similar nuclear density and nuclear size still differ in morphological populations, texture, and spatial organization?

## Experimental design

Two native 40x H&E regions of interest were cropped from one bladder specimen. Each ROI is 4096 x 4096 pixels. The native pixel size is 0.263012 µm, so each field is about 1077 µm wide.

ROI 1 contains vessels, densely packed small dark nuclei, and larger surrounding nuclei. ROI 2 is a separate field with clustered small dark nuclei, mixed stroma, and a dark linear region that may be a tissue fold. These notes are visual descriptions. They have not been confirmed by a pathologist.

## Project roadmap

### Core mini-thesis workflow

- H&E image selection — complete
- ROI selection — complete
- Cellpose segmentation — complete
- Nuclear feature extraction — complete
- Exploratory data analysis — complete
- Manual annotation — pilot complete, 21 unique objects
- Random Forest classification — future work
- Classification visualization — future work
- Selected spatial analysis — complete for the current clustering analysis
- Interpretation and limitations — complete in the local mini-thesis

### Supporting exploratory analyses

- Resolution comparison — complete
- RGB versus separated H&E segmentation — complete
- Leiden clustering — complete
- UMAP — complete
- Cluster stability — complete
- Nuclear morphology atlas — complete
- Texture sensitivity analysis — complete
- Interactive Napari exploration — complete, including segmentation comparison

### Future research

- CellDIVE comparison
- H&E and CellDIVE registration
- Protein-marker-assisted cell classification
- Whole-cell segmentation
- Additional tissue specimens
- Pathologist validation

A short proposed outline is in [docs/mini_thesis_outline.md](docs/mini_thesis_outline.md).

## Completed notebooks

- [01_resolution_comparison.ipynb](notebooks/01_resolution_comparison.ipynb)
- [02_stain_comparison.ipynb](notebooks/02_stain_comparison.ipynb)
- [03_nuclear_segmentation.ipynb](notebooks/03_nuclear_segmentation.ipynb)
- [04_feature_extraction.ipynb](notebooks/04_feature_extraction.ipynb)
- [05_umap_leiden_clustering.ipynb](notebooks/05_umap_leiden_clustering.ipynb)
- [06_cluster_interpretation.ipynb](notebooks/06_cluster_interpretation.ipynb)
- [07_stability_and_validation.ipynb](notebooks/07_stability_and_validation.ipynb)
- [08_leiden_resolution_analysis.ipynb](notebooks/08_leiden_resolution_analysis.ipynb)
- [09_cluster_separation_and_overlap.ipynb](notebooks/09_cluster_separation_and_overlap.ipynb)
- [10_manual_annotation_and_quality_control.ipynb](notebooks/10_manual_annotation_and_quality_control.ipynb)
- [11_nuclear_morphology_atlas.ipynb](notebooks/11_nuclear_morphology_atlas.ipynb)
- [12_nuclear_vs_whole_cell_segmentation.ipynb](notebooks/12_nuclear_vs_whole_cell_segmentation.ipynb)
- [submission/Steve_Han_Computational_Pathology_Mini_Thesis.ipynb](submission/Steve_Han_Computational_Pathology_Mini_Thesis.ipynb)

## Current observations

- ROI 1 and ROI 2 have similar density and median nuclear diameter near 4.19 µm. Nuclear area is about 13.8 µm².
- Shared Haralick quantization reduced, but did not remove, the ROI contrast difference. Median contrast remains about 21% higher in ROI 1. The difference remains after matching on area and hematoxylin quartiles.
- Leiden experiment C produced 7 morphological clusters. These are descriptive groups, not confirmed cell types.
- Cluster 1 is more common in ROI 1. Clusters 2, 4, and 5 are more common in ROI 2 at baseline. The cluster 1, 2, and 4 directions persist across adequately matched seeds. Clusters 5 and 6 rematch poorly.
- Experiment C seed stability is moderate: mean ARI 0.43 across 10 seeds on a verified fixed neighborhood graph.
- ROI 1 contains a higher fraction of elongated nuclei independently of Leiden clustering.
- Cluster 1 is enriched for elongated nuclei, but its members still range from oval to highly elongated profiles. Nearly circular cluster 1 nuclei, defined as eccentricity < 0.40, are rare.
- Median heatmaps hide within-cluster variation. Cluster 1 circularity is more variable than the pooled population, while its eccentricity IQR is narrower.
- A fixed-graph resolution sweep does not support replacing the baseline resolution 0.50 partition in this iteration. Resolution 0.40 is a useful broader comparison, and 0.70 is a finer comparison.
- In PCA neighbor space, Experiment C clusters are relatively pure: own-neighbor percentages range from about 81% to 90% at k = 15. UMAP neighborhoods are more mixed.
- Cluster 3 is mainly a round-to-oval group. Its median PCA neighbor fraction in Cluster 3 is 0.93. The stronger visual overlap with Cluster 1 appears mostly in the UMAP projection.
- UMAP preserves exact 15-neighbor lists poorly: median PCA-versus-UMAP neighborhood Jaccard similarity is 0.034.

## Evidence categories

| Directly measured observation | Computational interpretation | Biological hypothesis requiring validation | Alternative explanations |
|---|---|---|---|
| ROI 1 median Haralick contrast is higher than ROI 2 | The current analysis detects regional differences in within-mask intensity variation | Differences in nuclear chromatin appearance or cell composition may contribute | Staining variation, tissue processing, segmentation quality, residual confounding |
| Median nuclear diameter is similar in the two ROIs | Size alone does not separate the fields | The ROIs may still differ in cell-population mixture | Sectioning plane and partial segmentation affect apparent size |
| Cluster 1 is more common in ROI 1 at baseline | The elongated morphological group is unevenly distributed in these fields | ROI 1 may contain more elongated nuclear profiles | Cluster instability, merged masks, regional architecture |
| ROI 1 has more nuclei above the pooled eccentricity 75th percentile | Elongation differs even without Leiden IDs | A higher proportion of elongated nuclei may be present in ROI 1 | Segmentation merges and sectioning angle |
| Cluster 3 PCA neighborhoods are mostly Cluster 3 | Cluster 3 is not mainly a mixture of Clusters 0 and 1 in the clustering space | Cluster 3 may represent a larger round-to-oval morphological group | UMAP distortion, boundary nuclei, segmentation variation |

No biological hypothesis in this table has been established by the current analysis.

## Representative quantitative figures

Cluster heatmap:

![Experiment C heatmap](figures/06_cluster_interpretation/previews/experiment_C_pooled_heatmap.png)

Cluster composition:

![Cluster composition](figures/06_cluster_interpretation/previews/experiment_C_grouped_percentages.png)

PCA neighborhood mixing:

![PCA mixing](figures/09_cluster_separation_and_overlap/previews/pca_mixing_heatmap.png)

UMAP neighborhood mixing:

![UMAP mixing](figures/09_cluster_separation_and_overlap/previews/umap_mixing_heatmap.png)

Clusters 0, 1, and 3 on UMAP:

![Clusters 0 1 3](figures/09_cluster_separation_and_overlap/previews/umap_clusters_0_1_3.png)

H&E crops, ROI images, and segmentation overlays are not shown here. Those images are confidential unpublished research images from the Peng He Lab at UCSF and are not for redistribution.

## Viewers

Jupyter viewer:

```python
from he_mini.viewer import HEViewer
```

The Jupyter and Napari viewers display confidential unpublished H&E images from the Peng He Lab CellDIVE bladder project at UCSF. Do not share screenshots or exported images.

Click **Activate viewer** before using the mouse wheel. Escape restores notebook scrolling. Shift+wheel also zooms.

Napari viewer, optional:

```bash
conda activate napari-env
python scripts/launch_napari.py --roi ROI_1 --experiment C
python scripts/launch_napari.py --both --check
python scripts/launch_napari.py --roi ROI_1 --annotate --sample-set pilot_random
python scripts/launch_napari.py --roi ROI_2 --annotate --sample-set pilot_random
python scripts/launch_napari.py --roi ROI_1 --annotate --sample-set repeat_blinded --review-pass 2
python scripts/launch_napari.py --roi ROI_2 --annotate --sample-set repeat_blinded --review-pass 2
python scripts/launch_napari.py --roi ROI_1 --annotate --sample-set pilot_random --cpu-threads 2
bash scripts/launch_annotation.sh ROI_1 pilot_random
python scripts/launch_napari.py --segmentation-compare --field r2_mixed_nuclei
```

The exploratory Napari layer list includes the tissue mask, yellow and black nuclear outlines, and one colored channel per Leiden cluster. Mouse selection uses the segmentation layer transform. Annotation mode opens a separate viewer with the H&E image and the selected nuclear outline.

The **Nuclear Feature Explorer** dock colors nuclei by a continuous measurement such as eccentricity, hematoxylin OD, or PCA neighborhood purity. Default display limits are pooled across both ROIs. Cluster filters, threshold filters, and UMAP coloring can be synchronized with that dock. Exported selection tables stay in `results/exports/` and are not part of the GitHub record.

Blinded annotation uses a dedicated viewer and does not show Leiden labels, UMAP positions, or calculated morphology measurements. See [docs/manual_nuclear_annotation.md](docs/manual_nuclear_annotation.md).

See [docs/napari_viewer.md](docs/napari_viewer.md), [docs/segmentation_comparison_viewer.md](docs/segmentation_comparison_viewer.md), [docs/data_model.md](docs/data_model.md), [docs/glossary.md](docs/glossary.md), [docs/references.md](docs/references.md), [docs/random_forest_analysis_plan.md](docs/random_forest_analysis_plan.md), [docs/rf_annotation_recommendation.md](docs/rf_annotation_recommendation.md), and [docs/nuclear_morphology_reference.md](docs/nuclear_morphology_reference.md).

## Limitations

No pathologist annotations are available. The two ROIs come from one specimen and are not independent biological replicates. The 21,613 eligible nuclei are spatially correlated measurements, not 21,613 independent samples. A reviewed tissue-fold mask is not yet available. The 21 pilot annotations are exploratory and are not independent expert ground truth. The source SVS, masks, feature matrices, and AnnData objects remain local.

## Future directions

Supervised classification should wait for reviewed labels. Leiden cluster IDs are not ground truth.

A later comparison with CellDIVE spatial proteomics may be informative. H&E and CellDIVE may represent adjacent or nearby tissue sections, so region-level comparisons may be more realistic than exact individual-cell correspondence.

Historical 20x workshop scripts remain in the repository for provenance. The current analysis uses the native 40x pipeline in `notebooks/` and `src/he_mini/`.

## Local requirements

- `comp_path_workshop` for notebooks
- `cellpose_arm64` for GPU segmentation
- `napari-env` for the optional desktop viewer
- local slide path and cached 40x ROIs
