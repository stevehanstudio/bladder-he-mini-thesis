# Computational Analysis of Nuclear Morphology and Spatial Heterogeneity in H&E-Stained Bladder Tissue

This working title is provisional. Diagnosis, grade, and tissue-compartment identities have not been confirmed by a pathologist.

The repository has two goals. The detailed notebooks are the local research and learning record. A later simplified Colab notebook will be prepared for workshop submission. That submission notebook and the final mini-thesis document have not been created in this iteration.

## Working configuration

- Native 40x RGB H&E
- 0.263012 µm/pixel from OpenSlide metadata
- Cellpose-SAM, diameter 50
- GPU inference in `cellpose_arm64`
- Crofton perimeter
- Minimum area 100 px² at 40x
- Original ROI origins, 4096 x 4096 pixels

Hematoxylin and eosin channels are used for visualization and feature extraction. Hematoxylin-only segmentation is not the primary method.

## Completed notebooks

- [01_resolution_comparison.ipynb](notebooks/01_resolution_comparison.ipynb)
- [02_stain_comparison.ipynb](notebooks/02_stain_comparison.ipynb)
- [03_nuclear_segmentation.ipynb](notebooks/03_nuclear_segmentation.ipynb)
- [04_feature_extraction.ipynb](notebooks/04_feature_extraction.ipynb)

## Planned notebooks

- `05_random_forest_classification.ipynb`
- `06_umap_leiden_clustering.ipynb`
- `07_spatial_analysis.ipynb`

UMAP/Leiden planning notes are in [docs/umap_leiden_plan.md](docs/umap_leiden_plan.md).

## Current findings

- Native 40x did not increase median nuclear diameter. Full-ROI medians remain near 4.19 µm.
- Experiment C remains the working segmentation configuration because 40x contours and circularity are more plausible.
- Hematoxylin-only segmentation produced many extra detections on red blood cells in a vessel lumen.
- ROI 1 and ROI 2 have similar nuclear density and median size. Both fields come from one specimen.

## Interactive viewer

```python
from he_mini.viewer import HEViewer
viewer = HEViewer(image=rgb, masks=masks, features=features, mpp=0.263012, roi_id="ROI_1")
viewer.show()
```

In a live notebook, set `SHOW_INTERACTIVE_VIEWER = True`. Use the mouse wheel to zoom around the pointer and drag to pan. GitHub readers should use the static figures.

## GPU execution

See [docs/gpu_environment.md](docs/gpu_environment.md).

```bash
conda activate cellpose_arm64
python scripts/extract_and_segment_rois.py
```

Notebook review uses `comp_path_workshop`.

## Important figures

- `figures/02_stain_comparison/full_resolution/rbc_lumen_segmentation_comparison.png`
- `figures/03_nuclear_segmentation/full_resolution/ROI_1_cellpose_boundaries_40x.png`
- `figures/03_nuclear_segmentation/full_resolution/ROI_2_cellpose_boundaries_40x.png`
- `figures/04_feature_extraction/full_resolution/feature_histograms.png`
- `figures/04_feature_extraction/full_resolution/montage_area.png`

## Limitations

No pathologist annotations are available. Manual validation candidates are listed in `results/validation/manual_validation_candidates.csv`. The source SVS, raw masks, and feature matrices remain local.

## Local rerun requirements

- local slide path in `roi_metadata.json` or `config/local_config.json`
- native 40x ROI PNGs
- cached segmentation masks
- `comp_path_workshop` for notebooks
- `cellpose_arm64` for GPU segmentation
