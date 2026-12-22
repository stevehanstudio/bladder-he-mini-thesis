# Bladder H&E mini-thesis

This repository develops the OmicsLogic Computational Pathology Workshop mini-thesis using local H&E images from the BladderDIVE research project. The workshop methods remain the baseline: Cellpose segmentation, morphology and Haralick features, Random Forest classification, and spatial analysis. The current work improves segmentation review, measurement validity, documentation, and visualization.

The source SVS, original ROI exports, masks, and thesis document stay local. Selected notebook figures may be shared for review.

## Current findings

- Native 40x did not increase median nuclear diameter. Historical CPU comparisons remain near 4.2-4.3 µm.
- Experiment C, native 40x with diameter 50, is the provisional working configuration. Diameter is an inference rescaling parameter, not a measured nuclear size.
- Default `regionprops` circularity above 1 at 20x is a perimeter-measurement artifact. Crofton perimeter is the current primary estimator.
- Hematoxylin input increased detections, including many objects on red blood cells in a vessel lumen. RGB remains the provisional segmentation input.
- A compatible GPU environment already exists: `cellpose_arm64`. See `docs/gpu_environment.md`.

These findings are provisional. No pathologist annotations are available yet.

## Notebooks

Completed for review:

- `notebooks/01_resolution_comparison.ipynb`
- `notebooks/02_stain_comparison.ipynb`

Planned after segmentation review:

- `notebooks/03_nuclear_segmentation.ipynb`
- `notebooks/04_feature_extraction.ipynb`
- `notebooks/05_random_forest_classification.ipynb`
- `notebooks/06_spatial_analysis.ipynb`
- `notebooks/07_umap_leiden_clustering.ipynb` optional; see `docs/umap_leiden_plan.md`

## Local files required to rerun

- `roi_metadata.json` or `config/local_config.json`
- local SVS path
- cached crops in `experiments/resolution_compare/crops/`
- historical masks in `experiments/resolution_compare/outputs/`
- stain masks in `experiments/stain_compare/masks/`

Copy `config/local_config.example.json` to `config/local_config.json` if needed. Do not commit private paths.

## Run

Notebook review and CPU analysis:

```bash
conda activate comp_path_workshop
jupyter lab
```

GPU segmentation:

```bash
conda activate cellpose_arm64
python scripts/run_stain_segmentation.py
```

Open the notebooks with the `comp_path_workshop` kernel. Set `SHOW_INTERACTIVE_VIEWER = True` in a live Jupyter session to use the interactive viewer.

Manual validation instructions are in `docs/manual_validation.md`.

## Baseline

The original pipeline and thesis draft are preserved locally in `baseline/`, `run_mini_thesis.py`, and `Mini-thesis_Bladder_HE_PH001.docx`. The final thesis document will not be regenerated until the analytical methodology is reviewed.
