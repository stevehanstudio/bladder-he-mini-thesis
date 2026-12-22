# Bladder H&E mini-thesis (local)

This folder holds the mini-thesis analysis for the OmicsLogic **Applied Computational Pathology** workshop. The analysis uses slide `PH 001 C13_085117.svs` from ongoing research in the Peng He Lab CellDIVE bladder project at UCSF.

These H&E images are not to be shared. Do not upload the SVS, ROI PNGs, figures, or thesis to a shared drive, public notebook, or other external location.

## Files

- `rois/ROI_1.png` training field, 20x
- `rois/ROI_2.png` unseen test field, 20x
- `run_mini_thesis.py` Cellpose, features, random forest, spatial scores
- `results/summary.json` measured counts
- `figures/` thesis figures
- `Mini-thesis_Bladder_HE_PH001.docx` draft thesis
- `reference_theses/` peer submissions used only as local formatting benchmarks
- `baseline/` preserved copy of the current pipeline, ROIs, results, figures, and thesis
- `experiments/compare_resolution.py` 20x versus 40x Cellpose comparison; outputs stay local
- `notebooks/01_resolution_comparison.ipynb` documented review of the resolution comparison

The executed notebook embeds confidential H&E images and results. Keep it local. Clear outputs before any public share.

## Rerun

From this folder, with the workshop Python environment active:

```bash
conda activate comp_path_workshop
python run_mini_thesis.py
python write_thesis.py
```
