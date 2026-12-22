# Tissue-fold annotation

ROI 2 metadata records a tissue fold. A dark linear region is visible on the native 40x crop, but no reviewed exclusion mask is stored with the baseline analysis.

Dark staining alone is not used to classify a fold. Dense lymphoid aggregates and other genuine tissue structures can also appear dark.

## Manual annotation

```bash
conda activate napari-env
python scripts/annotate_tissue_fold.py --roi ROI_2 --notes "Reviewed suspected fold"
```

Draw polygons around the suspected fold, then close the viewer. The script writes:

- `results/annotations/ROI_2_tissue_fold_mask.npy`
- `results/annotations/ROI_2_tissue_fold_annotation.json`

QuPath polygons exported as a binary mask with the same 4096 x 4096 shape are also acceptable if they are saved to the same path after review.

## Reuse

`scripts/analyze_stability.py` loads a saved mask if it exists. Nuclei are excluded when at least 25% of their mask pixels overlap the annotation. The baseline tables are not overwritten.

If no mask is present, the sensitivity analysis is reported as incomplete and the baseline results remain unchanged.
