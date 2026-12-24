# Tissue-fold annotation

ROI 2 metadata records a tissue fold. A dark linear region is visible on the native 40x crop, but no reviewed exclusion mask is stored with the baseline analysis.

The ROI 2 crop is a confidential unpublished H&E image from the Peng He Lab CellDIVE bladder project at UCSF. It is not to be shared, redistributed, or uploaded.

Dark staining alone is not used to classify a fold. Dense lymphoid aggregates and other genuine tissue structures can also appear dark.

## Manual annotation

Launch the ROI 2 fold tool from the repository root:

```bash
conda activate napari-env
python scripts/annotate_tissue_fold.py --roi ROI_2 --notes "Reviewed suspected fold"
```

Draw one or more polygons around the suspected fold. Do not outline every dark region. Close the viewer after the polygons are complete. The script then rasterizes the polygons and writes the mask.

Draw polygons around the suspected fold, then close the viewer. The script writes:

- `results/annotations/ROI_2_tissue_fold_mask.npy`
- `results/annotations/ROI_2_tissue_fold_annotation.json`

QuPath polygons exported as a binary mask with the same 4096 x 4096 shape are also acceptable if they are saved to the same path after review.

## Reuse

`scripts/analyze_stability.py` loads a saved mask if it exists. Nuclei are excluded when at least 25% of their mask pixels overlap the annotation. The baseline tables are not overwritten.

If no mask is present, the sensitivity analysis is reported as incomplete and the baseline results remain unchanged.

To review a saved mask, reload `ROI_2_tissue_fold_mask.npy` onto the native 40x crop and confirm that the excluded region matches the reviewed fold rather than unrelated dark tissue. A later sensitivity analysis can then compare the original tables with summaries that exclude nuclei overlapping the mask by at least 25%. Baseline files stay unchanged.
