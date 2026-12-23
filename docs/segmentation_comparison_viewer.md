# Segmentation comparison viewer

This Napari mode compares existing Notebook 12 masks. It does not rerun Cellpose, and it is separate from Leiden exploration and formal annotation.

## Launch

```bash
conda activate napari-env
python scripts/launch_napari.py --segmentation-compare
python scripts/launch_napari.py --segmentation-compare --field r2_mixed_nuclei
```

A non-GUI check:

```bash
python scripts/launch_napari.py --segmentation-compare --field r2_mixed_nuclei --check
```

## Default view

The viewer opens the original H&E field with cyan Experiment A boundaries and magenta Experiment C boundaries. Experiment A remains the reference method. Experiment C is exploratory and is not validated whole-cell segmentation.

Display-only hematoxylin and eosin maps are contrast-adjusted for viewing. The Experiment B, C, and D input layers are the arrays Cellpose received.

## Inspect a nucleus

1. Choose a field and an experiment pair. The default pair is A versus C.
2. Click a nucleus. The inspector shows A-D measurements and pairwise IoU and containment values.
3. Missing matches appear as N/A. Ambiguous matches are labeled. Correspondence is not forced.
4. Use Next and Previous to walk a review filter. Unmatched and red-blood-cell-like filters include objects from the selected comparison experiment, even when no Experiment A mask is present.
5. Turn on **Follow selection** to center Next/Previous objects while keeping the current zoom.
6. Optional QC notes are saved under `results/annotations/segmentation_review/`. They are not Random Forest labels. The note box clears when the selected object changes.
7. The parent-ROI overview shows where the current field sits inside ROI 1 or ROI 2.

## Export

**Export clean H&E** writes the selected crop without boundaries. **Export comparison** writes boundary and additional-pixel figures for the currently selected experiment pair. Files are saved in `figures/12_nuclear_vs_whole_cell/napari_examples/`.

## Manual GUI checklist

1. Launch comparison mode and confirm the H&E image, cyan A outlines, and magenta C outlines are aligned.
2. Confirm the micrometer scale bar is visible.
3. Switch from A versus C to B versus D and confirm zoom and pan stay in place.
4. Change field and confirm the image and masks update together.
5. Click a nucleus and confirm the highlight surrounds the object under the cursor.
6. Confirm unmatched objects show N/A rather than a forced partner.
7. Turn on additional pixels and confirm the extra region follows the selected comparison pair.
12. In the full-ROI viewer, show **Segmentation comparison fields**, zoom to one field, then reset to the full ROI.
8. Open the blood-rich field preset and inspect lumen detections.
9. Save a review note and confirm it is not written into the formal annotation table.
10. Export a clean crop and a comparison figure.
11. Launch the original Leiden viewer and annotation mode and confirm they still open.
