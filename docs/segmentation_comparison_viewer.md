# Segmentation comparison viewer

This Napari mode compares existing Notebook 12 masks. It does not rerun Cellpose, and it is separate from Leiden exploration and formal annotation.

The comparison fields are confidential unpublished H&E images from the Peng He Lab CellDIVE bladder project at UCSF. Do not share, redistribute, or upload screenshots.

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

The window title includes the field number, crop ID, and parent ROI, for example `Segmentation comparison — F3 — r1_sparse_rbc — ROI 1`. The title updates when the field changes.

The viewer opens the original H&E field with cyan Experiment A boundaries and magenta Experiment C boundaries. Experiment A remains the reference method. Experiment C is exploratory and is not validated whole-cell segmentation. The right-hand dock wraps text, keeps vertical scrolling, and avoids horizontal scrolling.

Display-only hematoxylin and eosin maps are contrast-adjusted for viewing. The Experiment B, C, and D input layers are the arrays Cellpose received.

## Inspect a nucleus

1. Choose a field and an experiment pair. The default pair is A versus C.
2. Click a nucleus. The inspector shows object ID, area, diameter, eccentricity, circularity, mean hematoxylin OD, mean eosin OD, and the selected-pair IoU, containment, area difference, area ratio, radial expansion, and matching status.
3. An unmatched object is labeled unmatched. If a best-overlap candidate exists below IoU 0.50, the inspector states that IoU and the threshold. Correspondence is not forced.
4. Use Next and Previous to walk a review filter. Unmatched and red-blood-cell-like filters include objects from the selected comparison experiment, even when no Experiment A mask is present.
5. Turn on **Follow selection** to center Next/Previous objects while keeping the current zoom.
6. Layer eye icons and dock checkboxes stay synchronized. Uncheck **Show selected object highlight**, or press `h`, to hide the highlight without losing the current selection.
7. Switching layers, pairs, or presets keeps the current zoom. Changing fields resets the camera.
8. Optional QC notes are saved under `results/annotations/segmentation_review/`. They are not Random Forest labels. The category and note reset when the selected object changes. Unsaved edits trigger a warning.
9. The parent-ROI overview shows where the current field sits inside ROI 1 or ROI 2.

## Export

**Export clean H&E** writes the selected crop without boundaries. **Export comparison** writes boundary and additional-pixel figures for the currently selected experiment pair. Files are saved in `figures/12_nuclear_vs_whole_cell/napari_examples/`.

## Manual GUI checklist

1. Launch comparison mode and confirm the H&E image, cyan A outlines, and magenta C outlines are aligned.
2. Confirm the micrometer scale bar is visible.
3. Switch from A versus C to B versus D and confirm zoom and pan stay in place.
4. Change field and confirm the image, masks, and window title update together.
5. Click a nucleus and confirm the highlight surrounds the object under the cursor.
6. Confirm unmatched objects show N/A rather than a forced partner, and that a below-threshold best overlap is explained.
7. Toggle a layer eye icon and confirm the matching dock checkbox updates.
7. Turn on additional pixels and confirm the extra region follows the selected comparison pair.
12. In the full-ROI viewer, show **Segmentation comparison fields**, zoom to one field, then reset to the full ROI.
8. Open the blood-rich field preset and inspect lumen detections.
9. Save a review note and confirm it is not written into the formal annotation table.
10. Export a clean crop and a comparison figure.
11. Launch the original Leiden viewer and annotation mode and confirm they still open.
