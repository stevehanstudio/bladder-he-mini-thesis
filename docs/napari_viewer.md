# Napari desktop viewer

Napari is optional. The analysis notebooks continue to run without it.

The viewer displays confidential unpublished H&E images from the Peng He Lab CellDIVE bladder project at UCSF. Do not share, redistribute, or upload screenshots or exported images.

## Environment

Reuse the existing `napari-env` environment:

- Python 3.11.14
- napari 0.6.6
- Qt 5.15.15 with PyQt5
- OpenGL 4.6 on NVIDIA GB10

Do not install napari into `comp_path_workshop` or `cellpose_arm64`.

## Launch

From the repository root:

```bash
conda activate napari-env
python scripts/launch_napari.py --roi ROI_1
python scripts/launch_napari.py --roi ROI_2 --experiment C
python scripts/launch_napari.py --both --experiment C
python scripts/launch_napari.py --roi ROI_1 --annotate --sample-set pilot_random
python scripts/launch_napari.py --roi ROI_2 --annotate --sample-set pilot_random
python scripts/launch_napari.py --roi ROI_1 --annotate --sample-set repeat_blinded --review-pass 2
python scripts/launch_napari.py --roi ROI_2 --annotate --sample-set repeat_blinded --review-pass 2
python scripts/launch_napari.py --roi ROI_1 --annotate --sample-set pilot_random --cpu-threads 2 --profile-startup
python scripts/launch_napari.py --segmentation-compare --field r2_mixed_nuclei
```

Low-resource annotation launch:

```bash
bash scripts/launch_annotation.sh ROI_1 pilot_random
```

Segmentation comparison mode is documented in [segmentation_comparison_viewer.md](segmentation_comparison_viewer.md). It stays separate from Leiden exploration and formal annotation.

`--both` opens the two ROIs in separate windows. The ROIs are not concatenated.

The viewer now fits the window to the current display. Tall docks scroll internally, so the window can be resized vertically and maximized even when several right-hand panels are open. Close and relaunch the viewer to pick up this layout change.

A non-GUI mapping check:

```bash
python scripts/launch_napari.py --both --check
```

The check reports the number of nuclei tested and the number of mapping failures. It uses the same world-to-mask conversion as the click callback.

## Coordinate systems

These five systems are distinct:

| System | Order | Units | Where it appears |
|---|---|---|---|
| Array coordinates | row, column = y, x | native pixels | mask indexing, `centroid_y`, `centroid_x` |
| Image coordinates | x, y | native pixels | some plotting libraries |
| Napari world coordinates | y, x | micrometers with the current scale | `event.position`, `viewer.cursor.position`, `camera.center` |
| Physical coordinates | x, y | micrometers | `centroid_x_um`, `centroid_y_um` |
| Native-resolution pixels | y, x | 40x pixels | ROI images and filtered masks |

In napari 0.6.6, mouse events report world coordinates. The H&E and mask layers use `scale=(0.263012, 0.263012)`. A click is converted with the **Instance masks** layer transform:

```python
coords = mask_layer.world_to_data(event.position)
y, x = np.rint(coords[-2:]).astype(int)
```

The viewer does not divide by a hardcoded pixel size. Scale, translation, and other layer transforms remain valid because conversion goes through `world_to_data()` and `data_to_world()`.

Camera centering converts the nucleus centroid from data coordinates to world coordinates with the same layer transform. The current zoom is left unchanged unless you pan or zoom yourself.

## Default view

The viewer opens the native 40x H&E image with black nuclear outlines and one colored layer per Leiden cluster. Other layers are available in the layer list. The scale bar uses micrometers.

**Tissue mask** marks stained tissue. A pixel is tissue when its mean RGB value is below 230. Pale lumens and near-white background stay outside the mask. Segmentation uses this mask to drop objects whose centroids fall on background. Turn on **Tissue mask** to see the filled tissue region. **Tissue outline** traces the outer tissue edge after small gaps and pale holes are closed for display.

**Nuclear boundaries (black)** are the outer outlines of the filtered Cellpose nuclei. Black is the default overlay on the light H&E image. **Nuclear boundaries** is the same outline in yellow, which is easier to see when the H&E layer is off and the canvas is dark. The Leiden controls checkbox **Show boundaries** toggles the black overlay.

**Segmentation comparison fields** is an optional Shapes layer with the three Notebook 12 field boxes for the open ROI. It starts hidden. The **Comparison fields** dock can show the boxes, zoom to F1-F6, and reset to the full ROI.

Each Leiden cluster has its own layer, named `Cluster 0`, `Cluster 1`, and so on. The colors match the UMAP and notebook figures. Hide a cluster layer to remove that group from the overlay. **Leiden clusters (all)** is the combined overlay and starts hidden. Cluster controls can also filter Experiment A, B, or C. Cluster numbers are not comparable across experiments.

Changing the experiment updates the cluster layers, combined overlay, centroid colors, UMAP coordinates, UMAP colors, cluster list, inspector cluster field, and UMAP title.

## Linked selection

Selections use the unique pair `(roi_id, label)` and the corresponding `object_id`. Point order is not assumed to match segmentation labels.

- Click a nucleus on the H&E image to highlight its outline, update the inspector, and mark the same nucleus on UMAP.
- Click a UMAP point within about 10 screen pixels to select that nucleus, center the tissue view, and update the inspector.
- Clicking blank UMAP space clears the selection.
- Rectangle and lasso modes can select several UMAP points. The tissue view then highlights the corresponding nuclei.
- Escape or **Clear selection** removes the highlight.
- **Center view on selection** can be turned off if you want to keep the current camera position.

UMAP is not recomputed during viewer interaction. The dock uses the saved `umap1_*` and `umap2_*` coordinates. The UMAP axes use equal data scaling, so resizing the dock does not stretch one embedding axis more than the other.

Cluster controls can hide unselected clusters, dim them, or restore all clusters. The UMAP dock can color points by Leiden cluster, continuous features, stability, PCA neighborhood purity, neighborhood Jaccard, PCA silhouette, or Cluster 0/1/3 neighbor fractions. **Restore Leiden coloring** in the Feature Explorer returns the categorical view.

## Nuclear Feature Explorer

The **Nuclear Feature Explorer** dock colors nuclei by one continuous measurement at a time.

1. Choose a feature group and feature.
2. Choose filled masks, boundaries, or centroids.
3. Optionally filter by Leiden cluster, current UMAP selection, or a measurement range.
4. Toggle H&E and segmentation boundaries to inspect spatial organization.
5. Switch the UMAP dock to **Continuous feature**, **ROI**, **Stability**, or one of the separation measurements.

Default contrast limits are pooled across ROI 1 and ROI 2. Bounded features such as eccentricity can use the full 0 to 1 range. ROI-specific contrast is optional and is labeled in the dock.

The explorer updates one overlay layer rather than creating a full-resolution image for every feature. It does not rerun segmentation, PCA, UMAP, or Leiden.

Example:

1. Select Experiment C.
2. Select cluster 1.
3. Select eccentricity.
4. Display filled masks.
5. Hide or show H&E and inspect whether highly elongated nuclei follow tissue structures.

**Export selected CSV** writes a local table under `results/exports/`. Do not commit those individual-level tables.

Threshold overlays use the same cluster and measurement filters as the colored nuclei. Stability coloring uses a fixed 0 to 1 range.

## Manual annotation mode

```bash
python scripts/prepare_annotation_sets.py
python scripts/launch_napari.py --roi ROI_1 --annotate --sample-set pilot_random
python scripts/launch_napari.py --roi ROI_2 --annotate --sample-set pilot_random
python scripts/launch_napari.py --roi ROI_1 --annotate --sample-set repeat_blinded --review-pass 2
python scripts/launch_napari.py --roi ROI_2 --annotate --sample-set repeat_blinded --review-pass 2
```

Annotation mode opens a dedicated viewer with the original H&E image, the selected nuclear outline, and the annotation dock. Leiden labels, UMAP cluster identities, and calculated morphology measurements are not loaded. See [manual_nuclear_annotation.md](manual_nuclear_annotation.md).

## Automated validation versus manual GUI validation

Automated validation is the `--check` command and `tests/test_coordinates.py`. Those tests convert known interior mask pixels to world coordinates, convert them back with the viewer selection logic, and confirm the label, feature row, and Leiden assignment.

Manual GUI validation still needs a person looking at the windows:

1. Launch `python scripts/launch_napari.py --roi ROI_1 --experiment C`.
2. Click a nucleus. Confirm that the cyan outline surrounds the nucleus under the cursor, not a neighbor.
3. Note the object ID in the inspector, for example `ROI_1_5607`.
4. Search for the same ID. Confirm that the same mask is highlighted and that the measurements match the clicked nucleus.
5. Click the corresponding UMAP point. Confirm that the tissue view centers on the same nucleus.
6. Zoom and pan, then click the same nucleus again. Confirm that the highlighted mask still matches the click.
7. Change the experiment from C to A or B. Confirm that UMAP colors, cluster layers, and the inspector cluster field all change together.
8. Repeat steps 2 to 6 on ROI 2.
9. In Nuclear Feature Explorer, select Experiment C, cluster 1, and eccentricity. Confirm that only cluster 1 nuclei are brightly colored and that a clicked nucleus still highlights on UMAP.
10. Apply an eccentricity threshold such as 0.85 to 1.00 and confirm that the selected count changes.
11. Switch UMAP coloring to Continuous feature and confirm that the UMAP uses the same feature and limits.
12. Repeat the feature-coloring check on ROI 2.
13. Resize the Napari window and confirm that the UMAP is not stretched along only one axis.
14. Launch annotation mode and confirm that the dedicated viewer shows only the H&E image, the selected outline, and the annotation controls.

If a click highlights the wrong nucleus after zooming, stop and re-run `--check` before interpreting measurements.
