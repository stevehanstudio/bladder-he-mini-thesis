# Napari desktop viewer

Napari is optional. The analysis notebooks continue to run without it.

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
```

`--both` opens the two ROIs in separate windows. The ROIs are not concatenated.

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

UMAP is not recomputed during viewer interaction. The dock uses the saved `umap1_*` and `umap2_*` coordinates.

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

If a click highlights the wrong nucleus after zooming, stop and re-run `--check` before interpreting measurements.
