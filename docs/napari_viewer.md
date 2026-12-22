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

## Default view

The viewer opens the native 40x H&E image with black nuclear outlines and one colored layer per Leiden cluster. Other layers are available in the layer list. The scale bar uses 0.263012 µm/pixel.

**Tissue mask** marks stained tissue. A pixel is tissue when its mean RGB value is below 230. Pale lumens and near-white background stay outside the mask. Segmentation uses this mask to drop objects whose centroids fall on background. Turn on **Tissue mask** to see the filled tissue region. **Tissue outline** traces the outer tissue edge after small gaps and pale holes are closed for display.

**Nuclear boundaries (black)** are the outer outlines of the filtered Cellpose nuclei. Black is the default overlay on the light H&E image. **Nuclear boundaries** is the same outline in yellow, which is easier to see when the H&E layer is off and the canvas is dark. The Leiden controls checkbox **Show boundaries** toggles the black overlay.

Each Leiden cluster has its own layer, named `Cluster 0`, `Cluster 1`, and so on. The colors match the UMAP and notebook figures. Hide a cluster layer to remove that group from the overlay. **Leiden clusters (all)** is the combined overlay and starts hidden. Cluster controls can also filter Experiment A, B, or C. Cluster numbers are not comparable across experiments.

Use the nucleus inspector to click a nucleus, search by `object_id` or label, and copy the measurements.
