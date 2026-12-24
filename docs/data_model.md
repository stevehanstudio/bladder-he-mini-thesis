# Authoritative results and nucleus identifiers

This note records the current data model after the native 40x segmentation, shared-quantization features, and Leiden clustering.

The H&E images are confidential unpublished research images from ongoing work in the Peng He Lab CellDIVE bladder project at UCSF. They are not to be shared, redistributed, or uploaded.

## Authoritative analysis files

These files are the current source of truth. They stay local.

| Role | Path |
|---|---|
| Native 40x ROI images | `rois/native_40x/ROI_1_40x.png`, `ROI_2_40x.png` |
| Filtered instance masks | `results/segmentation/ROI_{1,2}_filtered_masks.npy` |
| Shared-quantization features | `results/features/v2_shared_quantization/` |
| Clustered eligible nuclei | `results/clustering/eligible_with_clusters.csv` |
| AnnData object | `results/clustering/nuclei_v2.h5ad` |
| Clustering summary | `results/clustering/clustering_results.json` |

Generated visualization outputs live under `figures/`. Historical 20x workshop results remain in `results/roi_*` and `baseline/`.

Manual morphology annotations, when collected, stay in `results/annotations/nuclear_morphology/` and are keyed by `object_id`.

## Identifier relationships

- `roi_id` is `ROI_1` or `ROI_2`.
- `label` is the filtered Cellpose instance ID inside that ROI mask. Labels restart at 1 in each ROI.
- `object_id` is `{roi_id}_{label}`, for example `ROI_1_42`. This is unique across the pooled table.
- Feature-table rows are keyed by `object_id`. Do not join nuclei by DataFrame row order.
- `centroid_y` / `centroid_x` are ROI pixel coordinates. `centroid-0` equals `centroid_y` and `centroid-1` equals `centroid_x`.
- Array indexing uses `(row, column) = (y, x)`. Napari mouse events use world coordinates, which equal micrometers when the layer scale is `0.263012` and translation is zero.
- `centroid_x_um` / `centroid_y_um` are those pixel coordinates multiplied by `0.263012`.
- `slide_x` / `slide_y` are whole-slide level-0 coordinates.
- `leiden_A`, `leiden_B`, and `leiden_C` are independent partitions. Cluster 0 in experiment A is not cluster 0 in experiment C.
- `umap1_*` / `umap2_*` are visualization coordinates only.

Current native 40x analysis:

- Feature rows: ROI 1 = 10,606; ROI 2 = 11,073
- Clustered eligible nuclei: ROI 1 = 10,573; ROI 2 = 11,040; total = 21,613
- Eligibility excludes boundary-touching nuclei and invalid Haralick measurements

Segmentation and feature extraction were performed on the native 40x ROI images. Display uses the same 40x arrays. Do not mix these coordinates with the older 20x workshop masks.
