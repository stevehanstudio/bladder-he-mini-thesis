# Manual nuclear annotation and validation

This workflow is optional until manual annotations exist. The annotations you draw are preliminary quality-control labels, not expert pathologist annotations. Do not generate reference masks from Cellpose outputs.

QuPath is already installed on this machine and can be used to outline nuclei.

## QuPath export

1. Open the local SVS in QuPath.
2. Navigate to the same physical field used in the notebooks. The 40x test crops are 1024 x 1024 pixels and 269 um wide.
3. Use the polygon or brush tool to outline 50 to 100 nuclei across:
   - small round lymphocyte-like nuclei
   - larger epithelial-like nuclei
   - elongated stromal-like nuclei
   - densely packed nuclei
   - mixed regions
   - vessel edges
   - difficult artifacts
4. Give each annotation a unique identifier.
5. Export the selected annotations as GeoJSON.
6. Record the crop origin in whole-slide level-0 coordinates.

## Import into Python

```python
from pathlib import Path
from he_mini.validation import geojson_to_mask, detection_scores

ref = geojson_to_mask(
    Path("annotations/example.geojson"),
    shape=(1024, 1024),
    origin_xy=(level0_x, level0_y),
)
scores = detection_scores(pred_mask, ref, iou_threshold=0.5)
```

Use fully annotated subregions when calculating precision and recall. Otherwise unannotated nuclei will be counted as false positives.

## Measurements

The validation helpers report IoU, Dice, precision, recall, F1, area error, and diameter error. Split and merged objects can be inspected with `he_mini.matching.overlap_counts`.

Visual comparison should show manual boundaries and predicted boundaries on the same H&E crop.
