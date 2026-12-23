#!/usr/bin/env python3
"""Write notebook 12. Figures and tables are loaded at runtime."""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks" / "12_nuclear_vs_whole_cell_segmentation.ipynb"


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip() + "\n")


def code(text: str):
    return nbf.v4.new_code_cell(text.strip() + "\n")


CELLS = [
    md("""
# 12. Nuclear versus whole-cell segmentation

This notebook asks why a separated hematoxylin-and-eosin input produced larger Cellpose-SAM masks, and what tissue information those extra pixels contain. It does not change the baseline RGB segmentation, feature tables, PCA, UMAP, Leiden labels, or stability results.

## Table of contents

0. [Spatial sampling overview](#12.0-spatial-sampling-overview)
1. [Input representations](#12.1-input-representations)
2. [Four segmentation experiments](#12.2-four-segmentation-experiments)
3. [Diameter comparison](#12.3-diameter-comparison)
4. [Mask containment](#12.4-mask-containment)
5. [Shared and additional pixels](#12.5-shared-and-additional-pixels)
6. [Representative examples](#12.6-representative-examples)
7. [Blood-rich field](#12.7-blood-rich-field)
8. [Conclusions](#12.8-conclusions)
9. [Interactive comparison viewer](#12.9-interactive-comparison-viewer)
"""),
    md("""
## 12.0 Spatial sampling overview

The primary morphological analysis uses two complete native 40x ROIs. The segmentation experiments in this notebook use six smaller fields cropped from those ROIs. The smaller fields keep Cellpose comparisons practical while still covering distinct tissue appearances.

The verified whole-slide image is 113415 × 87668 pixels at 0.263012 µm/pixel, or about 29.83 × 23.06 mm. Each ROI is 4096 × 4096 pixels, about 1077 × 1077 µm. Each comparison field is 1024 × 1024 pixels, about 269 × 269 µm.

The six fields were selected visually for the earlier resolution comparison. Their names describe appearance only. They have not been confirmed by a pathologist.

![Whole-slide ROI overview](../figures/12_nuclear_vs_whole_cell/overview/previews/01_whole_slide_roi_overview.png)

ROI 1 is cyan and ROI 2 is orange. The two ROIs do not overlap.

![Comparison field locations](../figures/12_nuclear_vs_whole_cell/overview/previews/02_roi_comparison_field_locations.png)

![Six-field montage](../figures/12_nuclear_vs_whole_cell/overview/previews/03_six_field_montage.png)

The six comparison fields do not overlap within either ROI. F4 and F5 share an edge but no pixels. The union of the three field boxes covers 18.75% of each ROI.
"""),
    code("""
from pathlib import Path
import sys
from IPython.display import display

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
from he_mini.spatial_overview import coverage_table, field_table

display(field_table().round(2))
display(coverage_table().round(2))
"""),
    md("""
## 12.1 Input representations

**Question.** What image does Cellpose actually receive?

The original RGB image already contains both hematoxylin and eosin information. An H&E image is stored as **RGB** channels: red, green, and blue intensities. Those channels do not correspond one-to-one with stains. Hematoxylin and eosin both affect all three RGB values. Color deconvolution changes how that information is represented and presented to Cellpose. It does not add a stain that was absent from the RGB field.

**Optical density** is a logarithmic transform of transmitted intensity. **Color deconvolution** uses the Ruifrok-Johnston stain vectors to estimate hematoxylin optical density, eosin optical density, and a residual component. This changes the representation of information already present in the RGB image. It does not create new biological information.

In Experiments B, C, and D, the separated channels are placed into one multichannel array and segmented together. They are not segmented independently and merged afterward.

![Input channels](../figures/12_nuclear_vs_whole_cell/previews/input_channel_comparison.png)

Look at the RGB image first, then the three gray RGB channels, then the hematoxylin, eosin, and residual maps. Nuclei are dark in RGB and bright in hematoxylin optical density. Pink tissue is brighter in the eosin map.

**Observed.** Hematoxylin and eosin maps are computed from the same RGB field. The residual map is the leftover component after those two stains are estimated.

**Conclude.** RGB, hematoxylin, and eosin are different views of the same tissue, not independent measurements.

**Uncertain.** Deconvolution is an estimate. Residual stain, section thickness, and overlapping colors can mix the channels.
"""),
    code("""
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from IPython.display import display

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
import sys
sys.path.insert(0, str(ROOT / "src"))
from he_mini.stains import cellpose_inputs

FIG = ROOT / "figures/12_nuclear_vs_whole_cell"
rgb = np.array(Image.open(ROOT / "experiments/resolution_compare/crops/r1_epithelial_vessel_40x.png").convert("RGB"))
inputs = cellpose_inputs(rgb)
for name in ["rgb", "cellpose_hematoxylin", "cellpose_hematoxylin_eosin", "cellpose_hematoxylin_zeros"]:
    arr = inputs[name]
    print(name, arr.shape, arr.dtype, "channel_axis=-1", "min/max", int(arr.min()), int(arr.max()))
print("B, C, and D share the same hematoxylin channel:",
      np.array_equal(inputs["cellpose_hematoxylin"][..., 0], inputs["cellpose_hematoxylin_eosin"][..., 0]),
      np.array_equal(inputs["cellpose_hematoxylin"][..., 0], inputs["cellpose_hematoxylin_zeros"][..., 0]))
"""),
    md("""
The repository builds these arrays as follows:

- **A:** original RGB `uint8`, shape `(1024, 1024, 3)`.
- **B:** hematoxylin optical density, percentile-scaled from 1 to 99, converted to `uint8`, then repeated as `[H, H, H]`.
- **C:** `[H, E, 0]`, using the same hematoxylin array as B and a separately scaled eosin array.
- **D:** `[H, 0, 0]`, using that same hematoxylin array.

Cellpose then converts the array to three channels, rescales it because diameter is 50, and normalizes each channel separately to the 1st and 99th percentiles. A constant zero channel stays zero and does not produce NaN or infinite values. After that preprocessing, the hematoxylin channel reaching the model is identical for B, C, and D.

**Takeaway.** C versus D isolates the effect of adding eosin. B versus D isolates the effect of repeating hematoxylin.
"""),
    md("""
## 12.2 Four segmentation experiments

**Question.** How do the four inputs change object counts and sizes?

All four experiments used the same six native 40x fields, Cellpose-SAM `cpsam` weights, diameter 50, `channel_axis=-1`, `normalize=True`, flow threshold 0.4, cell-probability threshold 0.0, `min_size=15`, and the same tissue and area filters. Experiments A, B, and C reused existing masks. Experiment D was cached separately.

The table below labels the aggregation method. Pooled medians use every object. Field-level values are medians of the six field medians.
"""),
    code("""
summary = pd.read_csv(FIG / "tables/four_experiment_summary.csv")
display(summary.round(3))
display(pd.read_csv(FIG / "tables/four_experiment_summary_by_field.csv").round(3))
display(pd.read_csv(FIG / "tables/four_experiment_summary_excluding_rbc_field.csv").round(3))
"""),
    md("""
Pooled median diameters were A 4.05 µm, B 4.08 µm, C 5.55 µm, and D 4.24 µm. The corresponding medians of field-level median diameters were 4.27, 4.18, 5.62, and 4.26 µm. Total object counts were 4495, 5211, 6182, and 5367.

After excluding the blood-rich field `r1_sparse_rbc`, pooled median diameters were A 4.04 µm, B 4.07 µm, C 5.61 µm, and D 4.24 µm. Totals were 4412, 4852, 5768, and 5000. The C size increase remains after that exclusion.

**A versus B.** RGB and repeated hematoxylin produced similar sizes. Hematoxylin detected more objects.

**B versus D.** Repeating hematoxylin across three channels changed the result only modestly. D was slightly larger than B.

**C versus D.** Adding eosin as a separate channel produced substantially larger masks. This is the main difference.

**A versus C.** Separated H&E produced larger masks than the RGB baseline.

These statements describe the measured masks. Larger masks are not automatically better masks.
"""),
    md("""
## 12.3 Diameter comparison

**Question.** Are the size differences limited to one field?

![Diameter distributions](../figures/12_nuclear_vs_whole_cell/previews/four_experiment_diameter_distributions.png)

![Field diameters](../figures/12_nuclear_vs_whole_cell/previews/field_diameter_comparison.png)

Look at whether the C curve is shifted relative to A, B, and D, and whether that shift appears in every field.

**Observed.** A, B, and D overlap near 4 µm. C is shifted toward larger diameters in every field. Excluding the blood-rich field did not remove the C size increase: the pooled C median remained 5.61 µm.

**Conclude.** The larger C masks are not explained by hematoxylin channel duplication alone.

**Uncertain.** Diameter is a size summary. It does not show which pixels were added.
"""),
    md("""
## 12.4 Mask containment

**Question.** Are the original RGB masks contained inside the larger C masks?

Matching uses a sparse overlap table and one-to-one Hungarian assignment on IoU. Pairs below the IoU threshold are excluded during assignment. Splits, merges, and unmatched objects remain in the event files. Equivalent radial expansion is `(diameter C - diameter A) / 2`. It is a geometric summary, not evidence of uniform expansion.

**IoU versus containment.** Intersection over union, or IoU, is the shared area divided by the combined area. Containment is the shared area divided by the smaller mask. If two masks are identical, both values are 1. If a larger mask completely contains a smaller mask, containment stays 1 while IoU falls because the extra area increases the union. That is why a high IoU threshold can hide containment when C is much larger than A.

![IoU and containment](../figures/12_nuclear_vs_whole_cell/previews/iou_containment_illustration.png)

| Case | IoU | A contained in B | B contained in A |
|---|---|---|---|
| Identical masks | 1.00 | 1.00 | 1.00 |
| Larger mask contains smaller mask | 0.25 | 1.00 | 0.25 |
| Partial overlap | 0.38 | 0.56 | 0.56 |
| No overlap | 0.00 | 0.00 | 0.00 |

Containment is useful here because the question is whether the RGB nuclear mask sits inside the larger C mask. IoU remains useful as a strict one-to-one matching rule.

At IoU 0.50, the **median field-level** matching percentage was 44.5%, while the **pooled object-level** percentage was 38.8% (1,743 of 4,495 Experiment A objects). At IoU 0.30, 93.4% of Experiment A objects were matched in the pooled calculation, and the median field-level percentage was 92.4%. After excluding the blood-rich field, the IoU 0.50 pooled percentage was 38.1% (1,683 of 4,412), and the median of the remaining five fields was 40.8%.

Containment candidates with at least 50% of A inside C were therefore also recorded, and ambiguous relationships were labeled separately.
"""),
    code("""
iou = pd.read_csv(FIG / "tables/four_experiment_iou_sensitivity.csv")
ac = iou[iou.pair == "A_vs_C"]
rows = []
for min_iou, sub in ac.groupby("min_iou"):
    rows.append({
        "min_iou": min_iou,
        "median_field_pct": sub.pct_left_retained.median(),
        "pooled_pct": 100 * sub.n_matches.sum() / sub.n_left.sum(),
        "n_matches": int(sub.n_matches.sum()),
        "n_A_objects": int(sub.n_left.sum()),
    })
display(pd.DataFrame(rows).round(2))
display(ac[ac.min_iou == 0.50][["field", "n_left", "n_matches", "pct_left_retained"]].round(2))
display(pd.read_csv(FIG / "tables/containment_summary.csv").round(3))
contain = pd.read_csv(FIG / "tables/containment_candidates.csv")
display(contain[contain.pair == "A_vs_C"].relationship.value_counts())
"""),
    md("""
Among A-C matches at IoU 0.50, the median fraction of A contained in C was 1.00. 95% of those A masks had at least 90% of their area inside C, and 91% had at least 95% inside. Median additional area was 10.6 µm², and median equivalent radial expansion was 0.68 µm. D versus C showed the same pattern. These containment values describe the accepted IoU matches, not every A object.

**Observed.** Where a one-to-one match was accepted, A usually sat inside a larger C mask.

**Conclude.** Experiment C generally expanded around the RGB nuclear profile rather than replacing it with an unrelated object.

**Uncertain.** IoU 0.50 kept 38.8% of A objects in the pooled calculation and a median of 44.5% within fields. Containment among unmatched or merged objects needs separate review. About 15% of matched C masks also overlapped another A nucleus.
"""),
    md("""
## 12.5 Shared and additional pixels

**Question.** What staining is present in the pixels that C adds?

For each matched pair, pixels were split into shared, left-only, and C-only regions. Stain values used the original deconvolution and were not renormalized inside each mask. Empty regions were recorded as missing, not as zero stain. The summary uses one paired difference per object, so large masks do not dominate.

A 1.5 µm external ring around C was also measured for clean contained objects. Other masks, background, and image borders were excluded. The ring is a local reference, not biological ground truth.
"""),
    code("""
display(pd.read_csv(FIG / "tables/region_stain_medians.csv").round(4))
display(pd.read_csv(FIG / "tables/additional_pixel_stain_summary.csv").round(4))
display(pd.read_csv(FIG / "tables/surrounding_ring_summary.csv").round(4))
display(pd.read_csv(FIG / "tables/empty_region_counts.csv"))
"""),
    md("""
For A versus C, additional C pixels had lower median hematoxylin OD than the shared region in 99% of objects and higher median eosin OD in 96% of objects. The surrounding ring had still lower hematoxylin and higher eosin than the additional C pixels.

**Observed.** Extra C pixels are less hematoxylin-rich than the shared nuclear region and more eosin-rich, but they are not identical to the immediate surrounding ring.

**Conclude.** C is sensitive to tissue outside the RGB nuclear mask. Those pixels may include cytoplasm, extracellular material, neighboring nuclei, or other structures.

**Uncertain.** Eosin-positive pixels are not automatically cytoplasm belonging to the target cell. 15% of matched C masks overlapped another A nucleus, so some expansion may include neighboring nuclear material.
"""),
    md("""
## 12.6 Representative examples

**Question.** What do the enlarged C boundaries look like on the tissue?

These galleries are automatically selected candidates, not confirmed biological findings. Each panel uses the same 32 µm field. Cyan is A, magenta is C.

Look at whether C surrounds the same nucleus, spills into pink tissue, or touches a neighbor.

![Contained example](../figures/12_nuclear_vs_whole_cell/galleries/r2_mixed_nuclei_A606_C825.png)

In this contained example, A sits inside a larger C outline. The extra pixels form a rim around the RGB mask.

![High-eosin extra pixels](../figures/12_nuclear_vs_whole_cell/galleries/r2_stroma_sparse_A20_C26.png)

Here the extra C pixels extend into paler tissue beside the nucleus. Inspect whether that rim follows a cell boundary or simply includes nearby stroma.

![Possible neighbor inclusion](../figures/12_nuclear_vs_whole_cell/galleries/r2_dense_fold_A664_C831.png)

This candidate was flagged because the C mask overlapped more than one A nucleus. Crowded fields need this check before any C mask is treated as one cell.

The remaining gallery figures are in `figures/12_nuclear_vs_whole_cell/galleries/`.

**Takeaway.** Visual review is required. Automatic categories are prompts for inspection.
"""),
    md("""
## 12.7 Blood-rich field

**Question.** Why do B, C, and D detect far more objects in `r1_sparse_rbc` than RGB?

![Blood-rich field](../figures/12_nuclear_vs_whole_cell/previews/blood_rich_field_comparison.png)

Look at the vessel lumen. RGB leaves most red cells unoutlined. B, C, and D outline many of them.
"""),
    code("""
rbc = pd.read_csv(FIG / "tables/rbc_like_candidates.csv")
display(rbc[rbc.field == "r1_sparse_rbc"].round(3))
"""),
    md("""
In this field, A retained 83 objects and 0 red-cell-like candidates. B, C, and D retained 359, 414, and 367 objects, of which 75%, 74%, and 75% were computationally flagged as red-cell-like. These flags are color candidates, not confirmed red-cell detections.

**Observed.** The extra detections appear when hematoxylin is supplied without the original RGB context, including Experiment D, which has no eosin channel.

**Conclude.** The blood-rich false-positive problem is not caused by adding eosin. It is already present for hematoxylin-only inputs.

**Uncertain.** The color rule can also flag some tissue objects. Counts, density, median area, clustering, and later classification would all be affected if these candidates entered the reference table.
"""),
    md("""
## 12.8 Conclusions

Direct measurements:

1. Repeating hematoxylin across three channels changes segmentation only modestly. B and D remain near 4.1 to 4.2 µm pooled median diameter, and matched B-D IoU is 0.92.
2. Adding eosin as a separate channel enlarges the masks. C versus D median diameter increases from 4.24 µm to 5.55 µm.
3. Among IoU 0.50 A-C matches, RGB masks are generally contained in C. Median containment is 100%, and median extra area is 10.6 µm².
4. Additional C pixels have lower hematoxylin and higher eosin than the shared nuclear region.
5. Hematoxylin-containing inputs B, C, and D all over-detect in the blood-rich lumen. RGB does not.
6. Excluding `r1_sparse_rbc` does not remove the C size increase or the low IoU 0.50 matching rate.

Visual observations:

- C outlines often form a rim around the RGB nuclear profile.
- Some C masks in crowded or folded tissue touch neighboring nuclei.
- B, C, and D outline many objects in the vessel lumen.

Plausible interpretations:

- Separated eosin information makes Cellpose-SAM expand beyond the RGB nuclear boundary.
- The extra pixels may include perinuclear tissue, but that is not proven cytoplasm.

Unresolved questions:

- Whether any C boundary corresponds to a true cell membrane.
- Whether partial nuclear sectioning, rather than segmentation, explains the 4.2 µm RGB median.

Experiment C is **not** a validated whole-cell segmentation method. The reference segmentation for this mini-thesis remains the original RGB Cellpose-SAM masks.

For CellDIVE, DAPI-based nuclear masks and H&E RGB nuclear masks are closer in meaning than either is to Experiment C. Compare population distributions in physical units and similar tissue regions. Do not assume nucleus-to-nucleus correspondence, and do not treat larger H&E masks as whole-cell measurements.
"""),
    md("""
## 12.9 Interactive comparison viewer

Use Napari to inspect the same six fields without rerunning Cellpose.

```bash
conda activate napari-env
python scripts/launch_napari.py --segmentation-compare
python scripts/launch_napari.py --segmentation-compare --field r2_mixed_nuclei
```

The default view shows the original H&E image with cyan Experiment A boundaries and magenta Experiment C boundaries. Other image, mask, and comparison layers can be turned on from the layer list or the comparison dock. Display-only hematoxylin and eosin maps are contrast-adjusted for viewing. The Experiment B, C, and D Cellpose-input layers are the arrays the model received.

Click a nucleus to inspect A-D measurements. Missing matches are shown as N/A. An IoU match is a strict one-to-one correspondence. A containment candidate can still be listed when IoU is below 0.50. If more than one candidate exists, the inspector marks the match as ambiguous.

**Visual review checklist**

- Small, dark, round nuclei: does A follow the dark nuclear profile, and does C add a thin rim or a large extra region?
- Larger, lighter nuclei: is the RGB mask missing pale nuclear material, or is C extending into surrounding tissue?
- Elongated stromal-like nuclei: does either mask follow the long axis, or does it spill sideways?
- Densely packed nuclei: does one C mask cover two A nuclei?
- Blood vessels and red blood cells: do B, C, or D outline objects in the lumen that RGB leaves unsegmented?
- Tissue folds: are extra objects or merged masks concentrated in the dark fold?
- Abundant eosin staining: do extra C pixels follow pink tissue that may be cytoplasm, stroma, or a neighbor?

Routine H&E does not reliably show cell membranes. A larger mask can include cytoplasm, extracellular matrix, neighboring nuclei, red cells, or a segmentation artifact. Experiment C is not validated whole-cell segmentation. Review notes in the viewer are exploratory QC records and are not Random Forest labels.
"""),
]

nb = nbf.v4.new_notebook()
nb["cells"] = CELLS
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "pygments_lexer": "ipython3"},
}
NB.write_text(nbf.writes(nb), encoding="utf-8")
print(f"wrote {NB}")
