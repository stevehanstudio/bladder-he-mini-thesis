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

1. [Input representations](#12.1-input-representations)
2. [Four segmentation experiments](#12.2-four-segmentation-experiments)
3. [Diameter comparison](#12.3-diameter-comparison)
4. [Mask containment](#12.4-mask-containment)
5. [Shared and additional pixels](#12.5-shared-and-additional-pixels)
6. [Representative examples](#12.6-representative-examples)
7. [Blood-rich field](#12.7-blood-rich-field)
8. [Conclusions](#12.8-conclusions)
"""),
    md("""
## 12.1 Input representations

**Question.** What image does Cellpose actually receive?

An H&E image is stored as **RGB** channels: red, green, and blue intensities. Those channels do not correspond one-to-one with stains. Hematoxylin and eosin both affect all three RGB values.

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

**Observed.** A, B, and D overlap near 4 µm. C is shifted toward larger diameters in every field. Excluding the blood-rich field did not remove the C size increase.

**Conclude.** The larger C masks are not explained by hematoxylin channel duplication alone.

**Uncertain.** Diameter is a size summary. It does not show which pixels were added.
"""),
    md("""
## 12.4 Mask containment

**Question.** Are the original RGB masks contained inside the larger C masks?

Matching uses a sparse overlap table and one-to-one Hungarian assignment on IoU. Pairs below the IoU threshold are excluded during assignment. Splits, merges, and unmatched objects remain in the event files. Equivalent radial expansion is `(diameter C - diameter A) / 2`. It is a geometric summary, not evidence of uniform expansion.

A high IoU threshold can hide containment when C is much larger than A. At IoU 0.50, only about 45% of A objects remained matched to C. Containment candidates with at least 50% of A inside C were therefore also recorded, and ambiguous relationships were labeled separately.
"""),
    code("""
display(pd.read_csv(FIG / "tables/containment_summary.csv").round(3))
display(pd.read_csv(FIG / "tables/four_experiment_iou_sensitivity.csv").groupby(["pair", "min_iou"])[["n_matches", "pct_left_retained", "n_splits", "n_merges"]].median().round(2))
contain = pd.read_csv(FIG / "tables/containment_candidates.csv")
display(contain[contain.pair == "A_vs_C"].relationship.value_counts())
"""),
    md("""
Among A-C matches at IoU 0.50, the median fraction of A contained in C was 1.00. 95% of those A masks had at least 90% of their area inside C, and 91% had at least 95% inside. Median additional area was 10.6 µm², and median equivalent radial expansion was 0.68 µm. D versus C showed the same pattern.

**Observed.** Where a one-to-one match was accepted, A usually sat inside a larger C mask.

**Conclude.** Experiment C generally expanded around the RGB nuclear profile rather than replacing it with an unrelated object.

**Uncertain.** IoU 0.50 kept fewer than half of A objects. Containment among unmatched or merged objects needs separate review. About 15% of matched C masks also overlapped another A nucleus.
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
]

nb = nbf.v4.new_notebook()
nb["cells"] = CELLS
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "pygments_lexer": "ipython3"},
}
NB.write_text(nbf.writes(nb), encoding="utf-8")
print(f"wrote {NB}")
