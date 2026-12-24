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

The H&E images shown here are confidential unpublished research images from the Peng He Lab CellDIVE bladder project at UCSF. They are not to be shared, redistributed, or uploaded.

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
10. [Visual review of segmentation across different tissue environments](#12.10-visual-review-of-segmentation-across-different-tissue-environments)
11. [Hematoxylin signal in red blood cells](#12.11-hematoxylin-signal-in-red-blood-cells)
12. [Field-level A versus C comparison](#12.12-field-level-a-versus-c-comparison)
13. [Final segmentation recommendation](#12.13-final-segmentation-recommendation)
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
    md("""
## 12.10 Visual review of segmentation across different tissue environments

Four fields were inspected manually in Napari:

- F1 `r1_dense_lymph`
- F3 `r1_sparse_rbc`
- F5 `r2_mixed_nuclei`
- F6 `r2_stroma_sparse`

The figures below were drawn from the saved RGB images and masks. They are not Napari screenshots. Within each field, all four panels use the same crop and magnification. Full-field overviews use a 20 µm scale bar. Enlarged regions use a 10 µm scale bar.

The notes that follow are qualitative observations from exploratory visual review. They are not pathologist-confirmed findings and they are not formal segmentation-accuracy measurements.
"""),
    md("""
### F1 — Dense lymphocyte-like region

![F1 overview](../figures/12_nuclear_vs_whole_cell/visual_review/previews/F1_r1_dense_lymph_overview.png)

![F1 enlarged](../figures/12_nuclear_vs_whole_cell/visual_review/previews/F1_r1_dense_lymph_enlarged.png)

- Numerous closely packed, small, dark, approximately round nuclear profiles are present.
- Experiment A generally follows the darker nuclear interiors.
- Experiment C produces larger masks that frequently approach neighboring masks.
- Additional pixels often occupy the spaces between adjacent nuclei.
- Some Experiment C boundaries produce a polygonal or tessellated appearance.
- It is unclear whether these boundaries represent actual cell membranes, cytoplasm, or algorithmically assigned surrounding tissue.

Saved field summaries support the size difference: F1 Experiment A median diameter is 3.89 µm and Experiment C is 5.41 µm. Only 36.7% of A objects match a C object at IoU ≥ 0.50.
"""),
    md("""
### F5 — Mixed nuclear morphology

![F5 overview](../figures/12_nuclear_vs_whole_cell/visual_review/previews/F5_r2_mixed_nuclei_overview.png)

![F5 enlarged](../figures/12_nuclear_vs_whole_cell/visual_review/previews/F5_r2_mixed_nuclei_enlarged.png)

- This field contains nuclei with a variety of shapes, sizes, and staining intensities.
- Experiment A generally follows the visible nuclear profiles.
- Experiment C frequently expands beyond the darker nuclear region.
- Some Experiment C detections appear in relatively pale regions without an obvious corresponding dark nuclear profile.
- The degree of expansion varies between objects.

F5 A and C median diameters are 4.17 µm and 5.64 µm. The IoU 0.50 match rate is 48.2%.
"""),
    md("""
### F6 — Sparse stromal-like region

![F6 overview](../figures/12_nuclear_vs_whole_cell/visual_review/previews/F6_r2_stroma_sparse_overview.png)

![F6 enlarged](../figures/12_nuclear_vs_whole_cell/visual_review/previews/F6_r2_stroma_sparse_enlarged.png)

- This field contains relatively sparse, elongated, oval, and round nuclear profiles surrounded by abundant pale pink tissue.
- Experiment A and Experiment C boundaries frequently appear more similar here than in the densely populated regions.
- Some additional Experiment C detections correspond to pink structures without an obvious hematoxylin-rich nucleus.
- Several elongated nuclear profiles appear to be captured similarly by both experiments.

F6 A and C median diameters are closer than in F1 or F5: 4.86 µm versus 5.60 µm. The IoU 0.50 match rate is 80.2%.
"""),
    md("""
### F3 — Blood-rich region

![F3 overview](../figures/12_nuclear_vs_whole_cell/visual_review/previews/F3_r1_sparse_rbc_overview.png)

![F3 enlarged](../figures/12_nuclear_vs_whole_cell/visual_review/previews/F3_r1_sparse_rbc_enlarged.png)

- Numerous pink or red erythrocyte-like structures are visible within an apparent vessel lumen.
- Experiment A largely avoids segmenting these structures.
- Experiments B, C, and D detect many of them.
- Experiment D is particularly informative because it receives no explicit eosin channel.

The enlarged A-versus-C crop is dominated by the vessel lumen. Experiment A leaves most erythrocyte-like objects unoutlined. Experiment C outlines many of them.
"""),
    md("""
## 12.11 Hematoxylin signal in red blood cells

During Napari review of F3, the apparent red blood cells remained visible in the separated hematoxylin channel. Many appeared as bright rings or crescents around darker interiors. Many vessel-wall nuclei appeared brighter and more solid. The eosin channel was strong throughout many erythrocyte-like structures. Experiment D retained the ring-like structures even though it contains no explicit eosin channel.

### Stain-separation figure

![F3 stain overview](../figures/12_nuclear_vs_whole_cell/visual_review/previews/F3_r1_sparse_rbc_stain_overview.png)

![F3 stain enlarged](../figures/12_nuclear_vs_whole_cell/visual_review/previews/F3_r1_sparse_rbc_stain_enlarged.png)

The enlarged stain figure marks two erythrocyte-like structures (`R1`, `R2`) and two nucleated tissue profiles (`N1`, `N2`). Display panels for hematoxylin and eosin optical density are percentile-scaled for viewing. Quantitative measurements later in this section use the original continuous optical-density arrays.

Experiment D is displayed in red because the estimated hematoxylin signal is placed in the first RGB input channel and the other two channels are zero. The red color is a display assignment. It is not evidence that the input contains eosin.

### Color deconvolution

Hematoxylin binds nucleic acids and related basophilic material and appears blue-purple in RGB. Eosin binds many proteins and appears pink. Both stains absorb light, so a stained pixel is darker than unstained glass. **Optical density** converts transmitted intensity into an absorption scale. Color deconvolution then estimates how much of that absorption is attributed to each stain.

This project uses `skimage.color.rgb2hed`, which applies the standard Ruifrok-Johnston H&E stain matrix. The matrix is fixed. It is not estimated from this slide. The method assumes that the observed color is a mixture of the reference stain vectors and that optical density is linear in stain amount. Those assumptions can fail when staining is uneven, when other absorbers are present, or when the slide stain differs from the reference vectors.

A separated hematoxylin image is therefore not equivalent to an experimentally acquired DNA-specific fluorescence image such as DAPI. Mature human erythrocytes normally lack nuclei. Estimated hematoxylin signal in an erythrocyte-like structure does not establish the presence of nuclear DNA.

Plausible explanations for residual signal include imperfect stain separation, spectral overlap, hemoglobin-related optical absorption, optical and edge effects, and later percentile normalization of the Cellpose input. These remain hypotheses. The current data do not identify the exact cause.

### Object stain measurements

Measurements below come from saved masks and continuous optical-density arrays, not from contrast-adjusted Napari display images. For each F3 object the table stores mean and median hematoxylin OD, mean and median eosin OD, area, equivalent diameter, eccentricity, and circularity.
"""),
    code("""
f3_objects = pd.read_csv(FIG / "visual_review/tables/f3_object_stain_morphology.csv")
display(
    f3_objects.groupby("experiment")[
        [
            "hematoxylin_od_mean",
            "hematoxylin_od_median",
            "eosin_od_mean",
            "eosin_od_median",
            "area_um2",
            "equivalent_diameter_um",
            "eccentricity",
            "circularity",
        ]
    ].median().round(4)
)
"""),
    md("""
![F3 stain scatter](../figures/12_nuclear_vs_whole_cell/visual_review/previews/F3_mean_H_vs_mean_E.png)

The scatter plot uses mean hematoxylin OD on the x-axis and mean eosin OD on the y-axis, with shared axis limits. Points are colored by the existing red-blood-cell-like candidate flag.

The flag is a provisional RGB color screen, not a confirmed red-cell label. An object is flagged when mean red > 140, mean red > mean green + 15, mean red > mean blue + 15, and mean blue > 80. The rule uses staining color and does not use circularity. Because the flag itself uses color, separation on this scatter plot may be partly circular. The plot is exploratory and cannot independently validate the candidate flag.

In F3, flagged B, C, and D objects have lower median hematoxylin OD and higher median eosin OD than unflagged objects. Experiment A has no flagged objects.
"""),
    md("""
### Red blood cell over-detection

The compact F3 table was checked against `figures/12_nuclear_vs_whole_cell/tables/rbc_like_candidates.csv`. The previously reported counts match: A 83 objects and 0 candidates; B 359 and 269 (74.9%); C 414 and 306 (73.9%); D 367 and 277 (75.5%).
"""),
    code("""
rbc_f3 = pd.read_csv(FIG / "visual_review/tables/f3_rbc_like_summary.csv")
display(rbc_f3.round(1))
saved = pd.read_csv(FIG / "tables/rbc_like_candidates.csv")
saved = saved[saved.field == "r1_sparse_rbc"][["experiment", "n_objects", "n_rbc_like_candidates"]]
print("Saved table counts:")
display(saved)
"""),
    md("""
If these candidates entered a nuclear table, they would inflate nuclear counts and density, shift size distributions, alter morphological clustering, and add non-nuclear objects to later classification. An RBC-like candidate percentage is not a measured false-positive rate, because independently reviewed ground truth is not available. No objects were removed, and the baseline segmentation was not changed.
"""),
    md("""
## 12.12 Field-level A versus C comparison

Visual inspection suggested that Experiment C expands more noticeably around nuclei in densely populated fields than in some sparse stromal-like regions. The table below tests that observation with saved comparison results. Population medians describe all detected objects. Paired differences, IoU, match percentage, and reference containment describe matched objects only.
"""),
    code("""
field_summary = pd.read_csv(FIG / "visual_review/tables/field_level_A_vs_C_summary.csv")
display(field_summary.round(3))
"""),
    md("""
![Six-field A versus C summary](../figures/12_nuclear_vs_whole_cell/visual_review/previews/six_field_A_vs_C_summary.png)

The saved results are consistent with the visual impression, but they do not prove a cause. Dense fields F1, F4, and F5 have larger population diameter gaps and larger paired diameter differences than F6. F6 has a smaller paired diameter difference (0.76 µm versus about 1.38 to 1.42 µm in F1, F4, and F5) and a higher IoU 0.50 match rate (80.2% versus 22.9% to 48.2%). F3 is a special blood-rich field: A detects few lumen objects, so its A-versus-C comparison is not a simple sparse-stroma case.

Restricting the paired analysis to IoU ≥ 0.50 preferentially retains objects whose A and C boundaries are already more similar. That can understate expansion among unmatched objects. The IoU 0.30 match rates are much higher in the dense fields (about 93% to 96%), which is a sensitivity check: many A objects still overlap a C object, but the overlap often falls below 0.50. Containment candidates likewise show that A masks are usually inside C even when IoU is modest. Median reference containment among IoU 0.50 matches is 1.0 in every field.

These fields differ in staining, morphology, tissue composition, and artifacts. Local cell density is therefore not established as the cause of mask expansion. The association remains exploratory.
"""),
    md("""
## 12.13 Final segmentation recommendation

1. **Does Cellpose-SAM applied to our original RGB H&E image appear to segment nuclei or whole cells?**  
   Experiment A masks generally follow the darker nuclear profiles. The working description is nuclear or nuclear-profile segmentation.

2. **Does separating hematoxylin and eosin change segmentation behavior?**  
   Yes. Hematoxylin-containing inputs B, C, and D change counts and, in the blood-rich field, detect many erythrocyte-like objects that RGB largely avoids.

3. **Does adding the separated eosin channel produce larger masks?**  
   Yes. Experiment C masks are larger than A, B, and D masks. Among IoU 0.50 A-C matches, A is usually contained in C.

4. **Can we conclude that these larger masks represent whole cells?**  
   No. Routine H&E does not reliably show cell membranes. Extra C pixels may include cytoplasm, stroma, neighboring nuclei, red cells, or algorithmically assigned surrounding tissue.

5. **Why are erythrocyte-like structures detected in the separated hematoxylin inputs?**  
   The structures remain visible in the estimated hematoxylin channel, including Experiment D, which has no eosin channel. Residual signal could reflect imperfect stain separation, spectral overlap, hemoglobin absorption, edge effects, or input normalization. The exact cause is not established. Residual hematoxylin signal is not evidence of nuclear DNA.

6. **Which segmentation should we use for subsequent Random Forest classification?**  
   Retain Experiment A as the reference segmentation. Treat Experiment C as exploratory expanded segmentation.

7. **What are the implications for comparing H&E segmentation with our DAPI-only CellDIVE segmentation?**  
   Use comparable nuclear measurements. Do not treat equivalent nuclear diameter as whole-cell diameter. Do not assume that adjacent tissue sections contain the same individual cells.

Working recommendation:

- Retain Experiment A as the reference segmentation.
- Describe the measurements as nuclear or nuclear-profile measurements.
- Treat Experiment C as exploratory expanded segmentation.
- Do not describe Experiment C as validated whole-cell segmentation.
- Do not assume that Experiment A is perfectly accurate. Partial nuclear masks, sectioning effects, and missed nuclei remain possible.
- Use comparable nuclear measurements when eventually comparing H&E with CellDIVE.
- Avoid interpreting equivalent nuclear diameter as whole-cell diameter.
- Do not assume that adjacent tissue sections contain the same individual cells.

This investigation matters for the original research question because ROI comparisons of morphology, texture, and spatial organization depend on what was actually measured. If Experiment C diameters were treated as whole-cell size, or if blood-rich false detections entered the nuclear table, the two ROIs could appear different for segmentation reasons rather than tissue-population reasons.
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
