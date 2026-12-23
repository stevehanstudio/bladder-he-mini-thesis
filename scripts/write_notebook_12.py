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

This notebook asks what the current H&E masks actually cover. It does not change the baseline segmentation, feature tables, PCA, UMAP, Leiden labels, or stability results.

## Table of contents

1. [Scientific question and motivation](#12.1-scientific-question-and-motivation)
2. [Nuclear versus whole-cell segmentation](#12.2-nuclear-versus-whole-cell-segmentation)
3. [Audit of our existing pipeline](#12.3-audit-of-our-existing-pipeline)
4. [Selection of representative tissue regions](#12.4-selection-of-representative-tissue-regions)
5. [Segmentation experiments](#12.5-segmentation-experiments)
6. [Visual comparison of segmentation boundaries](#12.6-visual-comparison-of-segmentation-boundaries)
7. [Quantitative comparison of matched objects](#12.7-quantitative-comparison-of-matched-objects)
8. [Comparison of nuclear and surrounding staining](#12.8-comparison-of-nuclear-and-surrounding-staining)
9. [Implications for CellDIVE](#12.9-implications-for-celldive)
10. [Conclusions and limitations](#12.10-conclusions-and-limitations)
"""),
    md("""
## 12.1 Scientific question and motivation

The original H&E analysis was motivated in part by a later comparison with CellDIVE. DAPI mainly marks nuclei. H&E also contains eosin, which stains cytoplasm and extracellular tissue.

The working question is:

**Does incorporating eosin staining information into Cellpose-SAM segmentation change the detected object boundaries and resulting morphology measurements in bladder H&E tissue?**

A second, related question is whether the current masks look more like nuclei, partial nuclei, or whole cells. Median equivalent diameter near 4.2 µm is the reason this needs to be checked directly.
"""),
    md("""
## 12.2 Nuclear versus whole-cell segmentation

A **nuclear mask** covers the stained nucleus. A **whole-cell mask** would also cover cytoplasm out to the cell membrane. **Cytoplasmic area** is whole-cell area minus nuclear area. The **nuclear-to-cytoplasmic ratio** and the **nuclear-to-cell area fraction** can be calculated only after both boundaries are known.

DAPI-only segmentation generally cannot establish cytoplasmic boundaries. Hematoxylin-only segmentation is also primarily nuclear, because hematoxylin marks nucleic acids more strongly than cytoplasm. RGB H&E gives the model more tissue information, including eosin. That extra information still does not guarantee a reliable cell membrane. Expanding a nuclear mask is only an approximation.

![Synthetic cell and overlap](../figures/12_nuclear_vs_whole_cell/previews/iou_and_synthetic_cell.png)

The left panel shows why two masks can have similar areas and still cover different pixels. Intersection over union, or IoU, is intersection divided by union. Dice is twice the intersection divided by the sum of the two areas. The right panel shows a nucleus, cytoplasm, a whole-cell outline, and an artificially expanded nuclear outline. Expansion is not a measured cell boundary.

**Takeaway.** A nuclear-to-cytoplasmic ratio should not be reported from this dataset until nuclear and whole-cell boundaries have both been established.
"""),
    md("""
## 12.3 Audit of our existing pipeline

The reference pipeline supplies the native RGB H&E array to Cellpose-SAM. Hematoxylin is **not** extracted before segmentation. There is no grayscale conversion and no intensity inversion in the reference run. Color deconvolution is used later for feature extraction.

| Item | Verified value |
|---|---|
| Cellpose version | 4.0.8 in the GPU segmentation environment |
| Model | `CellposeModel` default `cpsam` |
| Weights | local `cpsam` checkpoint |
| Input | RGB `uint8`, shape 4096 x 4096 x 3, channel axis last |
| Hematoxylin before segmentation | no |
| Grayscale or inversion | no |
| Normalization | `normalize=True` |
| Diameter | 50 pixels |
| Internal rescaling | Cellpose rescales from diameter when diameter is set |
| Cell probability threshold | 0.0 |
| Flow threshold | 0.4 |
| Minimum object size | Cellpose `min_size=15`, then project filter area >= 100 px |
| Postprocessing | tissue-centroid filter, small/large area filter; no erosion or dilation |
| Pixel size | 0.263012 µm |
| Measurements | taken from filtered masks, not from later-edited masks |

Cellpose-SAM can segment objects from RGB histology images and from nuclear/cytoplasmic fluorescence pairs. A function name such as `segment_nuclei` would not prove nuclear segmentation. Here the evidence is the input image, the mask sizes, and the visual boundaries.

Notebook 02 already compared RGB, hematoxylin, and grayscale on the same six 40x fields. Hematoxylin increased detections, including many objects in a vessel lumen. Median diameters stayed near 4.2 µm for all three inputs. RGB did **not** produce larger masks than hematoxylin.

**Takeaway.** The current reference masks come from RGB H&E, but their size is still in the nuclear range reported earlier.
"""),
    code("""
from pathlib import Path
import pandas as pd
from IPython.display import display, Markdown

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
FIG = ROOT / "figures/12_nuclear_vs_whole_cell"
display(pd.read_csv(FIG / "tables/experiment_summary.csv").round(3))
"""),
    md("""
## 12.4 Selection of representative tissue regions

The six fields are the same native 40x crops used in notebooks 01 and 02. They include dense small dark nuclei, larger round or oval nuclei, elongated stromal-like nuclei, isolated nuclei with surrounding eosin, crowded tissue, and a vessel with red blood cells. The fold field is kept as a possible artifact example. These are visual descriptions, not confirmed cell identities.

All experiments use the same pixel arrays and the same 0.263012 µm calibration.

![Field overview](../figures/12_nuclear_vs_whole_cell/previews/field_overview.png)

**Takeaway.** The comparison is limited to these six fields. The full ROIs were not resegmented.
"""),
    md("""
## 12.5 Segmentation experiments

Three input representations were compared. Diameter, normalization, flow threshold, cell-probability threshold, and minimum size were kept the same.

- **Experiment A.** Existing RGB H&E masks from the earlier stain comparison.
- **Experiment B.** Existing hematoxylin-only masks. Hematoxylin optical density was percentile-scaled, converted to 8-bit, and stacked as a bright three-channel image.
- **Experiment C.** New exploratory input: scaled hematoxylin in channel 0, scaled eosin in channel 1, and zeros in channel 2. Cellpose-SAM uses the first three channels and is trained to be channel-order invariant. This is **not** a validated whole-cell method. Deconvolved H&E channels are not the same as fluorescence nuclear and cytoplasmic stains.

**Takeaway.** Experiment C tests whether separated eosin information changes the masks. It does not prove that those masks are cell boundaries.
"""),
    md("""
## 12.6 Visual comparison of segmentation boundaries

Look at whether the outline follows the visible nuclear edge, spills into pink tissue, merges neighbors, or misses a nucleus. Cyan is Experiment A, yellow is Experiment B, and magenta is Experiment C.

![Epithelial and vessel field](../figures/12_nuclear_vs_whole_cell/previews/r1_epithelial_vessel_six_panel.png)

![Epithelial boundaries](../figures/12_nuclear_vs_whole_cell/previews/r1_epithelial_vessel_boundary_overlay.png)

![Vessel and red blood cells](../figures/12_nuclear_vs_whole_cell/previews/r1_sparse_rbc_six_panel.png)

![Stromal field](../figures/12_nuclear_vs_whole_cell/previews/r2_stroma_sparse_boundary_overlay.png)

![Dense lymphocyte-like field](../figures/12_nuclear_vs_whole_cell/previews/r1_dense_lymph_six_panel.png)

![Fold field](../figures/12_nuclear_vs_whole_cell/previews/r2_dense_fold_six_panel.png)

![Mixed nuclei](../figures/12_nuclear_vs_whole_cell/previews/r2_mixed_nuclei_six_panel.png)

The gallery below contains automatically selected candidates. They are not confirmed errors.

![Candidate gallery](../figures/12_nuclear_vs_whole_cell/previews/candidate_gallery.png)

In the nearly identical example, cyan and yellow outlines sit on almost the same nuclear edge. In the RGB-extends example, look for cyan pixels outside the yellow outline. In the hematoxylin-extends example, look for yellow pixels outside cyan. The vessel field is useful for checking whether a method outlines red blood cells.

**Takeaway.** Visual review is required before treating any larger mask as a whole cell.
"""),
    md("""
## 12.7 Quantitative comparison of matched objects

The summary table uses the same tissue-area denominator within each field. Matching uses pixel IoU and one-to-one Hungarian assignment. Splits, merges, and unmatched objects are retained in the event files.

![Diameter distributions](../figures/12_nuclear_vs_whole_cell/previews/diameter_distributions.png)

![Area boxplots](../figures/12_nuclear_vs_whole_cell/previews/area_boxplots.png)

![Paired areas](../figures/12_nuclear_vs_whole_cell/previews/paired_area_A_vs_B.png)
"""),
    code("""
display(pd.read_csv(FIG / "tables/experiment_summary_by_field.csv").round(3))
matches = pd.read_csv(FIG / "tables/matched_objects.csv")
display(matches.groupby("pair")[["iou", "dice", "area_difference_um2", "area_ratio_a_over_b", "diameter_difference_um", "centroid_displacement_um", "frac_a_outside_b", "frac_b_outside_a"]].median().round(3))
display(pd.read_csv(FIG / "tables/iou_threshold_sensitivity.csv").groupby(["pair", "min_iou"])[["n_matches", "n_unmatched_left", "n_unmatched_right", "n_splits", "n_merges"]].median().round(1))
"""),
    md("""
On these six fields, Experiment A median diameter is 4.27 µm and Experiment B is 4.18 µm. RGB masks are therefore **not** larger than hematoxylin-only masks. Experiment C median diameter is 5.62 µm. That increase shows that the separated-channel input changes the masks. It does not establish whole-cell size.

Matched A versus B objects have median IoU 0.91. Only 38% of those RGB masks are larger than the paired hematoxylin mask. Matched A versus C objects have median IoU 0.56, and 98% of Experiment C masks are larger than the paired RGB mask.

**Takeaway.** Adding native RGB color did not enlarge the reference masks relative to hematoxylin. Supplying separated hematoxylin and eosin did enlarge them.
"""),
    md("""
## 12.8 Comparison of nuclear and surrounding staining

For matched A and B objects, pixels were divided into shared, RGB-only, and hematoxylin-only regions. Hematoxylin and eosin optical density were measured with the same Ruifrok-Johnston deconvolution used elsewhere.

![Shared and unique pixels](../figures/12_nuclear_vs_whole_cell/previews/r1_dense_lymph_shared_unique.png)
"""),
    code("""
display(pd.read_csv(FIG / "tables/matched_region_stain_summary.csv").round(4))
"""),
    md("""
Shared pixels have higher median hematoxylin OD than either unique region. RGB-only pixels have slightly higher median eosin OD than shared pixels, but the absolute eosin values are small and the unique regions contain few pixels. Eosin-rich pixels can be cytoplasm, stroma, red blood cells, or other tissue. They are not automatically cytoplasm belonging to the target nucleus.

**Takeaway.** RGB and hematoxylin masks usually cover the same nuclear pixels. The small unique rims do not demonstrate whole-cell capture.
"""),
    md("""
## 12.9 Implications for CellDIVE

The local CellDIVE project was inspected read-only. Pixel calibration recorded in that project is 0.325 µm. Local scripts include both a DAPI-only nuclear workflow and a two-channel Cellpose workflow that can use DAPI with a second marker such as VIM. Those runs are not interchangeable with DAPI-only nuclear masks.

Private CellDIVE measurements are stored only in a local gitignored file. They are not shown here.

H&E and CellDIVE may come from adjacent sections. Direct nucleus-to-nucleus registration was not attempted. A future comparison should start with comparable tissue regions and population distributions, using physical units.

Useful later channels could include DAPI for nuclei, PanCK or other epithelial markers, vimentin, and CD45RO. Lineage markers do not outline every cell. A membrane-associated marker can help only for the cells that express it.

Checklist if a later comparison is repeated:

- Confirm the exact CellDIVE mask used for quantification.
- Confirm whether that mask is nuclear, expanded, or membrane-refined.
- Convert both datasets to µm and µm².
- Compare distributions in similar tissue regions.
- Do not assume one-to-one nuclear correspondence.

**Takeaway.** H&E RGB masks and CellDIVE DAPI masks can both be nuclear measurements, but they are not automatically comparable object-by-object.
"""),
    md("""
## 12.10 Conclusions and limitations

Verified observations:

- The reference pipeline sends native RGB H&E to Cellpose-SAM.
- On the six comparison fields, RGB and hematoxylin masks are similar in size and usually overlap strongly.
- RGB does not produce larger masks than hematoxylin alone.
- Separated hematoxylin and eosin channels produce larger masks. This is an exploratory input, not a validated cell segmentation.
- Unique RGB pixels are few and only slightly more eosin-rich than shared nuclear pixels.

What cannot be concluded:

- The current masks have not been shown to be whole-cell boundaries.
- A 4.2 µm median diameter is compatible with nuclear profiles, including partial or off-center sections. It is not by itself proof of partial segmentation.
- No nuclear-to-cytoplasmic ratio is reported.

Limitations: six fields, one specimen, no pathologist outlines, and no CellDIVE registration.

Recommended next step: visually review the candidate gallery and a few Experiment C overlays in napari before deciding whether any mask can support whole-cell measurements.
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
