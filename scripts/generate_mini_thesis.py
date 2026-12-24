#!/usr/bin/env python3
"""Assemble the submission mini-thesis from saved project results.

This script does not rerun segmentation, clustering, or annotation.
It reads existing figures and tables, writes composite figures under
submission/figures/, and generates the Word report plus review files.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Mm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
SUB = ROOT / "submission"
FIG_OUT = SUB / "figures"
DOCX_PATH = SUB / "Steve_Han_Computational_Pathology_Mini_Thesis.docx"
MD_PATH = SUB / "mini_thesis_source.md"
VERIFY_PATH = SUB / "result_verification.md"

NAVY = RGBColor(31, 78, 121)
BLACK = RGBColor(0, 0, 0)
BODY_FONT = "Helvetica"


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/opentype/urw-base35/NimbusSans-Bold.otf" if bold
        else "/usr/share/fonts/opentype/urw-base35/NimbusSans-Regular.otf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf" if bold
        else "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold
        else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def open_rgb(path: Path) -> Image.Image:
    return Image.open(path).convert("RGB")


def fit_width(im: Image.Image, width: int) -> Image.Image:
    if im.width == width:
        return im
    height = max(1, int(round(im.height * width / im.width)))
    return im.resize((width, height), Image.Resampling.LANCZOS)


def fit_box(im: Image.Image, width: int, height: int) -> Image.Image:
    scale = min(width / im.width, height / im.height)
    new_size = (max(1, int(round(im.width * scale))), max(1, int(round(im.height * scale))))
    return im.resize(new_size, Image.Resampling.LANCZOS)


def paste_center(canvas: Image.Image, im: Image.Image, box: tuple[int, int, int, int]) -> None:
    x0, y0, x1, y1 = box
    fitted = fit_box(im, x1 - x0, y1 - y0)
    x = x0 + (x1 - x0 - fitted.width) // 2
    y = y0 + (y1 - y0 - fitted.height) // 2
    canvas.paste(fitted, (x, y))


def label(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str, size: int = 28) -> None:
    draw.text(xy, text, fill=(20, 20, 20), font=font(size, bold=True))


def add_scale_bar(im: Image.Image, um: float, mpp: float = 0.263012, origin_px: int | None = None) -> Image.Image:
    out = im.copy()
    draw = ImageDraw.Draw(out)
    length = int(round(um / mpp * (im.width / (origin_px or im.width))))
    # If the image was resized from a known native width, caller should pass origin_px.
    bar_h = max(6, im.height // 80)
    margin = max(16, im.width // 40)
    x1 = im.width - margin
    x0 = x1 - length
    y1 = im.height - margin
    y0 = y1 - bar_h
    draw.rectangle([x0, y0, x1, y1], fill=(20, 20, 20))
    text = f"{int(um)} µm"
    fnt = font(max(16, im.height // 28), bold=True)
    bbox = draw.textbbox((0, 0), text, font=fnt)
    tw = bbox[2] - bbox[0]
    draw.text((x0 + (length - tw) / 2, y0 - (bbox[3] - bbox[1]) - 6), text, fill=(20, 20, 20), font=fnt)
    return out


def crop_whitespace(im: Image.Image, threshold: int = 248, pad: int = 12) -> Image.Image:
    arr = np.asarray(im)
    mask = np.any(arr < threshold, axis=2)
    rows = np.where(mask.any(axis=1))[0]
    cols = np.where(mask.any(axis=0))[0]
    if len(rows) == 0 or len(cols) == 0:
        return im
    y0 = max(0, int(rows[0]) - pad)
    y1 = min(im.height, int(rows[-1]) + pad + 1)
    x0 = max(0, int(cols[0]) - pad)
    x1 = min(im.width, int(cols[-1]) + pad + 1)
    return im.crop((x0, y0, x1, y1))


def crop_overview_panel(im: Image.Image, row: int, col: int, nrows: int, ncols: int) -> Image.Image:
    w, h = im.size
    # Visual-review overviews have a small title band and panel labels.
    top = int(h * 0.045)
    left = int(w * 0.01)
    usable_w = w - 2 * left
    usable_h = h - top - int(h * 0.01)
    pw = usable_w // ncols
    ph = usable_h // nrows
    x0 = left + col * pw
    y0 = top + row * ph
    return im.crop((x0, y0, x0 + pw, y0 + ph))


def assemble_figures() -> dict[str, Path]:
    FIG_OUT.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    # Figure 1. Whole-slide overview and ROI/field locations.
    wsi = crop_whitespace(open_rgb(ROOT / "figures/12_nuclear_vs_whole_cell/overview/01_whole_slide_roi_overview.png"))
    fields = crop_whitespace(open_rgb(ROOT / "figures/12_nuclear_vs_whole_cell/overview/02_roi_comparison_field_locations.png"))
    canvas = Image.new("RGB", (2400, 2100), "white")
    draw = ImageDraw.Draw(canvas)
    paste_center(canvas, wsi, (40, 46, 2360, 1040))
    paste_center(canvas, fields, (40, 1090, 2360, 2060))
    label(draw, (40, 8), "A")
    label(draw, (40, 1052), "B")
    p = FIG_OUT / "figure1_tissue_overview.png"
    canvas.save(p, dpi=(300, 300))
    paths["fig1"] = p

    # Figure 2. Baseline nuclear segmentation and feature distributions.
    bounds = open_rgb(ROOT / "figures/03_nuclear_segmentation/full_resolution/ROI_1_cellpose_boundaries_40x.png")
    bounds = bounds.resize((1400, 1400), Image.Resampling.LANCZOS)
    bounds = add_scale_bar(bounds, 100, origin_px=4096)
    roi2 = open_rgb(ROOT / "figures/03_nuclear_segmentation/full_resolution/ROI_2_HE_40x.png")
    roi2 = roi2.resize((1400, 1400), Image.Resampling.LANCZOS)
    hists = open_rgb(ROOT / "figures/04_feature_extraction/full_resolution/feature_histograms.png")
    canvas = Image.new("RGB", (2400, 2140), "white")
    draw = ImageDraw.Draw(canvas)
    paste_center(canvas, bounds, (40, 46, 1180, 1120))
    paste_center(canvas, roi2, (1220, 46, 2360, 1120))
    paste_center(canvas, hists, (40, 1170, 2360, 2100))
    label(draw, (40, 8), "A  ROI 1 RGB nuclear boundaries")
    label(draw, (1220, 8), "B  ROI 2 H&E")
    label(draw, (40, 1132), "C")
    p = FIG_OUT / "figure2_segmentation_and_features.png"
    canvas.save(p, dpi=(300, 300))
    paths["fig2"] = p

    # Figure 3. PCA, UMAP, and cluster heatmap for clustering feature set C.
    pca = open_rgb(ROOT / "figures/05_umap_leiden_clustering/pca/experiment_C_cumulative_variance.png")
    umap = open_rgb(ROOT / "figures/05_umap_leiden_clustering/umap/experiment_C_umap_leiden.png")
    heat = open_rgb(ROOT / "figures/06_cluster_interpretation/heatmaps/experiment_C_pooled_heatmap_annotated.png")
    canvas = Image.new("RGB", (2400, 2300), "white")
    draw = ImageDraw.Draw(canvas)
    paste_center(canvas, pca, (40, 46, 1080, 980))
    paste_center(canvas, umap, (1120, 46, 2360, 980))
    paste_center(canvas, heat, (20, 1030, 2380, 2260))
    label(draw, (40, 8), "A")
    label(draw, (1120, 8), "B")
    label(draw, (40, 992), "C")
    p = FIG_OUT / "figure3_clustering.png"
    canvas.save(p, dpi=(300, 300))
    paths["fig3"] = p

    # Figure 4. Spatial maps and clustering stability.
    roi1 = open_rgb(ROOT / "figures/05_umap_leiden_clustering/spatial_maps/ROI_1_leiden_C_centroids.png")
    roi2c = open_rgb(ROOT / "figures/05_umap_leiden_clustering/spatial_maps/ROI_2_leiden_C_centroids.png")
    ari = open_rgb(ROOT / "figures/07_stability_and_validation/stability/experiment_C_fixed_graph_ari.png")
    stab = open_rgb(ROOT / "figures/07_stability_and_validation/stability/stability_by_cluster.png")
    canvas = Image.new("RGB", (2400, 2140), "white")
    draw = ImageDraw.Draw(canvas)
    paste_center(canvas, roi1, (40, 46, 1180, 1100))
    paste_center(canvas, roi2c, (1220, 46, 2360, 1100))
    paste_center(canvas, ari, (40, 1150, 1180, 2100))
    paste_center(canvas, stab, (1220, 1150, 2360, 2100))
    label(draw, (40, 8), "A")
    label(draw, (1220, 8), "B")
    label(draw, (40, 1112), "C")
    label(draw, (1220, 1112), "D")
    p = FIG_OUT / "figure4_spatial_stability.png"
    canvas.save(p, dpi=(300, 300))
    paths["fig4"] = p

    # Figure 5. Segmentation inputs A and C in representative fields.
    f1 = open_rgb(ROOT / "figures/12_nuclear_vs_whole_cell/visual_review/F1_r1_dense_lymph_overview.png")
    f5 = open_rgb(ROOT / "figures/12_nuclear_vs_whole_cell/visual_review/F5_r2_mixed_nuclei_overview.png")
    f6 = open_rgb(ROOT / "figures/12_nuclear_vs_whole_cell/visual_review/F6_r2_stroma_sparse_overview.png")
    summary = open_rgb(ROOT / "figures/12_nuclear_vs_whole_cell/visual_review/six_field_A_vs_C_summary.png")
    canvas = Image.new("RGB", (2400, 2300), "white")
    draw = ImageDraw.Draw(canvas)
    panels = [
        (f1, 0, 0, "F1 A original"),
        (f1, 1, 1, "F1 additional C pixels"),
        (f5, 0, 0, "F5 A original"),
        (f5, 1, 1, "F5 additional C pixels"),
        (f6, 0, 0, "F6 A original"),
        (f6, 1, 1, "F6 additional C pixels"),
    ]
    boxes = [
        (40, 50, 820, 820),
        (840, 50, 1620, 820),
        (40, 860, 820, 1630),
        (840, 860, 1620, 1630),
        (1640, 50, 2360, 820),
        (1640, 860, 2360, 1630),
    ]
    # Layout: left two columns F1/F5, right column F6, bottom summary.
    boxes = [
        (40, 46, 820, 760),
        (840, 46, 1620, 760),
        (40, 800, 820, 1510),
        (840, 800, 1620, 1510),
        (1640, 46, 2360, 760),
        (1640, 800, 2360, 1510),
    ]
    letters = ["A", "B", "C", "D", "E", "F"]
    for (src, r, c, title), box, letter in zip(panels, boxes, letters):
        crop = crop_overview_panel(src, r, c, 2, 2)
        paste_center(canvas, crop, box)
        label(draw, (box[0], box[1] - 34), f"{letter}  {title}", size=24)
    paste_center(canvas, summary, (40, 1560, 2360, 2260))
    label(draw, (40, 1524), "G", size=24)
    p = FIG_OUT / "figure5_segmentation_A_vs_C.png"
    canvas.save(p, dpi=(300, 300))
    paths["fig5"] = p

    # Figure 6. Erythrocyte-rich field and diameter distributions.
    f3 = open_rgb(ROOT / "figures/12_nuclear_vs_whole_cell/visual_review/F3_r1_sparse_rbc_stain_overview.png")
    diam = open_rgb(ROOT / "figures/12_nuclear_vs_whole_cell/previews/four_experiment_diameter_distributions.png")
    canvas = Image.new("RGB", (2400, 2140), "white")
    draw = ImageDraw.Draw(canvas)
    paste_center(canvas, f3, (40, 46, 2360, 1420))
    paste_center(canvas, diam, (80, 1470, 2320, 2100))
    label(draw, (40, 8), "A")
    label(draw, (40, 1432), "B")
    p = FIG_OUT / "figure6_erythrocyte_field.png"
    canvas.save(p, dpi=(300, 300))
    paths["fig6"] = p
    return paths


def set_run_font(run, size=11, bold=False, italic=False, color=None):
    run.font.name = BODY_FONT
    rfonts = run._element.rPr.rFonts
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rfonts.set(qn(attr), BODY_FONT)
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    run.font.color.rgb = color if color is not None else BLACK


def shade_cell(cell, hex_color: str) -> None:
    tc = cell._tePr if hasattr(cell, "_tePr") else cell._tc
    tcPr = tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), hex_color)
    shd.set(qn("w:val"), "clear")
    tcPr.append(shd)


def set_cell_border(cell) -> None:
    tc = cell._tc
    tcPr = tc.get_or_add_tcPr()
    tcBorders = OxmlElement("w:tcBorders")
    for edge in ("top", "left", "bottom", "right"):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), "4")
        el.set(qn("w:color"), "8AA0B8")
        tcBorders.append(el)
    tcPr.append(tcBorders)


def prevent_row_split(row) -> None:
    tr = row._tr
    trPr = tr.get_or_add_trPr()
    cant = OxmlElement("w:cantSplit")
    trPr.append(cant)


def add_page_number(paragraph) -> None:
    run1 = paragraph.add_run()
    set_run_font(run1, size=10)
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    run1._r.append(fld_begin)
    run1._r.append(instr)
    run1._r.append(fld_end)


def add_paragraph(doc, text, *, size=11, bold=False, italic=False, space_after=8, space_before=0,
                  align="left", keep_with_next=False, first_line=True):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.space_before = Pt(space_before)
    p.paragraph_format.line_spacing = 1.15
    p.paragraph_format.keep_together = True
    p.paragraph_format.keep_with_next = keep_with_next
    if first_line and align == "left" and not bold:
        p.paragraph_format.first_line_indent = Cm(0.5)
    if align == "center":
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.first_line_indent = Cm(0)
    elif align == "justify":
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    run = p.add_run(text)
    set_run_font(run, size=size, bold=bold, italic=italic)
    return p


def add_heading_styled(doc, text, level=1):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(12 if level == 1 else 8)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.keep_together = True
    p.paragraph_format.line_spacing = 1.15
    size = 14 if level == 1 else 12
    run = p.add_run(text)
    set_run_font(run, size=size, bold=True, color=NAVY)
    return p


def add_caption(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(10)
    p.paragraph_format.line_spacing = 1.08
    p.paragraph_format.keep_together = True
    run = p.add_run(text)
    set_run_font(run, size=10, italic=True)
    return p


def add_figure(doc, path: Path, caption: str, width_cm: float = 15.6):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    run = p.add_run()
    run.add_picture(str(path), width=Cm(width_cm))
    add_caption(doc, caption)


def add_table(doc, headers, rows, caption: str):
    cap = add_caption(doc, caption)
    cap.paragraph_format.keep_with_next = True
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True
    for j, header in enumerate(headers):
        cell = table.rows[0].cells[j]
        cell.text = ""
        p = cell.paragraphs[0]
        run = p.add_run(header)
        set_run_font(run, size=9, bold=True, color=RGBColor(255, 255, 255))
        shade_cell(cell, "1F4E79")
        set_cell_border(cell)
    prevent_row_split(table.rows[0])
    for i, row in enumerate(rows):
        for j, value in enumerate(row):
            cell = table.rows[i + 1].cells[j]
            cell.text = ""
            p = cell.paragraphs[0]
            run = p.add_run(str(value))
            set_run_font(run, size=9)
            if i % 2 == 1:
                shade_cell(cell, "F3F6F9")
            set_cell_border(cell)
        prevent_row_split(table.rows[i + 1])
        if i < len(rows) - 1:
            for cell in table.rows[i + 1].cells:
                cell.paragraphs[0].paragraph_format.keep_with_next = True
    for cell in table.rows[0].cells:
        cell.paragraphs[0].paragraph_format.keep_with_next = True
    doc.add_paragraph().paragraph_format.space_after = Pt(6)
    return table


def configure_document(doc: Document) -> None:
    section = doc.sections[0]
    section.page_width = Mm(210)
    section.page_height = Mm(297)
    section.left_margin = Cm(2.2)
    section.right_margin = Cm(2.2)
    section.top_margin = Cm(2.2)
    section.bottom_margin = Cm(2.2)
    footer = section.footer
    footer.is_linked_to_previous = False
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_page_number(p)
    style = doc.styles["Normal"]
    style.font.name = BODY_FONT
    style.font.size = Pt(11)
    rfonts = style._element.rPr.rFonts
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rfonts.set(qn(attr), BODY_FONT)


ABSTRACT = (
    "Hematoxylin and eosin (H&E) staining remains the standard method for visualizing tissue "
    "architecture in histopathology. This exploratory study asked to what extent nuclear morphology, "
    "staining intensity, and texture features extracted from H&E-stained bladder tissue can characterize "
    "nuclear heterogeneity, and how sensitive the resulting interpretations are to segmentation strategy "
    "and unsupervised clustering stability. Two native 40× regions of interest were cropped from one "
    "bladder whole-slide image measuring 113,415 × 87,668 pixels at 0.263012 µm/pixel. Cellpose-SAM "
    "applied to RGB images retained 21,679 nuclear profiles; 21,613 eligible nuclei entered clustering. "
    "Median equivalent diameter was 4.20 µm and median nuclear area was 13.8 µm². Leiden clustering of "
    "morphology, stain, and Haralick texture features produced seven groups. The mean pairwise adjusted "
    "Rand index across ten random seeds on a fixed neighborhood graph was 0.431, indicating only moderate "
    "partition stability. Across six comparison fields, RGB segmentation detected 4,495 objects, whereas "
    "a hematoxylin–eosin input detected 6,182 objects with a larger pooled median diameter (5.55 µm versus "
    "4.05 µm). In an erythrocyte-rich field, RGB detected 83 objects with no heuristic red-cell flags, "
    "while alternative inputs flagged most additional detections. A 21-object manual annotation pilot "
    "showed that combined morphology categories were often ambiguous. Quantitative nuclear features can "
    "describe heterogeneity, but segmentation choice and clustering reproducibility constrain biological "
    "interpretation."
)


def thesis_markdown() -> str:
    return f"""# Computational Analysis of Nuclear Morphological Heterogeneity in Bladder Tissue Using H&E Histopathology Images

**Steve Han**  
OmicsLogic Computational Pathology Workshop  
December 2026  
https://github.com/stevehanstudio/bladder-he-mini-thesis

## Abstract

{ABSTRACT}

**Keywords:** Computational pathology, hematoxylin and eosin, nuclear morphology, Cellpose-SAM, Haralick texture, Leiden clustering, bladder tissue.

## 1. Introduction

Hematoxylin and eosin (H&E) staining is the routine method used to visualize nuclear and cytoplasmic organization in tissue sections. Hematoxylin binds basophilic nuclear material and appears blue-purple, whereas eosin stains eosinophilic cytoplasm and extracellular matrix pink. Computational pathology converts these images into quantitative measurements that can be compared across regions, samples, and later molecular assays [1].

Nuclear size, shape, staining intensity, and chromatin texture are among the most accessible H&E descriptors. Area, equivalent diameter, eccentricity, and circularity summarize two-dimensional nuclear profiles. Optical-density estimates after color deconvolution provide stain-specific intensity measurements [2]. Haralick features computed from gray-level co-occurrence matrices describe local staining variation inside each mask [3]. These measurements are only as reliable as the nuclear boundaries from which they are calculated. Segmentation errors change object counts, size distributions, and downstream clusters.

Unsupervised clustering can reveal morphological structure without predefined cell-type labels. Principal component analysis (PCA) reduces correlated features [4], Uniform Manifold Approximation and Projection (UMAP) provides a two-dimensional display [5], and Leiden community detection partitions a neighborhood graph [6]. Cluster labels are exploratory groups. They are not validated biological cell types, and they can change when the random seed, graph, or feature set changes.

This project follows the OmicsLogic Computational Pathology Workshop sequence of image selection, nuclear segmentation, feature extraction, exploratory clustering, and quality control. A later comparison with spatial proteomics is scientifically attractive, but adjacent sections may not contain identical individual cells. The present analysis is restricted to H&E morphology.

**Research question.** To what extent can nuclear morphology, staining intensity, and texture features extracted from H&E-stained bladder tissue characterize nuclear heterogeneity, and how sensitive are the resulting interpretations to segmentation strategy and unsupervised clustering stability?

**Objectives.** (1) Document a reproducible workflow for nuclear segmentation and quantitative feature extraction. (2) Characterize nuclear heterogeneity using morphological, intensity, and texture features. (3) Explore morphological patterns with dimensionality reduction and unsupervised clustering. (4) Evaluate clustering reproducibility. (5) Investigate how alternative segmentation inputs affect nuclear boundaries, object detection, and interpretation. A secondary objective was to test the feasibility of a manual morphology annotation framework for future supervised classification.

## 2. Materials and Methods

### 2.1 Dataset and region selection

The primary dataset is one bladder H&E whole-slide image (Figure 1A). Diagnosis, grade, histological subtype, and tissue-compartment identities have not been independently confirmed and are not inferred here. The slide measures 113,415 × 87,668 pixels at native 40× magnification and 0.263012 µm/pixel, corresponding to approximately 29.83 × 23.06 mm. Two regions of interest (ROIs) were cropped at level 0. Each ROI is 4,096 × 4,096 pixels, or approximately 1,077 × 1,077 µm (about 1.16 mm²).

ROI 1 and ROI 2 were selected as spatially separate fields with visually distinct nuclear packing. ROI 1 contains vessels, densely packed small dark nuclear profiles, and larger surrounding nuclei. ROI 2 contains clustered small dark nuclei, mixed stroma, and a dark linear region that may represent a tissue fold. These notes are visual descriptions. No reviewed fold mask was available, and dark regions were not automatically classified as folds. The study is an exploratory analysis of two selected regions from a single slide. Historical 20× workshop exports were not used for the final measurements. A separate public atlas example, if present in the wider workshop materials, was not part of this analysis.

### 2.2 Image preprocessing and stain separation

Native 40× RGB crops were loaded without further downsampling. Color deconvolution used the Ruifrok–Johnston H&E vectors as implemented in `skimage.color.rgb2hed` [2, 14]. The first optical-density channel is the hematoxylin estimate, the second is the eosin estimate, and the third is a residual channel. Estimated hematoxylin optical density is an image-derived stain estimate. It is not equivalent to a DNA-specific fluorescence measurement. For display and for some segmentation inputs, stain channels were percentile-scaled between the 1st and 99th percentiles.

### 2.3 Nuclear segmentation

Baseline nuclear segmentation used Cellpose-SAM (`CellposeModel`, Cellpose 4.0.8) on the original RGB images [15, 16]. Inference used diameter 50, `normalize=True`, `flow_threshold=0.4`, `cellprob_threshold=0.0`, and `min_size=15`. Diameter is an inference rescaling parameter, not a measured nuclear diameter. An earlier resolution and diameter benchmark compared 20× and 40× inputs and found that native 40× did not increase median nuclear diameter, but produced more plausible circularity and smoother contours. That benchmark is distinct from the later nuclear-versus-expanded segmentation investigation in Section 2.7.

Detected masks were filtered by tissue membership of the centroid, a minimum area of 100 pixels, and a maximum area of 1% of the ROI. Objects whose centroids fell outside tissue were removed as background. Pixel measurements were converted to physical units with 0.263012 µm/pixel. Equivalent diameter was computed as \(d = 2\\sqrt{{A/\\pi}}\).

To avoid ambiguity, clustering feature sets and segmentation inputs are named separately. Clustering feature sets A, B, and C are defined in Section 2.5. Segmentation inputs A–D are defined in Section 2.7.

### 2.4 Quantitative feature extraction

Morphology features included area, Crofton perimeter, equivalent diameter, major and minor axis lengths, aspect ratio, eccentricity, solidity, extent, and circularity [12, 14]. Intensity features included RGB channel statistics, grayscale mean and standard deviation, and hematoxylin and eosin optical-density mean and standard deviation. Thirteen Haralick features were computed with Mahotas from the hematoxylin optical-density channel after shared 32-level quantization [3, 13]. Shared limits were estimated from equal samples of nuclear pixels in both ROIs (1st–99th percentiles; seed 42). Texture was marked invalid when fewer than 16 co-occurrence pairs were available. Clustering used five Haralick features: contrast, correlation, entropy, angular second moment, and inverse difference moment.

### 2.5 Dimensionality reduction and clustering

Nuclei touching the ROI boundary or lacking valid Haralick measurements were excluded from clustering. Three feature sets were evaluated. Feature set A used six morphology measurements. Feature set B added stain and grayscale intensity. Feature set C added the five Haralick features and is the baseline clustering analysis. Area, aspect ratio, and Haralick contrast were log1p-transformed. Features were standardized, and PCA retained the smallest number of components explaining at least 90% of variance [4]. An unweighted undirected 15-nearest-neighbor graph was built in PCA space with Euclidean distance. Leiden clustering used resolution 0.50 and seed 42 [6]. UMAP was computed from the same PCA embedding for visualization only (`n_neighbors=15`, `min_dist=0.3`, seed 42) [5]. UMAP coordinates were not used to construct the Leiden graph.

### 2.6 Clustering stability

Stability of feature-set C was assessed by repeating Leiden clustering on a verified fixed neighborhood graph with seeds 42, 7, 99, 1, 2, 3, 11, 13, 17, and 19. Pairwise agreement was summarized with the adjusted Rand index (ARI) [7]. Graph reconstruction reproduced the saved checksum. Cluster-level neighborhood stability was defined as the fraction of a nucleus’s 15 PCA neighbors that retained the same baseline cluster label across seeds. Composition robustness compared ROI 1 minus ROI 2 cluster percentages after matching clusters across seeds by Jaccard similarity of at least 0.25 [8]. Reproducible graph construction does not guarantee reproducible community assignments.

### 2.7 Alternative segmentation investigation

Six 1,024 × 1,024 pixel fields (about 269 × 269 µm) were cropped from the two ROIs (Figure 1B): F1 densely packed dark nuclear profiles, F2 a vascular field, F3 an erythrocyte-rich field, F4 a suspected tissue-fold field, F5 mixed nuclear morphology, and F6 more sparsely distributed nuclear profiles. Four Cellpose-SAM inputs were compared, all with diameter 50: segmentation input A, original RGB H&E; input B, [H, H, H]; input C, [H, E, 0]; and input D, [H, 0, 0]. Hematoxylin and eosin channels were percentile-scaled before stacking.

Objects were matched one-to-one by the Hungarian algorithm on intersection over union (IoU). Match rates were reported at IoU thresholds 0.30, 0.50, and 0.70. Additional comparisons included equivalent diameter, unmatched objects, containment, and pixels present in C but not in A. Potential erythrocyte-like detections were flagged when mean RGB values satisfied red > 140, red > green + 15, red > blue + 15, and blue > 80. These flags are heuristic. They are not measured false-positive rates, and no objects were removed on this basis. Visual review used Napari overlays of the saved masks [10, 11].

### 2.8 Manual annotation pilot

A blinded Napari interface recorded morphology_qc_v1 labels while concealing clustering and feature overlays. The planned pilot was a spatially distributed random sample of 100 nuclei from development blocks. The current file `annotations_current.csv` contains 21 unique ROI 1 objects, all from review pass 1. Primary categories were small round dark nucleus, large round or oval nucleus, elongated or spindle-shaped nucleus, uncertain or ambiguous morphology, and artifact or segmentation failure. Independent shape, size, staining, confidence, and segmentation QC attributes were also recorded. The pilot involved a single reviewer with AI-assisted discussion and calibration. These annotations are not independent expert pathology ground truth. No supervised classifier was trained.

## 3. Results

### 3.1 Nuclear segmentation and feature extraction

Cellpose-SAM detected 11,487 objects in ROI 1 and 11,988 objects in ROI 2. After filtering, 10,606 and 11,073 nuclear profiles were retained (Table 1). Tissue area was 0.893 mm² in ROI 1 and 0.927 mm² in ROI 2, giving densities of 11,879 and 11,948 retained nuclei/mm². Thirty-three retained nuclei touched the ROI boundary in each region. After excluding boundary-touching nuclei and invalid Haralick measurements, 10,573 ROI 1 nuclei and 11,040 ROI 2 nuclei remained eligible for clustering (n = 21,613).

Among eligible nuclei, median equivalent diameter was 4.19 µm in ROI 1 and 4.20 µm in ROI 2 (pooled 4.20 µm). Median area was 13.77 µm² and 13.84 µm². ROI 1 nuclei were slightly more elongated (median eccentricity 0.703 versus 0.653) and slightly less circular (0.932 versus 0.948). Median hematoxylin optical density was similar (0.056 versus 0.058). Median Haralick contrast was 10.68 in ROI 1 and 8.83 in ROI 2, a 21.0% higher ROI 1 median. After weighting by pooled area-by-hematoxylin strata, the relative contrast difference remained 22.3%. Median entropy differed by only 2.8%.

### 3.2 Nuclear morphological heterogeneity

Feature distributions overlapped substantially between ROIs, but they were not identical (Figure 2C). Area and diameter were right-skewed. Circularity was concentrated near 1, with a tail of less circular profiles. Eccentricity spanned nearly the full 0–1 range. Hematoxylin optical density and Haralick entropy also showed continuous rather than discrete variation. These measurements describe heterogeneity of two-dimensional nuclear profiles. They do not by themselves identify cell types.

### 3.3 Unsupervised clustering and spatial distribution

Feature set C retained 7 principal components, explaining 92.3% of variance (PC1 38.6%, PC2 19.7%, PC3 13.9%; Figure 3A). Leiden clustering produced 7 groups containing 5,064, 5,031, 4,159, 3,376, 1,537, 1,355, and 1,091 nuclei (23.4%, 23.3%, 19.2%, 15.6%, 7.1%, 6.3%, and 5.0%). The PCA-space silhouette score was 0.086, indicating weak separation. UMAP showed overlapping neighborhoods rather than isolated islands (Figure 3B). Feature-set A produced 14 clusters and feature-set B produced 6 clusters; ARI between feature-set partitions was low (A versus C, 0.128; B versus C, 0.224).

Cluster medians distinguished descriptive morphological groups (Figure 3C). Cluster 0 contained relatively small, dark profiles (median diameter 3.97 µm; hematoxylin OD 0.071; contrast 13.06). Cluster 1 contained more elongated profiles (median eccentricity 0.843; aspect ratio 1.86; circularity 0.823) and was more common in ROI 1 (28.8% versus 18.0%). Cluster 2 had lower contrast (6.41). Cluster 4 contained larger, paler profiles (median diameter 5.18 µm; hematoxylin OD 0.026; contrast 2.66). Cluster 5 contained small, dark, relatively circular profiles and was more common in ROI 2 (8.6% versus 3.8%). Cluster 6 contained larger profiles (median diameter 5.25 µm). Spatial maps showed mixed local neighborhoods rather than exclusive regional occupancy (Figure 4A, B). These labels remain descriptive.

### 3.4 Clustering stability

The previously cited mean pairwise ARI of approximately 0.431 belongs to feature-set C Leiden clustering on the fixed 15-nearest-neighbor graph. Across the 45 seed pairs, mean ARI was 0.431, median ARI 0.426, minimum 0.289, and maximum 0.565 (Figure 4C). An earlier three-seed calculation on the same baseline graph gave a mean ARI of 0.459; that value is not the ten-seed result. Graph reconstruction was exact, so the observed variability arose from Leiden initialization rather than from rebuilding the neighborhood graph.

Neighborhood-stability medians were high within the baseline partition (0.867–0.963; Figure 4D), but cluster matching across seeds was uneven. Clusters 1–4 retained the direction of the ROI composition difference in every adequately matched seed. Cluster 0 changed direction across seeds. Clusters 5 and 6 matched adequately in only 2 of 9 and 1 of 9 comparison seeds. Limited clustering stability is therefore an important result: some composition findings are more reproducible than the identities of the smaller clusters.

### 3.5 Effects of segmentation strategy

Across the six fields, segmentation input A detected 4,495 objects, B 5,211, C 6,182, and D 5,367 (Table 2). Pooled median equivalent diameters were 4.05, 4.08, 5.55, and 4.24 µm. Input C therefore produced both more objects and larger masks. At IoU ≥ 0.50, the fraction of A objects matched to C ranged from 22.9% in F4 to 80.2% in F6. Match rates were much higher at IoU ≥ 0.30, indicating that many A–C pairs overlapped but did not share a tight boundary.

In F1, A detected 1,269 objects and C detected 1,727; the A match rate at IoU 0.50 was 36.7%, and the median paired C − A diameter difference was 1.38 µm. In F5, counts were 1,072 versus 1,433, with a 48.2% match rate and a 1.42 µm paired diameter increase. In F6, counts were closer (258 versus 322), the match rate was 80.2%, and the paired diameter increase was 0.76 µm. In F3, A detected only 83 objects, whereas C detected 414. Additional C pixels, relative to shared pixels, had lower hematoxylin optical density in 99.3% of matched A–C objects and higher eosin optical density in 95.8%. Visual review showed that C often extended beyond dark nuclear interiors into surrounding cytoplasm or extracellular space (Figure 5). Input C is therefore an expanded segmentation input, not validated whole-cell segmentation. RGB input A was retained as the reference nuclear method because its masks more closely followed dark nuclear profiles and did not show the same systematic expansion.

### 3.6 Erythrocyte-like detections and stain separation

In F3, the heuristic flag identified 0 of 83 A objects, 269 of 359 B objects (74.9%), 306 of 414 C objects (73.9%), and 277 of 367 D objects (75.5%). Residual erythrocyte-like structures remained visible in the estimated hematoxylin channel (Figure 6A). Input D contained no eosin channel, so eosin contrast cannot explain every residual detection. The exact cause of the residual signal was not established. Because the flag itself uses RGB color, subsequent stain-intensity comparisons of flagged objects are not independent of the detection rule. No objects were removed on the basis of these flags.

### 3.7 Exploratory manual annotation findings

The current annotation table contains 21 unique objects, all from ROI 1 and review pass 1 (Table 3). Primary labels were elongated or spindle-shaped (7), uncertain or ambiguous (7), small round dark (5), and large round or oval (2). No object was labeled as an artifact or segmentation failure. Segmentation QC was acceptable for 16 objects, uncertain for 4, and partial or undersized for 1. Five of the seven ambiguous annotations had acceptable segmentation QC, indicating that morphological uncertainty was not explained solely by mask failure.

Identical recorded shape, size, and staining combinations sometimes received different primary labels. ROI_1_510 and ROI_1_8283 were both recorded as oval, medium, and intermediate, but were labeled large round or oval and small round dark. ROI_1_977 and ROI_1_8630 were both recorded as round, medium, and intermediate, but were labeled small round dark and uncertain or ambiguous. The combined categories therefore did not map uniquely onto the independent attributes. The sample is too small to estimate class prevalence, classification performance, or annotation reproducibility.

## 4. Discussion

The two ROIs had similar nuclear density and median size, yet they differed in elongation, texture, and cluster composition. Feature-set C recovered descriptive groups of small dark profiles, elongated profiles, and larger paler profiles. Those groups are useful for exploring heterogeneity. They are not validated cell types, and the low silhouette score shows that the feature space is continuous.

Segmentation strategy changed the objects being measured. RGB input A produced nuclear-scale masks. Input C expanded many masks and increased detections, especially in dense or erythrocyte-rich fields. Extra C pixels tended to have lower hematoxylin and higher eosin signal, consistent with inclusion of non-nuclear tissue. Because later clustering used the RGB masks, those clustering results should be interpreted as properties of the reference nuclear profiles, not of expanded C objects.

Stain deconvolution made hematoxylin and eosin estimates available, but separation was imperfect. Erythrocyte-like structures remained visible in the hematoxylin display, and color-based flags cannot serve as independent validation. Combined morphology labels were also unstable relative to independent shape, size, and staining attributes. Future annotation may be more reliable if those attributes remain separate.

H&E morphology could later be compared with spatial proteomics at a regional scale. Adjacent sections may not contain the same individual cells, so one-to-one nuclear matching should not be assumed. The present study remains exploratory. It does not establish diagnostic or clinical utility.

## 5. Limitations

This is a single-slide study with two selected ROIs, so ROI selection bias is possible. No independent pathology ground truth is available. Measurements describe two-dimensional nuclear profiles in tissue sections. Segmentation boundaries remain uncertain, and stain separation is imperfect. Clustering is sensitive to random initialization, and some clusters rematch poorly across seeds. The annotation pilot is small, limited to ROI 1, and based on a single reviewer with AI-assisted calibration. No supervised classifier was trained or independently validated. Nuclei from one slide are not independent biological replicates.

## 6. Future Directions

Further work should expand manual annotation, keep shape, size, and staining labels independent, and train a Random Forest only after spatially separated training and evaluation sets are available. Simple feature-based baselines should be compared with any classifier. Additional tissue samples are needed before biological generalization. H&E-derived nuclear morphology can later be compared with CellDIVE spatial proteomics at a regional scale, recognizing that adjacent sections may not contain identical cells.

## 7. Conclusion

A reproducible H&E workflow segmented 21,679 nuclear profiles in two bladder ROIs and quantified morphology, staining, and texture in 21,613 eligible nuclei. The measurements revealed continuous nuclear heterogeneity and seven exploratory Leiden groups, but mean clustering agreement across seeds was only moderate (ARI 0.431). Alternative segmentation inputs changed object counts and mask size, and erythrocyte-like detections remained a confounder after stain separation. Quantitative nuclear morphology is a useful framework for exploring tissue heterogeneity, while segmentation quality and clustering reproducibility constrain biological interpretation.

## 8. References

1. Bera, K., Schalper, K. A., Rimm, D. L., Velcheti, V. & Madabhushi, A. Artificial intelligence in digital pathology — new tools for diagnosis and precision oncology. *Nature Reviews Clinical Oncology* 16, 703–715 (2019). https://doi.org/10.1038/s41571-019-0252-y
2. Ruifrok, A. C. & Johnston, D. A. Quantification of histochemical staining by color deconvolution. *Analytical and Quantitative Cytology and Histology* 23, 291–299 (2001).
3. Haralick, R. M., Shanmugam, K. & Dinstein, I. Textural features for image classification. *IEEE Transactions on Systems, Man, and Cybernetics* SMC-3, 610–621 (1973). https://doi.org/10.1109/TSMC.1973.4309314
4. Jolliffe, I. T. *Principal Component Analysis*, 2nd edition. Springer (2002). https://doi.org/10.1007/b98835
5. McInnes, L., Healy, J. & Melville, J. UMAP: Uniform Manifold Approximation and Projection for Dimension Reduction. arXiv:1802.03426 (2018). https://doi.org/10.48550/arXiv.1802.03426
6. Traag, V. A., Waltman, L. & van Eck, N. J. From Louvain to Leiden: guaranteeing well-connected communities. *Scientific Reports* 9, 5233 (2019). https://doi.org/10.1038/s41598-019-41695-z
7. Hubert, L. & Arabie, P. Comparing partitions. *Journal of Classification* 2, 193–218 (1985). https://doi.org/10.1007/BF01908075
8. Jaccard, P. The distribution of the flora in the alpine zone. *New Phytologist* 11, 37–50 (1912). https://doi.org/10.1111/j.1469-8137.1912.tb05611.x
9. Rousseeuw, P. J. Silhouettes: a graphical aid to the interpretation and validation of cluster analysis. *Journal of Computational and Applied Mathematics* 20, 53–65 (1987). https://doi.org/10.1016/0377-0427(87)90125-7
10. napari contributors. napari: a multi-dimensional image viewer for Python. Zenodo. https://doi.org/10.5281/zenodo.3555620
11. napari stable documentation. https://napari.org/stable/
12. scikit-image `regionprops` documentation. https://scikit-image.org/docs/stable/api/skimage.measure.html
13. Coelho, L. P. Mahotas: Open source software for scriptable computer vision. *Journal of Open Research Software* 1, e3 (2013). https://doi.org/10.5334/jors.ac
14. van der Walt, S. et al. scikit-image: image processing in Python. *PeerJ* 2, e453 (2014). https://doi.org/10.7717/peerj.453
15. Stringer, C., Wang, T., Michaelos, M. & Pachitariu, M. Cellpose: a generalist algorithm for cellular segmentation. *Nature Methods* 18, 100–106 (2021). https://doi.org/10.1038/s41592-020-01018-x
16. Pachitariu, M., Rariden, M. & Stringer, C. Cellpose-SAM: superhuman generalization for cellular segmentation. *bioRxiv* (2025). https://doi.org/10.1101/2025.04.28.651001

Software used for the saved analysis included Cellpose 4.0.8, NumPy 2.2.6, pandas 2.3.3, scikit-learn 1.7.2, scikit-image 0.25.2, UMAP 0.6.1, leidenalg 0.12.0, igraph 1.0.0, and Mahotas 1.4.18.

## Figures and tables

Figure 1. Tissue overview. (A) Whole-slide H&E thumbnail with ROI 1 and ROI 2 locations and a 5 mm scale bar. (B) Native 40× ROI crops showing the six comparison fields.

Figure 2. Baseline nuclear segmentation and feature distributions.

Figure 3. Clustering feature set C: PCA variance, UMAP, and cluster heatmap.

Figure 4. Spatial distribution and clustering stability for feature set C.

Figure 5. Segmentation inputs A and C in representative fields.

Figure 6. Erythrocyte-rich field F3 and diameter distributions for segmentation inputs A–D.

Table 1. Dataset and nuclear segmentation summary by ROI.

Table 2. Segmentation-input comparison across the six Notebook 12 fields.

Table 3. Exploratory manual annotation results.
"""


def write_verification() -> None:
    text = """# Result verification notes

Internal review file. Not part of the submitted thesis.

Clustering feature sets A/B/C are distinct from Notebook 12 segmentation inputs A/B/C/D.

| Claim | Value | Source | Experiment / stage |
|---|---|---|---|
| WSI dimensions | 113415 × 87668 px | OpenSlide read of the local slide; also Notebook 12 | primary slide |
| Native MPP | 0.263012 µm/pixel | roi metadata; Notebook 12 | native 40× |
| ROI size | 4096 × 4096 px; ~1077 µm | spatial_validation.json; Notebook 12 | ROI 1 and ROI 2 |
| Detected objects | ROI 1 11487; ROI 2 11988 | results/segmentation/segmentation_manifest.json | baseline RGB Cellpose-SAM |
| Retained nuclei | ROI 1 10606; ROI 2 11073; total 21679 | results/features/segmentation_qc_summary.csv | after tissue/area filtering |
| Eligible clustered nuclei | ROI 1 10573; ROI 2 11040; total 21613 | results/clustering/eligible_with_clusters.csv; clustering_results.json | exclude boundary and invalid Haralick |
| Tissue area / density | ROI 1 0.893 mm², 11879 nuclei/mm²; ROI 2 0.927 mm², 11948 nuclei/mm² | segmentation_qc_summary.csv | retained nuclei |
| Median diameter, eligible | ROI 1 4.187 µm; ROI 2 4.197 µm; pooled 4.197 µm | eligible_with_clusters.csv; roi_feature_comparison.csv | baseline RGB masks |
| Median area, eligible | ROI 1 13.766 µm²; ROI 2 13.835 µm²; pooled 13.835 µm² | same | baseline RGB masks |
| Median eccentricity | ROI 1 0.703; ROI 2 0.653 | roi_feature_comparison.csv | eligible nuclei |
| Median contrast | ROI 1 10.682; ROI 2 8.830; crude relative difference 21.0% | roi_feature_comparison.csv; stability_validation_summary.json | shared quantization |
| Weighted contrast difference | 22.3% | stability_validation_summary.json | area-by-hematoxylin strata |
| Feature-set C PCA | 7 PCs; 92.3% variance; PC1 38.6% | clustering_results.json; separation_summary.json | clustering feature set C |
| Feature-set C clusters | 7 clusters; sizes 5064, 5031, 4159, 3376, 1537, 1355, 1091 | clustering_results.json; cluster_summary_C.csv | Leiden resolution 0.50, seed 42 |
| Feature-set C silhouette | 0.086 | clustering_results.json | PCA space |
| Ten-seed mean pairwise ARI | 0.431254 | stability_validation_summary.json; resolution_sweep_metrics.csv resolution 0.50 | feature-set C, fixed graph, seeds 42, 7, 99, 1, 2, 3, 11, 13, 17, 19 |
| Earlier three-seed ARI | 0.458918 | clustering_results.json stability_mean_ari | feature-set C, seeds 42, 7, 99; not the ten-seed result |
| Cluster 1 ROI composition | ROI 1 28.8%; ROI 2 18.0%; difference 10.7 percentage points | experiment_C_roi_composition.csv | baseline seed 42 |
| Neighborhood stability medians | 0.911, 0.874, 0.867, 0.933, 0.956, 0.963, 0.889 | cluster_neighborhood_stability.csv | feature-set C |
| Clusters 5 and 6 rematch | 2/9 and 1/9 adequately matched | composition_robustness_summary.csv | Jaccard ≥ 0.25 |
| Six-field object counts | A 4495; B 5211; C 6182; D 5367 | four_experiment_summary.csv | Notebook 12 segmentation inputs |
| Six-field pooled median diameter | A 4.048 µm; B 4.080 µm; C 5.552 µm; D 4.239 µm | four_experiment_summary.csv | pooled objects, not median of field medians |
| Median of field-median diameters | A 4.266 µm; B 4.176 µm; C 5.619 µm | experiment_summary.csv | different summary statistic; not used as the pooled median |
| F1 A/C counts and IoU 0.50 match | 1269 / 1727; 36.7% | field_level_A_vs_C_summary.csv | segmentation A vs C |
| F5 A/C counts and IoU 0.50 match | 1072 / 1433; 48.2% | same | segmentation A vs C |
| F6 A/C counts and IoU 0.50 match | 258 / 322; 80.2% | same | segmentation A vs C |
| F3 A/C counts | 83 / 414 | same | erythrocyte-rich field |
| F3 RBC-like flags | A 83/0; B 359/269; C 414/306; D 367/277 | f3_rbc_like_summary.csv | RGB heuristic |
| Additional C pixels vs shared | 99.3% lower hematoxylin; 95.8% higher eosin | additional_pixel_stain_summary.csv | A vs C matched objects |
| Annotations | 21 unique ROI 1 pass-1 objects | annotations_current.csv | morphology_qc_v1 |
| Morphology counts | small_round_dark 5; large_round_or_oval 2; elongated_or_spindle 7; uncertain_or_ambiguous 7; artifact 0 | annotations_current.csv | current pilot |
| QC counts | acceptable 16; uncertain 4; partial_or_undersized 1 | annotations_current.csv | current pilot |
| Ambiguous with acceptable QC | 5 of 7 | annotations_current.csv | ROI_1_8630, 5569, 9744, 144, 307 |
| Conflicting combined labels | oval/medium/intermediate: ROI_1_510 large_round_or_oval vs ROI_1_8283 small_round_dark; round/medium/intermediate: ROI_1_977 small_round_dark vs ROI_1_8630 uncertain_or_ambiguous | annotations_current.csv | current pilot |

## Unresolved or stage-specific notes

- `clustering_results.json` reports feature-set C `stability_mean_ari` 0.459 from the earlier three-seed calculation. The later ten-seed fixed-graph analysis reports 0.431. The thesis uses 0.431 and identifies the experiment.
- `experiment_summary.csv` stores the median of field-median diameters. `four_experiment_summary.csv` stores pooled object medians. The thesis uses the pooled values and reports field-level medians separately.
- README and older outline text still describe annotation and Random Forest as planned. The current annotation file contains 21 records. No classifier was trained.
- Slide metadata notes contain diagnostic language. Diagnosis was not independently confirmed, so the thesis uses visual descriptions only.
- The local sharing note states that H&E images are not to be shared, redistributed, or uploaded. The thesis is a local document and includes derived figures. GitHub upload of those figures needs personal confirmation.
"""
    VERIFY_PATH.write_text(text)


def build_docx(figures: dict[str, Path]) -> None:
    doc = Document()
    configure_document(doc)

    add_paragraph(
        doc,
        "Computational Analysis of Nuclear Morphological Heterogeneity in Bladder Tissue Using H&E Histopathology Images",
        size=16, bold=True, align="center", first_line=False, space_after=6,
    )
    add_paragraph(doc, "Steve Han", size=12, align="center", first_line=False, space_after=0)
    add_paragraph(doc, "OmicsLogic Computational Pathology Workshop", size=11, italic=True, align="center", first_line=False, space_after=0)
    add_paragraph(doc, "December 2026", size=11, align="center", first_line=False, space_after=0)
    add_paragraph(doc, "https://github.com/stevehanstudio/bladder-he-mini-thesis", size=10, align="center", first_line=False, space_after=10)

    add_heading_styled(doc, "Abstract")
    add_paragraph(doc, ABSTRACT, align="justify")
    add_paragraph(
        doc,
        "Keywords: Computational pathology, hematoxylin and eosin, nuclear morphology, Cellpose-SAM, Haralick texture, Leiden clustering, bladder tissue.",
        italic=True, first_line=False,
    )

    add_heading_styled(doc, "1. Introduction")
    add_paragraph(doc, "Hematoxylin and eosin (H&E) staining is the routine method used to visualize nuclear and cytoplasmic organization in tissue sections. Hematoxylin binds basophilic nuclear material and appears blue-purple, whereas eosin stains eosinophilic cytoplasm and extracellular matrix pink. Computational pathology converts these images into quantitative measurements that can be compared across regions, samples, and later molecular assays [1].", align="justify")
    add_paragraph(doc, "Nuclear size, shape, staining intensity, and chromatin texture are among the most accessible H&E descriptors. Area, equivalent diameter, eccentricity, and circularity summarize two-dimensional nuclear profiles. Optical-density estimates after color deconvolution provide stain-specific intensity measurements [2]. Haralick features computed from gray-level co-occurrence matrices describe local staining variation inside each mask [3]. These measurements are only as reliable as the nuclear boundaries from which they are calculated. Segmentation errors change object counts, size distributions, and downstream clusters.", align="justify")
    add_paragraph(doc, "Unsupervised clustering can reveal morphological structure without predefined cell-type labels. Principal component analysis (PCA) reduces correlated features [4], Uniform Manifold Approximation and Projection (UMAP) provides a two-dimensional display [5], and Leiden community detection partitions a neighborhood graph [6]. Cluster labels are exploratory groups. They are not validated biological cell types, and they can change when the random seed, graph, or feature set changes.", align="justify")
    add_paragraph(doc, "This project follows the OmicsLogic Computational Pathology Workshop sequence of image selection, nuclear segmentation, feature extraction, exploratory clustering, and quality control. A later comparison with spatial proteomics is scientifically attractive, but adjacent sections may not contain identical individual cells. The present analysis is restricted to H&E morphology.", align="justify")
    add_paragraph(doc, "Research question. To what extent can nuclear morphology, staining intensity, and texture features extracted from H&E-stained bladder tissue characterize nuclear heterogeneity, and how sensitive are the resulting interpretations to segmentation strategy and unsupervised clustering stability?", align="justify")
    add_paragraph(doc, "Objectives. (1) Document a reproducible workflow for nuclear segmentation and quantitative feature extraction. (2) Characterize nuclear heterogeneity using morphological, intensity, and texture features. (3) Explore morphological patterns with dimensionality reduction and unsupervised clustering. (4) Evaluate clustering reproducibility. (5) Investigate how alternative segmentation inputs affect nuclear boundaries, object detection, and interpretation. A secondary objective was to test the feasibility of a manual morphology annotation framework for future supervised classification.", align="justify")

    add_heading_styled(doc, "2. Materials and Methods")
    add_heading_styled(doc, "2.1 Dataset and region selection", level=2)
    add_paragraph(doc, "The primary dataset is one bladder H&E whole-slide image (Figure 1A). Diagnosis, grade, histological subtype, and tissue-compartment identities have not been independently confirmed and are not inferred here. The slide measures 113,415 × 87,668 pixels at native 40× magnification and 0.263012 µm/pixel, corresponding to approximately 29.83 × 23.06 mm. Two regions of interest (ROIs) were cropped at level 0. Each ROI is 4,096 × 4,096 pixels, or approximately 1,077 × 1,077 µm (about 1.16 mm²).", align="justify")
    add_paragraph(doc, "ROI 1 and ROI 2 were selected as spatially separate fields with visually distinct nuclear packing. ROI 1 contains vessels, densely packed small dark nuclear profiles, and larger surrounding nuclei. ROI 2 contains clustered small dark nuclei, mixed stroma, and a dark linear region that may represent a tissue fold. These notes are visual descriptions. No reviewed fold mask was available, and dark regions were not automatically classified as folds. The study is an exploratory analysis of two selected regions from a single slide. Historical 20× workshop exports were not used for the final measurements.", align="justify")

    add_heading_styled(doc, "2.2 Image preprocessing and stain separation", level=2)
    add_paragraph(doc, "Native 40× RGB crops were loaded without further downsampling. Color deconvolution used the Ruifrok–Johnston H&E vectors as implemented in skimage.color.rgb2hed [2, 14]. The first optical-density channel is the hematoxylin estimate, the second is the eosin estimate, and the third is a residual channel. Estimated hematoxylin optical density is an image-derived stain estimate. It is not equivalent to a DNA-specific fluorescence measurement. For display and for some segmentation inputs, stain channels were percentile-scaled between the 1st and 99th percentiles.", align="justify")

    add_heading_styled(doc, "2.3 Nuclear segmentation", level=2)
    add_paragraph(doc, "Baseline nuclear segmentation used Cellpose-SAM (CellposeModel, Cellpose 4.0.8) on the original RGB images [15, 16]. Inference used diameter 50, normalize=True, flow_threshold=0.4, cellprob_threshold=0.0, and min_size=15. Diameter is an inference rescaling parameter, not a measured nuclear diameter. An earlier resolution and diameter benchmark compared 20× and 40× inputs and found that native 40× did not increase median nuclear diameter, but produced more plausible circularity and smoother contours. That benchmark is distinct from the later nuclear-versus-expanded segmentation investigation in Section 2.7.", align="justify")
    add_paragraph(doc, "Detected masks were filtered by tissue membership of the centroid, a minimum area of 100 pixels, and a maximum area of 1% of the ROI. Objects whose centroids fell outside tissue were removed as background. Pixel measurements were converted to physical units with 0.263012 µm/pixel. Equivalent diameter was computed as d = 2√(A/π). To avoid ambiguity, clustering feature sets and segmentation inputs are named separately. Clustering feature sets A, B, and C are defined in Section 2.5. Segmentation inputs A–D are defined in Section 2.7.", align="justify")
    add_figure(doc, figures["fig1"], "Figure 1. Tissue overview. (A) Whole-slide H&E thumbnail with ROI 1 and ROI 2 locations and a 5 mm scale bar. (B) Native 40× ROI crops showing the six 1,024 × 1,024 pixel comparison fields used in the later segmentation investigation. Descriptive field names are visual labels and are not confirmed tissue diagnoses.")

    add_heading_styled(doc, "2.4 Quantitative feature extraction", level=2)
    add_paragraph(doc, "Morphology features included area, Crofton perimeter, equivalent diameter, major and minor axis lengths, aspect ratio, eccentricity, solidity, extent, and circularity [12, 14]. Intensity features included RGB channel statistics, grayscale mean and standard deviation, and hematoxylin and eosin optical-density mean and standard deviation. Thirteen Haralick features were computed with Mahotas from the hematoxylin optical-density channel after shared 32-level quantization [3, 13]. Shared limits were estimated from equal samples of nuclear pixels in both ROIs (1st–99th percentiles; seed 42). Texture was marked invalid when fewer than 16 co-occurrence pairs were available. Clustering used five Haralick features: contrast, correlation, entropy, angular second moment, and inverse difference moment.", align="justify")

    add_heading_styled(doc, "2.5 Dimensionality reduction and clustering", level=2)
    add_paragraph(doc, "Nuclei touching the ROI boundary or lacking valid Haralick measurements were excluded from clustering. Three feature sets were evaluated. Feature set A used six morphology measurements. Feature set B added stain and grayscale intensity. Feature set C added the five Haralick features and is the baseline clustering analysis. Area, aspect ratio, and Haralick contrast were log1p-transformed. Features were standardized, and PCA retained the smallest number of components explaining at least 90% of variance [4]. An unweighted undirected 15-nearest-neighbor graph was built in PCA space with Euclidean distance. Leiden clustering used resolution 0.50 and seed 42 [6]. UMAP was computed from the same PCA embedding for visualization only (n_neighbors=15, min_dist=0.3, seed 42) [5]. UMAP coordinates were not used to construct the Leiden graph.", align="justify")

    add_heading_styled(doc, "2.6 Clustering stability", level=2)
    add_paragraph(doc, "Stability of feature-set C was assessed by repeating Leiden clustering on a verified fixed neighborhood graph with seeds 42, 7, 99, 1, 2, 3, 11, 13, 17, and 19. Pairwise agreement was summarized with the adjusted Rand index (ARI) [7]. Graph reconstruction reproduced the saved checksum. Cluster-level neighborhood stability was defined as the fraction of a nucleus’s 15 PCA neighbors that retained the same baseline cluster label across seeds. Composition robustness compared ROI 1 minus ROI 2 cluster percentages after matching clusters across seeds by Jaccard similarity of at least 0.25 [8]. Reproducible graph construction does not guarantee reproducible community assignments.", align="justify")

    add_heading_styled(doc, "2.7 Alternative segmentation investigation", level=2)
    add_paragraph(doc, "Six 1,024 × 1,024 pixel fields (about 269 × 269 µm) were cropped from the two ROIs (Figure 1B): F1 densely packed dark nuclear profiles, F2 a vascular field, F3 an erythrocyte-rich field, F4 a suspected tissue-fold field, F5 mixed nuclear morphology, and F6 more sparsely distributed nuclear profiles. Four Cellpose-SAM inputs were compared, all with diameter 50: segmentation input A, original RGB H&E; input B, [H, H, H]; input C, [H, E, 0]; and input D, [H, 0, 0]. Hematoxylin and eosin channels were percentile-scaled before stacking.", align="justify")
    add_paragraph(doc, "Objects were matched one-to-one by the Hungarian algorithm on intersection over union (IoU). Match rates were reported at IoU thresholds 0.30, 0.50, and 0.70. Additional comparisons included equivalent diameter, unmatched objects, containment, and pixels present in C but not in A. Potential erythrocyte-like detections were flagged when mean RGB values satisfied red > 140, red > green + 15, red > blue + 15, and blue > 80. These flags are heuristic. They are not measured false-positive rates, and no objects were removed on this basis. Visual review used Napari overlays of the saved masks [10, 11].", align="justify")

    add_heading_styled(doc, "2.8 Manual annotation pilot", level=2)
    add_paragraph(doc, "A blinded Napari interface recorded morphology_qc_v1 labels while concealing clustering and feature overlays. The planned pilot was a spatially distributed random sample of 100 nuclei from development blocks. The current annotation file contains 21 unique ROI 1 objects, all from review pass 1. Primary categories were small round dark nucleus, large round or oval nucleus, elongated or spindle-shaped nucleus, uncertain or ambiguous morphology, and artifact or segmentation failure. Independent shape, size, staining, confidence, and segmentation QC attributes were also recorded. The pilot involved a single reviewer with AI-assisted discussion and calibration. These annotations are not independent expert pathology ground truth. No supervised classifier was trained.", align="justify")

    add_heading_styled(doc, "3. Results")
    add_heading_styled(doc, "3.1 Nuclear segmentation and feature extraction", level=2)
    add_paragraph(doc, "Cellpose-SAM detected 11,487 objects in ROI 1 and 11,988 objects in ROI 2. After filtering, 10,606 and 11,073 nuclear profiles were retained (Table 1). Tissue area was 0.893 mm² in ROI 1 and 0.927 mm² in ROI 2, giving densities of 11,879 and 11,948 retained nuclei/mm². Thirty-three retained nuclei touched the ROI boundary in each region. After excluding boundary-touching nuclei and invalid Haralick measurements, 10,573 ROI 1 nuclei and 11,040 ROI 2 nuclei remained eligible for clustering (n = 21,613).", align="justify")
    add_paragraph(doc, "Among eligible nuclei, median equivalent diameter was 4.19 µm in ROI 1 and 4.20 µm in ROI 2 (pooled 4.20 µm). Median area was 13.77 µm² and 13.84 µm². ROI 1 nuclei were slightly more elongated (median eccentricity 0.703 versus 0.653) and slightly less circular (0.932 versus 0.948). Median hematoxylin optical density was similar (0.056 versus 0.058). Median Haralick contrast was 10.68 in ROI 1 and 8.83 in ROI 2, a 21.0% higher ROI 1 median. After weighting by pooled area-by-hematoxylin strata, the relative contrast difference remained 22.3%. Median entropy differed by only 2.8%.", align="justify")
    add_figure(doc, figures["fig2"], "Figure 2. Baseline nuclear segmentation and feature distributions. (A) ROI 1 RGB Cellpose-SAM boundaries at native 40× with a 100 µm scale bar. (B) ROI 2 H&E field with an approximately 200 µm scale bar from the saved export. (C) Distributions of area, equivalent diameter, circularity, eccentricity, hematoxylin optical density, and Haralick entropy for retained nuclei in ROI 1 and ROI 2.")
    add_table(
        doc,
        ["Measure", "ROI 1", "ROI 2"],
        [
            ["Detected objects", "11,487", "11,988"],
            ["Retained nuclear profiles", "10,606", "11,073"],
            ["Eligible clustered nuclei", "10,573", "11,040"],
            ["Tissue area (mm²)", "0.893", "0.927"],
            ["Retained nuclei/mm²", "11,879", "11,948"],
            ["Median diameter (µm)", "4.19", "4.20"],
            ["Median area (µm²)", "13.77", "13.84"],
            ["Median eccentricity", "0.703", "0.653"],
            ["Median Haralick contrast", "10.68", "8.83"],
        ],
        "Table 1. Dataset and nuclear segmentation summary by ROI. Diameter, area, eccentricity, and contrast are medians of eligible nuclei. Density uses retained nuclei and tissue area.",
    )

    add_heading_styled(doc, "3.2 Nuclear morphological heterogeneity", level=2)
    add_paragraph(doc, "Feature distributions overlapped substantially between ROIs, but they were not identical (Figure 2C). Area and diameter were right-skewed. Circularity was concentrated near 1, with a tail of less circular profiles. Eccentricity spanned nearly the full 0–1 range. Hematoxylin optical density and Haralick entropy also showed continuous rather than discrete variation. These measurements describe heterogeneity of two-dimensional nuclear profiles. They do not by themselves identify cell types.", align="justify")

    add_heading_styled(doc, "3.3 Unsupervised clustering and spatial distribution", level=2)
    add_paragraph(doc, "Feature set C retained 7 principal components, explaining 92.3% of variance (PC1 38.6%, PC2 19.7%, PC3 13.9%; Figure 3A). Leiden clustering produced 7 groups containing 5,064, 5,031, 4,159, 3,376, 1,537, 1,355, and 1,091 nuclei (23.4%, 23.3%, 19.2%, 15.6%, 7.1%, 6.3%, and 5.0%). The PCA-space silhouette score was 0.086, indicating weak separation [9]. UMAP showed overlapping neighborhoods rather than isolated islands (Figure 3B). Feature-set A produced 14 clusters and feature-set B produced 6 clusters; ARI between feature-set partitions was low (A versus C, 0.128; B versus C, 0.224).", align="justify")
    add_paragraph(doc, "Cluster medians distinguished descriptive morphological groups (Figure 3C). Cluster 0 contained relatively small, dark profiles (median diameter 3.97 µm; hematoxylin OD 0.071; contrast 13.06). Cluster 1 contained more elongated profiles (median eccentricity 0.843; aspect ratio 1.86; circularity 0.823) and was more common in ROI 1 (28.8% versus 18.0%). Cluster 2 had lower contrast (6.41). Cluster 4 contained larger, paler profiles (median diameter 5.18 µm; hematoxylin OD 0.026; contrast 2.66). Cluster 5 contained small, dark, relatively circular profiles and was more common in ROI 2 (8.6% versus 3.8%). Cluster 6 contained larger profiles (median diameter 5.25 µm). Spatial maps showed mixed local neighborhoods rather than exclusive regional occupancy (Figure 4A, B). These labels remain descriptive.", align="justify")
    add_figure(doc, figures["fig3"], "Figure 3. Clustering feature set C. (A) Cumulative PCA variance; seven components were retained to exceed 90%. (B) UMAP display colored by Leiden cluster. UMAP was used for visualization only. (C) Cluster median heatmap of morphology, staining, and Haralick features, shown as pooled standardized values.", width_cm=16.2)
    add_figure(doc, figures["fig4"], "Figure 4. Spatial distribution and clustering stability for feature set C. (A, B) Leiden cluster centroids on ROI 1 and ROI 2. (C) Pairwise adjusted Rand index across ten seeds on the fixed neighborhood graph. (D) Neighborhood-stability distributions by baseline cluster.")

    add_heading_styled(doc, "3.4 Clustering stability", level=2)
    add_paragraph(doc, "The previously cited mean pairwise ARI of approximately 0.431 belongs to feature-set C Leiden clustering on the fixed 15-nearest-neighbor graph. Across the 45 seed pairs, mean ARI was 0.431, median ARI 0.426, minimum 0.289, and maximum 0.565 (Figure 4C). An earlier three-seed calculation on the same baseline graph gave a mean ARI of 0.459; that value is not the ten-seed result. Graph reconstruction was exact, so the observed variability arose from Leiden initialization rather than from rebuilding the neighborhood graph.", align="justify")
    add_paragraph(doc, "Neighborhood-stability medians were high within the baseline partition (0.867–0.963; Figure 4D), but cluster matching across seeds was uneven. Clusters 1–4 retained the direction of the ROI composition difference in every adequately matched seed. Cluster 0 changed direction across seeds. Clusters 5 and 6 matched adequately in only 2 of 9 and 1 of 9 comparison seeds. Limited clustering stability is therefore an important result: some composition findings are more reproducible than the identities of the smaller clusters.", align="justify")

    add_heading_styled(doc, "3.5 Effects of segmentation strategy", level=2)
    add_paragraph(doc, "Across the six fields, segmentation input A detected 4,495 objects, B 5,211, C 6,182, and D 5,367 (Table 2). Pooled median equivalent diameters were 4.05, 4.08, 5.55, and 4.24 µm. Input C therefore produced both more objects and larger masks. At IoU ≥ 0.50, the fraction of A objects matched to C ranged from 22.9% in F4 to 80.2% in F6. Match rates were much higher at IoU ≥ 0.30, indicating that many A–C pairs overlapped but did not share a tight boundary.", align="justify")
    add_paragraph(doc, "In F1, A detected 1,269 objects and C detected 1,727; the A match rate at IoU 0.50 was 36.7%, and the median paired C − A diameter difference was 1.38 µm. In F5, counts were 1,072 versus 1,433, with a 48.2% match rate and a 1.42 µm paired diameter increase. In F6, counts were closer (258 versus 322), the match rate was 80.2%, and the paired diameter increase was 0.76 µm. In F3, A detected only 83 objects, whereas C detected 414. Additional C pixels, relative to shared pixels, had lower hematoxylin optical density in 99.3% of matched A–C objects and higher eosin optical density in 95.8%. Visual review showed that C often extended beyond dark nuclear interiors into surrounding cytoplasm or extracellular space (Figure 5). Input C is therefore an expanded segmentation input, not validated whole-cell segmentation. RGB input A was retained as the reference nuclear method because its masks more closely followed dark nuclear profiles and did not show the same systematic expansion.", align="justify")
    add_table(
        doc,
        ["Input", "Objects", "Pooled median diameter (µm)", "Pooled median area (µm²)"],
        [
            ["A RGB", "4,495", "4.05", "12.87"],
            ["B [H, H, H]", "5,211", "4.08", "13.07"],
            ["C [H, E, 0]", "6,182", "5.55", "24.21"],
            ["D [H, 0, 0]", "5,367", "4.24", "14.11"],
        ],
        "Table 2. Segmentation-input comparison across the six Notebook 12 fields. Values are pooled object counts and pooled medians, not the median of field medians.",
    )
    add_figure(doc, figures["fig5"], "Figure 5. Segmentation inputs A and C in representative fields. (A, C, E) Original RGB fields F1, F5, and F6. (B, D, F) Pixels present in input C and absent from input A. (G) Field-level median diameters and median paired C − A diameter differences. Input C expanded beyond many dark nuclear interiors, especially in F1 and F5.")

    add_heading_styled(doc, "3.6 Erythrocyte-like detections and stain separation", level=2)
    add_paragraph(doc, "In F3, the heuristic flag identified 0 of 83 A objects, 269 of 359 B objects (74.9%), 306 of 414 C objects (73.9%), and 277 of 367 D objects (75.5%). Residual erythrocyte-like structures remained visible in the estimated hematoxylin channel (Figure 6A). Input D contained no eosin channel, so eosin contrast cannot explain every residual detection. The exact cause of the residual signal was not established. Because the flag itself uses RGB color, subsequent stain-intensity comparisons of flagged objects are not independent of the detection rule. No objects were removed on the basis of these flags.", align="justify")
    add_figure(doc, figures["fig6"], "Figure 6. Erythrocyte-rich field F3. (A) Original H&E, estimated hematoxylin and eosin channels, and segmentation overlays for inputs A, C, and D. Residual red-cell-like structures remain visible after stain separation. (B) Equivalent-diameter distributions for segmentation inputs A–D across all six fields.")

    add_heading_styled(doc, "3.7 Exploratory manual annotation findings", level=2)
    add_paragraph(doc, "The current annotation table contains 21 unique objects, all from ROI 1 and review pass 1 (Table 3). Primary labels were elongated or spindle-shaped (7), uncertain or ambiguous (7), small round dark (5), and large round or oval (2). No object was labeled as an artifact or segmentation failure. Segmentation QC was acceptable for 16 objects, uncertain for 4, and partial or undersized for 1. Five of the seven ambiguous annotations had acceptable segmentation QC, indicating that morphological uncertainty was not explained solely by mask failure.", align="justify")
    add_paragraph(doc, "Identical recorded shape, size, and staining combinations sometimes received different primary labels. ROI_1_510 and ROI_1_8283 were both recorded as oval, medium, and intermediate, but were labeled large round or oval and small round dark. ROI_1_977 and ROI_1_8630 were both recorded as round, medium, and intermediate, but were labeled small round dark and uncertain or ambiguous. The combined categories therefore did not map uniquely onto the independent attributes. The sample is too small to estimate class prevalence, classification performance, or annotation reproducibility.", align="justify")
    add_table(
        doc,
        ["Category", "Count"],
        [
            ["Unique annotated objects", "21"],
            ["Small round dark", "5"],
            ["Large round or oval", "2"],
            ["Elongated or spindle-shaped", "7"],
            ["Uncertain or ambiguous", "7"],
            ["Artifact or segmentation failure", "0"],
            ["QC acceptable", "16"],
            ["QC uncertain", "4"],
            ["QC partial or undersized", "1"],
        ],
        "Table 3. Exploratory manual annotation results from the current morphology_qc_v1 file. All 21 objects are from ROI 1 and review pass 1.",
    )

    add_heading_styled(doc, "4. Discussion")
    add_paragraph(doc, "The two ROIs had similar nuclear density and median size, yet they differed in elongation, texture, and cluster composition. Feature-set C recovered descriptive groups of small dark profiles, elongated profiles, and larger paler profiles. Those groups are useful for exploring heterogeneity. They are not validated cell types, and the low silhouette score shows that the feature space is continuous.", align="justify")
    add_paragraph(doc, "Segmentation strategy changed the objects being measured. RGB input A produced nuclear-scale masks. Input C expanded many masks and increased detections, especially in dense or erythrocyte-rich fields. Extra C pixels tended to have lower hematoxylin and higher eosin signal, consistent with inclusion of non-nuclear tissue. Because later clustering used the RGB masks, those clustering results should be interpreted as properties of the reference nuclear profiles, not of expanded C objects.", align="justify")
    add_paragraph(doc, "Stain deconvolution made hematoxylin and eosin estimates available, but separation was imperfect. Erythrocyte-like structures remained visible in the hematoxylin display, and color-based flags cannot serve as independent validation. Combined morphology labels were also unstable relative to independent shape, size, and staining attributes. Future annotation may be more reliable if those attributes remain separate.", align="justify")
    add_paragraph(doc, "H&E morphology could later be compared with spatial proteomics at a regional scale. Adjacent sections may not contain the same individual cells, so one-to-one nuclear matching should not be assumed. The present study remains exploratory. It does not establish diagnostic or clinical utility.", align="justify")

    add_heading_styled(doc, "5. Limitations")
    add_paragraph(doc, "This is a single-slide study with two selected ROIs, so ROI selection bias is possible. No independent pathology ground truth is available. Measurements describe two-dimensional nuclear profiles in tissue sections. Segmentation boundaries remain uncertain, and stain separation is imperfect. Clustering is sensitive to random initialization, and some clusters rematch poorly across seeds. The annotation pilot is small, limited to ROI 1, and based on a single reviewer with AI-assisted calibration. No supervised classifier was trained or independently validated. Nuclei from one slide are not independent biological replicates.", align="justify")

    add_heading_styled(doc, "6. Future Directions")
    add_paragraph(doc, "Further work should expand manual annotation, keep shape, size, and staining labels independent, and train a Random Forest only after spatially separated training and evaluation sets are available. Simple feature-based baselines should be compared with any classifier. Additional tissue samples are needed before biological generalization. H&E-derived nuclear morphology can later be compared with CellDIVE spatial proteomics at a regional scale, recognizing that adjacent sections may not contain identical cells.", align="justify")

    add_heading_styled(doc, "7. Conclusion")
    add_paragraph(doc, "A reproducible H&E workflow segmented 21,679 nuclear profiles in two bladder ROIs and quantified morphology, staining, and texture in 21,613 eligible nuclei. The measurements revealed continuous nuclear heterogeneity and seven exploratory Leiden groups, but mean clustering agreement across seeds was only moderate (ARI 0.431). Alternative segmentation inputs changed object counts and mask size, and erythrocyte-like detections remained a confounder after stain separation. Quantitative nuclear morphology is a useful framework for exploring tissue heterogeneity, while segmentation quality and clustering reproducibility constrain biological interpretation.", align="justify")

    add_heading_styled(doc, "8. References")
    refs = [
        "1. Bera, K., Schalper, K. A., Rimm, D. L., Velcheti, V. & Madabhushi, A. Artificial intelligence in digital pathology — new tools for diagnosis and precision oncology. Nature Reviews Clinical Oncology 16, 703–715 (2019). https://doi.org/10.1038/s41571-019-0252-y",
        "2. Ruifrok, A. C. & Johnston, D. A. Quantification of histochemical staining by color deconvolution. Analytical and Quantitative Cytology and Histology 23, 291–299 (2001).",
        "3. Haralick, R. M., Shanmugam, K. & Dinstein, I. Textural features for image classification. IEEE Transactions on Systems, Man, and Cybernetics SMC-3, 610–621 (1973). https://doi.org/10.1109/TSMC.1973.4309314",
        "4. Jolliffe, I. T. Principal Component Analysis, 2nd edition. Springer (2002). https://doi.org/10.1007/b98835",
        "5. McInnes, L., Healy, J. & Melville, J. UMAP: Uniform Manifold Approximation and Projection for Dimension Reduction. arXiv:1802.03426 (2018). https://doi.org/10.48550/arXiv.1802.03426",
        "6. Traag, V. A., Waltman, L. & van Eck, N. J. From Louvain to Leiden: guaranteeing well-connected communities. Scientific Reports 9, 5233 (2019). https://doi.org/10.1038/s41598-019-41695-z",
        "7. Hubert, L. & Arabie, P. Comparing partitions. Journal of Classification 2, 193–218 (1985). https://doi.org/10.1007/BF01908075",
        "8. Jaccard, P. The distribution of the flora in the alpine zone. New Phytologist 11, 37–50 (1912). https://doi.org/10.1111/j.1469-8137.1912.tb05611.x",
        "9. Rousseeuw, P. J. Silhouettes: a graphical aid to the interpretation and validation of cluster analysis. Journal of Computational and Applied Mathematics 20, 53–65 (1987). https://doi.org/10.1016/0377-0427(87)90125-7",
        "10. napari contributors. napari: a multi-dimensional image viewer for Python. Zenodo. https://doi.org/10.5281/zenodo.3555620",
        "11. napari stable documentation. https://napari.org/stable/",
        "12. scikit-image regionprops documentation. https://scikit-image.org/docs/stable/api/skimage.measure.html",
        "13. Coelho, L. P. Mahotas: Open source software for scriptable computer vision. Journal of Open Research Software 1, e3 (2013). https://doi.org/10.5334/jors.ac",
        "14. van der Walt, S. et al. scikit-image: image processing in Python. PeerJ 2, e453 (2014). https://doi.org/10.7717/peerj.453",
        "15. Stringer, C., Wang, T., Michaelos, M. & Pachitariu, M. Cellpose: a generalist algorithm for cellular segmentation. Nature Methods 18, 100–106 (2021). https://doi.org/10.1038/s41592-020-01018-x",
        "16. Pachitariu, M., Rariden, M. & Stringer, C. Cellpose-SAM: superhuman generalization for cellular segmentation. bioRxiv (2025). https://doi.org/10.1101/2025.04.28.651001",
    ]
    for ref in refs:
        add_paragraph(doc, ref, size=10, first_line=False, space_after=1)
    add_paragraph(doc, "Software used for the saved analysis included Cellpose 4.0.8, NumPy 2.2.6, pandas 2.3.3, scikit-learn 1.7.2, scikit-image 0.25.2, UMAP 0.6.1, leidenalg 0.12.0, igraph 1.0.0, and Mahotas 1.4.18.", size=10, first_line=False, space_before=4)

    doc.save(DOCX_PATH)


def main() -> None:
    SUB.mkdir(parents=True, exist_ok=True)
    figures = assemble_figures()
    MD_PATH.write_text(thesis_markdown())
    write_verification()
    words = len(ABSTRACT.split())
    if not 200 <= words <= 250:
        raise SystemExit(f"Abstract word count {words} is outside 200–250")
    build_docx(figures)
    print(f"Wrote {DOCX_PATH}")
    print(f"Abstract words: {words}")
    for key, path in figures.items():
        print(f"{key}: {path} {Image.open(path).size}")


if __name__ == "__main__":
    main()
