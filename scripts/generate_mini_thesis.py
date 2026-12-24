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
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Mm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
SUB = ROOT / "submission"
FIG_OUT = SUB / "figures"
SAFE_FIG_OUT = SUB / "figures_safe"
DOCX_PATH = SUB / "Steve_Han_Computational_Pathology_Mini_Thesis.docx"
SAFE_DOCX_PATH = SUB / "Steve_Han_Computational_Pathology_Mini_Thesis_submission_safe.docx"
MD_PATH = SUB / "mini_thesis_source.md"
VERIFY_PATH = SUB / "result_verification.md"
IMAGE_USE_NOTE = (
    "The H&E images are confidential unpublished research images from ongoing work in the "
    "Peng He Lab CellDIVE bladder project at UCSF. They are used here only for this workshop "
    "analysis and are not to be shared, redistributed, or uploaded."
)
IMAGE_CAPTION_NOTE = (
    " Confidential unpublished H&E images from the Peng He Lab, UCSF; not for redistribution."
)
GITHUB_URL = "https://github.com/stevehanstudio/bladder-he-mini-thesis"
COLAB_URL = (
    "https://colab.research.google.com/github/stevehanstudio/"
    "bladder-he-mini-thesis/blob/main/submission/"
    "Steve_Han_Computational_Pathology_Mini_Thesis.ipynb"
)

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


FIELD_LEGEND = [
    ("F1", "Dense dark profiles", (0, 170, 200)),
    ("F2", "Vascular field", (30, 90, 200)),
    ("F3", "Erythrocyte-rich field", (180, 40, 40)),
    ("F4", "Suspected fold", (120, 60, 160)),
    ("F5", "Mixed morphology", (20, 140, 70)),
    ("F6", "Sparse profiles", (180, 120, 20)),
]

HEATMAP_FEATURES = [
    ("area_um2", "Nuclear area (µm²)"),
    ("equivalent_diameter_um", "Equivalent diameter (µm)"),
    ("perimeter_um", "Perimeter (µm)"),
    ("circularity", "Circularity"),
    ("eccentricity", "Eccentricity"),
    ("aspect_ratio", "Aspect ratio"),
    ("solidity", "Solidity"),
    ("extent", "Extent"),
    ("hematoxylin_od_mean", "Mean hematoxylin OD"),
    ("hematoxylin_od_std", "Hematoxylin OD SD"),
    ("eosin_od_mean", "Mean eosin OD"),
    ("grayscale_mean", "Mean grayscale intensity"),
    ("grayscale_std", "Grayscale intensity SD"),
    ("haralick_contrast", "Contrast"),
    ("haralick_entropy", "Entropy"),
    ("haralick_correlation", "Correlation"),
    ("haralick_angular_second_moment", "Angular second moment"),
    ("haralick_inverse_difference_moment", "Inverse difference moment"),
]

CLUSTER_SIZES = {0: 5064, 1: 5031, 2: 4159, 3: 3376, 4: 1537, 5: 1355, 6: 1091}


def crop_field_legend(im: Image.Image) -> Image.Image:
    """Remove the original small field-name legend so a larger legend can be drawn."""
    arr = np.asarray(im)
    # The source overview places a two-row legend under the ROI panels.
    cut = int(im.height * 0.86)
    return im.crop((0, 0, im.width, cut))


def draw_field_legend(canvas: Image.Image, y: int) -> None:
    draw = ImageDraw.Draw(canvas)
    draw.text((40, y), "Descriptive field names. Not confirmed diagnoses.", fill=(20, 20, 20), font=font(28, bold=True))
    for i, (field_id, name, color) in enumerate(FIELD_LEGEND):
        col = i % 3
        row = i // 3
        x = 40 + col * 780
        yy = y + 46 + row * 48
        draw.rectangle([x, yy + 6, x + 28, yy + 34], outline=color, width=4)
        draw.text((x + 40, yy), f"{field_id}  {name}", fill=(20, 20, 20), font=font(28))


def render_readable_heatmap(path: Path) -> Path:
    import matplotlib.pyplot as plt

    medians = pd.read_csv(
        ROOT / "figures/06_cluster_interpretation/tables/experiment_C_standardized_medians.csv",
        index_col=0,
    )
    columns = [name for name, _ in HEATMAP_FEATURES]
    data = medians[columns]
    values = data.to_numpy().T
    fig, ax = plt.subplots(figsize=(12.4, 9.6))
    im = ax.imshow(values, aspect="auto", cmap="coolwarm", vmin=-1.5, vmax=1.5)
    total = sum(CLUSTER_SIZES.values())
    xticklabels = [
        f"{cluster}\nn={CLUSTER_SIZES[cluster]}\n{100.0 * CLUSTER_SIZES[cluster] / total:.1f}%"
        for cluster in data.index.astype(int)
    ]
    ax.set_xticks(range(len(data.index)))
    ax.set_xticklabels(xticklabels, fontsize=12)
    ax.set_yticks(range(len(HEATMAP_FEATURES)))
    ax.set_yticklabels([label for _, label in HEATMAP_FEATURES], fontsize=12)
    ax.set_xlabel("Leiden cluster", fontsize=13)
    ax.set_title("Experiment C pooled cluster heatmap", fontsize=15, pad=10)
    ax.axhline(7.5, color="black", lw=1.1)
    ax.axhline(12.5, color="black", lw=1.1)
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            ax.text(j, i, f"{values[i, j]:.2f}", ha="center", va="center", fontsize=10, color="black")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Median standardized value (0 = pooled mean; clipped at ±1.5)", fontsize=11)
    cbar.ax.tick_params(labelsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


def render_readable_ac_summary(path: Path) -> Path:
    import matplotlib.pyplot as plt

    table = pd.read_csv(ROOT / "figures/12_nuclear_vs_whole_cell/visual_review/tables/field_level_A_vs_C_summary.csv")
    labels = table["field_id"].tolist()
    x = np.arange(len(table))
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.8))
    width = 0.36
    axes[0].bar(x - width / 2, table.A_median_diameter_um, width, label="A population median", color="#4c78a8")
    axes[0].bar(x + width / 2, table.C_median_diameter_um, width, label="C population median", color="#e45756")
    axes[0].set_ylabel("Median equivalent diameter (µm)", fontsize=12)
    axes[0].set_title("Population medians", fontsize=13)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=12)
    axes[0].tick_params(axis="y", labelsize=11)
    axes[0].legend(frameon=False, fontsize=11)
    axes[1].bar(x, table.median_paired_diameter_difference_um, color="#72b7b2")
    axes[1].set_ylabel("Median paired C − A diameter (µm)", fontsize=12)
    axes[1].set_title("Matched objects at IoU ≥ 0.50", fontsize=13)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=12)
    axes[1].tick_params(axis="y", labelsize=11)
    fig.suptitle("Experiment A versus C across six comparison fields", fontsize=14)
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


def assemble_figures() -> dict[str, Path]:
    FIG_OUT.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    # Figure 1. Whole-slide overview and ROI/field locations.
    wsi = crop_whitespace(open_rgb(ROOT / "figures/12_nuclear_vs_whole_cell/overview/01_whole_slide_roi_overview.png"))
    fields = crop_field_legend(crop_whitespace(open_rgb(ROOT / "figures/12_nuclear_vs_whole_cell/overview/02_roi_comparison_field_locations.png")))
    canvas = Image.new("RGB", (2400, 2320), "white")
    draw = ImageDraw.Draw(canvas)
    paste_center(canvas, wsi, (40, 46, 2360, 980))
    paste_center(canvas, fields, (20, 1040, 2380, 2140))
    draw_field_legend(canvas, 2160)
    label(draw, (40, 8), "A")
    label(draw, (40, 1002), "B")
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
    heat = open_rgb(render_readable_heatmap(FIG_OUT / "experiment_C_heatmap_readable.png"))
    canvas = Image.new("RGB", (2400, 2480), "white")
    draw = ImageDraw.Draw(canvas)
    paste_center(canvas, pca, (40, 46, 1080, 900))
    paste_center(canvas, umap, (1120, 46, 2360, 900))
    paste_center(canvas, heat, (10, 960, 2390, 2440))
    label(draw, (40, 8), "A")
    label(draw, (1120, 8), "B")
    label(draw, (40, 918), "C")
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
    summary = open_rgb(render_readable_ac_summary(FIG_OUT / "six_field_A_vs_C_readable.png"))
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
    paste_center(canvas, summary, (20, 1560, 2380, 2280))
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


def assemble_safe_figures() -> dict[str, Path]:
    """Assemble quantitative figures that do not contain microscopy images."""
    import matplotlib.pyplot as plt

    SAFE_FIG_OUT.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    hists = open_rgb(ROOT / "figures/04_feature_extraction/full_resolution/feature_histograms.png")
    p = SAFE_FIG_OUT / "safe_figure1_feature_distributions.png"
    hists.save(p, dpi=(300, 300))
    paths["fig1"] = p

    pca = open_rgb(ROOT / "figures/05_umap_leiden_clustering/pca/experiment_C_cumulative_variance.png")
    umap = open_rgb(ROOT / "figures/05_umap_leiden_clustering/umap/experiment_C_umap_leiden.png")
    heat = open_rgb(render_readable_heatmap(SAFE_FIG_OUT / "experiment_C_heatmap_readable.png"))
    canvas = Image.new("RGB", (2400, 2480), "white")
    draw = ImageDraw.Draw(canvas)
    paste_center(canvas, pca, (40, 46, 1080, 900))
    paste_center(canvas, umap, (1120, 46, 2360, 900))
    paste_center(canvas, heat, (10, 960, 2390, 2440))
    label(draw, (40, 8), "A")
    label(draw, (1120, 8), "B")
    label(draw, (40, 918), "C")
    p = SAFE_FIG_OUT / "safe_figure2_clustering.png"
    canvas.save(p, dpi=(300, 300))
    paths["fig2"] = p

    composition = open_rgb(ROOT / "figures/06_cluster_interpretation/composition/experiment_C_grouped_percentages.png")
    ari = open_rgb(ROOT / "figures/07_stability_and_validation/stability/experiment_C_fixed_graph_ari.png")
    stab = open_rgb(ROOT / "figures/07_stability_and_validation/stability/stability_by_cluster.png")
    canvas = Image.new("RGB", (2400, 2140), "white")
    draw = ImageDraw.Draw(canvas)
    paste_center(canvas, composition, (40, 46, 2360, 1040))
    paste_center(canvas, ari, (40, 1150, 1180, 2100))
    paste_center(canvas, stab, (1220, 1150, 2360, 2100))
    label(draw, (40, 8), "A")
    label(draw, (40, 1112), "B")
    label(draw, (1220, 1112), "C")
    p = SAFE_FIG_OUT / "safe_figure3_composition_stability.png"
    canvas.save(p, dpi=(300, 300))
    paths["fig3"] = p

    summary = open_rgb(render_readable_ac_summary(SAFE_FIG_OUT / "six_field_A_vs_C_readable.png"))
    diam = open_rgb(ROOT / "figures/12_nuclear_vs_whole_cell/previews/four_experiment_diameter_distributions.png")
    canvas = Image.new("RGB", (2400, 1800), "white")
    draw = ImageDraw.Draw(canvas)
    paste_center(canvas, summary, (40, 46, 2360, 900))
    paste_center(canvas, diam, (200, 960, 2200, 1740))
    label(draw, (40, 8), "A")
    label(draw, (40, 918), "B")
    p = SAFE_FIG_OUT / "safe_figure4_segmentation_comparison.png"
    canvas.save(p, dpi=(300, 300))
    paths["fig4"] = p

    rbc = pd.read_csv(ROOT / "figures/12_nuclear_vs_whole_cell/visual_review/tables/f3_rbc_like_summary.csv")
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    colors = ["#0072B2", "#E69F00", "#CC79A7", "#009E73"]
    ax.bar(rbc["Experiment"], rbc["Percent RBC-like"], color=colors)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Segmentation input")
    ax.set_ylabel("Heuristic RBC-like flags (%)")
    ax.set_title("F3 erythrocyte-like flags")
    fig.tight_layout()
    p = SAFE_FIG_OUT / "safe_figure5_rbc_flags.png"
    fig.savefig(p, dpi=300)
    plt.close(fig)
    paths["fig5"] = p

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8))
    axes[0].barh(
        ["Small round dark", "Large round or oval", "Elongated or spindle", "Uncertain or ambiguous", "Artifact"],
        [5, 2, 7, 7, 0],
        color="#0072B2",
    )
    axes[0].set_xlabel("Count")
    axes[0].set_title("Primary morphology labels")
    axes[1].bar(["Acceptable", "Uncertain", "Partial"], [16, 4, 1], color="#009E73")
    axes[1].set_ylabel("Count")
    axes[1].set_title("Segmentation QC")
    fig.tight_layout()
    p = SAFE_FIG_OUT / "safe_figure6_annotation_summary.png"
    fig.savefig(p, dpi=300)
    plt.close(fig)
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
    p.paragraph_format.keep_together = False
    p.paragraph_format.keep_with_next = keep_with_next
    if first_line and align == "left" and not bold:
        p.paragraph_format.first_line_indent = Cm(0)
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
    set_run_font(run, size=9.5, italic=True)
    return p


def add_hyperlink(paragraph, text: str, url: str, size: float = 10) -> None:
    r_id = paragraph.part.relate_to(url, RT.HYPERLINK, is_external=True)
    hyperlink = OxmlElement("w:hyperlink")
    hyperlink.set(qn("r:id"), r_id)
    run = OxmlElement("w:r")
    rpr = OxmlElement("w:rPr")
    rfonts = OxmlElement("w:rFonts")
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rfonts.set(qn(attr), BODY_FONT)
    rpr.append(rfonts)
    sz = OxmlElement("w:sz")
    sz.set(qn("w:val"), str(int(size * 2)))
    rpr.append(sz)
    color = OxmlElement("w:color")
    color.set(qn("w:val"), "1F4E79")
    rpr.append(color)
    underline = OxmlElement("w:u")
    underline.set(qn("w:val"), "single")
    rpr.append(underline)
    run.append(rpr)
    text_el = OxmlElement("w:t")
    text_el.text = text
    run.append(text_el)
    hyperlink.append(run)
    paragraph._p.append(hyperlink)


def add_figure(doc, path: Path, caption: str, width_cm: float = 16.6):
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
    doc.add_paragraph().paragraph_format.space_after = Pt(4)
    return table


def add_workflow_table(doc) -> None:
    add_table(
        doc,
        ["Step", "Method", "Key parameters"],
        [
            ["Image selection", "Native 40× ROI crop", "4,096 × 4,096 px; 0.263012 µm/pixel"],
            ["H&E stain separation", "skimage.color.rgb2hed", "H, E, and DAB vectors; only H and E used"],
            ["Cellpose-SAM segmentation", "CellposeModel 4.0.8, RGB", "diameter 50; normalize True; flow 0.4; cellprob 0.0; min_size 15"],
            ["Morphological features", "regionprops; Crofton perimeter", "min area 100 px; tissue-centroid filter"],
            ["Haralick texture", "Mahotas; shared 32-level quantization", "minimum 16 co-occurrence pairs"],
            ["PCA", "StandardScaler + PCA", "log1p area, aspect ratio, contrast; ≥90% variance"],
            ["UMAP", "Visualization only", "n_neighbors 15; min_dist 0.3; seed 42"],
            ["Leiden clustering", "15-NN graph in PCA space", "resolution 0.50; seed 42"],
            ["Clustering stability", "Fixed-graph Leiden", "10 seeds; 45 pairwise ARI comparisons"],
            ["Segmentation QC", "IoU matching; RGB heuristic", "IoU 0.30/0.50/0.70; R>140, R>G+15, R>B+15, B>80"],
        ],
        "Table 1. Computational workflow summary. Clustering feature sets A–C are distinct from segmentation inputs A–D.",
    )


def configure_document(doc: Document) -> None:
    section = doc.sections[0]
    section.page_width = Mm(210)
    section.page_height = Mm(297)
    section.left_margin = Cm(2.0)
    section.right_margin = Cm(2.0)
    section.top_margin = Cm(2.0)
    section.bottom_margin = Cm(2.0)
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

Open computational companion notebook in Google Colab: {COLAB_URL}

GitHub: {GITHUB_URL}

## Abstract

{ABSTRACT}

**Keywords:** Computational pathology, hematoxylin and eosin, nuclear morphology, Cellpose-SAM, Haralick texture, Leiden clustering, bladder tissue.

## 1. Introduction

H&E staining remains the standard method for viewing nuclear and tissue architecture. Computational pathology converts those images into measurements that can be compared across regions [1]. Nuclear size, shape, staining intensity, and chromatin texture are useful H&E descriptors, but they depend on the nuclear boundaries from which they are calculated [2, 3].

The workshop demonstrated Random Forest classification of tumor cells and tumor-infiltrating lymphocytes. The bladder H&E dataset used here lacks independently verified cell-type annotations. This study therefore used unsupervised clustering to explore nuclear morphological heterogeneity. Generating training labels solely from nuclear area and staining thresholds could introduce circularity when those same measurements are later used as predictive features. A manual annotation pilot was initiated to evaluate the feasibility of a future supervised workflow. Unsupervised clustering is not equivalent to validated supervised classification.

**Research question.** To what extent can nuclear morphology, staining intensity, and texture features from H&E-stained bladder tissue characterize nuclear heterogeneity, and how sensitive are the resulting interpretations to segmentation strategy and unsupervised clustering stability?

## 2. Materials and Methods

The computational sequence is summarized in Table 1. The sections below record dataset choices and analysis decisions that are not fully captured by that table.

### 2.1 Dataset and region selection

The primary dataset is one bladder H&E whole-slide image. Diagnosis, grade, and tissue-compartment identities have not been independently confirmed. The slide measures 113,415 × 87,668 pixels at native 40× magnification, or approximately 29.83 × 23.06 mm. Two 4,096 × 4,096 pixel ROIs were cropped at level 0 (about 1.16 mm² each). ROI 1 contains vessels, densely packed small dark nuclear profiles, and larger surrounding nuclei. ROI 2 contains clustered small dark nuclei, mixed stroma, and a dark linear region that may represent a tissue fold. These notes are visual descriptions only. {IMAGE_USE_NOTE}

### 2.2 Analysis decisions

Color deconvolution used the Ruifrok–Johnston vectors in `skimage.color.rgb2hed` [2, 14]. The HED transformation uses hematoxylin, eosin, and DAB stain vectors. Only the estimated hematoxylin and eosin components were used. Estimated hematoxylin optical density is an image-derived stain estimate, not DNA-specific fluorescence. Cellpose diameter 50 is an inference rescaling parameter, not a measured nuclear diameter. Equivalent diameter was computed as \(d = 2\\sqrt{{A/\\pi}}\). Clustering feature sets A–C are distinct from segmentation inputs A–D.

Eligible nuclei excluded objects touching the ROI boundary or lacking valid Haralick measurements. Feature set C, the baseline clustering analysis, combined morphology, stain intensity, and five Haralick features. PCA, Leiden clustering, and UMAP used the settings in Table 1. UMAP was not used to construct the Leiden graph. Stability used a verified fixed neighborhood graph. Six 1,024 × 1,024 pixel fields were used for the segmentation-input comparison. A blinded Napari interface recorded 21 unique ROI 1 annotations from one review pass. Those labels are not independent expert pathology ground truth, and no classifier was trained.

## 3. Results

### 3.1 Nuclear segmentation and feature extraction

Cellpose-SAM detected 11,487 objects in ROI 1 and 11,988 in ROI 2. After filtering, 10,606 and 11,073 nuclear profiles were retained (Table 2). Tissue area was 0.893 mm² and 0.927 mm², giving densities of 11,879 and 11,948 retained nuclei/mm². After excluding boundary-touching nuclei and invalid Haralick measurements, 10,573 and 11,040 nuclei remained eligible (n = 21,613).

Eligible-nucleus median diameter was 4.19 µm in ROI 1 and 4.20 µm in ROI 2. ROI 1 nuclei were more elongated (median eccentricity 0.703 versus 0.653). Median Haralick contrast was 10.68 versus 8.83, a 21.0% higher ROI 1 median; the weighted difference remained 22.3%. Figure 1 shows the slide overview and comparison fields. Figure 2 shows baseline segmentation and feature distributions. The distributions overlap, but they are not identical. These measurements describe two-dimensional nuclear profiles and do not identify cell types. The next question is whether the combined feature space contains discrete groups.

### 3.2 Unsupervised clustering and spatial distribution

Feature set C retained 7 principal components and 92.3% of variance (Figure 3A). Leiden clustering produced 7 groups. The low silhouette score of 0.086 indicates weak separation among the seven clusters in the selected principal component space. The observed overlap is consistent with gradual morphological variation, although the underlying population structure remains uncertain. UMAP showed overlapping neighborhoods rather than isolated islands (Figure 3B).

Cluster medians distinguished descriptive groups (Figure 3C; Table 3). Cluster 1 contained more elongated profiles and was more common in ROI 1 (28.8% versus 18.0%). Cluster 4 contained larger, paler profiles. Spatial maps showed mixed local neighborhoods rather than exclusive regional occupancy (Figure 4A, B). These labels remain descriptive. The next question is whether the same groups reappear when Leiden is restarted.

### 3.3 Clustering stability

Across 45 seed pairs on the fixed graph, mean ARI was 0.431, median 0.426, minimum 0.289, and maximum 0.565 (Figure 4C). Graph reconstruction was exact, so the variability came from Leiden initialization. Neighborhood-stability medians were high within the baseline partition (0.867–0.963; Figure 4D), but clusters 5 and 6 rematched poorly across seeds. Some composition findings are more reproducible than the identities of the smaller clusters. The next question is whether the measured objects themselves depend on segmentation input.

### 3.4 Effects of segmentation strategy

Across six fields, inputs A–D detected 4,495, 5,211, 6,182, and 5,367 objects, with pooled median diameters of 4.05, 4.08, 5.55, and 4.24 µm (Table 4). Relative to input A, input C increased object count by 37.5% and pooled median diameter by 37.2%. At IoU ≥ 0.50, A-to-C match rates ranged from 22.9% in F4 to 80.2% in F6. Input C often extended beyond dark nuclear interiors (Figure 5). Input C is an expanded segmentation input, not validated whole-cell segmentation. RGB input A was retained as the reference nuclear method.

### 3.5 Erythrocyte-like detections and annotation pilot

In F3, the heuristic flag identified 0 of 83 A objects, 269 of 359 B objects (74.9%), 306 of 414 C objects (73.9%), and 277 of 367 D objects (75.5%). Residual erythrocyte-like structures remained visible in the estimated hematoxylin channel (Figure 6A). Input D contained no eosin channel, so removing eosin alone did not eliminate these detections. The flags are not validated false-positive rates.

The annotation pilot contains 21 unique objects (Table 5). Seven were labeled uncertain or ambiguous, and five of those seven had acceptable segmentation QC. Combined morphology categories did not map uniquely onto independent shape, size, and staining attributes. The sample is too small for classification.

## 4. Discussion

Similar nuclear density and median diameter coexisted with regional differences in elongation and chromatin texture. Feature-set C recovered descriptive morphological groups, but those groups are not validated cell types.

Segmentation input selection changed object counts, nuclear boundaries, and quantitative measurements. Later clustering used the RGB masks, so those results describe the reference nuclear profiles rather than expanded C objects.

Reproducible graph construction did not guarantee stable Leiden community assignments. Mean pairwise ARI was 0.431.

Reliable supervised classification will require clearer annotation definitions and independent validation. Combined primary labels were often ambiguous even when segmentation QC was acceptable.

H&E morphology could later be compared with CellDIVE spatial proteomics at a regional scale. Adjacent sections may not contain the same individual cells.

## 5. Limitations and future directions

This is a single-slide study with two selected ROIs and no independent pathology ground truth. Segmentation and stain separation remain uncertain. Clustering is sensitive to initialization. The annotation pilot is small and based on one reviewer with AI-assisted calibration. Future work should expand independent annotations, keep shape, size, and staining labels separate, and train a Random Forest only after spatially separated evaluation sets are available.

## 6. Conclusion

A reproducible H&E workflow segmented 21,679 nuclear profiles and quantified 21,613 eligible nuclei. The measurements revealed nuclear heterogeneity and seven exploratory Leiden groups, but mean clustering agreement across seeds was only moderate (ARI 0.431). Alternative segmentation inputs changed object counts and mask size, and erythrocyte-like detections remained a confounder after stain separation.

## 7. References

1. Bera, K., Schalper, K. A., Rimm, D. L., Velcheti, V. & Madabhushi, A. Artificial intelligence in digital pathology. Nature Reviews Clinical Oncology 16, 703–715 (2019). https://doi.org/10.1038/s41571-019-0252-y
2. Ruifrok, A. C. & Johnston, D. A. Quantification of histochemical staining by color deconvolution. Analytical and Quantitative Cytology and Histology 23, 291–299 (2001).
3. Haralick, R. M., Shanmugam, K. & Dinstein, I. Textural features for image classification. IEEE Transactions on Systems, Man, and Cybernetics SMC-3, 610–621 (1973). https://doi.org/10.1109/TSMC.1973.4309314
4. Jolliffe, I. T. Principal Component Analysis, 2nd edition. Springer (2002). https://doi.org/10.1007/b98835
5. McInnes, L., Healy, J. & Melville, J. UMAP: Uniform Manifold Approximation and Projection for Dimension Reduction. arXiv:1802.03426 (2018). https://doi.org/10.48550/arXiv.1802.03426
6. Traag, V. A., Waltman, L. & van Eck, N. J. From Louvain to Leiden: guaranteeing well-connected communities. Scientific Reports 9, 5233 (2019). https://doi.org/10.1038/s41598-019-41695-z
7. Hubert, L. & Arabie, P. Comparing partitions. Journal of Classification 2, 193–218 (1985). https://doi.org/10.1007/BF01908075
8. Jaccard, P. The distribution of the flora in the alpine zone. New Phytologist 11, 37–50 (1912). https://doi.org/10.1111/j.1469-8137.1912.tb05611.x
9. Rousseeuw, P. J. Silhouettes: a graphical aid to the interpretation and validation of cluster analysis. Journal of Computational and Applied Mathematics 20, 53–65 (1987). https://doi.org/10.1016/0377-0427(87)90125-7
10. napari contributors. napari: a multi-dimensional image viewer for Python. Zenodo. https://doi.org/10.5281/zenodo.3555620
11. napari stable documentation. https://napari.org/stable/
12. scikit-image regionprops documentation. https://scikit-image.org/docs/stable/api/skimage.measure.html
13. Coelho, L. P. Mahotas: Open source software for scriptable computer vision. Journal of Open Research Software 1, e3 (2013). https://doi.org/10.5334/jors.ac
14. van der Walt, S. et al. scikit-image: image processing in Python. PeerJ 2, e453 (2014). https://doi.org/10.7717/peerj.453
15. Stringer, C., Wang, T., Michaelos, M. & Pachitariu, M. Cellpose: a generalist algorithm for cellular segmentation. Nature Methods 18, 100–106 (2021). https://doi.org/10.1038/s41592-020-01018-x
16. Pachitariu, M., Rariden, M. & Stringer, C. Cellpose-SAM: superhuman generalization for cellular segmentation. bioRxiv (2025). https://doi.org/10.1101/2025.04.28.651001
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
| Median contrast | ROI 1 10.682; ROI 2 8.830; crude relative difference 21.0% | roi_feature_comparison.csv; stability_validation_summary.json | shared quantization |
| Feature-set C PCA | 7 PCs; 92.3% variance; PC1 38.6% | clustering_results.json; separation_summary.json | clustering feature set C |
| Feature-set C clusters | 7 clusters; sizes 5064, 5031, 4159, 3376, 1537, 1355, 1091 | clustering_results.json; cluster_summary_C.csv | Leiden resolution 0.50, seed 42 |
| Feature-set C silhouette | 0.086 | clustering_results.json | PCA space |
| Ten-seed mean pairwise ARI | 0.431254 | stability_validation_summary.json; resolution_sweep_metrics.csv resolution 0.50 | feature-set C, fixed graph, seeds 42, 7, 99, 1, 2, 3, 11, 13, 17, 19 |
| Earlier three-seed ARI | 0.458918 | clustering_results.json stability_mean_ari | feature-set C, seeds 42, 7, 99; not the ten-seed result |
| Six-field object counts | A 4495; B 5211; C 6182; D 5367 | four_experiment_summary.csv | Notebook 12 segmentation inputs |
| Six-field pooled median diameter | A 4.047502 µm; C 5.552194 µm; C vs A +37.2% | four_experiment_summary.csv | pooled objects |
| Six-field object-count change | C vs A +37.5% | four_experiment_summary.csv | (6182-4495)/4495 |
| F3 RBC-like flags | A 83/0; B 359/269; C 414/306; D 367/277 | f3_rbc_like_summary.csv | RGB heuristic |
| Annotations | 21 unique ROI 1 pass-1 objects | annotations_current.csv | morphology_qc_v1 |

## Unresolved or stage-specific notes

- `clustering_results.json` reports feature-set C `stability_mean_ari` 0.459 from the earlier three-seed calculation. The later ten-seed fixed-graph analysis reports 0.431. The thesis uses 0.431. The three-seed value is retained here only as a historical distinction.
- `experiment_summary.csv` stores the median of field-median diameters. `four_experiment_summary.csv` stores pooled object medians. The thesis uses the pooled values.
- The local sharing note states that H&E images are not to be shared, redistributed, or uploaded. The illustrated thesis includes derived microscopy figures and should remain local unless sharing is authorized.
- The HED transform uses hematoxylin, eosin, and DAB stain vectors. The manuscript no longer describes the third channel as a residual channel.
"""
    VERIFY_PATH.write_text(text)


REFS = [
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


def add_title_block(doc, subtitle: str | None = None) -> None:
    add_paragraph(
        doc,
        "Computational Analysis of Nuclear Morphological Heterogeneity in Bladder Tissue Using H&E Histopathology Images",
        size=16, bold=True, align="center", first_line=False, space_after=6,
    )
    if subtitle:
        add_paragraph(doc, subtitle, size=11, italic=True, align="center", first_line=False, space_after=4)
    add_paragraph(doc, "Steve Han", size=12, align="center", first_line=False, space_after=0)
    add_paragraph(doc, "OmicsLogic Computational Pathology Workshop", size=11, italic=True, align="center", first_line=False, space_after=0)
    add_paragraph(doc, "December 2026", size=11, align="center", first_line=False, space_after=2)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(0)
    add_hyperlink(p, "Open computational companion notebook in Google Colab", COLAB_URL, size=10)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(8)
    add_hyperlink(p, GITHUB_URL, GITHUB_URL, size=10)


def add_common_front_matter(doc, figures=None, illustrated: bool = True) -> None:
    add_heading_styled(doc, "Abstract")
    add_paragraph(doc, ABSTRACT, align="justify", space_after=6)
    add_paragraph(
        doc,
        "Keywords: Computational pathology, hematoxylin and eosin, nuclear morphology, Cellpose-SAM, Haralick texture, Leiden clustering, bladder tissue.",
        italic=True, first_line=False, space_after=6,
    )
    add_heading_styled(doc, "1. Introduction")
    add_paragraph(doc, "H&E staining remains the standard method for viewing nuclear and tissue architecture. Computational pathology converts those images into measurements that can be compared across regions [1]. Nuclear size, shape, staining intensity, and chromatin texture are useful H&E descriptors, but they depend on the nuclear boundaries from which they are calculated [2, 3].", align="justify", space_after=6)
    add_paragraph(doc, "The workshop demonstrated Random Forest classification of tumor cells and tumor-infiltrating lymphocytes. The bladder H&E dataset used here lacks independently verified cell-type annotations. This study therefore used unsupervised clustering to explore nuclear morphological heterogeneity. Generating training labels solely from nuclear area and staining thresholds could introduce circularity when those same measurements are later used as predictive features. A manual annotation pilot was initiated to evaluate the feasibility of a future supervised workflow. Unsupervised clustering is not equivalent to validated supervised classification.", align="justify", space_after=6)
    add_paragraph(doc, "Research question. To what extent can nuclear morphology, staining intensity, and texture features from H&E-stained bladder tissue characterize nuclear heterogeneity, and how sensitive are the resulting interpretations to segmentation strategy and unsupervised clustering stability?", align="justify", space_after=6)
    add_heading_styled(doc, "2. Materials and Methods")
    add_paragraph(doc, "The computational sequence is summarized in Table 1. The sections below record dataset choices and analysis decisions that are not fully captured by that table.", align="justify", space_after=6)
    add_workflow_table(doc)
    add_heading_styled(doc, "2.1 Dataset and region selection", level=2)
    add_paragraph(doc, "The primary dataset is one bladder H&E whole-slide image. Diagnosis, grade, and tissue-compartment identities have not been independently confirmed. The slide measures 113,415 × 87,668 pixels at native 40× magnification, or approximately 29.83 × 23.06 mm. Two 4,096 × 4,096 pixel ROIs were cropped at level 0 (about 1.16 mm² each). ROI 1 contains vessels, densely packed small dark nuclear profiles, and larger surrounding nuclei. ROI 2 contains clustered small dark nuclei, mixed stroma, and a dark linear region that may represent a tissue fold. These notes are visual descriptions only. " + IMAGE_USE_NOTE, align="justify", space_after=6)
    if illustrated:
        add_figure(doc, figures["fig1"], "Figure 1. Tissue overview. (A) Whole-slide H&E thumbnail with ROI 1 and ROI 2 locations and a 5 mm scale bar. (B) Native 40× ROI crops showing F1 dense dark profiles, F2 vascular field, F3 erythrocyte-rich field, F4 suspected fold, F5 mixed morphology, and F6 sparse profiles. Descriptive field names are visual labels, not confirmed diagnoses." + IMAGE_CAPTION_NOTE)
        add_paragraph(doc, "Figure 1 shows that the two ROIs are spatially separate and that the later comparison fields sample dense, vascular, erythrocyte-rich, fold-like, mixed, and sparse regions. The next analysis asks whether nuclear boundaries and feature distributions differ between these regions.", align="justify", space_after=6)
    add_heading_styled(doc, "2.2 Analysis decisions", level=2)
    add_paragraph(doc, "Color deconvolution used the Ruifrok–Johnston vectors in skimage.color.rgb2hed [2, 14]. The HED transformation uses hematoxylin, eosin, and DAB stain vectors. Only the estimated hematoxylin and eosin components were used. Estimated hematoxylin optical density is an image-derived stain estimate, not DNA-specific fluorescence. Cellpose diameter 50 is an inference rescaling parameter, not a measured nuclear diameter. Equivalent diameter was computed as d = 2√(A/π). Clustering feature sets A–C are distinct from segmentation inputs A–D.", align="justify", space_after=6)
    add_paragraph(doc, "Eligible nuclei excluded objects touching the ROI boundary or lacking valid Haralick measurements. Feature set C, the baseline clustering analysis, combined morphology, stain intensity, and five Haralick features. PCA, Leiden clustering, and UMAP used the settings in Table 1. UMAP was not used to construct the Leiden graph. Stability used a verified fixed neighborhood graph. Six 1,024 × 1,024 pixel fields were used for the segmentation-input comparison. A blinded Napari interface recorded 21 unique ROI 1 annotations from one review pass. Those labels are not independent expert pathology ground truth, and no classifier was trained.", align="justify", space_after=6)


def add_results_tables(doc) -> None:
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
        "Table 2. Dataset and nuclear segmentation summary by ROI. Diameter, area, eccentricity, and contrast are medians of eligible nuclei. Density uses retained nuclei and tissue area.",
    )
    add_cluster_table(doc)
    add_table(
        doc,
        ["Input", "Objects", "Pooled median diameter (µm)", "Pooled median area (µm²)"],
        [
            ["A RGB", "4,495", "4.05", "12.87"],
            ["B [H, H, H]", "5,211", "4.08", "13.07"],
            ["C [H, E, 0]", "6,182", "5.55", "24.21"],
            ["D [H, 0, 0]", "5,367", "4.24", "14.11"],
        ],
        "Table 4. Segmentation-input comparison across the six Notebook 12 fields. Values are pooled object counts and pooled medians, not the median of field medians.",
    )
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
        "Table 5. Exploratory manual annotation results. All 21 objects are from ROI 1 and review pass 1.",
    )


def add_cluster_table(doc) -> None:
    add_table(
        doc,
        ["Cluster", "Nuclei", "Percent"],
        [
            ["0", "5,064", "23.4%"],
            ["1", "5,031", "23.3%"],
            ["2", "4,159", "19.2%"],
            ["3", "3,376", "15.6%"],
            ["4", "1,537", "7.1%"],
            ["5", "1,355", "6.3%"],
            ["6", "1,091", "5.0%"],
        ],
        "Table 3. Feature-set C Leiden cluster sizes among 21,613 eligible nuclei. These groups are descriptive and are not validated cell types.",
    )


def add_back_matter(doc) -> None:
    add_heading_styled(doc, "4. Discussion")
    add_paragraph(doc, "Similar nuclear density and median diameter coexisted with regional differences in elongation and chromatin texture. Feature-set C recovered descriptive morphological groups, but those groups are not validated cell types.", align="justify", space_after=6)
    add_paragraph(doc, "Segmentation input selection changed object counts, nuclear boundaries, and quantitative measurements. Later clustering used the RGB masks, so those results describe the reference nuclear profiles rather than expanded C objects.", align="justify", space_after=6)
    add_paragraph(doc, "Reproducible graph construction did not guarantee stable Leiden community assignments. Mean pairwise ARI was 0.431.", align="justify", space_after=6)
    add_paragraph(doc, "Reliable supervised classification will require clearer annotation definitions and independent validation. Combined primary labels were often ambiguous even when segmentation QC was acceptable.", align="justify", space_after=6)
    add_paragraph(doc, "H&E morphology could later be compared with CellDIVE spatial proteomics at a regional scale. Adjacent sections may not contain the same individual cells.", align="justify", space_after=6)
    add_heading_styled(doc, "5. Limitations and future directions")
    add_paragraph(doc, "This is a single-slide study with two selected ROIs and no independent pathology ground truth. Segmentation and stain separation remain uncertain. Clustering is sensitive to initialization. The annotation pilot is small and based on one reviewer with AI-assisted calibration. Future work should expand independent annotations, keep shape, size, and staining labels separate, and train a Random Forest only after spatially separated evaluation sets are available.", align="justify", space_after=6)
    add_heading_styled(doc, "6. Conclusion")
    add_paragraph(doc, "A reproducible H&E workflow segmented 21,679 nuclear profiles and quantified 21,613 eligible nuclei. The measurements revealed nuclear heterogeneity and seven exploratory Leiden groups, but mean clustering agreement across seeds was only moderate (ARI 0.431). Alternative segmentation inputs changed object counts and mask size, and erythrocyte-like detections remained a confounder after stain separation.", align="justify", space_after=6)
    add_heading_styled(doc, "7. References")
    for ref in REFS:
        add_paragraph(doc, ref, size=10, first_line=False, space_after=1)
    add_paragraph(doc, "Software used for the saved analysis included Cellpose 4.0.8, NumPy 2.2.6, pandas 2.3.3, scikit-learn 1.7.2, scikit-image 0.25.2, UMAP 0.6.1, leidenalg 0.12.0, igraph 1.0.0, and Mahotas 1.4.18.", size=10, first_line=False, space_before=4)
    add_paragraph(doc, "Data-use note: " + IMAGE_USE_NOTE, size=10, italic=True, first_line=False, space_before=6)


def build_docx(figures: dict[str, Path], *, illustrated: bool = True, path: Path = DOCX_PATH) -> None:
    doc = Document()
    configure_document(doc)
    if illustrated:
        add_title_block(doc)
    else:
        add_title_block(doc, "Submission-safe quantitative report")
        add_paragraph(doc, "This version excludes microscopy images and segmentation overlays. It retains quantitative plots and the same numerical findings as the illustrated manuscript.", italic=True, first_line=False, space_after=6)
    add_common_front_matter(doc, figures=figures, illustrated=illustrated)

    add_heading_styled(doc, "3. Results")
    add_heading_styled(doc, "3.1 Nuclear segmentation and feature extraction", level=2)
    add_paragraph(doc, "Cellpose-SAM detected 11,487 objects in ROI 1 and 11,988 in ROI 2. After filtering, 10,606 and 11,073 nuclear profiles were retained (Table 2). Tissue area was 0.893 mm² and 0.927 mm², giving densities of 11,879 and 11,948 retained nuclei/mm². After excluding boundary-touching nuclei and invalid Haralick measurements, 10,573 and 11,040 nuclei remained eligible (n = 21,613).", align="justify", space_after=6)
    add_paragraph(doc, "Eligible-nucleus median diameter was 4.19 µm in ROI 1 and 4.20 µm in ROI 2. ROI 1 nuclei were more elongated (median eccentricity 0.703 versus 0.653). Median Haralick contrast was 10.68 versus 8.83, a 21.0% higher ROI 1 median; the weighted difference remained 22.3%.", align="justify", space_after=6)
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
        "Table 2. Dataset and nuclear segmentation summary by ROI. Diameter, area, eccentricity, and contrast are medians of eligible nuclei. Density uses retained nuclei and tissue area.",
    )
    if illustrated:
        add_figure(doc, figures["fig2"], "Figure 2. Baseline nuclear segmentation and feature distributions. (A) ROI 1 RGB Cellpose-SAM boundaries at native 40× with a 100 µm scale bar. (B) ROI 2 H&E field. (C) Distributions of area, equivalent diameter, circularity, eccentricity, hematoxylin optical density, and Haralick entropy for retained nuclei." + IMAGE_CAPTION_NOTE)
        add_paragraph(doc, "Figure 2 shows nuclear-scale RGB boundaries and overlapping but non-identical feature distributions. Area and diameter are right-skewed, while eccentricity and texture vary continuously. These measurements do not identify cell types. The next question is whether the combined feature space contains discrete groups.", align="justify", space_after=6)
    else:
        add_figure(doc, figures["fig1"], "Figure 1. Distributions of area, equivalent diameter, circularity, eccentricity, hematoxylin optical density, and Haralick entropy for retained nuclei in ROI 1 and ROI 2.")
        add_paragraph(doc, "Figure 1 shows overlapping but non-identical feature distributions. Area and diameter are right-skewed, while eccentricity and texture vary continuously. These measurements do not identify cell types. The next question is whether the combined feature space contains discrete groups.", align="justify", space_after=6)

    add_heading_styled(doc, "3.2 Unsupervised clustering and spatial distribution", level=2)
    add_paragraph(doc, "Feature set C retained 7 principal components and 92.3% of variance. Leiden clustering produced 7 groups. The low silhouette score of 0.086 indicates weak separation among the seven clusters in the selected principal component space. The observed overlap is consistent with gradual morphological variation, although the underlying population structure remains uncertain [9].", align="justify", space_after=6)
    add_paragraph(doc, "Cluster 1 contained more elongated profiles and was more common in ROI 1 (28.8% versus 18.0%). Cluster 4 contained larger, paler profiles. These labels remain descriptive (Table 3).", align="justify", space_after=6)
    if illustrated:
        add_figure(doc, figures["fig3"], "Figure 3. Clustering feature set C. (A) Cumulative PCA variance; seven components were retained to exceed 90%. (B) UMAP display colored by Leiden cluster. UMAP was used for visualization only. (C) Cluster median heatmap of morphology, staining, and Haralick features.")
        add_paragraph(doc, "Figure 3 shows that seven principal components capture most of the selected variance, while UMAP neighborhoods overlap. The heatmap distinguishes small dark, elongated, and larger paler groups. The next question is whether those groups occupy exclusive tissue regions and remain stable across Leiden restarts.", align="justify", space_after=6)
        add_cluster_table(doc)
        add_figure(doc, figures["fig4"], "Figure 4. Spatial distribution and clustering stability for feature set C. (A, B) Leiden cluster centroids on ROI 1 and ROI 2. (C) Pairwise adjusted Rand index across ten seeds on the fixed neighborhood graph. (D) Neighborhood-stability distributions by baseline cluster." + IMAGE_CAPTION_NOTE)
        add_paragraph(doc, "Figure 4 shows mixed local neighborhoods rather than exclusive regional occupancy. Pairwise ARI is only moderate, even though neighborhood stability within the baseline partition is high. The next question is whether the measured objects themselves depend on segmentation input.", align="justify", space_after=6)
    else:
        add_figure(doc, figures["fig2"], "Figure 2. Clustering feature set C. (A) Cumulative PCA variance. (B) UMAP display colored by Leiden cluster. (C) Cluster median heatmap.")
        add_paragraph(doc, "Figure 2 shows that seven principal components capture most of the selected variance, while UMAP neighborhoods overlap. The heatmap distinguishes small dark, elongated, and larger paler groups. The next question is whether cluster composition and Leiden assignments are stable.", align="justify", space_after=6)
        add_cluster_table(doc)
        add_figure(doc, figures["fig3"], "Figure 3. Cluster composition and stability. (A) Cluster composition within each ROI. (B) Pairwise ARI across ten seeds on the fixed neighborhood graph. (C) Neighborhood-stability distributions by baseline cluster.")
        add_paragraph(doc, "Figure 3 shows that cluster 1 is more common in ROI 1, while pairwise ARI remains only moderate. The next question is whether the measured objects themselves depend on segmentation input.", align="justify", space_after=6)

    add_heading_styled(doc, "3.3 Clustering stability", level=2)
    add_paragraph(doc, "Across 45 seed pairs on the fixed graph, mean ARI was 0.431, median 0.426, minimum 0.289, and maximum 0.565. Graph reconstruction was exact, so the variability came from Leiden initialization. Neighborhood-stability medians were high within the baseline partition (0.867–0.963), but clusters 5 and 6 rematched poorly across seeds.", align="justify", space_after=6)

    add_heading_styled(doc, "3.4 Effects of segmentation strategy", level=2)
    add_paragraph(doc, "Across six fields, inputs A–D detected 4,495, 5,211, 6,182, and 5,367 objects, with pooled median diameters of 4.05, 4.08, 5.55, and 4.24 µm (Table 4). Relative to input A, input C increased object count by 37.5% and pooled median diameter by 37.2%. At IoU ≥ 0.50, A-to-C match rates ranged from 22.9% in F4 to 80.2% in F6. Input C is an expanded segmentation input, not validated whole-cell segmentation. RGB input A was retained as the reference nuclear method.", align="justify", space_after=6)
    add_table(
        doc,
        ["Input", "Objects", "Pooled median diameter (µm)", "Pooled median area (µm²)"],
        [
            ["A RGB", "4,495", "4.05", "12.87"],
            ["B [H, H, H]", "5,211", "4.08", "13.07"],
            ["C [H, E, 0]", "6,182", "5.55", "24.21"],
            ["D [H, 0, 0]", "5,367", "4.24", "14.11"],
        ],
        "Table 4. Segmentation-input comparison across the six Notebook 12 fields. Values are pooled object counts and pooled medians, not the median of field medians.",
    )
    if illustrated:
        add_figure(doc, figures["fig5"], "Figure 5. Segmentation inputs A and C in representative fields. (A, C, E) Original RGB fields F1, F5, and F6. (B, D, F) Pixels present in input C and absent from input A. (G) Field-level median diameters and median paired C − A diameter differences." + IMAGE_CAPTION_NOTE)
        add_paragraph(doc, "Figure 5 shows that input C often extended beyond dark nuclear interiors, especially in F1 and F5. The next quality-control question is whether alternative stain inputs also detect erythrocyte-like objects.", align="justify", space_after=6)
    else:
        add_figure(doc, figures["fig4"], "Figure 4. Segmentation-input comparison. (A) Field-level A versus C median diameters and paired diameter differences. (B) Equivalent-diameter distributions for segmentation inputs A–D across all six fields.")
        add_paragraph(doc, "Figure 4 shows larger C diameters and a shifted C diameter distribution. The next quality-control question is whether alternative stain inputs also detect erythrocyte-like objects.", align="justify", space_after=6)

    add_heading_styled(doc, "3.5 Erythrocyte-like detections and annotation pilot", level=2)
    add_paragraph(doc, "In F3, the heuristic flag identified 0 of 83 A objects, 269 of 359 B objects (74.9%), 306 of 414 C objects (73.9%), and 277 of 367 D objects (75.5%). Input D contained no eosin channel, so removing eosin alone did not eliminate these detections. The flags are not validated false-positive rates.", align="justify", space_after=6)
    if illustrated:
        add_figure(doc, figures["fig6"], "Figure 6. Erythrocyte-rich field F3. (A) Original H&E, estimated hematoxylin and eosin channels, and segmentation overlays for inputs A, C, and D. (B) Equivalent-diameter distributions for segmentation inputs A–D across all six fields." + IMAGE_CAPTION_NOTE)
        add_paragraph(doc, "Figure 6 shows residual erythrocyte-like structures after stain separation and a larger diameter distribution for input C. These observations motivated a small annotation pilot to test whether combined morphology labels can support later supervised classification.", align="justify", space_after=6)
    else:
        add_figure(doc, figures["fig5"], "Figure 5. Heuristic erythrocyte-like flag percentages in field F3 for segmentation inputs A–D.")
        add_paragraph(doc, "Figure 5 shows that RGB input A flagged no F3 objects, whereas inputs B–D flagged about three-quarters of their detections. These observations motivated a small annotation pilot to test whether combined morphology labels can support later supervised classification.", align="justify", space_after=6)
    add_paragraph(doc, "The annotation pilot contains 21 unique objects (Table 5). Seven were labeled uncertain or ambiguous, and five of those seven had acceptable segmentation QC. Combined morphology categories did not map uniquely onto independent shape, size, and staining attributes. The sample is too small for classification.", align="justify", space_after=6)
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
        "Table 5. Exploratory manual annotation results. All 21 objects are from ROI 1 and review pass 1.",
    )
    if not illustrated:
        add_figure(doc, figures["fig6"], "Figure 6. Aggregate annotation counts from the 21-object pilot.")
        add_paragraph(doc, "Figure 6 shows that ambiguous and elongated labels were the most common primary categories. This supports keeping shape, size, and staining attributes separate in later annotation.", align="justify", space_after=6)

    add_back_matter(doc)
    doc.save(path)


def main() -> None:
    SUB.mkdir(parents=True, exist_ok=True)
    figures = assemble_figures()
    safe_figures = assemble_safe_figures()
    MD_PATH.write_text(thesis_markdown())
    write_verification()
    words = len(ABSTRACT.split())
    if not 200 <= words <= 250:
        raise SystemExit(f"Abstract word count {words} is outside 200–250")
    build_docx(figures, illustrated=True, path=DOCX_PATH)
    build_docx(safe_figures, illustrated=False, path=SAFE_DOCX_PATH)
    print(f"Wrote {DOCX_PATH}")
    print(f"Wrote {SAFE_DOCX_PATH}")
    print(f"Abstract words: {words}")
    for key, path in figures.items():
        print(f"{key}: {path} {Image.open(path).size}")


if __name__ == "__main__":
    main()
