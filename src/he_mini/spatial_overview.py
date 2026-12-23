"""Spatial relationship among the whole slide, two ROIs, and six comparison fields.

Coordinates come from roi_metadata.json and experiments/resolution_utils.CROPS.
The 20x crop origins are converted to native 40x by multiplying by 2.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from he_mini.nuclei import MPP_UM
from he_mini.paths import project_root

ROI_SIZE = 4096
FIELD_SIZE = 1024
DOWNSAMPLE_20X = 2

FIELD_SPECS = (
    {
        "field_id": "F1",
        "crop_id": "r1_dense_lymph",
        "roi": "ROI_1",
        "xy20": (512, 1536),
        "short_name": "Dense lymphocyte-like region",
        "purpose": "Densely packed lymphocyte-like nuclei and vessels",
    },
    {
        "field_id": "F2",
        "crop_id": "r1_epithelial_vessel",
        "roi": "ROI_1",
        "xy20": (512, 512),
        "short_name": "Epithelial-like and vascular region",
        "purpose": "Larger epithelial-like nuclei, stroma, and a vessel",
    },
    {
        "field_id": "F3",
        "crop_id": "r1_sparse_rbc",
        "roi": "ROI_1",
        "xy20": (0, 0),
        "short_name": "Blood-rich region",
        "purpose": "Sparse tissue, vessel lumen, and red blood cells",
    },
    {
        "field_id": "F4",
        "crop_id": "r2_dense_fold",
        "roi": "ROI_2",
        "xy20": (1024, 512),
        "short_name": "Suspected tissue-fold region",
        "purpose": "Dense lymphocyte-like aggregate, vessels, and a tissue fold",
    },
    {
        "field_id": "F5",
        "crop_id": "r2_mixed_nuclei",
        "roi": "ROI_2",
        "xy20": (1024, 1024),
        "short_name": "Mixed nuclear morphology",
        "purpose": "Mixed dense and sparse nuclei with vessels",
    },
    {
        "field_id": "F6",
        "crop_id": "r2_stroma_sparse",
        "roi": "ROI_2",
        "xy20": (0, 1536),
        "short_name": "Sparse stromal-like region",
        "purpose": "Elongated stromal nuclei and sparse tissue",
    },
)

ROI_COLORS = {"ROI_1": (0, 170, 200), "ROI_2": (220, 120, 20)}
FIELD_COLORS = {
    "F1": (0, 170, 200),
    "F2": (30, 90, 200),
    "F3": (180, 40, 40),
    "F4": (120, 60, 160),
    "F5": (20, 140, 70),
    "F6": (180, 120, 20),
}


def overview_dir(root: Path | None = None) -> Path:
    root = project_root() if root is None else Path(root)
    return root / "figures" / "12_nuclear_vs_whole_cell" / "overview"


def load_roi_metadata(root: Path | None = None) -> dict[str, Any]:
    root = project_root() if root is None else Path(root)
    return json.loads((root / "roi_metadata.json").read_text())


def field_by_crop(crop_id: str) -> dict[str, Any]:
    return next(item for item in FIELD_SPECS if item["crop_id"] == crop_id)


def field_by_id(field_id: str) -> dict[str, Any]:
    return next(item for item in FIELD_SPECS if item["field_id"] == field_id)


def fields_for_roi(roi_id: str) -> list[dict[str, Any]]:
    return [item for item in FIELD_SPECS if item["roi"] == roi_id]


def field_xy40(spec: dict[str, Any]) -> tuple[int, int]:
    x20, y20 = spec["xy20"]
    return int(x20 * DOWNSAMPLE_20X), int(y20 * DOWNSAMPLE_20X)


def field_table(mpp: float = MPP_UM) -> pd.DataFrame:
    rows = []
    for spec in FIELD_SPECS:
        x, y = field_xy40(spec)
        rows.append(
            {
                "field_id": spec["field_id"],
                "crop_id": spec["crop_id"],
                "parent_roi": spec["roi"],
                "descriptive_name": spec["short_name"],
                "x_px": x,
                "y_px": y,
                "width_px": FIELD_SIZE,
                "height_px": FIELD_SIZE,
                "width_um": FIELD_SIZE * mpp,
                "height_um": FIELD_SIZE * mpp,
            }
        )
    return pd.DataFrame(rows)


def coverage_table(roi_size: int = ROI_SIZE, field_size: int = FIELD_SIZE) -> pd.DataFrame:
    rows = []
    for roi_id in ("ROI_1", "ROI_2"):
        mask = np.zeros((roi_size, roi_size), dtype=bool)
        overlap_px = 0
        for spec in fields_for_roi(roi_id):
            x, y = field_xy40(spec)
            box = np.zeros((roi_size, roi_size), dtype=bool)
            box[y : y + field_size, x : x + field_size] = True
            overlap_px += int(np.logical_and(mask, box).sum())
            mask |= box
        union_px = int(mask.sum())
        rows.append(
            {
                "roi_id": roi_id,
                "n_fields": 3,
                "union_px": union_px,
                "roi_px": roi_size * roi_size,
                "overlap_px": overlap_px,
                "coverage_pct": 100.0 * union_px / (roi_size * roi_size),
                "fields_overlap": overlap_px > 0,
            }
        )
    return pd.DataFrame(rows)


def roi_image_path(roi_id: str, root: Path | None = None) -> Path:
    root = project_root() if root is None else Path(root)
    return root / "rois" / "native_40x" / f"{roi_id}_40x.png"


def crop_image_path(crop_id: str, root: Path | None = None) -> Path:
    root = project_root() if root is None else Path(root)
    return root / "experiments" / "resolution_compare" / "crops" / f"{crop_id}_40x.png"


def load_rgb(path: Path) -> np.ndarray:
    return np.array(Image.open(path).convert("RGB"))


def validate_spatial_layout(root: Path | None = None) -> dict[str, Any]:
    """Compare saved crops with parent ROI pixels and check coordinate conventions."""
    root = project_root() if root is None else Path(root)
    meta = load_roi_metadata(root)
    report: dict[str, Any] = {
        "native_mpp_um": float(meta["native_mpp_um"]),
        "roi_size_px": {},
        "fields": [],
        "discrepancies": [],
    }
    rois = {}
    for roi_id in ("ROI_1", "ROI_2"):
        path = roi_image_path(roi_id, root)
        if not path.exists():
            report["discrepancies"].append(f"Missing ROI image {path}")
            continue
        rgb = load_rgb(path)
        rois[roi_id] = rgb
        report["roi_size_px"][roi_id] = list(rgb.shape[:2][::-1])
        expected = int(meta[roi_id]["level0_size"])
        if rgb.shape[0] != expected or rgb.shape[1] != expected:
            report["discrepancies"].append(f"{roi_id} image shape {rgb.shape[:2]} != {expected}")
    for spec in FIELD_SPECS:
        crop_path = crop_image_path(spec["crop_id"], root)
        item = {"field_id": spec["field_id"], "crop_id": spec["crop_id"], "roi": spec["roi"]}
        if spec["roi"] not in rois or not crop_path.exists():
            item["status"] = "missing"
            report["discrepancies"].append(f"Missing crop or ROI for {spec['crop_id']}")
            report["fields"].append(item)
            continue
        crop = load_rgb(crop_path)
        x, y = field_xy40(spec)
        roi = rois[spec["roi"]]
        extracted = roi[y : y + FIELD_SIZE, x : x + FIELD_SIZE]
        swapped = None
        if x + FIELD_SIZE <= roi.shape[0] and y + FIELD_SIZE <= roi.shape[1]:
            swapped = roi[x : x + FIELD_SIZE, y : y + FIELD_SIZE]
        item.update(
            {
                "crop_shape": list(crop.shape),
                "x_px": x,
                "y_px": y,
                "exact_match": bool(extracted.shape == crop.shape and np.array_equal(extracted, crop)),
                "max_abs_diff": int(np.abs(extracted.astype(int) - crop.astype(int)).max())
                if extracted.shape == crop.shape
                else None,
                "swapped_xy_match": bool(swapped is not None and swapped.shape == crop.shape and np.array_equal(swapped, crop)),
            }
        )
        if crop.shape[:2] != (FIELD_SIZE, FIELD_SIZE):
            report["discrepancies"].append(f"{spec['crop_id']} crop shape {crop.shape}")
        if not item["exact_match"]:
            report["discrepancies"].append(f"{spec['crop_id']} does not match ROI slice at ({x}, {y})")
        if item["swapped_xy_match"] and (x != y):
            report["discrepancies"].append(f"{spec['crop_id']} also matched swapped coordinates")
        report["fields"].append(item)
    report["coverage"] = coverage_table().to_dict(orient="records")
    return report


def _font(size: int) -> ImageFont.ImageFont:
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ):
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def _draw_scale_bar(draw: ImageDraw.ImageDraw, x: int, y: int, length_px: int, label: str, fill=(20, 20, 20)) -> None:
    draw.rectangle([x - 2, y - 2, x + length_px + 2, y + 10], fill=(255, 255, 255))
    draw.rectangle([x, y, x + length_px, y + 8], fill=fill)
    draw.rectangle([x - 1, y - 18, x + 8 + 8 * len(label), y - 1], fill=(255, 255, 255))
    draw.text((x, y - 20), label, fill=fill, font=_font(18))


def _label_with_backing(draw: ImageDraw.ImageDraw, xy: tuple[float, float], text: str, color, font) -> None:
    x, y = xy
    bbox = draw.textbbox((x, y), text, font=font)
    draw.rectangle([bbox[0] - 3, bbox[1] - 2, bbox[2] + 3, bbox[3] + 2], fill=(255, 255, 255))
    draw.text((x, y), text, fill=color, font=font)


def _resize(rgb: np.ndarray, max_side: int) -> tuple[np.ndarray, float]:
    image = Image.fromarray(rgb)
    scale = max_side / max(image.size)
    if scale < 1:
        image = image.resize((max(1, int(round(image.size[0] * scale))), max(1, int(round(image.size[1] * scale)))), Image.Resampling.LANCZOS)
    return np.array(image), image.size[0] / rgb.shape[1]


def make_whole_slide_overview(root: Path | None = None, thumb_width: int = 2800) -> Image.Image:
    import openslide

    root = project_root() if root is None else Path(root)
    meta = load_roi_metadata(root)
    slide = openslide.OpenSlide(str(meta["slide_path"]))
    slide_w, slide_h = slide.dimensions
    thumb = slide.get_thumbnail((thumb_width, int(round(thumb_width * slide_h / slide_w)))).convert("RGB")
    slide.close()
    tw, th = thumb.size
    pad_l, pad_t, pad_r, pad_b = 40, 50, 40, 90
    canvas = Image.new("RGB", (tw + pad_l + pad_r, th + pad_t + pad_b), (255, 255, 255))
    canvas.paste(thumb, (pad_l, pad_t))
    draw = ImageDraw.Draw(canvas)
    sx = tw / slide_w
    sy = th / slide_h
    font = _font(22)
    for roi_id, color in ROI_COLORS.items():
        x, y = meta[roi_id]["level0_xy"]
        size = int(meta[roi_id]["level0_size"])
        x0 = pad_l + x * sx
        y0 = pad_t + y * sy
        x1 = pad_l + (x + size) * sx
        y1 = pad_t + (y + size) * sy
        draw.rectangle([x0, y0, x1, y1], outline=color, width=5)
        label = roi_id.replace("_", " ")
        label_y = y0 - 32 if y0 > 40 else y1 + 8
        _label_with_backing(draw, (x0, label_y), label, color, font)
    mpp = float(meta["native_mpp_um"])
    bar_mm = 5.0
    bar_px = int(round((bar_mm * 1000.0 / mpp) * sx))
    _draw_scale_bar(draw, pad_l, pad_t + th + 36, bar_px, f"{bar_mm:.0f} mm")
    draw.text((pad_l + bar_px + 24, pad_t + th + 28), "Whole-slide H&E thumbnail with ROI locations", fill=(20, 20, 20), font=_font(18))
    return canvas


def make_roi_field_locations(root: Path | None = None, display_size: int = 1400) -> Image.Image:
    root = project_root() if root is None else Path(root)
    panels = []
    for roi_id in ("ROI_1", "ROI_2"):
        rgb = load_rgb(roi_image_path(roi_id, root))
        image = Image.fromarray(rgb).resize((display_size, display_size), Image.Resampling.LANCZOS)
        scale = display_size / rgb.shape[1]
        draw = ImageDraw.Draw(image)
        for spec in fields_for_roi(roi_id):
            x, y = field_xy40(spec)
            color = FIELD_COLORS[spec["field_id"]]
            x0, y0 = x * scale, y * scale
            x1, y1 = (x + FIELD_SIZE) * scale, (y + FIELD_SIZE) * scale
            draw.rectangle([x0, y0, x1, y1], outline=color, width=3)
            label_x = min(max(x0 + 8, 6), display_size - 48)
            label_y = y0 + 8 if y0 + 36 < display_size else y0 - 32
            if label_y < 4:
                label_y = y0 + 8
            _label_with_backing(draw, (label_x, label_y), spec["field_id"], color, _font(28))
        panels.append((roi_id, image, scale))
    legend_h = 210
    gap = 36
    canvas = Image.new("RGB", (display_size * 2 + gap + 80, display_size + legend_h + 70), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    for i, (roi_id, image, scale) in enumerate(panels):
        x = 30 + i * (display_size + gap)
        y = 40
        canvas.paste(image, (x, y))
        draw.text((x, 10), roi_id.replace("_", " "), fill=ROI_COLORS[roi_id], font=_font(24))
        bar_um = 200.0
        bar_px = int(round(bar_um / MPP_UM * scale))
        _draw_scale_bar(draw, x + 16, y + display_size - 28, bar_px, "200 µm", fill=(20, 20, 20))
    legend_y = display_size + 56
    draw.text((30, legend_y), "Descriptive field names. Not confirmed by a pathologist.", fill=(20, 20, 20), font=_font(18))
    for i, spec in enumerate(FIELD_SPECS):
        col = i % 3
        row = i // 3
        x = 30 + col * 520
        y = legend_y + 32 + row * 36
        color = FIELD_COLORS[spec["field_id"]]
        draw.rectangle([x, y + 4, x + 22, y + 22], outline=color, width=3)
        draw.text((x + 32, y), f"{spec['field_id']} — {spec['short_name']}", fill=(20, 20, 20), font=_font(18))
    return canvas


def make_six_field_montage(root: Path | None = None, panel: int = 512) -> Image.Image:
    root = project_root() if root is None else Path(root)
    label_h = 54
    gap = 16
    canvas = Image.new("RGB", (panel * 3 + gap * 4, (panel + label_h) * 2 + gap * 3 + 20), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    for i, spec in enumerate(FIELD_SPECS):
        row, col = divmod(i, 3)
        rgb = load_rgb(crop_image_path(spec["crop_id"], root))
        image = Image.fromarray(rgb).resize((panel, panel), Image.Resampling.LANCZOS)
        x = gap + col * (panel + gap)
        y = gap + row * (panel + label_h + gap)
        canvas.paste(image, (x, y))
        scale = panel / rgb.shape[1]
        bar_px = int(round(50.0 / MPP_UM * scale))
        _draw_scale_bar(draw, x + 12, y + panel - 24, bar_px, "50 µm", fill=(20, 20, 20))
        draw.text(
            (x, y + panel + 6),
            f"{spec['field_id']}  {spec['short_name']}",
            fill=(20, 20, 20),
            font=_font(18),
        )
    return canvas


def save_overview_figures(root: Path | None = None) -> dict[str, Path]:
    root = project_root() if root is None else Path(root)
    out = overview_dir(root)
    preview = out / "previews"
    out.mkdir(parents=True, exist_ok=True)
    preview.mkdir(parents=True, exist_ok=True)
    figures = {
        "01_whole_slide_roi_overview.png": make_whole_slide_overview(root),
        "02_roi_comparison_field_locations.png": make_roi_field_locations(root),
        "03_six_field_montage.png": make_six_field_montage(root, panel=640),
    }
    paths = {}
    for name, image in figures.items():
        path = out / name
        image.save(path, dpi=(300, 300))
        prev = image.copy()
        prev.thumbnail((1400, 1400), Image.Resampling.LANCZOS)
        prev.save(preview / name, dpi=(140, 140))
        paths[name] = path
    field_table().to_csv(out / "comparison_field_coordinates.csv", index=False)
    coverage_table().to_csv(out / "roi_field_coverage.csv", index=False)
    report = validate_spatial_layout(root)
    (out / "spatial_validation.json").write_text(json.dumps(report, indent=2))
    return paths


def napari_rectangles(roi_id: str) -> tuple[list[np.ndarray], list[str], list[tuple[float, float, float, float]]]:
    """Return field rectangles in napari (y, x) data coordinates."""
    shapes = []
    labels = []
    colors = []
    for spec in fields_for_roi(roi_id):
        x, y = field_xy40(spec)
        shapes.append(
            np.array(
                [
                    [y, x],
                    [y, x + FIELD_SIZE],
                    [y + FIELD_SIZE, x + FIELD_SIZE],
                    [y + FIELD_SIZE, x],
                ],
                dtype=float,
            )
        )
        labels.append(spec["field_id"])
        rgb = FIELD_COLORS[spec["field_id"]]
        colors.append((rgb[0] / 255.0, rgb[1] / 255.0, rgb[2] / 255.0, 1.0))
    return shapes, labels, colors


def parent_roi_overview(crop_id: str, root: Path | None = None, max_side: int = 280) -> np.ndarray:
    spec = field_by_crop(crop_id)
    rgb = load_rgb(roi_image_path(spec["roi"], root))
    image = Image.fromarray(rgb)
    image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    scale = image.size[0] / rgb.shape[1]
    draw = ImageDraw.Draw(image)
    x, y = field_xy40(spec)
    color = FIELD_COLORS[spec["field_id"]]
    draw.rectangle([x * scale, y * scale, (x + FIELD_SIZE) * scale, (y + FIELD_SIZE) * scale], outline=color, width=3)
    return np.array(image)
