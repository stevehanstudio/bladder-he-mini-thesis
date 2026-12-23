"""Publication figures and tables for Notebook 12 visual review.

Figures are drawn from saved RGB images, continuous optical-density arrays,
and existing masks. They are not Napari screenshots.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from he_mini.coordinates import MPP_UM
from he_mini.paths import project_root
from he_mini.segmentation_compare import (
    additional_pixel_masks,
    draw_scale_bar,
    load_field_bundle,
    overlay_boundaries,
)
from he_mini.spatial_overview import FIELD_SPECS, field_by_crop
from he_mini.stains import percentile_scale

REVIEW_FIELDS = (
    "r1_dense_lymph",
    "r1_sparse_rbc",
    "r2_mixed_nuclei",
    "r2_stroma_sparse",
)
ZOOM_BOXES = {
    "r1_dense_lymph": (360, 360, 256),
    "r1_sparse_rbc": (320, 320, 320),
    "r2_mixed_nuclei": (384, 384, 256),
    "r2_stroma_sparse": (320, 320, 320),
}
CYAN = (0, 220, 255)
MAGENTA = (255, 0, 220)


def review_dir(root: Path | None = None) -> Path:
    root = project_root() if root is None else Path(root)
    path = root / "figures" / "12_nuclear_vs_whole_cell" / "visual_review"
    path.mkdir(parents=True, exist_ok=True)
    (path / "previews").mkdir(parents=True, exist_ok=True)
    (path / "tables").mkdir(parents=True, exist_ok=True)
    return path


def table_dir(root: Path | None = None) -> Path:
    root = project_root() if root is None else Path(root)
    return root / "figures" / "12_nuclear_vs_whole_cell" / "tables"


def _font(size: int = 16):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except Exception:
        return ImageFont.load_default()


def _crop(image: np.ndarray, box: tuple[int, int, int] | None) -> np.ndarray:
    if box is None:
        return image
    y0, x0, size = box
    return image[y0 : y0 + size, x0 : x0 + size]


def _gray_rgb(channel01: np.ndarray) -> np.ndarray:
    u8 = (np.clip(channel01, 0.0, 1.0) * 255).astype(np.uint8)
    return np.stack([u8, u8, u8], axis=-1)


def _additional_overlay(rgb: np.ndarray, mask_a: np.ndarray, mask_c: np.ndarray) -> np.ndarray:
    extras = additional_pixel_masks(mask_a, mask_c)
    out = rgb.copy()
    extra = extras["comparison_only"].astype(bool)
    tint = out.astype(np.float32)
    tint[extra] = 0.45 * tint[extra] + 0.55 * np.array(MAGENTA, dtype=np.float32)
    return np.clip(tint, 0, 255).astype(np.uint8)


def _panel_grid(panels: list[tuple[str, np.ndarray]], title: str, scale_um: float) -> Image.Image:
    labeled = []
    for name, image in panels:
        rgb = draw_scale_bar(image, length_um=scale_um)
        labeled.append((name, rgb))
    h = max(im.shape[0] for _, im in labeled)
    w = max(im.shape[1] for _, im in labeled)
    cols = 2 if len(labeled) <= 4 else 3
    rows = int(np.ceil(len(labeled) / cols))
    pad = 12
    header = 36
    title_h = 42
    canvas = Image.new("RGB", (cols * w + (cols + 1) * pad, title_h + rows * (h + header) + (rows + 1) * pad), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, 10), title, fill=(20, 20, 20), font=_font(20))
    for i, (name, image) in enumerate(labeled):
        r, c = divmod(i, cols)
        x = pad + c * (w + pad)
        y = title_h + pad + r * (h + header + pad)
        draw.text((x, y), name, fill=(20, 20, 20), font=_font(15))
        canvas.paste(Image.fromarray(image), (x, y + header - 8))
    return canvas


def _save_figure(image: Image.Image, path: Path, preview_width: int = 1200) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)
    preview = image.copy()
    preview.thumbnail((preview_width, preview_width))
    preview.save(path.parent / "previews" / path.name)


def _four_panels(bundle: dict[str, Any], box: tuple[int, int, int] | None) -> list[tuple[str, np.ndarray]]:
    rgb = _crop(bundle["rgb"], box)
    mask_a = _crop(bundle["masks"]["A"], box)
    mask_c = _crop(bundle["masks"]["C"], box)
    a_only = overlay_boundaries(rgb, mask_a, CYAN, thickness=1)
    both = overlay_boundaries(a_only, mask_c, MAGENTA, thickness=1)
    extra = _additional_overlay(rgb, mask_a, mask_c)
    extra = overlay_boundaries(extra, mask_a, CYAN, thickness=1)
    return [
        ("A. Original RGB H&E", rgb),
        ("B. Experiment A boundaries", a_only),
        ("C. Experiments A and C", both),
        ("D. Additional Experiment C pixels", extra),
    ]


def write_visual_review_figures(root: Path | None = None) -> dict[str, Path]:
    root = project_root() if root is None else Path(root)
    out = review_dir(root)
    written = {}
    for field in REVIEW_FIELDS:
        spec = field_by_crop(field)
        bundle = load_field_bundle(field, root)
        overview = _panel_grid(
            _four_panels(bundle, None),
            f"{spec['field_id']} {field}: full-field overview",
            20.0,
        )
        zoom = _panel_grid(
            _four_panels(bundle, ZOOM_BOXES[field]),
            f"{spec['field_id']} {field}: enlarged region",
            10.0,
        )
        overview_path = out / f"{spec['field_id']}_{field}_overview.png"
        zoom_path = out / f"{spec['field_id']}_{field}_enlarged.png"
        _save_figure(overview, overview_path)
        _save_figure(zoom, zoom_path)
        written[f"{field}_overview"] = overview_path
        written[f"{field}_enlarged"] = zoom_path
    return written


def _od_display(channel: np.ndarray) -> np.ndarray:
    return _gray_rgb(percentile_scale(channel))


def _mark_points(rgb: np.ndarray, points: list[tuple[int, int, str]], color=(255, 255, 0)) -> np.ndarray:
    image = Image.fromarray(rgb.copy())
    draw = ImageDraw.Draw(image)
    font = _font(14)
    for y, x, label in points:
        draw.ellipse((x - 7, y - 7, x + 7, y + 7), outline=color, width=2)
        draw.text((x + 8, y - 10), label, fill=color, font=font)
    return np.array(image)


def choose_f3_markers(bundle: dict[str, Any], box: tuple[int, int, int]) -> list[tuple[int, int, str]]:
    y0, x0, size = box
    objects_a = bundle["objects"]["A"]
    objects_d = bundle["objects"]["D"]
    markers = []
    rbc = objects_d[objects_d.rbc_like.fillna(False)]
    nuclei = objects_a.copy()
    for table, prefix, n in ((rbc, "R", 2), (nuclei, "N", 2)):
        count = 0
        for row in table.itertuples(index=False):
            y, x = int(round(row.centroid_y)), int(round(row.centroid_x))
            if y0 + 12 <= y < y0 + size - 12 and x0 + 12 <= x < x0 + size - 12:
                markers.append((y - y0, x - x0, f"{prefix}{count + 1}"))
                count += 1
            if count >= n:
                break
    return markers


def choose_f3_mixed_box(bundle: dict[str, Any]) -> tuple[int, int, int]:
    d = bundle["objects"]["D"]
    a = bundle["objects"]["A"]
    best = None
    size = 256
    for y0 in range(0, 1024 - size + 1, 64):
        for x0 in range(0, 1024 - size + 1, 64):
            n_rbc = int(
                (
                    d.rbc_like.fillna(False)
                    & d.centroid_y.between(y0, y0 + size)
                    & d.centroid_x.between(x0, x0 + size)
                ).sum()
            )
            n_a = int((a.centroid_y.between(y0, y0 + size) & a.centroid_x.between(x0, x0 + size)).sum())
            score = min(n_rbc, 8) * min(n_a, 8)
            if best is None or score > best[0]:
                best = (score, y0, x0, size, n_rbc, n_a)
    if best is None or best[0] == 0:
        return ZOOM_BOXES["r1_sparse_rbc"]
    return (best[1], best[2], best[3])


def write_f3_stain_figures(root: Path | None = None) -> dict[str, Path]:
    root = project_root() if root is None else Path(root)
    out = review_dir(root)
    bundle = load_field_bundle("r1_sparse_rbc", root)
    mixed = choose_f3_mixed_box(bundle)
    written = {}
    for name, box, scale in (("overview", None, 20.0), ("enlarged", mixed, 10.0)):
        rgb = _crop(bundle["rgb"], box)
        h = _od_display(_crop(bundle["stains"]["hematoxylin_od"], box))
        e = _od_display(_crop(bundle["stains"]["eosin_od"], box))
        d_in = _crop(bundle["inputs"]["cellpose_hematoxylin_zeros"], box)
        a_bound = overlay_boundaries(rgb, _crop(bundle["masks"]["A"], box), CYAN)
        d_bound = overlay_boundaries(rgb, _crop(bundle["masks"]["D"], box), (0, 200, 70))
        if box is not None:
            markers = choose_f3_markers(bundle, box)
            rgb = _mark_points(rgb, markers)
            h = _mark_points(h, markers)
            e = _mark_points(e, markers)
            d_in = _mark_points(d_in, markers)
            a_bound = _mark_points(a_bound, markers)
            d_bound = _mark_points(d_bound, markers)
        figure = _panel_grid(
            [
                ("A. Original RGB H&E", rgb),
                ("B. Hematoxylin optical density", h),
                ("C. Eosin optical density", e),
                ("D. Experiment D input [H, 0, 0]", d_in),
                ("E. Experiment A boundaries", a_bound),
                ("F. Experiment D boundaries", d_bound),
            ],
            f"F3 r1_sparse_rbc stain comparison ({name})",
            scale,
        )
        path = out / f"F3_r1_sparse_rbc_stain_{name}.png"
        _save_figure(figure, path)
        written[name] = path
    written["mixed_box"] = mixed
    return written


def f3_object_table(root: Path | None = None) -> pd.DataFrame:
    root = project_root() if root is None else Path(root)
    bundle = load_field_bundle("r1_sparse_rbc", root)
    rows = []
    for exp in ("A", "B", "C", "D"):
        objects = bundle["objects"][exp].copy()
        masks = bundle["masks"][exp]
        h = bundle["stains"]["hematoxylin_od"]
        e = bundle["stains"]["eosin_od"]
        med_h = []
        med_e = []
        for label in objects.label.astype(int):
            mask = masks == int(label)
            med_h.append(float(np.median(h[mask])))
            med_e.append(float(np.median(e[mask])))
        objects["hematoxylin_od_median"] = med_h
        objects["eosin_od_median"] = med_e
        objects["field"] = "r1_sparse_rbc"
        rows.append(objects)
    table = pd.concat(rows, ignore_index=True)
    path = review_dir(root) / "tables" / "f3_object_stain_morphology.csv"
    table.to_csv(path, index=False)
    return table


def write_f3_scatter(table: pd.DataFrame, root: Path | None = None) -> Path:
    root = project_root() if root is None else Path(root)
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 8.2), sharex=True, sharey=True)
    xmin = float(table.hematoxylin_od_mean.min())
    xmax = float(table.hematoxylin_od_mean.max())
    ymin = float(table.eosin_od_mean.min())
    ymax = float(table.eosin_od_mean.max())
    pad_x = 0.05 * (xmax - xmin + 1e-6)
    pad_y = 0.05 * (ymax - ymin + 1e-6)
    for ax, exp in zip(axes.ravel(), ("A", "B", "C", "D")):
        sub = table[table.experiment == exp]
        other = sub[~sub.rbc_like.astype(bool)]
        flagged = sub[sub.rbc_like.astype(bool)]
        ax.scatter(other.hematoxylin_od_mean, other.eosin_od_mean, s=18, c="#4c78a8", alpha=0.8, label=f"Not flagged (n={len(other)})")
        ax.scatter(flagged.hematoxylin_od_mean, flagged.eosin_od_mean, s=18, c="#e45756", alpha=0.8, label=f"RBC-like flag (n={len(flagged)})")
        ax.set_title(f"Experiment {exp} (n={len(sub)})")
        ax.set_xlim(xmin - pad_x, xmax + pad_x)
        ax.set_ylim(ymin - pad_y, ymax + pad_y)
        ax.legend(frameon=False, fontsize=8)
    for ax in axes[1]:
        ax.set_xlabel("Mean hematoxylin OD")
    for ax in axes[:, 0]:
        ax.set_ylabel("Mean eosin OD")
    fig.suptitle("F3 object stain measurements from continuous OD arrays")
    fig.tight_layout()
    path = review_dir(root) / "F3_mean_H_vs_mean_E.png"
    fig.savefig(path, dpi=160)
    fig.savefig(review_dir(root) / "previews" / path.name, dpi=110)
    plt.close(fig)
    return path


def f3_rbc_summary(root: Path | None = None) -> pd.DataFrame:
    root = project_root() if root is None else Path(root)
    saved = pd.read_csv(table_dir(root) / "rbc_like_candidates.csv")
    f3 = saved[saved.field == "r1_sparse_rbc"].copy()
    f3["n_remaining"] = f3["n_objects"] - f3["n_rbc_like_candidates"]
    f3["pct_rbc_like"] = 100.0 * f3["frac_rbc_like_candidates"]
    out = f3.rename(
        columns={
            "experiment": "Experiment",
            "n_objects": "Total detected objects",
            "n_rbc_like_candidates": "RBC-like candidates",
            "pct_rbc_like": "Percent RBC-like",
            "n_remaining": "Remaining objects",
        }
    )[["Experiment", "Total detected objects", "RBC-like candidates", "Percent RBC-like", "Remaining objects"]]
    path = review_dir(root) / "tables" / "f3_rbc_like_summary.csv"
    out.to_csv(path, index=False)
    return out


def field_level_summary(root: Path | None = None) -> pd.DataFrame:
    root = project_root() if root is None else Path(root)
    summary = pd.read_csv(table_dir(root) / "four_experiment_summary_by_field.csv")
    matched = pd.read_csv(table_dir(root) / "four_experiment_matched_objects.csv")
    iou = pd.read_csv(table_dir(root) / "four_experiment_iou_sensitivity.csv")
    contain = pd.read_csv(table_dir(root) / "containment_candidates.csv")
    rows = []
    for spec in FIELD_SPECS:
        field = spec["crop_id"]
        a = summary[(summary.field == field) & (summary.experiment == "A")].iloc[0]
        c = summary[(summary.field == field) & (summary.experiment == "C")].iloc[0]
        pair = matched[(matched.field == field) & (matched.pair == "A_vs_C")]
        iou50 = iou[(iou.field == field) & (iou.pair == "A_vs_C") & (iou.min_iou == 0.5)].iloc[0]
        iou30 = iou[(iou.field == field) & (iou.pair == "A_vs_C") & (iou.min_iou == 0.3)].iloc[0]
        contain_rows = contain[(contain.field == field) & (contain.pair == "A_vs_C")]
        rows.append(
            {
                "field_id": spec["field_id"],
                "field": field,
                "descriptive_name": spec["short_name"],
                "A_object_count": int(a.n_objects),
                "C_object_count": int(c.n_objects),
                "A_median_diameter_um": float(a.median_diameter_um),
                "C_median_diameter_um": float(c.median_diameter_um),
                "population_median_diameter_difference_um": float(c.median_diameter_um - a.median_diameter_um),
                "median_paired_diameter_difference_um": float(pair.diameter_difference_um.median()) if len(pair) else np.nan,
                "median_paired_area_ratio": float(pair.area_ratio_b_over_a.median()) if len(pair) else np.nan,
                "median_iou": float(pair.iou.median()) if len(pair) else np.nan,
                "A_match_pct_iou_0_50": float(iou50.pct_left_retained),
                "A_match_pct_iou_0_30": float(iou30.pct_left_retained),
                "median_reference_containment": float(pair.frac_a_in_b.median()) if len(pair) else np.nan,
                "n_iou_0_50_matches": int(len(pair)),
                "n_containment_candidates": int(len(contain_rows)),
                "median_containment_candidate_frac_a_in_c": float(contain_rows.frac_a_in_b.median()) if len(contain_rows) else np.nan,
                "median_containment_candidate_iou": float(contain_rows.iou.median()) if len(contain_rows) else np.nan,
            }
        )
    table = pd.DataFrame(rows)
    path = review_dir(root) / "tables" / "field_level_A_vs_C_summary.csv"
    table.to_csv(path, index=False)
    return table


def write_field_summary_figure(table: pd.DataFrame, root: Path | None = None) -> Path:
    root = project_root() if root is None else Path(root)
    labels = [str(row.field_id) for row in table.itertuples(index=False)]
    x = np.arange(len(table))
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.6))
    width = 0.36
    axes[0].bar(x - width / 2, table.A_median_diameter_um, width, label="A population median", color="#4c78a8")
    axes[0].bar(x + width / 2, table.C_median_diameter_um, width, label="C population median", color="#e45756")
    axes[0].set_ylabel("Median equivalent diameter (µm)")
    axes[0].set_title("Population medians")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=8)
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].bar(x, table.median_paired_diameter_difference_um, color="#72b7b2")
    axes[1].set_ylabel("Median paired C − A diameter (µm)")
    axes[1].set_title("Matched objects at IoU ≥ 0.50")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=8)
    fig.suptitle("Experiment A versus C across six comparison fields")
    fig.tight_layout()
    path = review_dir(root) / "six_field_A_vs_C_summary.png"
    fig.savefig(path, dpi=160)
    fig.savefig(review_dir(root) / "previews" / path.name, dpi=110)
    plt.close(fig)
    return path


def generate_all(root: Path | None = None) -> dict[str, Any]:
    root = project_root() if root is None else Path(root)
    written = write_visual_review_figures(root)
    written.update({f"f3_stain_{k}": v for k, v in write_f3_stain_figures(root).items() if k != "mixed_box"})
    objects = f3_object_table(root)
    written["f3_scatter"] = write_f3_scatter(objects, root)
    written["f3_rbc"] = f3_rbc_summary(root)
    fields = field_level_summary(root)
    written["field_figure"] = write_field_summary_figure(fields, root)
    written["f3_objects"] = objects
    written["field_summary"] = fields
    return written
