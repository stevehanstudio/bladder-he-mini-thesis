#!/usr/bin/env python3
"""Four-experiment Notebook 12 analysis: A RGB, B HHH, C HE0, D H00."""

from __future__ import annotations

import shutil
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from skimage.measure import regionprops
from skimage.morphology import binary_dilation, disk
from skimage.segmentation import find_boundaries

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from he_mini.cache import utc_now, write_json
from he_mini.mask_compare import (
    containment_candidates,
    match_label_images,
    object_table,
    overlap_table,
    region_stain_summary,
)
from he_mini.morphology import tissue_mask
from he_mini.nuclei import MPP_UM, load_rgb
from he_mini.stains import cellpose_inputs, separate_stains
from resolution_utils import CROPS, ZOOM_BOXES, flag_rbc_like

CROP_DIR = ROOT / "experiments" / "resolution_compare" / "crops"
EXISTING = ROOT / "experiments" / "stain_compare" / "masks"
NEW_MASKS = ROOT / "experiments" / "nuclear_vs_cell" / "masks"
FIG = ROOT / "figures" / "12_nuclear_vs_whole_cell"
TABLES = FIG / "tables"
PREVIEWS = FIG / "previews"
GALLERY = FIG / "galleries"
for path in (FIG, TABLES, PREVIEWS, GALLERY, FIG / "supplementary"):
    path.mkdir(parents=True, exist_ok=True)

FIELDS = [crop["id"] for crop in CROPS]
COLORS = {"A": (0, 220, 255), "B": (255, 210, 0), "C": (255, 0, 220), "D": (0, 200, 70)}
PLOT_COLORS = {"A": "#00bcd4", "B": "#f9a825", "C": "#d81b60", "D": "#2e7d32"}
MIN_AREA = 100
CROP_UM = 32.0


def filter_field(rgb: np.ndarray, masks: np.ndarray) -> np.ndarray:
    tissue = tissue_mask(rgb)
    keep = np.zeros_like(masks, dtype=np.uint32)
    next_label = 1
    for region in regionprops(masks):
        y, x = region.centroid
        yi, xi = int(round(y)), int(round(x))
        if 0 <= yi < rgb.shape[0] and 0 <= xi < rgb.shape[1] and tissue[yi, xi] and region.area >= MIN_AREA:
            keep[masks == region.label] = next_label
            next_label += 1
    return keep


def thin_scale_bar(rgb: np.ndarray, length_um: float = 10.0) -> np.ndarray:
    out = rgb.copy()
    length_px = max(1, int(round(length_um / MPP_UM)))
    y = out.shape[0] - 6
    x0 = 4
    out[y : y + 2, x0 : x0 + length_px] = (255, 255, 255)
    out[y - 1 : y + 3, x0 : x0 + 1] = (0, 0, 0)
    return out


def save_fig(fig, stem: str, folder: Path = FIG) -> None:
    fig.savefig(folder / f"{stem}.png", dpi=150, bbox_inches="tight")
    fig.savefig(PREVIEWS / f"{stem}.png", dpi=110, bbox_inches="tight")
    plt.close(fig)


def crop_box(image, cy, cx, crop_um=CROP_UM):
    half = int(round((crop_um / MPP_UM) / 2))
    y, x = int(round(cy)), int(round(cx))
    y0, x0 = y - half, x - half
    y1, x1 = y + half, x + half
    pad = [(max(0, -y0), max(0, y1 - image.shape[0])), (max(0, -x0), max(0, x1 - image.shape[1]))]
    src = image[max(0, y0) : min(image.shape[0], y1), max(0, x0) : min(image.shape[1], x1)]
    if image.ndim == 3:
        canvas = np.zeros((2 * half, 2 * half, image.shape[2]), dtype=image.dtype)
    else:
        canvas = np.zeros((2 * half, 2 * half), dtype=image.dtype)
    canvas[pad[0][0] : pad[0][0] + src.shape[0], pad[1][0] : pad[1][0] + src.shape[1]] = src
    return canvas


def load_masks(field: str) -> dict[str, np.ndarray]:
    return {
        "A": np.load(EXISTING / f"{field}_rgb_masks.npy"),
        "B": np.load(EXISTING / f"{field}_hematoxylin_masks.npy"),
        "C": np.load(NEW_MASKS / f"{field}_C_masks.npy"),
        "D": np.load(NEW_MASKS / f"{field}_D_masks.npy"),
    }


def input_figure(field: str = "r1_epithelial_vessel") -> None:
    rgb = np.array(Image.open(CROP_DIR / f"{field}_40x.png").convert("RGB"))
    stains = separate_stains(rgb)
    panels = [
        (rgb, "Original RGB H&E"),
        (rgb[..., 0], "Red channel"),
        (rgb[..., 1], "Green channel"),
        (rgb[..., 2], "Blue channel"),
        (stains["hematoxylin_od"], "Hematoxylin OD"),
        (stains["eosin_od"], "Eosin OD"),
        (stains["residual_od"], "Residual OD"),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(11.2, 5.8))
    for ax, (img, title) in zip(axes.ravel(), panels):
        ax.imshow(img, cmap=None if img.ndim == 3 else "gray")
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    axes.ravel()[-1].axis("off")
    fig.suptitle(f"{field}: RGB channels and deconvolved stain components")
    fig.tight_layout()
    save_fig(fig, "input_channel_comparison")


def summarize_objects(objects: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    field = (
        objects.groupby(["field", "experiment"])
        .agg(
            n_objects=("label", "count"),
            objects_per_mm2=("objects_per_mm2", "first"),
            median_area_um2=("area_um2", "median"),
            median_diameter_um=("equivalent_diameter_um", "median"),
            iqr_diameter_um=("equivalent_diameter_um", lambda s: float(s.quantile(0.75) - s.quantile(0.25))),
            median_eccentricity=("eccentricity", "median"),
            median_circularity=("circularity", "median"),
            median_solidity=("solidity", "median"),
        )
        .reset_index()
    )
    pooled = (
        objects.groupby("experiment")
        .agg(
            total_objects=("label", "count"),
            pooled_median_area_um2=("area_um2", "median"),
            pooled_median_diameter_um=("equivalent_diameter_um", "median"),
            pooled_iqr_diameter_um=("equivalent_diameter_um", lambda s: float(s.quantile(0.75) - s.quantile(0.25))),
            pooled_median_eccentricity=("eccentricity", "median"),
            pooled_median_circularity=("circularity", "median"),
            pooled_median_solidity=("solidity", "median"),
        )
        .reset_index()
    )
    field_medians = (
        field.groupby("experiment")
        .agg(
            median_field_density_per_mm2=("objects_per_mm2", "median"),
            median_of_field_median_area_um2=("median_area_um2", "median"),
            median_of_field_median_diameter_um=("median_diameter_um", "median"),
            median_of_field_iqr_diameter_um=("iqr_diameter_um", "median"),
            median_of_field_median_eccentricity=("median_eccentricity", "median"),
            median_of_field_median_circularity=("median_circularity", "median"),
            median_of_field_median_solidity=("median_solidity", "median"),
        )
        .reset_index()
    )
    summary = pooled.merge(field_medians, on="experiment")
    return field, summary


def region_rows(field, pair, matches, mask_left, mask_right, stains, left_name, right_name):
    rows = []
    empty_counts = {"shared_empty": 0, "left_only_empty": 0, "right_only_empty": 0}
    for rec in matches.itertuples(index=False):
        left = mask_left == rec.label_a
        right = mask_right == rec.label_b
        regions = {
            "shared": np.logical_and(left, right),
            f"{left_name}_only": np.logical_and(left, ~right),
            f"{right_name}_only": np.logical_and(right, ~left),
        }
        if not regions["shared"].any():
            empty_counts["shared_empty"] += 1
        if not regions[f"{left_name}_only"].any():
            empty_counts["left_only_empty"] += 1
        if not regions[f"{right_name}_only"].any():
            empty_counts["right_only_empty"] += 1
        other = right & (mask_left > 0) & (mask_left != rec.label_a)
        other_overlap = int(np.unique(mask_left[other]).size)
        for name, region in regions.items():
            rows.append(
                {
                    "field": field,
                    "pair": pair,
                    "label_left": rec.label_a,
                    "label_right": rec.label_b,
                    "region": name,
                    "overlaps_other_left_masks": other_overlap,
                    **region_stain_summary(stains, region),
                }
            )
    return rows, empty_counts


def surrounding_ring(mask_c: np.ndarray, label: int, tissue: np.ndarray, radius_px: int) -> np.ndarray:
    obj = mask_c == label
    dil = binary_dilation(obj, disk(radius_px))
    ring = dil & ~obj & (mask_c == 0) & tissue
    ring[:radius_px, :] = False
    ring[-radius_px:, :] = False
    ring[:, :radius_px] = False
    ring[:, -radius_px:] = False
    return ring


def gallery_example(field, rgb, stains, masks, rec, category, note):
    a = masks["A"] == rec.label_a
    c = masks["C"] == rec.label_b
    props = [p for p in regionprops(masks["A"]) if p.label == rec.label_a]
    if not props:
        return None
    cy, cx = props[0].centroid
    rgb_c = crop_box(rgb, cy, cx)
    a_c = crop_box(a.astype(np.uint8), cy, cx).astype(bool)
    c_c = crop_box(c.astype(np.uint8), cy, cx).astype(bool)
    h_c = crop_box(stains["hematoxylin_od"], cy, cx)
    e_c = crop_box(stains["eosin_od"], cy, cx)
    overlay_a = rgb_c.copy()
    overlay_a[find_boundaries(a_c, mode="outer")] = COLORS["A"]
    overlay_c = rgb_c.copy()
    overlay_c[find_boundaries(c_c, mode="outer")] = COLORS["C"]
    both = rgb_c.copy()
    both[find_boundaries(a_c, mode="outer")] = COLORS["A"]
    both[find_boundaries(c_c, mode="outer")] = COLORS["C"]
    regions = np.zeros_like(rgb_c)
    regions[np.logical_and(a_c, c_c)] = (0, 200, 200)
    regions[np.logical_and(a_c, ~c_c)] = (0, 220, 255)
    regions[np.logical_and(c_c, ~a_c)] = (255, 0, 220)
    he = np.zeros_like(rgb_c)
    he[..., 0] = np.clip(e_c / (np.percentile(e_c, 99) + 1e-8) * 255, 0, 255)
    he[..., 2] = np.clip(h_c / (np.percentile(h_c, 99) + 1e-8) * 255, 0, 255)
    panels = [
        (thin_scale_bar(rgb_c), "RGB H&E"),
        (thin_scale_bar(overlay_a), "A boundary"),
        (thin_scale_bar(overlay_c), "C boundary"),
        (thin_scale_bar(both), "A cyan + C magenta"),
        (thin_scale_bar(regions), "Shared / A-only / C-only"),
        (thin_scale_bar(he), "Eosin red, hematoxylin blue"),
    ]
    fig, axes = plt.subplots(1, 6, figsize=(13.2, 2.6))
    for ax, (img, title) in zip(axes, panels):
        ax.imshow(img)
        ax.set_title(title, fontsize=8)
        ax.axis("off")
    fig.suptitle(
        f"{field} A{int(rec.label_a)}-C{int(rec.label_b)} | {category}\n"
        f"area A {rec.area_a_um2:.2f} µm²  area C {rec.area_b_um2:.2f} µm²  IoU {rec.iou:.2f}  "
        f"A in C {100*rec.frac_a_in_b:.1f}%  extra {rec.additional_b_minus_a_um2:.2f} µm²  "
        f"radial {rec.equivalent_radial_expansion_um:.2f} µm",
        fontsize=8,
    )
    fig.tight_layout()
    stem = f"{field}_A{int(rec.label_a)}_C{int(rec.label_b)}"
    save_fig(fig, stem, GALLERY)
    return {"field": field, "category": category, "note": note, "figure": stem, **{k: getattr(rec, k) for k in rec._fields if k != "Index"}}


def main() -> None:
    t0 = time.perf_counter()
    input_figure()
    object_frames = []
    match_frames = []
    containment_frames = []
    stain_frames = []
    ring_frames = []
    empty_records = []
    rbc_rows = []
    iou_rows = []
    timing = {"overlap_s": 0.0, "n_pairs": 0}
    gallery_pool = []
    field_cache = {}

    for crop in CROPS:
        field = crop["id"]
        rgb = np.array(Image.open(CROP_DIR / f"{field}_40x.png").convert("RGB"))
        stains = separate_stains(rgb)
        stains["grayscale"] = stains["grayscale"]
        raw = load_masks(field)
        masks = {key: filter_field(rgb, value) for key, value in raw.items()}
        tissue = tissue_mask(rgb)
        tissue_mm2 = float(tissue.sum()) * (MPP_UM ** 2) / 1e6
        field_cache[field] = {"rgb": rgb, "stains": stains, "masks": masks, "tissue": tissue}
        for key, mask in masks.items():
            feat = object_table(mask)
            feat["field"] = field
            feat["experiment"] = key
            feat["objects_per_mm2"] = float(len(feat) / tissue_mm2) if tissue_mm2 else np.nan
            object_frames.append(feat)
            feat.to_csv(TABLES / f"{field}_{key}_objects.csv", index=False)
            flags = flag_rbc_like(rgb, mask)
            rbc_rows.append(
                {
                    "field": field,
                    "experiment": key,
                    "n_objects": int(len(flags)),
                    "n_rbc_like_candidates": int(flags.rbc_like.sum()) if len(flags) else 0,
                    "frac_rbc_like_candidates": float(flags.rbc_like.mean()) if len(flags) else np.nan,
                }
            )

        for pair, left, right in (
            ("A_vs_B", "A", "B"),
            ("B_vs_D", "B", "D"),
            ("C_vs_D", "D", "C"),
            ("A_vs_C", "A", "C"),
            ("D_vs_C", "D", "C"),
            ("A_vs_D", "A", "D"),
        ):
            t_ov = time.perf_counter()
            overlaps = overlap_table(masks[left], masks[right])
            timing["overlap_s"] += time.perf_counter() - t_ov
            timing["n_pairs"] += 1
            labels_l = [int(x) for x in np.unique(masks[left]) if x > 0]
            labels_r = [int(x) for x in np.unique(masks[right]) if x > 0]
            for min_iou in (0.3, 0.5, 0.7):
                matched = match_label_images(masks[left], masks[right], min_iou=min_iou, overlaps=overlaps)
                iou_rows.append(
                    {
                        "field": field,
                        "pair": pair,
                        "min_iou": min_iou,
                        "n_left": len(labels_l),
                        "n_matches": int(len(matched["matches"])),
                        "pct_left_retained": 100.0 * len(matched["matches"]) / len(labels_l) if labels_l else np.nan,
                        "n_unmatched_left": len(matched["unmatched_a"]),
                        "n_unmatched_right": len(matched["unmatched_b"]),
                        "n_splits": len(matched["splits_a_to_b"]),
                        "n_merges": len(matched["merges_b_from_a"]),
                    }
                )
            matched = match_label_images(masks[left], masks[right], min_iou=0.5, overlaps=overlaps)
            if len(matched["matches"]):
                tmp = matched["matches"].copy()
                tmp["field"] = field
                tmp["pair"] = pair
                match_frames.append(tmp)
            contain = containment_candidates(overlaps, min_frac_a_in_b=0.5)
            if len(contain):
                contain = contain.copy()
                contain["field"] = field
                contain["pair"] = pair
                containment_frames.append(contain)
            write_json(
                TABLES / f"{field}_{pair}_events.json",
                {
                    "unmatched_a": matched["unmatched_a"],
                    "unmatched_b": matched["unmatched_b"],
                    "n_splits": len(matched["splits_a_to_b"]),
                    "n_merges": len(matched["merges_b_from_a"]),
                    "n_ambiguous_a": len(matched["ambiguous_a"]),
                    "assignment_objective": matched["assignment_objective"],
                },
            )

        for pair, left, right, left_name, right_name in (
            ("A_vs_C", "A", "C", "A", "C"),
            ("D_vs_C", "D", "C", "D", "C"),
            ("A_vs_B", "A", "B", "A", "B"),
        ):
            overlaps = overlap_table(masks[left], masks[right])
            matched = match_label_images(masks[left], masks[right], min_iou=0.5, overlaps=overlaps)["matches"]
            rows, empty = region_rows(field, pair, matched, masks[left], masks[right], stains, left_name, right_name)
            stain_frames.extend(rows)
            empty_records.append({"field": field, "pair": pair, **empty, "n_matches": int(len(matched))})
            if pair == "A_vs_C" and len(matched):
                gallery_pool.append(matched.assign(field=field))

        # Surrounding rings for clean A-C matches.
        overlaps = overlap_table(masks["A"], masks["C"])
        matched = match_label_images(masks["A"], masks["C"], min_iou=0.5, overlaps=overlaps)["matches"]
        radius_px = max(1, int(round(1.5 / MPP_UM)))
        if len(matched):
            clean = matched[(matched.frac_a_in_b >= 0.9) & (matched.iou >= 0.5)]
            for rec in clean.itertuples(index=False):
                shared = np.logical_and(masks["A"] == rec.label_a, masks["C"] == rec.label_b)
                extra = np.logical_and(masks["C"] == rec.label_b, masks["A"] != rec.label_a)
                ring = surrounding_ring(masks["C"], rec.label_b, tissue, radius_px)
                if extra.sum() == 0 or ring.sum() == 0:
                    continue
                for name, region in (("shared", shared), ("additional_C", extra), ("surrounding_ring", ring)):
                    ring_frames.append({"field": field, "label_a": rec.label_a, "label_c": rec.label_b, "region": name, **region_stain_summary(stains, region)})

    objects = pd.concat(object_frames, ignore_index=True)
    field_summary, summary = summarize_objects(objects)
    field_summary.to_csv(TABLES / "four_experiment_summary_by_field.csv", index=False)
    summary.to_csv(TABLES / "four_experiment_summary.csv", index=False)
    objects.to_csv(TABLES / "four_experiment_objects.csv", index=False)
    matches = pd.concat(match_frames, ignore_index=True) if match_frames else pd.DataFrame()
    matches.to_csv(TABLES / "four_experiment_matched_objects.csv", index=False)
    if containment_frames:
        pd.concat(containment_frames, ignore_index=True).to_csv(TABLES / "containment_candidates.csv", index=False)
    pd.DataFrame(iou_rows).to_csv(TABLES / "four_experiment_iou_sensitivity.csv", index=False)
    stains = pd.DataFrame(stain_frames)
    stains.to_csv(TABLES / "four_experiment_region_stains.csv", index=False)
    pd.DataFrame(empty_records).to_csv(TABLES / "empty_region_counts.csv", index=False)
    rings = pd.DataFrame(ring_frames)
    rings.to_csv(TABLES / "surrounding_ring_stains.csv", index=False)
    rbc = pd.DataFrame(rbc_rows)
    rbc.to_csv(TABLES / "rbc_like_candidates.csv", index=False)

    # Diameter distributions.
    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    for key in ("A", "B", "C", "D"):
        vals = objects.loc[objects.experiment == key, "equivalent_diameter_um"]
        ax.hist(vals, bins=40, histtype="step", density=True, color=PLOT_COLORS[key], label=f"Experiment {key}")
    ax.set_xlabel("Equivalent diameter (µm)")
    ax.set_ylabel("Density")
    ax.set_title("Equivalent diameter distributions, all six fields")
    ax.legend(frameon=False)
    fig.tight_layout()
    save_fig(fig, "four_experiment_diameter_distributions")

    # Field-by-field diameter table is saved; also a compact plot.
    fig, ax = plt.subplots(figsize=(8.4, 3.8))
    x = np.arange(len(FIELDS))
    width = 0.18
    for i, key in enumerate(("A", "B", "C", "D")):
        vals = [float(field_summary[(field_summary.field == f) & (field_summary.experiment == key)].median_diameter_um.iloc[0]) for f in FIELDS]
        ax.bar(x + (i - 1.5) * width, vals, width=width, color=PLOT_COLORS[key], label=key)
    ax.set_xticks(x)
    ax.set_xticklabels(FIELDS, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("Median diameter (µm)")
    ax.set_title("Field-level median equivalent diameter")
    ax.legend(frameon=False, ncol=4)
    fig.tight_layout()
    save_fig(fig, "field_diameter_comparison")

    # Containment summary for A vs C and D vs C.
    contain_summary = []
    for pair in ("A_vs_C", "D_vs_C"):
        sub = matches[matches.pair == pair] if len(matches) else pd.DataFrame()
        if sub.empty:
            continue
        row = {
            "pair": pair,
            "n_matches_iou_0.5": int(len(sub)),
            "median_iou": float(sub.iou.median()),
            "iqr_iou": float(sub.iou.quantile(0.75) - sub.iou.quantile(0.25)),
            "median_area_ratio_C_over_left": float(sub.area_ratio_b_over_a.median()),
            "median_frac_left_in_C": float(sub.frac_a_in_b.median()),
            "median_frac_C_in_left": float(sub.frac_b_in_a.median()),
            "median_additional_um2": float(sub.additional_b_minus_a_um2.median()),
            "median_only_left_um2": float(sub.only_a_um2.median()),
            "median_centroid_displacement_um": float(sub.centroid_displacement_um.median()),
            "median_diameter_change_um": float(sub.diameter_difference_um.median()),
            "median_radial_expansion_um": float(sub.equivalent_radial_expansion_um.median()),
            "iqr_radial_expansion_um": float(sub.equivalent_radial_expansion_um.quantile(0.75) - sub.equivalent_radial_expansion_um.quantile(0.25)),
        }
        for thr in (0.50, 0.75, 0.90, 0.95):
            row[f"pct_left_contained_{int(thr*100)}"] = 100.0 * float((sub.frac_a_in_b >= thr).mean())
        contain_summary.append(row)
        fig, ax = plt.subplots(figsize=(5.6, 3.4))
        ax.hist(sub.frac_a_in_b, bins=20, color=PLOT_COLORS["C"], edgecolor="white")
        ax.set_xlabel("Fraction of left mask contained in C")
        ax.set_ylabel("Matched objects")
        ax.set_title(f"{pair}: containment at IoU >= 0.50")
        fig.tight_layout()
        save_fig(fig, f"containment_{pair}", FIG / "supplementary")
    pd.DataFrame(contain_summary).to_csv(TABLES / "containment_summary.csv", index=False)

    # Stain summaries: object-level paired differences, unweighted by mask size.
    stain_summary_rows = []
    for pair, extra_name, shared_name in (("A_vs_C", "C_only", "shared"), ("D_vs_C", "C_only", "shared")):
        sub = stains[stains.pair == pair]
        if sub.empty:
            continue
        wide_h = sub.pivot_table(index=["field", "label_left", "label_right"], columns="region", values="hematoxylin_od_mean")
        wide_e = sub.pivot_table(index=["field", "label_left", "label_right"], columns="region", values="eosin_od_mean")
        if extra_name in wide_h.columns and shared_name in wide_h.columns:
            dh = wide_h[extra_name] - wide_h[shared_name]
            de = wide_e[extra_name] - wide_e[shared_name]
            stain_summary_rows.append(
                {
                    "pair": pair,
                    "n_objects_with_extra": int(dh.notna().sum()),
                    "median_extra_minus_shared_hematoxylin": float(dh.median()),
                    "median_extra_minus_shared_eosin": float(de.median()),
                    "pct_extra_lower_hematoxylin": 100.0 * float((dh < 0).mean()),
                    "pct_extra_higher_eosin": 100.0 * float((de > 0).mean()),
                    "weighting": "one value per matched object; empty extra regions excluded",
                }
            )
    pd.DataFrame(stain_summary_rows).to_csv(TABLES / "additional_pixel_stain_summary.csv", index=False)
    if len(stains):
        stains.groupby(["pair", "region"])[
            ["n_pixels", "area_um2", "hematoxylin_od_mean", "hematoxylin_od_median", "eosin_od_mean", "eosin_od_median", "grayscale_mean"]
        ].median().to_csv(TABLES / "region_stain_medians.csv")

    if len(rings):
        rings.groupby("region")[["hematoxylin_od_mean", "eosin_od_mean", "n_pixels"]].median().to_csv(TABLES / "surrounding_ring_summary.csv")

    # Sensitivity excluding blood-rich field.
    no_rbc = objects[objects.field != "r1_sparse_rbc"]
    _, summary_no_rbc = summarize_objects(no_rbc)
    summary_no_rbc.to_csv(TABLES / "four_experiment_summary_excluding_rbc_field.csv", index=False)

    # Blood-rich comparison figure.
    cache = field_cache["r1_sparse_rbc"]
    y0, x0, size = ZOOM_BOXES["r1_sparse_rbc"]["40x"]
    fig, axes = plt.subplots(2, 4, figsize=(11.2, 5.8))
    for i, key in enumerate(("A", "B", "C", "D")):
        overlay = cache["rgb"].copy()
        overlay[find_boundaries(cache["masks"][key] > 0, mode="outer")] = COLORS[key]
        axes[0, i].imshow(overlay)
        axes[0, i].set_title(f"{key} full field")
        axes[1, i].imshow(overlay[y0 : y0 + size, x0 : x0 + size])
        axes[1, i].set_title(f"{key} vessel lumen")
        axes[0, i].axis("off")
        axes[1, i].axis("off")
    fig.suptitle("r1_sparse_rbc: four experiments on the same blood-rich field")
    fig.tight_layout()
    save_fig(fig, "blood_rich_field_comparison")

    # Gallery selection.
    gallery_rows = []
    if gallery_pool:
        pool = pd.concat(gallery_pool, ignore_index=True)
        stain_ac = stains[stains.pair == "A_vs_C"]
        extra = stain_ac[stain_ac.region == "C_only"][["field", "label_left", "label_right", "hematoxylin_od_mean", "eosin_od_mean", "overlaps_other_left_masks"]]
        pool = pool.merge(extra, left_on=["field", "label_a", "label_b"], right_on=["field", "label_left", "label_right"], how="left")
        picks = []
        def take(df, category, note, n=2):
            for rec in df.head(n).itertuples(index=False):
                picks.append((rec, category, note))
        take(pool.sort_values("iou", ascending=False), "nearly_identical", "Compare whether A and C outlines sit on the same edge.", 2)
        take(pool[pool.frac_a_in_b >= 0.95].sort_values("area_ratio_b_over_a", ascending=False), "A_contained_in_larger_C", "Ask whether C surrounds A or has shifted.", 3)
        if pool.eosin_od_mean.notna().any():
            take(pool.sort_values("eosin_od_mean", ascending=False), "additional_high_eosin", "Inspect whether extra pixels are pink tissue or another nucleus.", 2)
            take(pool.sort_values("hematoxylin_od_mean", ascending=False), "additional_high_hematoxylin", "Inspect whether extra pixels include nuclear stain.", 2)
        take(pool[pool.overlaps_other_left_masks.fillna(0) > 0].sort_values("overlaps_other_left_masks", ascending=False), "possible_neighbor_inclusion", "Look for a second A nucleus inside the C outline.", 2)
        take(pool[pool.field == "r1_sparse_rbc"], "blood_rich_field", "Check whether the object sits on tissue or red cells.", 2)
        take(pool[pool.field == "r2_stroma_sparse"], "elongated_profiles", "Follow the long axis of the nuclear profile.", 2)
        take(pool[pool.field == "r1_dense_lymph"], "dense_small_profiles", "Check crowding and whether C merges neighbors.", 2)
        seen = set()
        for rec, category, note in picks:
            key = (rec.field, int(rec.label_a), int(rec.label_b))
            if key in seen:
                continue
            seen.add(key)
            cache = field_cache[rec.field]
            row = gallery_example(rec.field, cache["rgb"], cache["stains"], cache["masks"], rec, category, note)
            if row:
                gallery_rows.append(row)
            if len(gallery_rows) >= 18:
                break
    pd.DataFrame(gallery_rows).to_csv(TABLES / "gallery_examples.csv", index=False)

    # Shared/unique visual for one contained example.
    if gallery_rows:
        pass

    write_json(
        ROOT / "experiments" / "nuclear_vs_cell" / "four_experiment_manifest.json",
        {
            "created_utc": utc_now(),
            "runtime_s": time.perf_counter() - t0,
            "overlap_runtime_s": timing["overlap_s"],
            "n_overlap_tables": timing["n_pairs"],
            "previous_abc_analysis_runtime_s": 293.6,
            "fields": FIELDS,
        },
    )
    print(summary.to_string(index=False))
    print("runtime_s", round(time.perf_counter() - t0, 2), "overlap_s", round(timing["overlap_s"], 2))
    if contain_summary:
        print(pd.DataFrame(contain_summary).to_string(index=False))
    if stain_summary_rows:
        print(pd.DataFrame(stain_summary_rows).to_string(index=False))


if __name__ == "__main__":
    main()
