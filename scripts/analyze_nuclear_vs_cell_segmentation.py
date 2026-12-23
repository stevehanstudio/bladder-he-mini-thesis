#!/usr/bin/env python3
"""Analyze RGB, hematoxylin, and H+E masks on the six comparison fields."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from skimage.measure import regionprops
from skimage.segmentation import find_boundaries

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from he_mini.cache import utc_now, write_json
from he_mini.mask_compare import match_label_images, object_table, region_stain_summary
from he_mini.morphology import tissue_mask
from he_mini.nuclei import MPP_UM, load_rgb
from he_mini.stains import separate_stains
from he_mini.visualization import add_scale_bar_rgb
from resolution_utils import CROPS

CROP_DIR = ROOT / "experiments" / "resolution_compare" / "crops"
EXISTING = ROOT / "experiments" / "stain_compare" / "masks"
C_MASKS = ROOT / "experiments" / "nuclear_vs_cell" / "masks"
FIG = ROOT / "figures" / "12_nuclear_vs_whole_cell"
TABLES = FIG / "tables"
for path in (FIG, TABLES, FIG / "previews", FIG / "galleries"):
    path.mkdir(parents=True, exist_ok=True)

FIELDS = [crop["id"] for crop in CROPS]
COLORS = {"A": (0, 255, 255), "B": (255, 255, 0), "C": (255, 0, 255)}
MIN_AREA = 100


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


def overlay_boundaries(rgb: np.ndarray, masks: np.ndarray, color) -> np.ndarray:
    out = rgb.copy()
    out[find_boundaries(masks > 0, mode="outer")] = color
    return add_scale_bar_rgb(out, MPP_UM, 20.0)


def combined_overlay(rgb: np.ndarray, masks: dict[str, np.ndarray]) -> np.ndarray:
    out = rgb.copy()
    for key, color in COLORS.items():
        out[find_boundaries(masks[key] > 0, mode="outer")] = color
    return add_scale_bar_rgb(out, MPP_UM, 20.0)


def save_fig(fig, stem: str, folder: Path = FIG) -> None:
    fig.savefig(folder / f"{stem}.png", dpi=140, bbox_inches="tight")
    fig.savefig(FIG / "previews" / f"{stem}.png", dpi=110, bbox_inches="tight")
    plt.close(fig)


def crop_around(image, cy, cx, half=48):
    y, x = int(round(cy)), int(round(cx))
    y0, x0 = max(0, y - half), max(0, x - half)
    y1, x1 = min(image.shape[0], y + half), min(image.shape[1], x + half)
    return image[y0:y1, x0:x1]


def main() -> None:
    summary_rows = []
    match_rows = []
    stain_rows = []
    iou_sensitivity = []
    gallery_candidates = []

    for crop in CROPS:
        field = crop["id"]
        rgb = np.array(Image.open(CROP_DIR / f"{field}_40x.png").convert("RGB"))
        stains = separate_stains(rgb)
        raw = {
            "A": np.load(EXISTING / f"{field}_rgb_masks.npy"),
            "B": np.load(EXISTING / f"{field}_hematoxylin_masks.npy"),
            "C": np.load(C_MASKS / f"{field}_C_masks.npy"),
        }
        filtered = {key: filter_field(rgb, masks) for key, masks in raw.items()}
        tissue = tissue_mask(rgb)
        tissue_mm2 = float(tissue.sum()) * (MPP_UM ** 2) / 1e6
        for key, masks in filtered.items():
            feat = object_table(masks)
            summary_rows.append(
                {
                    "field": field,
                    "experiment": key,
                    "n_objects": int(len(feat)),
                    "objects_per_mm2": float(len(feat) / tissue_mm2) if tissue_mm2 else np.nan,
                    "median_area_um2": float(feat.area_um2.median()) if len(feat) else np.nan,
                    "iqr_area_um2": float(feat.area_um2.quantile(0.75) - feat.area_um2.quantile(0.25)) if len(feat) else np.nan,
                    "median_diameter_um": float(feat.equivalent_diameter_um.median()) if len(feat) else np.nan,
                    "iqr_diameter_um": float(feat.equivalent_diameter_um.quantile(0.75) - feat.equivalent_diameter_um.quantile(0.25)) if len(feat) else np.nan,
                    "median_eccentricity": float(feat.eccentricity.median()) if len(feat) else np.nan,
                    "median_circularity": float(feat.circularity.median()) if len(feat) else np.nan,
                    "median_solidity": float(feat.solidity.median()) if len(feat) else np.nan,
                    "tissue_mm2": tissue_mm2,
                }
            )
            feat.to_csv(TABLES / f"{field}_{key}_objects.csv", index=False)

        for pair, left, right in (("A_vs_B", "A", "B"), ("A_vs_C", "A", "C"), ("B_vs_C", "B", "C")):
            for min_iou in (0.3, 0.5, 0.7):
                matched = match_label_images(filtered[left], filtered[right], min_iou=min_iou)
                iou_sensitivity.append(
                    {
                        "field": field,
                        "pair": pair,
                        "min_iou": min_iou,
                        "n_matches": int(len(matched["matches"])),
                        "n_unmatched_left": len(matched["unmatched_a"]),
                        "n_unmatched_right": len(matched["unmatched_b"]),
                        "n_splits": len(matched["splits_a_to_b"]),
                        "n_merges": len(matched["merges_b_from_a"]),
                        "median_iou": float(matched["matches"].iou.median()) if len(matched["matches"]) else np.nan,
                    }
                )
            matched = match_label_images(filtered[left], filtered[right], min_iou=0.5)
            if len(matched["matches"]):
                tmp = matched["matches"].copy()
                tmp["field"] = field
                tmp["pair"] = pair
                match_rows.append(tmp)
                if pair == "A_vs_B":
                    for rec in matched["matches"].itertuples(index=False):
                        gallery_candidates.append(
                            {
                                "field": field,
                                "label_a": rec.label_a,
                                "label_b": rec.label_b,
                                "iou": rec.iou,
                                "area_ratio": rec.area_ratio_a_over_b,
                                "frac_a_outside_b": rec.frac_a_outside_b,
                                "frac_b_outside_a": rec.frac_b_outside_a,
                                "centroid_y": float(regionprops(filtered["A"])[rec.label_a - 1].centroid[0])
                                if rec.label_a <= filtered["A"].max()
                                else np.nan,
                            }
                        )
            write_json(
                TABLES / f"{field}_{pair}_events.json",
                {
                    "unmatched_a": matched["unmatched_a"],
                    "unmatched_b": matched["unmatched_b"],
                    "n_splits": len(matched["splits_a_to_b"]),
                    "n_merges": len(matched["merges_b_from_a"]),
                    "splits": matched["splits_a_to_b"][:20],
                    "merges": matched["merges_b_from_a"][:20],
                },
            )

        matched_ab = match_label_images(filtered["A"], filtered["B"], min_iou=0.5)["matches"]
        od = {
            "hematoxylin_od": stains["hematoxylin_od"],
            "eosin_od": stains["eosin_od"],
            "grayscale": stains["grayscale"],
        }
        for rec in matched_ab.itertuples(index=False):
            a = filtered["A"] == rec.label_a
            b = filtered["B"] == rec.label_b
            regions = {
                "shared": np.logical_and(a, b),
                "rgb_only": np.logical_and(a, ~b),
                "hematoxylin_only": np.logical_and(b, ~a),
            }
            for name, region in regions.items():
                stain_rows.append(
                    {
                        "field": field,
                        "label_a": rec.label_a,
                        "label_b": rec.label_b,
                        "region": name,
                        **region_stain_summary(od, region),
                    }
                )

        fig, axes = plt.subplots(2, 3, figsize=(10.8, 7.2))
        panels = [
            (rgb, "A. Original RGB H&E"),
            (stains["hematoxylin_od"], "B. Hematoxylin OD"),
            (stains["eosin_od"], "C. Eosin OD"),
            (overlay_boundaries(rgb, filtered["A"], COLORS["A"]), "D. Experiment A RGB"),
            (overlay_boundaries(rgb, filtered["B"], COLORS["B"]), "E. Experiment B hematoxylin"),
            (overlay_boundaries(rgb, filtered["C"], COLORS["C"]), "F. Experiment C H+E channels"),
        ]
        for ax, (img, title) in zip(axes.ravel(), panels):
            ax.imshow(img, cmap="gray" if img.ndim == 2 else None)
            ax.set_title(title, fontsize=9)
            ax.axis("off")
        fig.suptitle(f"{field}: {crop['purpose']}")
        fig.tight_layout()
        save_fig(fig, f"{field}_six_panel")

        fig, axes = plt.subplots(1, 4, figsize=(12.4, 3.2))
        axes[0].imshow(overlay_boundaries(rgb, filtered["A"], COLORS["A"]))
        axes[0].set_title("A cyan")
        axes[1].imshow(overlay_boundaries(rgb, filtered["B"], COLORS["B"]))
        axes[1].set_title("B yellow")
        axes[2].imshow(overlay_boundaries(rgb, filtered["C"], COLORS["C"]))
        axes[2].set_title("C magenta")
        axes[3].imshow(combined_overlay(rgb, filtered))
        axes[3].set_title("Combined overlay")
        for ax in axes:
            ax.axis("off")
        fig.suptitle(f"{field}: individual and combined boundaries")
        fig.tight_layout()
        save_fig(fig, f"{field}_boundary_overlay")

        # Shared / unique mask regions for one matched example.
        if len(matched_ab):
            rec = matched_ab.sort_values("frac_a_outside_b", ascending=False).iloc[0]
            a = filtered["A"] == rec.label_a
            b = filtered["B"] == rec.label_b
            props = [p for p in regionprops(filtered["A"]) if p.label == rec.label_a][0]
            cy, cx = props.centroid
            vis = rgb.copy()
            vis[np.logical_and(a, b)] = (0.6 * vis[np.logical_and(a, b)] + np.array([0, 180, 180])).clip(0, 255)
            vis[np.logical_and(a, ~b)] = (0, 255, 255)
            vis[np.logical_and(b, ~a)] = (255, 255, 0)
            fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4))
            axes[0].imshow(crop_around(rgb, cy, cx))
            axes[0].set_title("RGB crop")
            axes[1].imshow(crop_around(vis.astype(np.uint8), cy, cx))
            axes[1].set_title("Shared cyan-tint, RGB-only cyan, H-only yellow")
            for ax in axes:
                ax.axis("off")
            fig.suptitle(f"{field}: shared and nonshared pixels for one matched pair")
            fig.tight_layout()
            save_fig(fig, f"{field}_shared_unique")

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(TABLES / "experiment_summary_by_field.csv", index=False)
    pooled = (
        summary.groupby("experiment")
        .agg(
            n_objects=("n_objects", "sum"),
            objects_per_mm2=("objects_per_mm2", "median"),
            median_area_um2=("median_area_um2", "median"),
            iqr_area_um2=("iqr_area_um2", "median"),
            median_diameter_um=("median_diameter_um", "median"),
            iqr_diameter_um=("iqr_diameter_um", "median"),
            median_eccentricity=("median_eccentricity", "median"),
            median_circularity=("median_circularity", "median"),
            median_solidity=("median_solidity", "median"),
        )
        .reset_index()
    )
    pooled.to_csv(TABLES / "experiment_summary.csv", index=False)
    matches = pd.concat(match_rows, ignore_index=True) if match_rows else pd.DataFrame()
    matches.to_csv(TABLES / "matched_objects.csv", index=False)
    pd.DataFrame(iou_sensitivity).to_csv(TABLES / "iou_threshold_sensitivity.csv", index=False)
    stains = pd.DataFrame(stain_rows)
    stains.to_csv(TABLES / "matched_region_stains.csv", index=False)
    if len(stains):
        stains.groupby("region")[["hematoxylin_od_mean", "eosin_od_mean", "grayscale_mean", "n_pixels", "area_um2"]].median().to_csv(
            TABLES / "matched_region_stain_summary.csv"
        )

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 5.2))
    for ax, roi in zip(axes, ("ROI_1", "ROI_2")):
        rgb = load_rgb(roi)
        ax.imshow(rgb[::4, ::4])
        ax.set_title(roi)
        ax.axis("off")
        for crop in CROPS:
            if crop["roi"] != roi:
                continue
            x20, y20 = crop["xy20"]
            ax.add_patch(plt.Rectangle((x20 * 2 / 4, y20 * 2 / 4), 1024 / 4, 1024 / 4, fill=False, edgecolor="cyan", linewidth=1.2))
            ax.text(x20 * 2 / 4 + 4, y20 * 2 / 4 + 16, crop["id"], color="yellow", fontsize=7)
    fig.suptitle("Selected 40x fields on the two native ROIs")
    fig.tight_layout()
    save_fig(fig, "field_overview")

    objects = []
    for field in FIELDS:
        for key in ("A", "B", "C"):
            feat = pd.read_csv(TABLES / f"{field}_{key}_objects.csv")
            feat["field"] = field
            feat["experiment"] = key
            objects.append(feat)
    objects = pd.concat(objects, ignore_index=True)
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for key, color in (("A", "cyan"), ("B", "gold"), ("C", "magenta")):
        vals = objects.loc[objects.experiment == key, "equivalent_diameter_um"]
        ax.hist(vals, bins=40, histtype="step", density=True, color=color, label=f"Experiment {key}")
    ax.set_xlabel("Equivalent diameter (µm)")
    ax.set_ylabel("Density")
    ax.set_title("Equivalent diameter distributions")
    ax.legend(frameon=False)
    fig.tight_layout()
    save_fig(fig, "diameter_distributions")

    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    data = [objects.loc[objects.experiment == key, "area_um2"] for key in ("A", "B", "C")]
    ax.boxplot(data, tick_labels=["A RGB", "B hematoxylin", "C H+E"], showfliers=False)
    ax.set_ylabel("Area (µm²)")
    ax.set_title("Mask area by experiment")
    fig.tight_layout()
    save_fig(fig, "area_boxplots")

    ab = matches[matches.pair == "A_vs_B"] if len(matches) else pd.DataFrame()
    if len(ab):
        fig, ax = plt.subplots(figsize=(4.8, 4.6))
        ax.scatter(ab.area_b_um2, ab.area_a_um2, s=8, alpha=0.35, c="#4c78a8")
        lim = max(ab.area_a_um2.max(), ab.area_b_um2.max())
        ax.plot([0, lim], [0, lim], color="black", linewidth=0.8)
        ax.set_xlabel("Experiment B area (µm²)")
        ax.set_ylabel("Experiment A area (µm²)")
        ax.set_title("Paired area of matched RGB and hematoxylin objects")
        fig.tight_layout()
        save_fig(fig, "paired_area_A_vs_B")

    # Educational IoU/Dice illustration and synthetic cell diagram.
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2))
    canvas = np.zeros((80, 80, 3), dtype=np.uint8)
    canvas[20:55, 20:55] = (0, 180, 180)
    canvas[30:65, 30:65] = np.maximum(canvas[30:65, 30:65], (180, 180, 0))
    axes[0].imshow(canvas)
    axes[0].set_title("Two masks: IoU = intersection / union")
    axes[0].axis("off")
    cell = np.ones((80, 80, 3), dtype=np.uint8) * 230
    yy, xx = np.ogrid[:80, :80]
    whole = (yy - 40) ** 2 + (xx - 40) ** 2 <= 28 ** 2
    nucleus = (yy - 40) ** 2 + (xx - 40) ** 2 <= 12 ** 2
    expanded = (yy - 40) ** 2 + (xx - 40) ** 2 <= 18 ** 2
    cell[whole] = (230, 170, 180)
    cell[nucleus] = (90, 50, 120)
    axes[1].imshow(cell)
    axes[1].contour(whole, colors="magenta", linewidths=0.8)
    axes[1].contour(nucleus, colors="cyan", linewidths=0.8)
    axes[1].contour(expanded, colors="yellow", linewidths=0.8)
    axes[1].set_title("Nucleus cyan, expanded yellow, whole cell magenta")
    axes[1].axis("off")
    fig.tight_layout()
    save_fig(fig, "iou_and_synthetic_cell")

    # Small gallery of automatically selected candidates, not confirmed errors.
    if gallery_candidates:
        cand = pd.DataFrame(gallery_candidates)
        picks = {
            "nearly_identical": cand.sort_values("iou", ascending=False).head(1),
            "rgb_extends_beyond_hematoxylin": cand.sort_values("frac_a_outside_b", ascending=False).head(1),
            "hematoxylin_extends_beyond_rgb": cand.sort_values("frac_b_outside_a", ascending=False).head(1),
        }
        fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.2))
        for ax, (name, subset) in zip(axes, picks.items()):
            row = subset.iloc[0]
            field = row.field
            rgb = np.array(Image.open(CROP_DIR / f"{field}_40x.png").convert("RGB"))
            a = filter_field(rgb, np.load(EXISTING / f"{field}_rgb_masks.npy"))
            b = filter_field(rgb, np.load(EXISTING / f"{field}_hematoxylin_masks.npy"))
            vis = overlay_boundaries(rgb, a, COLORS["A"])
            vis = vis.copy()
            vis[find_boundaries(b > 0, mode="outer")] = COLORS["B"]
            props = [p for p in regionprops(a) if p.label == int(row.label_a)]
            cy, cx = props[0].centroid if props else (512, 512)
            ax.imshow(crop_around(vis, cy, cx, half=40))
            ax.set_title(name.replace("_", " "), fontsize=8)
            ax.axis("off")
        fig.suptitle("Automatically selected candidates for visual review, not confirmed errors")
        fig.tight_layout()
        save_fig(fig, "candidate_gallery", FIG / "galleries")

    write_json(
        ROOT / "experiments" / "nuclear_vs_cell" / "analysis_manifest.json",
        {"created_utc": utc_now(), "fields": FIELDS, "min_area_px": MIN_AREA},
    )
    print(pooled.to_string(index=False))
    if (TABLES / "matched_region_stain_summary.csv").exists():
        print(pd.read_csv(TABLES / "matched_region_stain_summary.csv").to_string(index=False))


if __name__ == "__main__":
    main()
