#!/usr/bin/env python3
"""Filter native 40x masks, extract features, and save full-resolution figures."""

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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from he_mini.cache import fingerprint_array, fingerprint_file, utc_now, write_json
from he_mini.features import extract_feature_matrix
from he_mini.morphology import morphology_subset, tissue_mask
from he_mini.paths import load_metadata
from he_mini.segmentation import filter_masks
from he_mini.stains import cellpose_inputs, to_uint8
from he_mini.visualization import add_scale_bar_rgb, overlay_boundaries, overlay_centroids, overlay_masks, save_png
import resolution_utils as ru

META = load_metadata()
ROI_DIR = ROOT / "rois" / "native_40x"
MASK_DIR = ROOT / "results" / "segmentation"
FEATURE_DIR = ROOT / "results" / "features"
FIG = ROOT / "figures"
FEATURE_DIR.mkdir(parents=True, exist_ok=True)


def process_rois() -> pd.DataFrame:
    frames = []
    summaries = []
    mpp = float(META["native_mpp_um"])
    for roi_id in ("ROI_1", "ROI_2"):
        print(f"processing {roi_id}", flush=True)
        rgb = np.array(Image.open(ROI_DIR / f"{roi_id}_40x.png").convert("RGB"))
        raw = np.load(MASK_DIR / f"{roi_id}_raw_masks.npy")
        filtered, _, counts = filter_masks(rgb, raw, min_area_px=100)
        np.save(MASK_DIR / f"{roi_id}_filtered_masks.npy", filtered)
        print(f"{roi_id} filtered", counts, flush=True)
        origin = tuple(META[roi_id]["level0_xy"])
        features = extract_feature_matrix(rgb, filtered, mpp, roi_id, origin)
        print(f"{roi_id} features extracted", len(features), flush=True)
        features.to_csv(FEATURE_DIR / f"{roi_id}_features.csv", index=False)
        try:
            features.to_parquet(FEATURE_DIR / f"{roi_id}_features.parquet", index=False)
        except Exception as exc:
            print("parquet skipped", exc)
        frames.append(features)
        tissue = tissue_mask(rgb)
        tissue_mm2 = float(tissue.sum()) * (mpp ** 2) / 1e6
        morph = morphology_subset(features)
        summaries.append(
            {
                "roi_id": roi_id,
                **counts,
                "tissue_mm2": tissue_mm2,
                "tissue_fraction": float(tissue.mean()),
                "nuclei_per_mm2": counts["n_retained"] / tissue_mm2 if tissue_mm2 else np.nan,
                "median_area_um2": float(morph.area_um2.median()),
                "median_diameter_um": float(morph.equivalent_diameter_um.median()),
                "mask_fingerprint": fingerprint_array(filtered),
                "image_fingerprint": fingerprint_file(ROI_DIR / f"{roi_id}_40x.png"),
            }
        )
        # native-resolution exports
        out = FIG / "03_nuclear_segmentation" / "full_resolution"
        stains = cellpose_inputs(rgb)
        save_png(out / f"{roi_id}_HE_40x.png", add_scale_bar_rgb(rgb, mpp, 200))
        save_png(out / f"{roi_id}_cellpose_boundaries_40x.png", overlay_boundaries(rgb, filtered))
        save_png(out / f"{roi_id}_cellpose_masks_40x.png", overlay_masks(rgb, filtered))
        save_png(out / f"{roi_id}_hematoxylin.png", to_uint8(stains["display_hematoxylin"]))
        save_png(out / f"{roi_id}_eosin.png", to_uint8(stains["display_eosin"]))
        cents = features[["centroid_x", "centroid_y"]].to_numpy()
        save_png(out / f"{roi_id}_nuclear_centroids_40x.png", overlay_centroids(rgb, cents))
        np.save(ROOT / "results" / "stains" / f"{roi_id}_hematoxylin_od.npy", stains["hematoxylin_od"])
        np.save(ROOT / "results" / "stains" / f"{roi_id}_eosin_od.npy", stains["eosin_od"])
        print(roi_id, counts, "features", len(features), flush=True)
        features.to_csv(FEATURE_DIR / f"{roi_id}_features.csv", index=False)
    all_features = pd.concat(frames, ignore_index=True)
    all_features.to_csv(FEATURE_DIR / "all_features.csv", index=False)
    try:
        all_features.to_parquet(FEATURE_DIR / "all_features.parquet", index=False)
    except Exception as exc:
        print("combined parquet skipped", exc)
    write_json(FEATURE_DIR / "feature_metadata.json", {
        "created_utc": utc_now(),
        "mpp_um": mpp,
        "primary_perimeter": "crofton",
        "haralick_levels": 32,
        "haralick_channel": "hematoxylin_od",
        "summaries": summaries,
    })
    pd.DataFrame(summaries).to_csv(FEATURE_DIR / "segmentation_qc_summary.csv", index=False)
    return all_features


def save_experiment_figures() -> None:
    # Resolution comparison figures from cached 20x/40x crops.
    out1 = FIG / "01_resolution_comparison"
    (out1 / "full_resolution").mkdir(parents=True, exist_ok=True)
    (out1 / "previews").mkdir(parents=True, exist_ok=True)
    for field in ["r1_dense_lymph", "r1_epithelial_vessel", "r1_sparse_rbc", "r2_stroma_sparse", "r2_dense_fold"]:
        img20 = np.array(Image.open(ROOT / "experiments/resolution_compare/crops" / f"{field}_20x.png"))
        img40 = np.array(Image.open(ROOT / "experiments/resolution_compare/crops" / f"{field}_40x.png"))
        mask_a = np.load(ROOT / "experiments/resolution_compare/outputs" / f"{field}_20x_diam25_masks.npy")
        mask_c = np.load(ROOT / "experiments/resolution_compare/outputs" / f"{field}_40x_diam50_masks.npy")
        save_png(out1 / "full_resolution" / f"{field}_20x_HE.png", img20)
        save_png(out1 / "full_resolution" / f"{field}_40x_HE.png", img40)
        save_png(out1 / "full_resolution" / f"{field}_A_boundaries.png", overlay_boundaries(img20, mask_a))
        save_png(out1 / "full_resolution" / f"{field}_C_boundaries.png", overlay_boundaries(img40, mask_c))

    # Stain comparison figures
    out2 = FIG / "02_stain_comparison"
    (out2 / "full_resolution").mkdir(parents=True, exist_ok=True)
    (out2 / "previews").mkdir(parents=True, exist_ok=True)
    for field in ["r1_dense_lymph", "r1_epithelial_vessel", "r1_sparse_rbc", "r2_stroma_sparse"]:
        rgb = np.array(Image.open(ROOT / "experiments/resolution_compare/crops" / f"{field}_40x.png"))
        stains = cellpose_inputs(rgb)
        save_png(out2 / "full_resolution" / f"{field}_HE.png", rgb)
        save_png(out2 / "full_resolution" / f"{field}_hematoxylin.png", to_uint8(stains["display_hematoxylin"]))
        save_png(out2 / "full_resolution" / f"{field}_eosin.png", to_uint8(stains["display_eosin"]))
        for exp in ["rgb", "hematoxylin", "grayscale"]:
            mask = np.load(ROOT / "experiments/stain_compare/masks" / f"{field}_{exp}_masks.npy")
            save_png(out2 / "full_resolution" / f"{field}_{exp}_boundaries.png", overlay_boundaries(rgb, mask))

    # Dedicated RBC comparison figure
    field = "r1_sparse_rbc"
    rgb = np.array(Image.open(ROOT / "experiments/resolution_compare/crops" / f"{field}_40x.png"))
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6))
    axes[0].imshow(rgb)
    axes[0].set_title("H&E")
    for ax, exp in zip(axes[1:], ["rgb", "hematoxylin", "grayscale"]):
        mask = np.load(ROOT / "experiments/stain_compare/masks" / f"{field}_{exp}_masks.npy")
        ax.imshow(overlay_boundaries(rgb, mask))
        ax.set_title(exp)
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out2 / "full_resolution" / "rbc_lumen_segmentation_comparison.png", dpi=300)
    fig.savefig(out2 / "previews" / "rbc_lumen_segmentation_comparison.png", dpi=120)
    plt.close(fig)


def candidate_table(features: pd.DataFrame) -> None:
    morph = morphology_subset(features).copy()
    groups = []
    small = morph[(morph.equivalent_diameter_um <= morph.equivalent_diameter_um.quantile(0.25)) & (morph.hematoxylin_od_mean >= morph.hematoxylin_od_mean.quantile(0.6))]
    large = morph[(morph.equivalent_diameter_um >= morph.equivalent_diameter_um.quantile(0.75)) & (morph.hematoxylin_od_mean <= morph.hematoxylin_od_mean.quantile(0.4))]
    elong = morph[morph.eccentricity >= morph.eccentricity.quantile(0.9)]
    for name, subset, n in [
        ("small_round_dark", small, 10),
        ("larger_lightly_stained", large, 10),
        ("elongated", elong, 10),
    ]:
        take = subset.sample(n=min(n, len(subset)), random_state=42) if len(subset) else subset
        take = take.copy()
        take["candidate_group"] = name
        groups.append(take)
    cols = [
        "candidate_group", "roi_id", "label", "slide_x", "slide_y", "area_um2",
        "equivalent_diameter_um", "hematoxylin_od_mean", "eccentricity", "circularity",
    ]
    table = pd.concat(groups, ignore_index=True)[cols]
    out = ROOT / "results" / "validation"
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "manual_validation_candidates.csv", index=False)
    print("candidates", len(table))


def eda_and_montages(features: pd.DataFrame) -> None:
    out = FIG / "04_feature_extraction"
    (out / "full_resolution").mkdir(parents=True, exist_ok=True)
    (out / "previews").mkdir(parents=True, exist_ok=True)
    morph = morphology_subset(features)
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    plots = [
        ("area_um2", "Area (µm²)"),
        ("equivalent_diameter_um", "Diameter (µm)"),
        ("circularity", "Circularity"),
        ("eccentricity", "Eccentricity"),
        ("hematoxylin_od_mean", "Hematoxylin OD"),
        ("haralick_entropy", "Haralick entropy"),
    ]
    for ax, (col, title) in zip(axes.ravel(), plots):
        for roi, sub in morph.groupby("roi_id"):
            ax.hist(sub[col].dropna(), bins=40, histtype="step", density=True, label=roi)
        ax.set_title(title)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "full_resolution" / "feature_histograms.png", dpi=300)
    fig.savefig(out / "previews" / "feature_histograms.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(morph.area_um2, morph.hematoxylin_od_mean, s=2, alpha=0.25)
    ax.set_xlabel("Area (µm²)")
    ax.set_ylabel("Mean hematoxylin OD")
    fig.tight_layout()
    fig.savefig(out / "full_resolution" / "area_vs_hematoxylin.png", dpi=300)
    plt.close(fig)

    # Montages from ROI_1
    rgb = np.array(Image.open(ROI_DIR / "ROI_1_40x.png").convert("RGB"))
    masks = np.load(MASK_DIR / "ROI_1_filtered_masks.npy")
    roi = morph[morph.roi_id == "ROI_1"]
    specs = [
        ("area_um2", [0.05, 0.25, 0.5, 0.75, 0.95], "area"),
        ("circularity", [0.1, 0.5, 0.9], "circularity"),
        ("eccentricity", [0.1, 0.5, 0.9], "eccentricity"),
        ("hematoxylin_od_mean", [0.1, 0.5, 0.9], "hematoxylin"),
        ("haralick_entropy", [0.1, 0.9], "entropy"),
    ]
    for col, quantiles, tag in specs:
        valid = roi.dropna(subset=[col])
        fig, axes = plt.subplots(1, len(quantiles), figsize=(2.4 * len(quantiles), 2.6))
        if len(quantiles) == 1:
            axes = [axes]
        for ax, q in zip(axes, quantiles):
            target = valid[col].quantile(q)
            row = valid.iloc[(valid[col] - target).abs().argmin()]
            cy, cx = int(row.centroid_y), int(row.centroid_x)
            y0, x0 = max(0, cy - 32), max(0, cx - 32)
            crop = rgb[y0:y0+64, x0:x0+64]
            mask = masks[y0:y0+64, x0:x0+64]
            ax.imshow(overlay_boundaries(crop, mask == int(row.label)))
            ax.set_title(f"ID {int(row.label)}\n{col}={row[col]:.2f}", fontsize=8)
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(out / "full_resolution" / f"montage_{tag}.png", dpi=300)
        fig.savefig(out / "previews" / f"montage_{tag}.png", dpi=120)
        plt.close(fig)


def main() -> None:
    (ROOT / "results" / "stains").mkdir(parents=True, exist_ok=True)
    features = process_rois()
    save_experiment_figures()
    candidate_table(features)
    eda_and_montages(features)
    print("done", len(features))


if __name__ == "__main__":
    main()
