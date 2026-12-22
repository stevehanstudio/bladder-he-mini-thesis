#!/usr/bin/env python3
"""Compare Cellpose-SAM nuclear segmentation at 20x and native 40x.

Crops cover identical physical tissue. The main mini-thesis pipeline is not modified.
"""

from __future__ import annotations

import json
import resource
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import openslide
import pandas as pd
from cellpose import models
from PIL import Image
from skimage.measure import regionprops
from skimage.segmentation import find_boundaries

ROOT = Path(__file__).resolve().parents[1]
META = json.loads((ROOT / "roi_metadata.json").read_text())
OUT = Path(__file__).resolve().parent / "resolution_compare" / "outputs"
CROP_DIR = Path(__file__).resolve().parent / "resolution_compare" / "crops"
OUT.mkdir(parents=True, exist_ok=True)
CROP_DIR.mkdir(parents=True, exist_ok=True)

SLIDE_PATH = Path(META["slide_path"])
MPP_40 = float(META["native_mpp_um"])
MPP_20 = float(META["export_mpp_um"])
CROP_20 = 512
CROP_40 = 1024
MIN_AREA = {"20x": 25, "40x": 100}

# 20x pixel origins within the existing 2048 x 2048 ROI exports.
CROPS = [
    {
        "id": "r1_dense_lymph",
        "roi": "ROI_1",
        "xy20": (512, 1536),
        "purpose": "densely packed lymphocyte-like nuclei and vessels",
    },
    {
        "id": "r1_epithelial_vessel",
        "roi": "ROI_1",
        "xy20": (512, 512),
        "purpose": "larger epithelial-like nuclei, stroma, and a vessel",
    },
    {
        "id": "r1_sparse_rbc",
        "roi": "ROI_1",
        "xy20": (0, 0),
        "purpose": "sparse tissue, vessel lumen, and red blood cells",
    },
    {
        "id": "r2_dense_fold",
        "roi": "ROI_2",
        "xy20": (1024, 512),
        "purpose": "dense lymphocyte-like aggregate, vessels, and a tissue fold",
    },
    {
        "id": "r2_mixed_nuclei",
        "roi": "ROI_2",
        "xy20": (1024, 1024),
        "purpose": "mixed dense and sparse nuclei with vessels",
    },
    {
        "id": "r2_stroma_sparse",
        "roi": "ROI_2",
        "xy20": (0, 1536),
        "purpose": "elongated stromal nuclei and sparse tissue",
    },
]

EXPERIMENTS = [
    {"id": "A", "resolution": "20x", "diameter": 25, "label": "20x_diam25"},
    {"id": "B", "resolution": "20x", "diameter": None, "label": "20x_diamNone"},
    {"id": "C", "resolution": "40x", "diameter": 50, "label": "40x_diam50"},
    {"id": "D", "resolution": "40x", "diameter": None, "label": "40x_diamNone"},
]


def peak_rss_mb() -> float:
    # Linux ru_maxrss is kilobytes.
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def tissue_mask(img: np.ndarray) -> np.ndarray:
    return img.mean(axis=2) < 230


def extract_crop_pair(slide: openslide.OpenSlide, crop: dict) -> dict[str, np.ndarray]:
    roi = META[crop["roi"]]
    x20, y20 = crop["xy20"]
    x40 = int(roi["level0_xy"][0] + x20 * 2)
    y40 = int(roi["level0_xy"][1] + y20 * 2)
    img40 = np.array(slide.read_region((x40, y40), 0, (CROP_40, CROP_40)).convert("RGB"))
    img20 = np.array(Image.fromarray(img40).resize((CROP_20, CROP_20), Image.Resampling.LANCZOS))
    Image.fromarray(img20).save(CROP_DIR / f"{crop['id']}_20x.png")
    Image.fromarray(img40).save(CROP_DIR / f"{crop['id']}_40x.png")
    return {"20x": img20, "40x": img40, "level0_xy": (x40, y40)}


def filter_masks(img: np.ndarray, masks: np.ndarray, min_area: int) -> tuple[np.ndarray, pd.DataFrame]:
    tissue = tissue_mask(img)
    rows = []
    keep = np.zeros_like(masks)
    next_label = 1
    for region in regionprops(masks):
        y, x = region.centroid
        yi, xi = int(round(y)), int(round(x))
        if not (0 <= yi < img.shape[0] and 0 <= xi < img.shape[1]):
            continue
        if not tissue[yi, xi]:
            continue
        if region.area < min_area:
            continue
        keep[masks == region.label] = next_label
        rows.append(
            {
                "label": next_label,
                "area_px": int(region.area),
                "centroid_y": float(region.centroid[0]),
                "centroid_x": float(region.centroid[1]),
                "eccentricity": float(region.eccentricity),
            }
        )
        next_label += 1
    return keep, pd.DataFrame(rows)


def summarize_objects(df: pd.DataFrame, img: np.ndarray, mpp: float) -> dict:
    tissue = tissue_mask(img)
    tissue_mm2 = float(tissue.sum()) * (mpp ** 2) / 1e6
    if df.empty:
        return {
            "n_retained": 0,
            "tissue_mm2": tissue_mm2,
            "nuclei_per_mm2": 0.0,
            "median_area_um2": None,
            "median_equiv_diameter_um": None,
        }
    area_um2 = df["area_px"] * (mpp ** 2)
    diam_um = 2.0 * np.sqrt(area_um2 / np.pi)
    return {
        "n_retained": int(len(df)),
        "tissue_mm2": tissue_mm2,
        "nuclei_per_mm2": float(len(df) / tissue_mm2) if tissue_mm2 else 0.0,
        "median_area_um2": float(area_um2.median()),
        "median_equiv_diameter_um": float(diam_um.median()),
        "p25_equiv_diameter_um": float(diam_um.quantile(0.25)),
        "p75_equiv_diameter_um": float(diam_um.quantile(0.75)),
        "area_um2": area_um2.tolist(),
        "diam_um": diam_um.tolist(),
    }


def save_overlay_panel(img: np.ndarray, masks: np.ndarray, path: Path, title: str) -> None:
    bounds = find_boundaries(masks, mode="outer")
    overlay = img.copy()
    overlay[bounds] = (255, 255, 0)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(img)
    axes[0].set_title("H&E")
    axes[1].imshow(img)
    axes[1].imshow(np.ma.masked_where(masks == 0, masks), cmap="nipy_spectral", alpha=0.45)
    axes[1].set_title("Mask overlay")
    axes[2].imshow(overlay)
    axes[2].set_title("Boundaries")
    for ax in axes:
        ax.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def save_zoom(img: np.ndarray, masks: np.ndarray, path: Path, title: str, box: tuple[int, int, int]) -> None:
    x, y, size = box
    crop = img[y : y + size, x : x + size]
    mask = masks[y : y + size, x : x + size]
    bounds = find_boundaries(mask, mode="outer")
    overlay = crop.copy()
    overlay[bounds] = (255, 255, 0)
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    axes[0].imshow(crop)
    axes[0].set_title("H&E zoom")
    axes[1].imshow(overlay)
    axes[1].set_title("Boundary zoom")
    for ax in axes:
        ax.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_distribution_plot(records: list[dict], path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for rec in records:
        if not rec["diam_um"]:
            continue
        label = f"{rec['crop_id']} {rec['experiment']}"
        axes[0].hist(rec["area_um2"], bins=30, histtype="step", label=label, density=True)
        axes[1].hist(rec["diam_um"], bins=30, histtype="step", label=label, density=True)
    axes[0].set_xlabel("Nuclear area (µm²)")
    axes[0].set_ylabel("Density")
    axes[0].set_title("Nuclear area")
    axes[1].set_xlabel("Equivalent diameter (µm)")
    axes[1].set_title("Equivalent diameter")
    axes[1].legend(fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main() -> None:
    slide = openslide.OpenSlide(str(SLIDE_PATH))
    model = models.CellposeModel(gpu=False)
    crop_images = {}
    crop_meta = []
    for crop in CROPS:
        pair = extract_crop_pair(slide, crop)
        crop_images[crop["id"]] = pair
        crop_meta.append(
            {
                **crop,
                "level0_xy": list(pair["level0_xy"]),
                "size_20x": [CROP_20, CROP_20],
                "size_40x": [CROP_40, CROP_40],
                "field_width_um": CROP_20 * MPP_20,
            }
        )

    rows = []
    dist_records = []
    for crop in CROPS:
        pair = crop_images[crop["id"]]
        for exp in EXPERIMENTS:
            img = pair[exp["resolution"]]
            mpp = MPP_20 if exp["resolution"] == "20x" else MPP_40
            min_area = MIN_AREA[exp["resolution"]]
            t0 = time.perf_counter()
            rss0 = peak_rss_mb()
            masks_raw = model.eval(
                img,
                diameter=exp["diameter"],
                channel_axis=-1,
            )[0].astype(np.int32)
            runtime_s = time.perf_counter() - t0
            rss1 = peak_rss_mb()
            masks, df = filter_masks(img, masks_raw, min_area)
            stats = summarize_objects(df, img, mpp)
            stem = f"{crop['id']}_{exp['label']}"
            np.save(OUT / f"{stem}_masks.npy", masks)
            df.to_csv(OUT / f"{stem}_objects.csv", index=False)
            save_overlay_panel(
                img,
                masks,
                OUT / f"{stem}_overlay.png",
                f"{crop['id']} | {exp['id']} {exp['label']} | n={stats['n_retained']}",
            )
            zoom_size = 128 if exp["resolution"] == "20x" else 256
            save_zoom(
                img,
                masks,
                OUT / f"{stem}_zoom.png",
                f"{crop['id']} | {exp['label']} packed-nuclei zoom",
                (img.shape[1] // 2 - zoom_size // 2, img.shape[0] // 2 - zoom_size // 2, zoom_size),
            )
            row = {
                "crop_id": crop["id"],
                "purpose": crop["purpose"],
                "experiment": exp["id"],
                "resolution": exp["resolution"],
                "diameter": exp["diameter"] if exp["diameter"] is not None else "None",
                "n_detected": int(masks_raw.max()),
                "n_retained": stats["n_retained"],
                "tissue_mm2": stats["tissue_mm2"],
                "nuclei_per_mm2": stats["nuclei_per_mm2"],
                "median_area_um2": stats["median_area_um2"],
                "median_equiv_diameter_um": stats["median_equiv_diameter_um"],
                "p25_equiv_diameter_um": stats.get("p25_equiv_diameter_um"),
                "p75_equiv_diameter_um": stats.get("p75_equiv_diameter_um"),
                "runtime_s": runtime_s,
                "peak_rss_mb": rss1,
                "rss_delta_mb": rss1 - rss0,
                "min_area_px": min_area,
                "mpp_um": mpp,
                "cellpose_min_size_default": 15,
            }
            rows.append(row)
            dist_records.append(
                {
                    "crop_id": crop["id"],
                    "experiment": exp["id"],
                    "area_um2": stats.get("area_um2", []),
                    "diam_um": stats.get("diam_um", []),
                }
            )
            print(json.dumps({k: row[k] for k in row if k != "purpose"}), flush=True)

    results = pd.DataFrame(rows)
    results.to_csv(OUT / "resolution_metrics.csv", index=False)
    summary = {
        "slide": META["slide"],
        "cellpose_version": "4.0.9",
        "model": "CellposeModel default CPSAM",
        "gpu": False,
        "mpp_40_um": MPP_40,
        "mpp_20_um": MPP_20,
        "crops": crop_meta,
        "experiments": EXPERIMENTS,
        "metrics": rows,
        "note": "Main pipeline was not modified. QuPath nuclear annotations were not available.",
    }
    (OUT / "resolution_summary.json").write_text(json.dumps(summary, indent=2))
    save_distribution_plot(dist_records, OUT / "diameter_area_distributions.png")

    grouped = (
        results.groupby(["experiment", "resolution", "diameter"], as_index=False)
        .agg(
            n_crops=("crop_id", "count"),
            median_n_retained=("n_retained", "median"),
            mean_nuclei_per_mm2=("nuclei_per_mm2", "mean"),
            median_area_um2=("median_area_um2", "median"),
            median_equiv_diameter_um=("median_equiv_diameter_um", "median"),
            total_runtime_s=("runtime_s", "sum"),
            max_peak_rss_mb=("peak_rss_mb", "max"),
        )
    )
    grouped.to_csv(OUT / "resolution_metrics_by_experiment.csv", index=False)
    print(grouped.to_string(index=False))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
