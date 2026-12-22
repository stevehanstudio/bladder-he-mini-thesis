"""Reusable helpers for the 20x versus 40x resolution-comparison notebook.

The main mini-thesis pipeline is not imported or modified here.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.optimize import linear_sum_assignment
from skimage.color import rgb2gray
from skimage.measure import label, regionprops, regionprops_table
from skimage.segmentation import find_boundaries
from scipy.ndimage import binary_fill_holes

ROOT = Path(__file__).resolve().parents[1]
META_PATH = ROOT / "roi_metadata.json"
CACHE_DIR = Path(__file__).resolve().parent / "resolution_compare" / "notebook_cache"
CROP_DIR = Path(__file__).resolve().parent / "resolution_compare" / "crops"
LEGACY_OUT = Path(__file__).resolve().parent / "resolution_compare" / "outputs"

CROP_20 = 512
CROP_40 = 1024
MIN_AREA = {"20x": 25, "40x": 100}

CROPS = [
    {
        "id": "r1_dense_lymph",
        "roi": "ROI_1",
        "xy20": (512, 1536),
        "purpose": "Densely packed lymphocyte-like nuclei and vessels",
    },
    {
        "id": "r1_epithelial_vessel",
        "roi": "ROI_1",
        "xy20": (512, 512),
        "purpose": "Larger epithelial-like nuclei, stroma, and a vessel",
    },
    {
        "id": "r1_sparse_rbc",
        "roi": "ROI_1",
        "xy20": (0, 0),
        "purpose": "Sparse tissue, vessel lumen, and red blood cells",
    },
    {
        "id": "r2_dense_fold",
        "roi": "ROI_2",
        "xy20": (1024, 512),
        "purpose": "Dense lymphocyte-like aggregate, vessels, and a tissue fold",
    },
    {
        "id": "r2_mixed_nuclei",
        "roi": "ROI_2",
        "xy20": (1024, 1024),
        "purpose": "Mixed dense and sparse nuclei with vessels",
    },
    {
        "id": "r2_stroma_sparse",
        "roi": "ROI_2",
        "xy20": (0, 1536),
        "purpose": "Elongated stromal nuclei and sparse tissue",
    },
]

EXPERIMENTS = [
    {"id": "A", "resolution": "20x", "diameter": 25, "label": "20x_diam25"},
    {"id": "B", "resolution": "20x", "diameter": None, "label": "20x_diamNone"},
    {"id": "C", "resolution": "40x", "diameter": 50, "label": "40x_diam50"},
    {"id": "D", "resolution": "40x", "diameter": None, "label": "40x_diamNone"},
]

ZOOM_BOXES = {
    "r1_dense_lymph": {"kind": "packed lymphocyte-like nuclei", "20x": (180, 180, 128), "40x": (360, 360, 256)},
    "r1_epithelial_vessel": {"kind": "larger epithelial-like nuclei", "20x": (40, 20, 128), "40x": (80, 40, 256)},
    "r1_sparse_rbc": {"kind": "vessel lumen and red blood cells", "20x": (160, 160, 160), "40x": (320, 320, 320)},
    "r2_dense_fold": {"kind": "tissue fold and packed nuclei", "20x": (140, 140, 160), "40x": (280, 280, 320)},
    "r2_mixed_nuclei": {"kind": "mixed nuclear sizes", "20x": (192, 192, 128), "40x": (384, 384, 256)},
    "r2_stroma_sparse": {"kind": "elongated stromal nuclei", "20x": (160, 160, 160), "40x": (320, 320, 320)},
}


def load_metadata() -> dict:
    return json.loads(META_PATH.read_text())


def experiment_by_id(exp_id: str) -> dict:
    return next(exp for exp in EXPERIMENTS if exp["id"] == exp_id)


def crop_by_id(crop_id: str) -> dict:
    return next(crop for crop in CROPS if crop["id"] == crop_id)


def mpp_for(resolution: str, meta: dict) -> float:
    return float(meta["export_mpp_um"] if resolution == "20x" else meta["native_mpp_um"])


def tissue_mask(img: np.ndarray, threshold: int = 230) -> np.ndarray:
    return img.mean(axis=2) < threshold


def cache_stem(crop_id: str, exp: dict) -> str:
    return f"{crop_id}_{exp['label']}"


def expected_cache_record(crop_id: str, exp: dict, meta: dict) -> dict:
    return {
        "crop_id": crop_id,
        "experiment": exp["id"],
        "resolution": exp["resolution"],
        "diameter": exp["diameter"],
        "model": "CellposeModel_default_CPSAM",
        "cellpose_version": "4.0.9",
        "channel_axis": -1,
        "normalize": True,
        "flow_threshold": 0.4,
        "cellprob_threshold": 0.0,
        "min_size": 15,
        "min_area_px": MIN_AREA[exp["resolution"]],
        "mpp_um": mpp_for(exp["resolution"], meta),
        "gpu": False,
    }


def cache_matches(record: dict, expected: dict) -> bool:
    keys = [
        "crop_id",
        "experiment",
        "resolution",
        "diameter",
        "model",
        "min_area_px",
        "mpp_um",
        "channel_axis",
        "flow_threshold",
        "cellprob_threshold",
        "min_size",
    ]
    return all(record.get(k) == expected.get(k) for k in keys)


def load_cached_image(crop_id: str, resolution: str) -> np.ndarray | None:
    path = CROP_DIR / f"{crop_id}_{resolution}.png"
    if not path.exists():
        return None
    return np.array(Image.open(path).convert("RGB"))


def load_cached_masks(crop_id: str, exp: dict) -> np.ndarray | None:
    notebook_path = CACHE_DIR / f"{cache_stem(crop_id, exp)}_masks.npy"
    legacy_path = LEGACY_OUT / f"{cache_stem(crop_id, exp)}_masks.npy"
    path = notebook_path if notebook_path.exists() else legacy_path
    if not path.exists():
        return None
    return np.load(path)


def filter_masks(img: np.ndarray, masks: np.ndarray, min_area: int) -> tuple[np.ndarray, pd.DataFrame, dict]:
    """Keep tissue objects at or above the physical minimum area.

    Returns the relabeled mask, a table of retained objects, and exclusion counts.
    """
    tissue = tissue_mask(img)
    keep = np.zeros_like(masks, dtype=np.int32)
    rows = []
    counts = {
        "n_detected": int(masks.max()),
        "removed_background": 0,
        "removed_small": 0,
        "removed_boundary_touching": 0,
        "retained_boundary_touching": 0,
    }
    next_label = 1
    height, width = masks.shape
    for region in regionprops(masks):
        y, x = region.centroid
        yi, xi = int(round(y)), int(round(x))
        touches_boundary = (
            region.bbox[0] == 0
            or region.bbox[1] == 0
            or region.bbox[2] == height
            or region.bbox[3] == width
        )
        if not (0 <= yi < height and 0 <= xi < width) or not tissue[yi, xi]:
            counts["removed_background"] += 1
            continue
        if region.area < min_area:
            counts["removed_small"] += 1
            continue
        keep[masks == region.label] = next_label
        if touches_boundary:
            counts["retained_boundary_touching"] += 1
        rows.append(
            {
                "label": next_label,
                "area_px": int(region.area),
                "centroid_y": float(region.centroid[0]),
                "centroid_x": float(region.centroid[1]),
                "touches_boundary": bool(touches_boundary),
            }
        )
        next_label += 1
    counts["n_retained"] = int(len(rows))
    counts["n_removed"] = counts["n_detected"] - counts["n_retained"]
    counts["pct_removed"] = (
        100.0 * counts["n_removed"] / counts["n_detected"] if counts["n_detected"] else 0.0
    )
    return keep, pd.DataFrame(rows), counts


def extract_morphology(masks: np.ndarray, mpp: float) -> pd.DataFrame:
    if masks.max() == 0:
        return pd.DataFrame()
    table = regionprops_table(
        masks,
        properties=(
            "label",
            "area",
            "perimeter",
            "eccentricity",
            "solidity",
            "major_axis_length",
            "minor_axis_length",
            "centroid",
            "bbox",
        ),
    )
    df = pd.DataFrame(table)
    df["area_um2"] = df["area"] * (mpp ** 2)
    df["equivalent_diameter_um"] = 2.0 * np.sqrt(df["area_um2"] / np.pi)
    df["perimeter_um"] = df["perimeter"] * mpp
    df["major_axis_um"] = df["major_axis_length"] * mpp
    df["minor_axis_um"] = df["minor_axis_length"] * mpp
    peri = df["perimeter"].replace(0, np.nan)
    df["circularity"] = 4.0 * np.pi * df["area"] / (peri ** 2)
    df["aspect_ratio"] = df["major_axis_length"] / df["minor_axis_length"].replace(0, np.nan)
    height, width = masks.shape
    df["touches_boundary"] = (
        (df["bbox-0"] == 0)
        | (df["bbox-1"] == 0)
        | (df["bbox-2"] == height)
        | (df["bbox-3"] == width)
    )
    return df


def add_scale_bar(ax, mpp: float, length_um: float = 20.0, color: str = "black") -> None:
    img = ax.images[0].get_array()
    height = img.shape[0]
    px = length_um / mpp
    x0, y0 = 8, height - 12
    ax.plot([x0, x0 + px], [y0, y0], color=color, lw=2, solid_capstyle="butt")
    ax.text(x0, y0 - 4, f"{length_um:.0f} µm", color=color, fontsize=8)


def boundary_overlay(img: np.ndarray, masks: np.ndarray, color=(255, 255, 0)) -> np.ndarray:
    overlay = img.copy()
    overlay[find_boundaries(masks, mode="outer")] = color
    return overlay


def upsample_mask_to_40x(mask20: np.ndarray) -> np.ndarray:
    return np.repeat(np.repeat(mask20, 2, axis=0), 2, axis=1)


def match_masks(mask_a: np.ndarray, mask_b: np.ndarray, max_distance_px: float = 20.0) -> pd.DataFrame:
    """Match nuclei by centroid distance and compute IoU on a shared pixel grid."""
    props_a = regionprops(mask_a)
    props_b = regionprops(mask_b)
    if not props_a or not props_b:
        return pd.DataFrame()
    cents_a = np.array([p.centroid for p in props_a])
    cents_b = np.array([p.centroid for p in props_b])
    dist = np.linalg.norm(cents_a[:, None, :] - cents_b[None, :, :], axis=2)
    cost = dist.copy()
    cost[dist > max_distance_px] = 1e6
    row_ind, col_ind = linear_sum_assignment(cost)
    rows = []
    for i, j in zip(row_ind, col_ind):
        if dist[i, j] > max_distance_px:
            continue
        ra, rb = props_a[i].bbox, props_b[j].bbox
        r0 = min(ra[0], rb[0])
        c0 = min(ra[1], rb[1])
        r1 = max(ra[2], rb[2])
        c1 = max(ra[3], rb[3])
        a = mask_a[r0:r1, c0:c1] == props_a[i].label
        b = mask_b[r0:r1, c0:c1] == props_b[j].label
        inter = np.logical_and(a, b).sum()
        union = np.logical_or(a, b).sum()
        rows.append(
            {
                "label_a": int(props_a[i].label),
                "label_b": int(props_b[j].label),
                "centroid_distance_px": float(dist[i, j]),
                "iou": float(inter / union) if union else 0.0,
                "area_a_px": int(props_a[i].area),
                "area_b_px": int(props_b[j].area),
            }
        )
    return pd.DataFrame(rows)


def dark_blob_comparison(img: np.ndarray, masks: np.ndarray, mpp: float, win: int) -> pd.DataFrame:
    """Estimate a local dark nuclear blob around each mask centroid.

    This is a proxy for visible nuclear extent, not manual ground truth.
    """
    gray = rgb2gray(img)
    rows = []
    for region in regionprops(masks):
        cy, cx = region.centroid
        y0 = max(0, int(cy) - win)
        x0 = max(0, int(cx) - win)
        y1 = min(gray.shape[0], int(cy) + win + 1)
        x1 = min(gray.shape[1], int(cx) + win + 1)
        local = gray[y0:y1, x0:x1]
        local_mask = masks[y0:y1, x0:x1] == region.label
        if local_mask.sum() < 5:
            continue
        core = float(np.median(local[local_mask]))
        bg = float(np.median(local[~local_mask])) if (~local_mask).any() else 1.0
        thr = core + 0.45 * (bg - core)
        lab = label(local <= thr)
        cy_l, cx_l = int(round(cy - y0)), int(round(cx - x0))
        if not (0 <= cy_l < lab.shape[0] and 0 <= cx_l < lab.shape[1]):
            continue
        cid = int(lab[cy_l, cx_l])
        if cid == 0:
            overlaps = [((lab == i) & local_mask).sum() for i in range(1, int(lab.max()) + 1)]
            if not overlaps:
                continue
            cid = 1 + int(np.argmax(overlaps))
        blob = binary_fill_holes(lab == cid)
        if blob[0].any() or blob[-1].any() or blob[:, 0].any() or blob[:, -1].any():
            continue
        mask_diam = 2.0 * np.sqrt(region.area * (mpp ** 2) / np.pi)
        blob_diam = 2.0 * np.sqrt(blob.sum() * (mpp ** 2) / np.pi)
        rows.append(
            {
                "label": int(region.label),
                "centroid_y": float(cy),
                "centroid_x": float(cx),
                "mask_diameter_um": mask_diam,
                "darkblob_diameter_um": blob_diam,
                "blob_over_mask_area": float(blob.sum() / max(region.area, 1)),
                "blob_larger": bool(blob_diam > mask_diam),
            }
        )
    return pd.DataFrame(rows)


def flag_rbc_like(img: np.ndarray, masks: np.ndarray) -> pd.DataFrame:
    """Flag objects whose mean color is red-dominant.

    This is a provisional color screen, not a confirmed red-blood-cell label.
    """
    rows = []
    for region in regionprops(masks):
        pix = img[masks == region.label]
        red, green, blue = pix.mean(axis=0)
        rbc_like = bool(red > 140 and red > green + 15 and red > blue + 15 and blue > 80)
        rows.append(
            {
                "label": int(region.label),
                "centroid_y": float(region.centroid[0]),
                "centroid_x": float(region.centroid[1]),
                "mean_r": float(red),
                "mean_g": float(green),
                "mean_b": float(blue),
                "rbc_like": rbc_like,
            }
        )
    return pd.DataFrame(rows)
