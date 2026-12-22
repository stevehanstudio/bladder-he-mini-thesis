"""Segmentation filtering and quality-control flags."""

from __future__ import annotations

import numpy as np
import pandas as pd
from skimage.measure import regionprops

from he_mini.cache import count_objects
from he_mini.morphology import tissue_mask


def filter_masks(
    rgb: np.ndarray,
    masks: np.ndarray,
    min_area_px: int = 100,
    max_area_px: int | None = None,
) -> tuple[np.ndarray, pd.DataFrame, dict]:
    tissue = tissue_mask(rgb)
    keep = np.zeros(masks.shape, dtype=np.uint32)
    rows = []
    counts = {
        "n_detected": count_objects(masks),
        "removed_background": 0,
        "removed_small": 0,
        "removed_large": 0,
    }
    next_label = 1
    height, width = masks.shape
    max_area_px = max_area_px or int(0.01 * height * width)
    for region in regionprops(masks):
        y, x = region.centroid
        yi, xi = int(round(y)), int(round(x))
        touches = (
            region.bbox[0] == 0
            or region.bbox[1] == 0
            or region.bbox[2] == height
            or region.bbox[3] == width
        )
        if not (0 <= yi < height and 0 <= xi < width) or not tissue[yi, xi]:
            counts["removed_background"] += 1
            continue
        if region.area < min_area_px:
            counts["removed_small"] += 1
            continue
        if region.area > max_area_px:
            counts["removed_large"] += 1
            continue
        minr, minc, maxr, maxc = region.bbox
        local = masks[minr:maxr, minc:maxc] == region.label
        keep[minr:maxr, minc:maxc][local] = next_label
        pix = rgb[minr:maxr, minc:maxc][local]
        mean_r, mean_g, mean_b = pix.mean(axis=0)
        rbc_like = bool(mean_r > 140 and mean_r > mean_g + 15 and mean_r > mean_b + 15 and mean_b > 80)
        rows.append(
            {
                "label": next_label,
                "source_label": int(region.label),
                "area": int(region.area),
                "centroid_y": float(region.centroid[0]),
                "centroid_x": float(region.centroid[1]),
                "eccentricity": float(region.eccentricity),
                "touches_boundary": bool(touches),
                "very_large": bool(region.area > 4 * min_area_px * 8),
                "highly_elongated": bool(region.eccentricity >= 0.95),
                "rbc_like": rbc_like,
            }
        )
        next_label += 1
    table = pd.DataFrame(rows)
    counts["n_retained"] = int(len(table))
    counts["n_boundary"] = int(table["touches_boundary"].sum()) if len(table) else 0
    counts["pct_boundary"] = 100.0 * counts["n_boundary"] / counts["n_retained"] if counts["n_retained"] else 0.0
    return keep, table, counts
