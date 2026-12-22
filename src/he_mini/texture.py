"""Haralick texture features from nuclear masks."""

from __future__ import annotations

import numpy as np
import pandas as pd
from skimage.measure import regionprops

HARALICK_NAMES = [
    "haralick_angular_second_moment",
    "haralick_contrast",
    "haralick_correlation",
    "haralick_sum_of_squares_variance",
    "haralick_inverse_difference_moment",
    "haralick_sum_average",
    "haralick_sum_variance",
    "haralick_sum_entropy",
    "haralick_entropy",
    "haralick_difference_variance",
    "haralick_difference_entropy",
    "haralick_imc1",
    "haralick_imc2",
]


def quantize_channel(channel: np.ndarray, n_levels: int = 32, vmin: float | None = None, vmax: float | None = None) -> np.ndarray:
    """Quantize a full-ROI channel with shared limits. Background stays 0 after masking."""
    finite = channel[np.isfinite(channel)]
    if vmin is None:
        vmin = float(np.percentile(finite, 1))
    if vmax is None:
        vmax = float(np.percentile(finite, 99))
    scaled = (channel - vmin) / (vmax - vmin + 1e-8)
    q = np.clip(np.floor(scaled * n_levels), 0, n_levels - 1).astype(np.uint8) + 1
    return q


def haralick_for_region(quantized: np.ndarray, mask: np.ndarray, region, min_pairs: int = 16) -> dict:
    import mahotas as mt

    result = {name: np.nan for name in HARALICK_NAMES}
    result["haralick_valid"] = False
    result["haralick_n_pixels"] = 0
    minr, minc, maxr, maxc = region.bbox
    label = int(region.label)
    patch = quantized[minr:maxr, minc:maxc].copy()
    local = mask[minr:maxr, minc:maxc] == label
    patch[~local] = 0
    n_pixels = int(local.sum())
    result["haralick_n_pixels"] = n_pixels
    if n_pixels < min_pairs:
        result["haralick_fail_reason"] = "too_few_pixels"
        return result
    try:
        feats = mt.features.haralick(patch, ignore_zeros=True, return_mean=True, distance=1)
    except Exception as exc:
        result["haralick_fail_reason"] = type(exc).__name__
        return result
    if feats.shape[0] != 13 or not np.all(np.isfinite(feats)):
        result["haralick_fail_reason"] = "nonfinite_or_wrong_length"
        return result
    for name, value in zip(HARALICK_NAMES, feats):
        result[name] = float(value)
    result["haralick_valid"] = True
    result["haralick_fail_reason"] = ""
    return result


def haralick_for_mask(quantized: np.ndarray, mask: np.ndarray, label: int, min_pairs: int = 16) -> dict:
    region = next((r for r in regionprops(mask) if r.label == label), None)
    if region is None:
        result = {name: np.nan for name in HARALICK_NAMES}
        result["haralick_valid"] = False
        result["haralick_n_pixels"] = 0
        result["haralick_fail_reason"] = "missing_label"
        return result
    return haralick_for_region(quantized, mask, region, min_pairs=min_pairs)


def extract_haralick_table(quantized: np.ndarray, masks: np.ndarray) -> pd.DataFrame:
    rows = []
    for i, region in enumerate(regionprops(masks), start=1):
        row = {"label": int(region.label)}
        row.update(haralick_for_region(quantized, masks, region))
        rows.append(row)
        if i % 2000 == 0:
            print(f"haralick {i} nuclei", flush=True)
    return pd.DataFrame(rows)
