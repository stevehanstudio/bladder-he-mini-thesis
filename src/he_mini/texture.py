"""Haralick texture features from nuclear masks.

Mahotas 1.4.18 returns 13 features in this order:
ASM, contrast, correlation, sum-of-squares variance, inverse difference moment,
sum average, sum variance, sum entropy, entropy, difference variance,
difference entropy, IMC1, IMC2.

`preserve_haralick_bug=False` uses the corrected sum-variance definition.
`ignore_zeros=True` treats 0 as background. Genuine nuclear levels are 1..n_levels.
"""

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

# Undirected offsets for distance-1 pairs. No wraparound.
PAIR_OFFSETS = {
    "0": (0, 1),
    "45": (-1, 1),
    "90": (-1, 0),
    "135": (-1, -1),
}


def shared_intensity_limits(
    channels: list[np.ndarray],
    masks: list[np.ndarray] | None = None,
    low: float = 1.0,
    high: float = 99.0,
    max_per_roi: int = 200_000,
    seed: int = 42,
) -> dict:
    """Estimate shared percentiles with equal ROI contribution.

    If masks are supplied, only nuclear pixels are sampled. Otherwise finite
    non-background pixels are used. Each ROI contributes at most max_per_roi
    sampled pixels so one ROI cannot dominate the limits.
    """
    rng = np.random.default_rng(seed)
    samples = []
    for i, channel in enumerate(channels):
        values = channel[masks[i] > 0] if masks is not None else channel[np.isfinite(channel)]
        values = values[np.isfinite(values)]
        if values.size > max_per_roi:
            values = rng.choice(values, size=max_per_roi, replace=False)
        samples.append(values)
    pooled = np.concatenate(samples) if samples else np.array([0.0, 1.0])
    vmin = float(np.percentile(pooled, low))
    vmax = float(np.percentile(pooled, high))
    return {
        "vmin": vmin,
        "vmax": vmax,
        "low_percentile": low,
        "high_percentile": high,
        "max_per_roi": max_per_roi,
        "n_rois": len(channels),
        "n_sampled": int(pooled.size),
        "policy": "equal_roi_nuclear_pixels" if masks is not None else "equal_roi_finite_pixels",
        "seed": seed,
    }


def quantize_channel(
    channel: np.ndarray,
    n_levels: int = 32,
    vmin: float | None = None,
    vmax: float | None = None,
) -> np.ndarray:
    """Quantize a channel with explicit limits. Nuclear levels are 1..n_levels."""
    finite = channel[np.isfinite(channel)]
    if vmin is None:
        vmin = float(np.percentile(finite, 1))
    if vmax is None:
        vmax = float(np.percentile(finite, 99))
    scaled = (channel - vmin) / (vmax - vmin + 1e-8)
    return np.clip(np.floor(scaled * n_levels), 0, n_levels - 1).astype(np.uint8) + 1


def count_valid_pairs(
    mask: np.ndarray,
    label: int,
    quantized: np.ndarray | None = None,
    bbox: tuple[int, int, int, int] | None = None,
) -> dict:
    """Count undirected distance-1 pairs inside one nuclear instance.

    A pair is valid when both pixels belong to the same label. If a quantized
    image is supplied, both pixels must also be nonzero. Counts are geometric
    undirected pairs, not doubled GLCM entries. No wraparound is used.
    """
    if bbox is None:
        rows, cols = np.where(mask == label)
        if rows.size == 0:
            local = np.zeros((0, 0), dtype=bool)
            qlocal = None
        else:
            r0, r1 = int(rows.min()), int(rows.max()) + 1
            c0, c1 = int(cols.min()), int(cols.max()) + 1
            local = mask[r0:r1, c0:c1] == label
            qlocal = None if quantized is None else quantized[r0:r1, c0:c1]
    else:
        r0, c0, r1, c1 = bbox
        local = mask[r0:r1, c0:c1] == label
        qlocal = None if quantized is None else quantized[r0:r1, c0:c1]
    counts = {}
    total = 0
    if local.size == 0:
        for name in PAIR_OFFSETS:
            counts[f"haralick_pairs_{name}"] = 0
        counts["haralick_total_pairs"] = 0
        counts["haralick_min_direction_pairs"] = 0
        return counts
    for name, (dr, dc) in PAIR_OFFSETS.items():
        src_r = slice(max(0, -dr), local.shape[0] - max(0, dr))
        src_c = slice(max(0, -dc), local.shape[1] - max(0, dc))
        dst_r = slice(max(0, dr), local.shape[0] - max(0, -dr))
        dst_c = slice(max(0, dc), local.shape[1] - max(0, -dc))
        pair = local[src_r, src_c] & local[dst_r, dst_c]
        if qlocal is not None:
            pair &= (qlocal[src_r, src_c] > 0) & (qlocal[dst_r, dst_c] > 0)
        n = int(pair.sum())
        counts[f"haralick_pairs_{name}"] = n
        total += n
    counts["haralick_total_pairs"] = total
    counts["haralick_min_direction_pairs"] = int(min(counts[f"haralick_pairs_{k}"] for k in PAIR_OFFSETS))
    return counts


def haralick_for_region(
    quantized: np.ndarray,
    mask: np.ndarray,
    region,
    min_pairs: int = 16,
) -> dict:
    import mahotas as mt

    result = {name: np.nan for name in HARALICK_NAMES}
    result["haralick_valid"] = False
    result["haralick_n_pixels"] = int(region.area)
    result.update(count_valid_pairs(mask, int(region.label), quantized, bbox=region.bbox))
    result["haralick_low_support"] = bool(result["haralick_total_pairs"] < min_pairs)
    if result["haralick_total_pairs"] < min_pairs:
        result["haralick_fail_reason"] = "too_few_pairs"
        return result
    minr, minc, maxr, maxc = region.bbox
    patch = quantized[minr:maxr, minc:maxc].copy()
    local = mask[minr:maxr, minc:maxc] == int(region.label)
    patch[~local] = 0
    try:
        feats = mt.features.haralick(
            patch,
            ignore_zeros=True,
            preserve_haralick_bug=False,
            return_mean=True,
            distance=1,
        )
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
        result.update(
            {
                "haralick_valid": False,
                "haralick_n_pixels": 0,
                "haralick_fail_reason": "missing_label",
                "haralick_low_support": True,
            }
        )
        return result
    return haralick_for_region(quantized, mask, region, min_pairs=min_pairs)


def extract_haralick_table(quantized: np.ndarray, masks: np.ndarray, min_pairs: int = 16) -> pd.DataFrame:
    rows = []
    for i, region in enumerate(regionprops(masks), start=1):
        row = {"label": int(region.label)}
        row.update(haralick_for_region(quantized, masks, region, min_pairs=min_pairs))
        rows.append(row)
        if i % 2000 == 0:
            print(f"haralick {i} nuclei", flush=True)
    return pd.DataFrame(rows)


def glcm_horizontal(patch: np.ndarray, n_levels: int, ignore_zeros: bool = True) -> np.ndarray:
    """Raw horizontal co-occurrence counts for a small demonstration matrix."""
    glcm = np.zeros((n_levels + 1, n_levels + 1), dtype=np.int32)
    left = patch[:, :-1]
    right = patch[:, 1:]
    for a, b in zip(left.ravel(), right.ravel()):
        if ignore_zeros and (a == 0 or b == 0):
            continue
        glcm[int(a), int(b)] += 1
    return glcm
