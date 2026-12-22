"""Match nuclei across segmentation configurations in a common coordinate system."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from skimage.measure import regionprops
from skimage.transform import resize


def upsample_labels(mask: np.ndarray, scale: int = 2) -> np.ndarray:
    """Nearest-neighbor resize of a label image."""
    out = resize(
        mask,
        (mask.shape[0] * scale, mask.shape[1] * scale),
        order=0,
        preserve_range=True,
        anti_aliasing=False,
    )
    return out.astype(mask.dtype)


def match_masks(
    mask_a: np.ndarray,
    mask_b: np.ndarray,
    max_distance_px: float = 20.0,
    min_iou: float = 0.1,
) -> pd.DataFrame:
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
        r0, c0 = min(ra[0], rb[0]), min(ra[1], rb[1])
        r1, c1 = max(ra[2], rb[2]), max(ra[3], rb[3])
        a = mask_a[r0:r1, c0:c1] == props_a[i].label
        b = mask_b[r0:r1, c0:c1] == props_b[j].label
        inter = np.logical_and(a, b).sum()
        union = np.logical_or(a, b).sum()
        iou = float(inter / union) if union else 0.0
        if iou < min_iou:
            continue
        dice = float(2 * inter / (a.sum() + b.sum())) if (a.sum() + b.sum()) else 0.0
        rows.append(
            {
                "label_a": int(props_a[i].label),
                "label_b": int(props_b[j].label),
                "centroid_distance_px": float(dist[i, j]),
                "iou": iou,
                "dice": dice,
                "area_a_px": int(props_a[i].area),
                "area_b_px": int(props_b[j].area),
            }
        )
    return pd.DataFrame(rows)


def overlap_counts(mask_a: np.ndarray, mask_b: np.ndarray, min_iou: float = 0.1) -> dict:
    """Count potential splits and merges from one-to-many overlaps."""
    matched = match_masks(mask_a, mask_b, min_iou=min_iou)
    labels_a = [p.label for p in regionprops(mask_a)]
    labels_b = [p.label for p in regionprops(mask_b)]
    split_a = 0
    merge_b = 0
    for lab in labels_a:
        partners = 0
        a = mask_a == lab
        for other in np.unique(mask_b[a]):
            if other == 0:
                continue
            b = mask_b == other
            inter = np.logical_and(a, b).sum()
            union = np.logical_or(a, b).sum()
            if union and inter / union >= min_iou:
                partners += 1
        if partners > 1:
            split_a += 1
    for lab in labels_b:
        partners = 0
        b = mask_b == lab
        for other in np.unique(mask_a[b]):
            if other == 0:
                continue
            a = mask_a == other
            inter = np.logical_and(a, b).sum()
            union = np.logical_or(a, b).sum()
            if union and inter / union >= min_iou:
                partners += 1
        if partners > 1:
            merge_b += 1
    return {
        "n_a": len(labels_a),
        "n_b": len(labels_b),
        "n_matched": int(len(matched)),
        "unmatched_a": len(labels_a) - int(matched["label_a"].nunique()) if len(matched) else len(labels_a),
        "unmatched_b": len(labels_b) - int(matched["label_b"].nunique()) if len(matched) else len(labels_b),
        "potential_splits_a": split_a,
        "potential_merges_b": merge_b,
        "matches": matched,
    }
