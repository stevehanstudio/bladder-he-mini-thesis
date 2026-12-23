"""Pixel-level mask matching and overlap metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from skimage.measure import regionprops

from he_mini.morphology import circularity, equivalent_diameter_um
from he_mini.nuclei import MPP_UM


def iou_dice(mask_a: np.ndarray, mask_b: np.ndarray) -> tuple[float, float]:
    inter = np.logical_and(mask_a, mask_b).sum()
    union = np.logical_or(mask_a, mask_b).sum()
    iou = float(inter / union) if union else 0.0
    denom = mask_a.sum() + mask_b.sum()
    dice = float(2 * inter / denom) if denom else 0.0
    return iou, dice


def object_table(masks: np.ndarray, mpp: float = MPP_UM) -> pd.DataFrame:
    rows = []
    for region in regionprops(masks):
        area_um2 = float(region.area) * mpp ** 2
        peri = float(region.perimeter) if region.perimeter else np.nan
        rows.append(
            {
                "label": int(region.label),
                "area_px": int(region.area),
                "area_um2": area_um2,
                "equivalent_diameter_um": float(equivalent_diameter_um(area_um2)),
                "eccentricity": float(region.eccentricity),
                "solidity": float(region.solidity),
                "circularity": float(circularity(region.area, peri)) if peri and peri > 0 else np.nan,
                "centroid_y": float(region.centroid[0]),
                "centroid_x": float(region.centroid[1]),
            }
        )
    return pd.DataFrame(rows)


def match_label_images(
    mask_a: np.ndarray,
    mask_b: np.ndarray,
    min_iou: float = 0.5,
    mpp: float = MPP_UM,
) -> dict:
    """One-to-one matching by IoU with the Hungarian algorithm."""
    props_a = {int(p.label): p for p in regionprops(mask_a)}
    props_b = {int(p.label): p for p in regionprops(mask_b)}
    labels_a = list(props_a)
    labels_b = list(props_b)
    iou = np.zeros((len(labels_a), len(labels_b)), dtype=float)
    cents_b = np.array([props_b[lb].centroid for lb in labels_b]) if labels_b else np.zeros((0, 2))
    for i, la in enumerate(labels_a):
        pa = props_a[la]
        if len(labels_b) == 0:
            continue
        dist = np.linalg.norm(cents_b - np.array(pa.centroid), axis=1)
        nearby = np.where(dist <= 40.0)[0]
        a_full = mask_a == la
        for j in nearby:
            lb = labels_b[j]
            pb = props_b[lb]
            r0 = min(pa.bbox[0], pb.bbox[0])
            c0 = min(pa.bbox[1], pb.bbox[1])
            r1 = max(pa.bbox[2], pb.bbox[2])
            c1 = max(pa.bbox[3], pb.bbox[3])
            a = a_full[r0:r1, c0:c1]
            b = mask_b[r0:r1, c0:c1] == lb
            iou[i, j] = iou_dice(a, b)[0]
    if iou.size == 0:
        assigned = []
    else:
        cost = 1.0 - iou
        ri, cj = linear_sum_assignment(cost)
        assigned = [(labels_a[i], labels_b[j], float(iou[i, j])) for i, j in zip(ri, cj)]

    matches = []
    used_a = set()
    used_b = set()
    for la, lb, score in assigned:
        if score < min_iou:
            continue
        a = mask_a == la
        b = mask_b == lb
        iou_v, dice_v = iou_dice(a, b)
        area_a = float(a.sum()) * mpp ** 2
        area_b = float(b.sum()) * mpp ** 2
        cy_a, cx_a = props_a[la].centroid
        cy_b, cx_b = props_b[lb].centroid
        matches.append(
            {
                "label_a": la,
                "label_b": lb,
                "iou": iou_v,
                "dice": dice_v,
                "area_a_um2": area_a,
                "area_b_um2": area_b,
                "area_difference_um2": area_a - area_b,
                "area_ratio_a_over_b": area_a / area_b if area_b else np.nan,
                "diameter_a_um": float(equivalent_diameter_um(area_a)),
                "diameter_b_um": float(equivalent_diameter_um(area_b)),
                "diameter_difference_um": float(equivalent_diameter_um(area_a) - equivalent_diameter_um(area_b)),
                "centroid_displacement_um": float(np.hypot(cy_a - cy_b, cx_a - cx_b) * mpp),
                "frac_a_outside_b": float(np.logical_and(a, ~b).sum() / a.sum()) if a.sum() else np.nan,
                "frac_b_outside_a": float(np.logical_and(b, ~a).sum() / b.sum()) if b.sum() else np.nan,
            }
        )
        used_a.add(la)
        used_b.add(lb)

    overlap_ab = iou >= 0.1
    splits = []
    merges = []
    for i, la in enumerate(labels_a):
        partners = [labels_b[j] for j in range(len(labels_b)) if overlap_ab[i, j]]
        if len(partners) > 1:
            splits.append({"label_a": la, "labels_b": partners, "n": len(partners)})
    for j, lb in enumerate(labels_b):
        partners = [labels_a[i] for i in range(len(labels_a)) if overlap_ab[i, j]]
        if len(partners) > 1:
            merges.append({"label_b": lb, "labels_a": partners, "n": len(partners)})

    return {
        "matches": pd.DataFrame(matches),
        "unmatched_a": [la for la in labels_a if la not in used_a],
        "unmatched_b": [lb for lb in labels_b if lb not in used_b],
        "splits_a_to_b": splits,
        "merges_b_from_a": merges,
        "min_iou": min_iou,
    }


def region_stain_summary(rgb_od: dict[str, np.ndarray], region: np.ndarray, mpp: float = MPP_UM) -> dict:
    n = int(region.sum())
    if n == 0:
        return {
            "n_pixels": 0,
            "area_um2": 0.0,
            "hematoxylin_od_mean": np.nan,
            "eosin_od_mean": np.nan,
            "grayscale_mean": np.nan,
        }
    return {
        "n_pixels": n,
        "area_um2": n * mpp ** 2,
        "hematoxylin_od_mean": float(rgb_od["hematoxylin_od"][region].mean()),
        "eosin_od_mean": float(rgb_od["eosin_od"][region].mean()),
        "grayscale_mean": float(rgb_od["grayscale"][region].mean()),
    }
