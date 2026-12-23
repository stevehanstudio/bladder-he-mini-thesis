"""Pixel-level mask matching and overlap metrics.

Overlap is computed from a sparse label contingency table. Full-image Boolean
masks are not rebuilt for every object pair. One-to-one matching uses the
Hungarian algorithm on IoU, with the minimum IoU enforced during assignment.
"""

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
                "equivalent_diameter_um": float(np.asarray(equivalent_diameter_um(area_um2))),
                "eccentricity": float(region.eccentricity),
                "solidity": float(region.solidity),
                "circularity": float(np.asarray(circularity(region.area, peri))) if peri and peri > 0 else np.nan,
                "centroid_y": float(region.centroid[0]),
                "centroid_x": float(region.centroid[1]),
            }
        )
    return pd.DataFrame(rows)


def _label_areas(masks: np.ndarray) -> np.ndarray:
    if masks.size == 0 or masks.max() == 0:
        return np.zeros(1, dtype=np.int64)
    return np.bincount(masks.ravel().astype(np.int64))


def _centroids(masks: np.ndarray) -> dict[int, tuple[float, float]]:
    return {int(p.label): (float(p.centroid[0]), float(p.centroid[1])) for p in regionprops(masks)}


def overlap_table(mask_a: np.ndarray, mask_b: np.ndarray, mpp: float = MPP_UM) -> pd.DataFrame:
    """Return every overlapping label pair and its pixel-overlap metrics."""
    if mask_a.shape != mask_b.shape:
        raise ValueError("Mask images must have the same shape")
    areas_a = _label_areas(mask_a)
    areas_b = _label_areas(mask_b)
    flat_a = mask_a.ravel().astype(np.int64)
    flat_b = mask_b.ravel().astype(np.int64)
    both = (flat_a > 0) & (flat_b > 0)
    if not np.any(both):
        return pd.DataFrame(
            columns=[
                "label_a",
                "label_b",
                "intersection_px",
                "area_a_px",
                "area_b_px",
                "union_px",
                "iou",
                "dice",
                "frac_a_in_b",
                "frac_b_in_a",
            ]
        )
    max_b = int(flat_b.max()) + 1
    keys = flat_a[both] * max_b + flat_b[both]
    uniq, counts = np.unique(keys, return_counts=True)
    labels_a = (uniq // max_b).astype(int)
    labels_b = (uniq % max_b).astype(int)
    rows = []
    cents_a = _centroids(mask_a)
    cents_b = _centroids(mask_b)
    for la, lb, inter in zip(labels_a, labels_b, counts):
        area_a = int(areas_a[la]) if la < len(areas_a) else 0
        area_b = int(areas_b[lb]) if lb < len(areas_b) else 0
        union = area_a + area_b - int(inter)
        iou = float(inter / union) if union else 0.0
        dice = float(2 * inter / (area_a + area_b)) if (area_a + area_b) else 0.0
        cy_a, cx_a = cents_a.get(int(la), (np.nan, np.nan))
        cy_b, cx_b = cents_b.get(int(lb), (np.nan, np.nan))
        area_a_um2 = area_a * mpp ** 2
        area_b_um2 = area_b * mpp ** 2
        diam_a = float(np.asarray(equivalent_diameter_um(area_a_um2)))
        diam_b = float(np.asarray(equivalent_diameter_um(area_b_um2)))
        rows.append(
            {
                "label_a": int(la),
                "label_b": int(lb),
                "intersection_px": int(inter),
                "area_a_px": area_a,
                "area_b_px": area_b,
                "union_px": int(union),
                "iou": iou,
                "dice": dice,
                "frac_a_in_b": float(inter / area_a) if area_a else np.nan,
                "frac_b_in_a": float(inter / area_b) if area_b else np.nan,
                "area_a_um2": area_a_um2,
                "area_b_um2": area_b_um2,
                "area_ratio_b_over_a": area_b_um2 / area_a_um2 if area_a_um2 else np.nan,
                "additional_b_minus_a_px": int(area_b - inter),
                "only_a_px": int(area_a - inter),
                "additional_b_minus_a_um2": (area_b - inter) * mpp ** 2,
                "only_a_um2": (area_a - inter) * mpp ** 2,
                "diameter_a_um": diam_a,
                "diameter_b_um": diam_b,
                "diameter_difference_um": diam_b - diam_a,
                "equivalent_radial_expansion_um": (diam_b - diam_a) / 2.0,
                "centroid_displacement_um": float(np.hypot(cy_a - cy_b, cx_a - cx_b) * mpp),
                "area_difference_um2": area_a_um2 - area_b_um2,
                "area_ratio_a_over_b": area_a_um2 / area_b_um2 if area_b_um2 else np.nan,
                "frac_a_outside_b": float(1.0 - inter / area_a) if area_a else np.nan,
                "frac_b_outside_a": float(1.0 - inter / area_b) if area_b else np.nan,
            }
        )
    return pd.DataFrame(rows)


def match_from_overlap(
    overlaps: pd.DataFrame,
    labels_a: list[int],
    labels_b: list[int],
    min_iou: float = 0.5,
) -> dict:
    """One-to-one Hungarian matching that ignores pairs below min_iou."""
    if overlaps.empty or not labels_a or not labels_b:
        return {
            "matches": pd.DataFrame(),
            "unmatched_a": list(labels_a),
            "unmatched_b": list(labels_b),
            "splits_a_to_b": [],
            "merges_b_from_a": [],
            "ambiguous_a": [],
            "min_iou": min_iou,
        }
    index_a = {lab: i for i, lab in enumerate(labels_a)}
    index_b = {lab: i for i, lab in enumerate(labels_b)}
    iou = np.zeros((len(labels_a), len(labels_b)), dtype=float)
    lookup = {}
    for rec in overlaps.itertuples(index=False):
        if rec.label_a in index_a and rec.label_b in index_b:
            iou[index_a[rec.label_a], index_b[rec.label_b]] = rec.iou
            lookup[(int(rec.label_a), int(rec.label_b))] = rec
    cost = 1.0 - iou
    cost[iou < min_iou] = 1e6
    ri, cj = linear_sum_assignment(cost)
    match_rows = []
    used_a = set()
    used_b = set()
    for i, j in zip(ri, cj):
        if iou[i, j] < min_iou:
            continue
        rec = lookup.get((labels_a[i], labels_b[j]))
        if rec is None:
            continue
        match_rows.append(overlaps[(overlaps.label_a == labels_a[i]) & (overlaps.label_b == labels_b[j])].iloc[0].to_dict())
        used_a.add(labels_a[i])
        used_b.add(labels_b[j])

    splits = []
    merges = []
    ambiguous_a = []
    partners_a = overlaps[overlaps.iou >= 0.1].groupby("label_a")["label_b"].apply(list)
    partners_b = overlaps[overlaps.iou >= 0.1].groupby("label_b")["label_a"].apply(list)
    for la, partners in partners_a.items():
        if len(partners) > 1:
            splits.append({"label_a": int(la), "labels_b": [int(x) for x in partners], "n": len(partners)})
            ambiguous_a.append(int(la))
    for lb, partners in partners_b.items():
        if len(partners) > 1:
            merges.append({"label_b": int(lb), "labels_a": [int(x) for x in partners], "n": len(partners)})
    return {
        "matches": pd.DataFrame(match_rows),
        "unmatched_a": [la for la in labels_a if la not in used_a],
        "unmatched_b": [lb for lb in labels_b if lb not in used_b],
        "splits_a_to_b": splits,
        "merges_b_from_a": merges,
        "ambiguous_a": ambiguous_a,
        "min_iou": min_iou,
        "assignment_objective": "maximize IoU; pairs below min_iou are excluded before assignment",
    }


def match_label_images(
    mask_a: np.ndarray,
    mask_b: np.ndarray,
    min_iou: float = 0.5,
    mpp: float = MPP_UM,
    overlaps: pd.DataFrame | None = None,
) -> dict:
    """One-to-one matching by IoU with the Hungarian algorithm."""
    labels_a = [int(x) for x in np.unique(mask_a) if x > 0]
    labels_b = [int(x) for x in np.unique(mask_b) if x > 0]
    table = overlap_table(mask_a, mask_b, mpp=mpp) if overlaps is None else overlaps
    return match_from_overlap(table, labels_a, labels_b, min_iou=min_iou)


def containment_candidates(
    overlaps: pd.DataFrame,
    min_frac_a_in_b: float = 0.5,
) -> pd.DataFrame:
    """Candidate correspondences based on containment, independent of strict IoU."""
    if overlaps.empty:
        return overlaps.copy()
    work = overlaps[overlaps.frac_a_in_b >= min_frac_a_in_b].copy()
    if work.empty:
        return work
    work["n_b_for_a"] = work.groupby("label_a")["label_b"].transform("count")
    work["n_a_for_b"] = work.groupby("label_b")["label_a"].transform("count")
    work["relationship"] = "one_to_one"
    work.loc[work.n_b_for_a > 1, "relationship"] = "split_or_ambiguous"
    work.loc[work.n_a_for_b > 1, "relationship"] = "merge_or_ambiguous"
    work.loc[(work.n_b_for_a > 1) & (work.n_a_for_b > 1), "relationship"] = "complex_ambiguous"
    return work


def region_stain_summary(rgb_od: dict[str, np.ndarray], region: np.ndarray, mpp: float = MPP_UM) -> dict:
    n = int(region.sum())
    if n == 0:
        return {
            "n_pixels": 0,
            "area_um2": 0.0,
            "hematoxylin_od_mean": np.nan,
            "hematoxylin_od_median": np.nan,
            "eosin_od_mean": np.nan,
            "eosin_od_median": np.nan,
            "grayscale_mean": np.nan,
            "empty": True,
        }
    return {
        "n_pixels": n,
        "area_um2": n * mpp ** 2,
        "hematoxylin_od_mean": float(rgb_od["hematoxylin_od"][region].mean()),
        "hematoxylin_od_median": float(np.median(rgb_od["hematoxylin_od"][region])),
        "eosin_od_mean": float(rgb_od["eosin_od"][region].mean()),
        "eosin_od_median": float(np.median(rgb_od["eosin_od"][region])),
        "grayscale_mean": float(rgb_od["grayscale"][region].mean()),
        "empty": False,
    }
