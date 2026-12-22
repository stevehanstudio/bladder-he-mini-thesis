"""Nuclear morphology measurements from segmentation masks."""

from __future__ import annotations

import numpy as np
import pandas as pd
from skimage.measure import find_contours, perimeter, perimeter_crofton, regionprops, regionprops_table


def tissue_mask(img: np.ndarray, threshold: int = 230) -> np.ndarray:
    if img.ndim == 2:
        return img < threshold
    return img.mean(axis=2) < threshold


def equivalent_diameter_um(area_um2: np.ndarray | float) -> np.ndarray | float:
    return 2.0 * np.sqrt(np.asarray(area_um2) / np.pi)


def circularity(area: np.ndarray | float, perim: np.ndarray | float) -> np.ndarray | float:
    perim = np.asarray(perim, dtype=float)
    area = np.asarray(area, dtype=float)
    out = np.full(np.broadcast(area, perim).shape, np.nan, dtype=float)
    valid = perim > 0
    out[valid] = 4.0 * np.pi * area[valid] / (perim[valid] ** 2)
    return out if out.shape else float(out)


def contour_perimeter_px(binary: np.ndarray) -> float:
    contours = find_contours(binary.astype(float), 0.5)
    if not contours:
        return 0.0
    contour = max(contours, key=len)
    diffs = np.diff(contour, axis=0)
    return float(np.sqrt((diffs ** 2).sum(axis=1)).sum())


def object_perimeters(masks: np.ndarray) -> pd.DataFrame:
    rows = []
    for region in regionprops(masks):
        minr, minc, maxr, maxc = region.bbox
        local = masks[minr:maxr, minc:maxc] == region.label
        rows.append(
            {
                "label": int(region.label),
                "perimeter_regionprops_px": float(region.perimeter),
                "perimeter_skimage_px": float(perimeter(local, neighborhood=4)),
                "perimeter_crofton_px": float(perimeter_crofton(local, directions=4)),
                "perimeter_contour_px": contour_perimeter_px(local),
            }
        )
    return pd.DataFrame(rows)


def extract_morphology(masks: np.ndarray, mpp: float, primary_perimeter: str = "crofton") -> pd.DataFrame:
    """Extract morphology. Boundary-touching objects are flagged and retained."""
    if masks.max() == 0:
        return pd.DataFrame()
    table = regionprops_table(
        masks,
        properties=(
            "label",
            "area",
            "perimeter",
            "perimeter_crofton",
            "eccentricity",
            "solidity",
            "extent",
            "convex_area",
            "orientation",
            "major_axis_length",
            "minor_axis_length",
            "centroid",
            "bbox",
        ),
    )
    df = pd.DataFrame(table)
    df["perimeter_regionprops_px"] = df["perimeter"]
    df["perimeter_crofton_px"] = df["perimeter_crofton"]
    df["perimeter_contour_px"] = np.nan
    height, width = masks.shape
    df["touches_boundary"] = (
        (df["bbox-0"] == 0)
        | (df["bbox-1"] == 0)
        | (df["bbox-2"] == height)
        | (df["bbox-3"] == width)
    )
    df["area_um2"] = df["area"] * (mpp ** 2)
    df["equivalent_diameter_um"] = equivalent_diameter_um(df["area_um2"])
    df["perimeter_regionprops_um"] = df["perimeter_regionprops_px"] * mpp
    df["perimeter_crofton_um"] = df["perimeter_crofton_px"] * mpp
    df["perimeter_contour_um"] = df["perimeter_contour_px"] * mpp
    df["major_axis_um"] = df["major_axis_length"] * mpp
    df["minor_axis_um"] = df["minor_axis_length"] * mpp
    df["circularity_regionprops"] = circularity(df["area"], df["perimeter_regionprops_px"])
    df["circularity_crofton"] = circularity(df["area"], df["perimeter_crofton_px"])
    df["circularity_contour"] = circularity(df["area"], df["perimeter_contour_px"])
    if primary_perimeter == "crofton":
        df["perimeter_um"] = df["perimeter_crofton_um"]
        df["circularity"] = df["circularity_crofton"]
    else:
        df["perimeter_um"] = df["perimeter_regionprops_um"]
        df["circularity"] = df["circularity_regionprops"]
    df["aspect_ratio"] = df["major_axis_length"] / df["minor_axis_length"].replace(0, np.nan)
    return df


def morphology_subset(df: pd.DataFrame) -> pd.DataFrame:
    """Primary morphology summaries exclude boundary-truncated nuclei."""
    if df.empty:
        return df
    return df.loc[~df["touches_boundary"]].copy()
