"""Combined nuclear feature extraction."""

from __future__ import annotations

import numpy as np
import pandas as pd
from skimage.color import rgb2gray
from skimage.measure import regionprops

from he_mini.morphology import extract_morphology
from he_mini.stains import separate_stains
from he_mini.texture import extract_haralick_table, quantize_channel


def _channel_stats(values: np.ndarray, prefix: str) -> dict:
    return {
        f"{prefix}_mean": float(np.mean(values)),
        f"{prefix}_median": float(np.median(values)),
        f"{prefix}_std": float(np.std(values)),
        f"{prefix}_min": float(np.min(values)),
        f"{prefix}_max": float(np.max(values)),
        f"{prefix}_p25": float(np.percentile(values, 25)),
        f"{prefix}_p75": float(np.percentile(values, 75)),
    }


def extract_intensity_features(rgb: np.ndarray, masks: np.ndarray) -> pd.DataFrame:
    stains = separate_stains(rgb)
    gray = rgb2gray(rgb)
    rows = []
    for region in regionprops(masks):
        minr, minc, maxr, maxc = region.bbox
        local = masks[minr:maxr, minc:maxc] == region.label
        row = {"label": int(region.label)}
        row.update(_channel_stats(rgb[minr:maxr, minc:maxc, 0][local], "red"))
        row.update(_channel_stats(rgb[minr:maxr, minc:maxc, 1][local], "green"))
        row.update(_channel_stats(rgb[minr:maxr, minc:maxc, 2][local], "blue"))
        row.update(_channel_stats(gray[minr:maxr, minc:maxc][local], "grayscale"))
        row.update(_channel_stats(stains["hematoxylin_od"][minr:maxr, minc:maxc][local], "hematoxylin_od"))
        row.update(_channel_stats(stains["eosin_od"][minr:maxr, minc:maxc][local], "eosin_od"))
        rows.append(row)
    return pd.DataFrame(rows)


def extract_feature_matrix(
    rgb: np.ndarray,
    masks: np.ndarray,
    mpp: float,
    roi_id: str,
    origin_xy: tuple[int, int],
    vmin: float | None = None,
    vmax: float | None = None,
    n_levels: int = 32,
    min_pairs: int = 16,
) -> pd.DataFrame:
    morph = extract_morphology(masks, mpp, primary_perimeter="crofton")
    intensity = extract_intensity_features(rgb, masks)
    stains = separate_stains(rgb)
    quantized = quantize_channel(stains["hematoxylin_od"], n_levels=n_levels, vmin=vmin, vmax=vmax)
    texture = extract_haralick_table(quantized, masks, min_pairs=min_pairs)
    df = morph.merge(intensity, on="label", how="left").merge(texture, on="label", how="left")
    df["roi_id"] = roi_id
    df["nuclear_label_id"] = df["label"]
    df["object_id"] = df["roi_id"] + "_" + df["label"].astype(str)
    df["centroid_y"] = df["centroid-0"]
    df["centroid_x"] = df["centroid-1"]
    df["centroid_x_um"] = df["centroid_x"] * mpp
    df["centroid_y_um"] = df["centroid_y"] * mpp
    df["slide_x"] = origin_xy[0] + df["centroid_x"]
    df["slide_y"] = origin_xy[1] + df["centroid_y"]
    df["mpp_um"] = mpp
    return df
