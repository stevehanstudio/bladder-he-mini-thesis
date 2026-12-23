"""Vectorized continuous-feature overlays for nuclear labels.

These helpers color existing segmentation labels. They do not modify the
original H&E image or the mask arrays.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib import colormaps
from skimage.morphology import dilation, disk
from skimage.segmentation import find_boundaries

from he_mini.display_names import BOUNDED_01_FEATURES


def feature_lookup(table: pd.DataFrame, feature: str, max_label: int) -> np.ndarray:
    lut = np.full(int(max_label) + 1, np.nan, dtype=np.float32)
    labels = table["label"].to_numpy(dtype=int)
    values = table[feature].to_numpy(dtype=float)
    valid = (labels >= 0) & (labels < len(lut)) & np.isfinite(values)
    lut[labels[valid]] = values[valid].astype(np.float32)
    return lut


def filled_feature_image(masks: np.ndarray, lut: np.ndarray) -> np.ndarray:
    clipped = np.clip(masks, 0, len(lut) - 1)
    image = lut[clipped]
    image = image.astype(np.float32, copy=True)
    image[masks <= 0] = np.nan
    return image


def boundary_feature_image(masks: np.ndarray, lut: np.ndarray, thickness: int = 1) -> np.ndarray:
    boundaries = find_boundaries(masks, mode="outer")
    if thickness > 1:
        boundaries = dilation(boundaries, disk(thickness - 1))
    image = np.full(masks.shape, np.nan, dtype=np.float32)
    image[boundaries] = lut[masks[boundaries]]
    image[masks <= 0] = np.nan
    return image


def threshold_mask(masks: np.ndarray, lut: np.ndarray, low: float, high: float) -> np.ndarray:
    values = filled_feature_image(masks, lut)
    keep = np.isfinite(values) & (values >= low) & (values <= high)
    return keep.astype(np.uint8)


def robust_limits(values: np.ndarray, feature: str, low: float = 1.0, high: float = 99.0) -> tuple[float, float]:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return 0.0, 1.0
    if feature in BOUNDED_01_FEATURES:
        return 0.0, 1.0
    vmin = float(np.percentile(finite, low))
    vmax = float(np.percentile(finite, high))
    if vmin == vmax:
        vmax = vmin + 1e-6
    return vmin, vmax


def colorize(values: np.ndarray, cmap_name: str, vmin: float, vmax: float, invert: bool = False) -> np.ndarray:
    cmap = colormaps.get_cmap(cmap_name + ("_r" if invert else ""))
    scaled = np.clip((values - vmin) / (vmax - vmin + 1e-12), 0.0, 1.0)
    rgba = cmap(scaled)
    rgba[~np.isfinite(values)] = (0.0, 0.0, 0.0, 0.0)
    return rgba.astype(np.float32)


def centroid_colors(table: pd.DataFrame, feature: str, cmap_name: str, vmin: float, vmax: float, invert: bool = False) -> np.ndarray:
    values = table[feature].to_numpy(dtype=float)
    return colorize(values, cmap_name, vmin, vmax, invert=invert)
