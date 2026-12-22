"""Native-resolution overlays and figure export helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
from skimage.segmentation import find_boundaries

from he_mini.viewer import as_rgb_uint8, filled_mask_rgba


def save_png(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(as_rgb_uint8(image)).save(path)


def overlay_boundaries(rgb: np.ndarray, masks: np.ndarray, color=(255, 255, 0)) -> np.ndarray:
    out = as_rgb_uint8(rgb).copy()
    out[find_boundaries(masks, mode="outer")] = color
    return out


def overlay_masks(rgb: np.ndarray, masks: np.ndarray, opacity: float = 0.40) -> np.ndarray:
    base = as_rgb_uint8(rgb).astype(np.float32)
    rgba = filled_mask_rgba(masks, opacity=opacity)
    alpha = rgba[..., 3:4]
    blended = base * (1 - alpha) + rgba[..., :3] * 255 * alpha
    return np.clip(blended, 0, 255).astype(np.uint8)


def overlay_centroids(rgb: np.ndarray, centroids_xy: np.ndarray, color=(0, 255, 255)) -> np.ndarray:
    out = as_rgb_uint8(rgb).copy()
    h, w = out.shape[:2]
    for x, y in centroids_xy:
        xi, yi = int(round(x)), int(round(y))
        if 0 <= yi < h and 0 <= xi < w:
            out[max(0, yi - 1) : yi + 2, max(0, xi - 1) : xi + 2] = color
    return out


def add_scale_bar_rgb(rgb: np.ndarray, mpp: float, length_um: float = 100.0) -> np.ndarray:
    out = as_rgb_uint8(rgb).copy()
    length_px = int(round(length_um / mpp))
    y = out.shape[0] - 40
    x0 = 30
    out[y : y + 6, x0 : x0 + length_px] = (0, 0, 0)
    return out
