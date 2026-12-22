"""Lightweight notebook viewer with a static Matplotlib fallback."""

from __future__ import annotations

import numpy as np
from skimage.segmentation import find_boundaries


def compose_view(
    image: np.ndarray,
    mask: np.ndarray | None = None,
    show_mask: bool = False,
    show_boundaries: bool = True,
    opacity: float = 0.40,
) -> np.ndarray:
    if image.ndim == 2:
        rgb = np.stack([image, image, image], axis=-1)
        if rgb.dtype != np.uint8:
            rgb = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
    else:
        rgb = image.copy()
    if mask is None:
        return rgb
    overlay = rgb.copy()
    if show_mask:
        colored = overlay.copy()
        colored[mask > 0] = (0.6 * colored[mask > 0] + 0.4 * np.array([255, 80, 80])).astype(np.uint8)
        overlay = ((1 - opacity) * overlay + opacity * colored).astype(np.uint8)
    if show_boundaries:
        bounds = find_boundaries(mask, mode="outer")
        overlay[bounds] = (
            (1 - opacity) * overlay[bounds] + opacity * np.array([255, 255, 0])
        ).astype(np.uint8)
    return overlay
