"""H&E color deconvolution and Cellpose input formatting."""

from __future__ import annotations

import numpy as np
from skimage.color import rgb2gray, rgb2hed


def percentile_scale(channel: np.ndarray, low: float = 1.0, high: float = 99.0) -> np.ndarray:
    lo, hi = np.percentile(channel, [low, high])
    scaled = (channel - lo) / (hi - lo + 1e-8)
    return np.clip(scaled, 0.0, 1.0)


def separate_stains(rgb: np.ndarray) -> dict[str, np.ndarray]:
    """Return hematoxylin, eosin, and residual optical-density channels.

    rgb2hed uses the standard Ruifrok-Johnston H&E vectors. Hematoxylin optical
    density is higher in nuclei, so nuclei appear bright in the raw H channel.
    """
    hed = rgb2hed(rgb)
    return {
        "hematoxylin_od": hed[..., 0],
        "eosin_od": hed[..., 1],
        "residual_od": hed[..., 2],
        "grayscale": rgb2gray(rgb),
    }


def to_uint8(channel01: np.ndarray) -> np.ndarray:
    return (np.clip(channel01, 0.0, 1.0) * 255).astype(np.uint8)


def stack_rgb(channel_u8: np.ndarray) -> np.ndarray:
    return np.stack([channel_u8, channel_u8, channel_u8], axis=-1)


def cellpose_inputs(rgb: np.ndarray) -> dict[str, np.ndarray]:
    """Build aligned segmentation inputs. RGB is preserved unchanged."""
    stains = separate_stains(rgb)
    h01 = percentile_scale(stains["hematoxylin_od"])
    g01 = stains["grayscale"]
    return {
        "rgb": rgb,
        "hematoxylin_od": stains["hematoxylin_od"],
        "eosin_od": stains["eosin_od"],
        "residual_od": stains["residual_od"],
        "grayscale": stains["grayscale"],
        "cellpose_hematoxylin": stack_rgb(to_uint8(h01)),  # nuclei bright
        "cellpose_hematoxylin_inverted": stack_rgb(to_uint8(1.0 - h01)),  # nuclei dark
        "cellpose_grayscale": stack_rgb(to_uint8(g01)),  # nuclei dark
        "display_hematoxylin": h01,
        "display_eosin": percentile_scale(stains["eosin_od"]),
        "display_residual": percentile_scale(stains["residual_od"]),
        "cellpose_hematoxylin_eosin": np.stack(
            [
                to_uint8(h01),
                to_uint8(percentile_scale(stains["eosin_od"])),
                np.zeros(rgb.shape[:2], dtype=np.uint8),
            ],
            axis=-1,
        ),
        "cellpose_hematoxylin_zeros": np.stack(
            [
                to_uint8(h01),
                np.zeros(rgb.shape[:2], dtype=np.uint8),
                np.zeros(rgb.shape[:2], dtype=np.uint8),
            ],
            axis=-1,
        ),
    }
