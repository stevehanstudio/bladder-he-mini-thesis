"""Coordinate conversions for the native 40x ROI arrays and napari layers.

Array coordinates are (row, column) = (y, x) in native pixels.
Napari 0.6.6 mouse events report world coordinates. Image and label layers
in this project use scale = (mpp, mpp) micrometers per pixel, so world
coordinates are physical micrometers when translation is zero.

Always convert through the layer transform. Do not divide by a hardcoded
pixel size, because scale and translation can change.
"""

from __future__ import annotations

from typing import Any

import numpy as np

# Native 40x pixel size used by the analysis tables. Display conversion
# should still go through the layer transform rather than this constant.
MPP_UM = 0.263012


def as_yx(position: Any) -> np.ndarray:
    """Return the last two coordinates as (y, x)."""
    values = np.asarray(position, dtype=float).reshape(-1)
    if values.size < 2:
        raise ValueError(f"Expected at least two coordinates, got {position!r}")
    return values[-2:]


def world_to_data_yx(layer: Any, world_position: Any) -> tuple[float, float]:
    """Convert a napari world position to layer data coordinates (y, x)."""
    data = as_yx(layer.world_to_data(world_position))
    return float(data[0]), float(data[1])


def data_yx_to_world(layer: Any, y: float, x: float) -> np.ndarray:
    """Convert layer data coordinates (y, x) to napari world coordinates."""
    return as_yx(layer.data_to_world((float(y), float(x))))


def mask_index_from_data(y: float, x: float, shape: tuple[int, ...]) -> tuple[int, int] | None:
    """Round data coordinates to an array index, or None if out of bounds."""
    yi = int(np.rint(y))
    xi = int(np.rint(x))
    if not (0 <= yi < int(shape[0]) and 0 <= xi < int(shape[1])):
        return None
    return yi, xi


def mask_index_from_world(
    layer: Any, world_position: Any, shape: tuple[int, ...]
) -> tuple[int, int] | None:
    """Convert a world click to a mask index using the layer transform."""
    y, x = world_to_data_yx(layer, world_position)
    return mask_index_from_data(y, x, shape)


def label_at_world(layer: Any, world_position: Any, masks: np.ndarray) -> int:
    """Return the segmentation label under a world-coordinate click.

    Background and out-of-bounds clicks return 0.
    """
    index = mask_index_from_world(layer, world_position, masks.shape)
    if index is None:
        return 0
    y, x = index
    return int(masks[y, x])


def camera_center_from_data(layer: Any, y: float, x: float) -> tuple[float, float]:
    """World-coordinate camera center for a data-space point."""
    world = data_yx_to_world(layer, y, x)
    return float(world[0]), float(world[1])


def pixel_distance(y0: float, x0: float, y1: float, x1: float) -> float:
    return float(np.hypot(float(y1) - float(y0), float(x1) - float(x0)))


def physical_distance_um(
    y0: float, x0: float, y1: float, x1: float, mpp: float = MPP_UM
) -> float:
    """Distance between two native pixel coordinates, in micrometers."""
    return pixel_distance(y0, x0, y1, x1) * float(mpp)


def scale_bar_length_px(length_um: float, mpp: float = MPP_UM) -> int:
    return int(round(float(length_um) / float(mpp)))


class AffineLayer:
    """Minimal stand-in for a napari layer transform used in tests."""

    def __init__(self, scale=(MPP_UM, MPP_UM), translate=(0.0, 0.0)):
        self.scale = np.asarray(scale, dtype=float)
        self.translate = np.asarray(translate, dtype=float)

    def data_to_world(self, position):
        data = as_yx(position)
        return data * self.scale[-2:] + self.translate[-2:]

    def world_to_data(self, position):
        world = as_yx(position)
        return (world - self.translate[-2:]) / self.scale[-2:]
