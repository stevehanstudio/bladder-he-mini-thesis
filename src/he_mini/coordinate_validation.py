"""Automated checks that napari world coordinates map back to mask labels."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from skimage.segmentation import find_boundaries

from he_mini.coordinates import AffineLayer, data_yx_to_world, label_at_world, mask_index_from_world
from he_mini.nuclei import lookup_nucleus


def interior_pixel(masks: np.ndarray, label: int) -> tuple[int, int] | None:
    """Return a pixel that belongs to the label and is not on the outer boundary."""
    hits = np.argwhere(masks == int(label))
    if hits.size == 0:
        return None
    local = masks == int(label)
    boundary = find_boundaries(local, mode="inner")
    interior = np.argwhere(local & ~boundary)
    chosen = interior[len(interior) // 2] if len(interior) else hits[len(hits) // 2]
    return int(chosen[0]), int(chosen[1])


def _nearest_nucleus(table: pd.DataFrame, y: float, x: float) -> pd.Series:
    dist = (table["centroid_y"] - y) ** 2 + (table["centroid_x"] - x) ** 2
    return table.loc[dist.idxmin()]


def select_validation_nuclei(masks: np.ndarray, table: pd.DataFrame, tissue: np.ndarray) -> pd.DataFrame:
    """Choose nuclei near corners, center, and tissue boundary."""
    height, width = masks.shape
    targets = {
        "upper_left": (0.08 * height, 0.08 * width),
        "upper_right": (0.08 * height, 0.92 * width),
        "lower_left": (0.92 * height, 0.08 * width),
        "lower_right": (0.92 * height, 0.92 * width),
        "center": (0.50 * height, 0.50 * width),
    }
    rows = []
    used = set()
    for name, (y, x) in targets.items():
        row = _nearest_nucleus(table, y, x)
        used.add(row.object_id)
        rec = row.to_dict()
        rec["validation_role"] = name
        rows.append(rec)

    tissue_boundary = find_boundaries(tissue.astype(bool), mode="inner")
    boundary_yx = np.argwhere(tissue_boundary)
    if len(boundary_yx):
        # Sample a few tissue-edge locations and take the nearest nucleus.
        picks = boundary_yx[np.linspace(0, len(boundary_yx) - 1, 4, dtype=int)]
        for i, (y, x) in enumerate(picks):
            row = _nearest_nucleus(table, float(y), float(x))
            if row.object_id in used:
                continue
            used.add(row.object_id)
            rec = row.to_dict()
            rec["validation_role"] = f"tissue_boundary_{i}"
            rows.append(rec)
    return pd.DataFrame(rows)


def validate_layer_mapping(
    layer: Any,
    masks: np.ndarray,
    features: pd.DataFrame,
    clustered: pd.DataFrame,
    roi_id: str,
    experiment: str = "C",
    nuclei: pd.DataFrame | None = None,
    tissue: np.ndarray | None = None,
) -> dict[str, Any]:
    """Round-trip selected nuclei through world coordinates and GUI lookup."""
    if nuclei is None:
        if tissue is None:
            tissue = np.ones(masks.shape, dtype=bool)
        nuclei = select_validation_nuclei(masks, clustered[clustered.roi_id == roi_id], tissue)

    failures = []
    tested = 0
    for row in nuclei.itertuples(index=False):
        pixel = interior_pixel(masks, int(row.label))
        if pixel is None:
            failures.append({"object_id": row.object_id, "reason": "missing_mask"})
            continue
        y, x = pixel
        world = data_yx_to_world(layer, y, x)
        recovered = mask_index_from_world(layer, world, masks.shape)
        tested += 1
        if recovered != (y, x):
            failures.append(
                {
                    "object_id": row.object_id,
                    "reason": "index_mismatch",
                    "pixel": [y, x],
                    "recovered": recovered,
                    "world": [float(world[0]), float(world[1])],
                }
            )
            continue
        label = label_at_world(layer, world, masks)
        if label != int(row.label):
            failures.append(
                {
                    "object_id": row.object_id,
                    "reason": "label_mismatch",
                    "expected": int(row.label),
                    "observed": label,
                }
            )
            continue
        feature_row = lookup_nucleus(features, roi_id, label)
        cluster_row = lookup_nucleus(clustered, roi_id, label)
        if feature_row is None or cluster_row is None:
            failures.append({"object_id": row.object_id, "reason": "missing_table_row"})
            continue
        if str(feature_row.object_id) != str(row.object_id) or str(cluster_row.object_id) != str(row.object_id):
            failures.append({"object_id": row.object_id, "reason": "object_id_mismatch"})
            continue
        if int(cluster_row[f"leiden_{experiment}"]) != int(getattr(row, f"leiden_{experiment}")):
            failures.append({"object_id": row.object_id, "reason": "leiden_mismatch"})

    return {
        "roi_id": roi_id,
        "n_tested": tested,
        "n_failures": len(failures),
        "failures": failures,
        "roles": nuclei["validation_role"].tolist() if "validation_role" in nuclei.columns else [],
    }


def validate_background_and_bounds(layer: Any, masks: np.ndarray) -> dict[str, Any]:
    failures = []
    background = np.argwhere(masks == 0)
    if len(background):
        y, x = (int(v) for v in background[len(background) // 2])
        world = data_yx_to_world(layer, y, x)
        if label_at_world(layer, world, masks) != 0:
            failures.append("background_not_zero")
    oob_world = data_yx_to_world(layer, -5, -5)
    if mask_index_from_world(layer, oob_world, masks.shape) is not None:
        failures.append("negative_oob_not_rejected")
    oob_world = data_yx_to_world(layer, masks.shape[0] + 8, masks.shape[1] + 8)
    if mask_index_from_world(layer, oob_world, masks.shape) is not None:
        failures.append("positive_oob_not_rejected")
    empty = label_at_world(layer, data_yx_to_world(layer, 0, 0), np.zeros_like(masks))
    if empty != 0:
        failures.append("empty_mask_not_zero")
    return {"n_failures": len(failures), "failures": failures}


def dummy_layer_roundtrip(scale=(0.263012, 0.263012), translate=(0.0, 0.0)) -> bool:
    layer = AffineLayer(scale=scale, translate=translate)
    world = layer.data_to_world((12.0, 34.0))
    data = layer.world_to_data(world)
    return bool(np.allclose(data, (12.0, 34.0)))
