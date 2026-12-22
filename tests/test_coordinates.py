"""Coordinate mapping tests for napari world-to-mask conversion."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from he_mini.coordinate_validation import (
    dummy_layer_roundtrip,
    interior_pixel,
    validate_background_and_bounds,
    validate_layer_mapping,
)
from he_mini.coordinates import AffineLayer, label_at_world, mask_index_from_world
from he_mini.nuclei import MPP_UM


def _toy_tables():
    masks = np.zeros((40, 50), dtype=np.int32)
    masks[2:8, 2:8] = 1
    masks[2:8, 40:47] = 2
    masks[30:37, 2:9] = 3
    masks[31:38, 40:48] = 4
    masks[16:24, 20:29] = 5
    features = pd.DataFrame(
        {
            "roi_id": ["ROI_1"] * 5,
            "label": [1, 2, 3, 4, 5],
            "object_id": [f"ROI_1_{i}" for i in range(1, 6)],
            "centroid_y": [5, 5, 33, 34, 20],
            "centroid_x": [5, 43, 5, 44, 24],
        }
    )
    clustered = features.copy()
    clustered["leiden_C"] = [0, 1, 2, 3, 4]
    return masks, features, clustered


def test_world_roundtrip_with_scale_and_translation():
    masks, features, clustered = _toy_tables()
    layer = AffineLayer(scale=(MPP_UM, MPP_UM), translate=(12.5, -3.25))
    result = validate_layer_mapping(layer, masks, features, clustered, "ROI_1", nuclei=clustered)
    assert result["n_tested"] == 5
    assert result["n_failures"] == 0


def test_hardcoded_world_as_pixels_would_fail():
    masks, _, _ = _toy_tables()
    layer = AffineLayer(scale=(MPP_UM, MPP_UM), translate=(0.0, 0.0))
    y, x = interior_pixel(masks, 5)
    world = layer.data_to_world((y, x))
    wrong_y, wrong_x = int(round(world[0])), int(round(world[1]))
    # World coordinates are micrometers, so treating them as pixels misses the nucleus.
    assert (wrong_y, wrong_x) != (y, x)
    assert label_at_world(layer, world, masks) == 5


def test_background_out_of_bounds_and_empty():
    masks, _, _ = _toy_tables()
    layer = AffineLayer(scale=(0.5, 0.5), translate=(4.0, 7.0))
    result = validate_background_and_bounds(layer, masks)
    assert result["n_failures"] == 0
    assert mask_index_from_world(layer, layer.data_to_world((-1, 0)), masks.shape) is None


def test_different_scales():
    assert dummy_layer_roundtrip(scale=(1.0, 1.0), translate=(0.0, 0.0))
    assert dummy_layer_roundtrip(scale=(0.263012, 0.263012), translate=(0.0, 0.0))
    assert dummy_layer_roundtrip(scale=(2.5, 1.25), translate=(10.0, -8.0))


def test_real_napari_layer_if_available():
    try:
        import napari
    except ImportError:
        return
    masks, features, clustered = _toy_tables()
    viewer = napari.Viewer(show=False)
    layer = viewer.add_labels(masks, name="Instance masks", scale=(MPP_UM, MPP_UM), translate=(1.5, 2.5))
    result = validate_layer_mapping(layer, masks, features, clustered, "ROI_1", nuclei=clustered)
    viewer.close()
    assert result["n_failures"] == 0


def test_authoritative_rois_if_present():
    mask_path = ROOT / "results" / "segmentation" / "ROI_1_filtered_masks.npy"
    cluster_path = ROOT / "results" / "clustering" / "eligible_with_clusters.csv"
    feature_path = ROOT / "results" / "features" / "v2_shared_quantization" / "all_features.csv"
    image_path = ROOT / "rois" / "native_40x" / "ROI_1_40x.png"
    if not (mask_path.exists() and cluster_path.exists() and feature_path.exists() and image_path.exists()):
        return
    from he_mini.coordinate_validation import select_validation_nuclei
    from he_mini.morphology import tissue_mask
    from he_mini.nuclei import load_clustered, load_features, load_masks, load_rgb

    try:
        import napari
    except ImportError:
        napari = None

    for roi_id in ("ROI_1", "ROI_2"):
        masks = load_masks(roi_id)
        features = load_features()
        clustered = load_clustered()
        tissue = tissue_mask(load_rgb(roi_id))
        nuclei = select_validation_nuclei(masks, clustered[clustered.roi_id == roi_id], tissue)
        if napari is None:
            layer = AffineLayer(scale=(MPP_UM, MPP_UM))
            viewer = None
        else:
            viewer = napari.Viewer(show=False)
            layer = viewer.add_labels(masks, name="Instance masks", scale=(MPP_UM, MPP_UM))
        result = validate_layer_mapping(
            layer, masks, features, clustered, roi_id, nuclei=nuclei, tissue=tissue
        )
        bounds = validate_background_and_bounds(layer, masks)
        if viewer is not None:
            viewer.close()
        assert result["n_tested"] >= 6
        assert result["n_failures"] == 0, result["failures"]
        assert bounds["n_failures"] == 0, bounds["failures"]
