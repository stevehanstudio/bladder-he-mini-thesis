"""Coordinate and identifier mapping checks."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from he_mini.nuclei import (
    cluster_binary_image,
    cluster_label_image,
    lookup_nucleus,
    lookup_object,
    points_yx,
)


def test_lookup_uses_roi_and_label_not_row_order():
    table = pd.DataFrame(
        {
            "roi_id": ["ROI_2", "ROI_1", "ROI_1"],
            "label": [1, 2, 1],
            "object_id": ["ROI_2_1", "ROI_1_2", "ROI_1_1"],
            "centroid_y": [10.0, 20.0, 30.0],
            "centroid_x": [11.0, 21.0, 31.0],
        }
    )
    row = lookup_nucleus(table, "ROI_1", 1)
    assert row is not None
    assert row.object_id == "ROI_1_1"
    assert lookup_object(table, "ROI_2_1").label == 1
    assert lookup_nucleus(table, "ROI_1", 99) is None


def test_cluster_label_image_and_napari_point_order():
    masks = np.array([[0, 1], [2, 2]], dtype=np.int32)
    table = pd.DataFrame({"label": [2, 1], "leiden_C": [5, 3]})
    mapped = cluster_label_image(masks, table, "C")
    assert mapped[0, 1] == 4
    assert mapped[1, 0] == 6
    cluster_five = cluster_binary_image(masks, table, "C", 5)
    assert cluster_five[0, 1] == 0
    assert cluster_five[1, 0] == 1
    assert cluster_five[1, 1] == 1
    points = points_yx(pd.DataFrame({"centroid_y": [4.5], "centroid_x": [7.5]}))
    assert points.shape == (1, 2)
    assert points[0, 0] == 4.5
    assert points[0, 1] == 7.5


def test_authoritative_tables_if_present():
    feature_path = ROOT / "results" / "features" / "v2_shared_quantization" / "all_features.csv"
    cluster_path = ROOT / "results" / "clustering" / "eligible_with_clusters.csv"
    mask_path = ROOT / "results" / "segmentation" / "ROI_1_filtered_masks.npy"
    if not (feature_path.exists() and cluster_path.exists() and mask_path.exists()):
        return
    features = pd.read_csv(feature_path)
    clustered = pd.read_csv(cluster_path)
    assert features["object_id"].is_unique
    assert clustered["object_id"].is_unique
    assert not features.duplicated(["roi_id", "label"]).any()
    masks = np.load(mask_path)
    roi1 = features[features.roi_id == "ROI_1"]
    y = np.clip(np.rint(roi1.centroid_y).astype(int), 0, masks.shape[0] - 1)
    x = np.clip(np.rint(roi1.centroid_x).astype(int), 0, masks.shape[1] - 1)
    assert np.array_equal(masks[y, x], roi1.label.to_numpy())
    assert (clustered.roi_id == "ROI_1").sum() == 10573
    assert (clustered.roi_id == "ROI_2").sum() == 11040
