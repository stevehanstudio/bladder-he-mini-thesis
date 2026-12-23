"""Checks for continuous feature overlays and label alignment."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from he_mini.feature_overlay import feature_lookup, filled_feature_image, threshold_mask
from he_mini.heterogeneity import assign_eccentricity_category, variability_ratio_table
from he_mini.resolution import adjacent_flows, membership_retention


def test_overlay_uses_segmentation_labels_not_row_order():
    masks = np.array([[0, 1, 1], [2, 2, 0]], dtype=np.int32)
    table = pd.DataFrame({"label": [2, 1], "eccentricity": [0.9, 0.2]})
    lut = feature_lookup(table, "eccentricity", int(masks.max()))
    image = filled_feature_image(masks, lut)
    assert np.isnan(image[0, 0])
    assert image[0, 1] == np.float32(0.2)
    assert image[1, 0] == np.float32(0.9)


def test_threshold_and_cluster_filter_combine():
    masks = np.array([[0, 1, 2], [3, 3, 0]], dtype=np.int32)
    table = pd.DataFrame(
        {
            "label": [1, 2, 3],
            "leiden_C": [1, 1, 0],
            "eccentricity": [0.2, 0.9, 0.5],
        }
    )
    selected = table[(table.leiden_C == 1) & (table.eccentricity >= 0.85)]
    lut = feature_lookup(selected, "eccentricity", int(masks.max()))
    overlay = threshold_mask(masks, lut, 0.85, 1.0)
    assert overlay[0, 1] == 0
    assert overlay[0, 2] == 1
    assert overlay[1, 0] == 0


def test_variability_ratio_reference_is_one_for_identical_iqr():
    df = pd.DataFrame(
        {
            "leiden_C": [0, 0, 0, 0, 1, 1, 1, 1],
            "eccentricity": [0.1, 0.2, 0.3, 0.4, 0.1, 0.2, 0.3, 0.4],
        }
    )
    table = variability_ratio_table(df, ["eccentricity"])
    assert np.allclose(table["eccentricity"], 1.0)


def test_eccentricity_categories_and_flow_counts():
    values = pd.Series([0.2, 0.5, 0.8, 0.9, 0.97])
    cats = assign_eccentricity_category(values)
    assert list(cats) == [
        "nearly_circular",
        "mildly_elongated",
        "moderately_elongated",
        "highly_elongated",
        "very_highly_elongated",
    ]
    source = np.array([0, 0, 1, 1])
    dest = np.array([2, 3, 3, 3])
    flows = adjacent_flows(source, dest, 0.4, 0.5)
    assert int(flows.shared_n.sum()) == 4


def test_unmatched_runs_are_not_counted_as_retention():
    baseline = np.array([0, 1, 1, 1, 1, 1])
    absorbed = np.array([2, 2, 2, 2, 2, 2])
    retention, matched = membership_retention(baseline, [absorbed], match_jaccard_min=0.25)
    # Cluster 0 has Jaccard 1/6 < 0.25, so that unmatched run is not counted as retention.
    assert matched[0] == 0
    assert np.isnan(retention[0])
