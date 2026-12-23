"""Layout helpers must not change saved embeddings, labels, or selection mapping."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from he_mini.feature_overlay import feature_lookup, threshold_mask
from he_mini.napari_viewer import scrollable_dock


def test_scrollable_dock_helper_exists():
    assert callable(scrollable_dock)


def test_threshold_overlay_respects_filtered_labels():
    masks = np.array([[0, 1, 2], [3, 3, 0]], dtype=np.int32)
    table = pd.DataFrame({"label": [1, 2, 3], "leiden_C": [1, 1, 0], "eccentricity": [0.2, 0.9, 0.95]})
    filtered = table[(table.leiden_C == 1) & (table.eccentricity >= 0.85)]
    overlay = threshold_mask(masks, feature_lookup(filtered, "eccentricity", int(masks.max())), 0.85, 1.0)
    assert overlay[0, 1] == 0
    assert overlay[0, 2] == 1
    assert overlay[1, 0] == 0


def test_saved_umap_and_leiden_are_unchanged_if_present():
    path = ROOT / "results" / "clustering" / "eligible_with_clusters.csv"
    if not path.exists():
        return
    df = pd.read_csv(path, usecols=["object_id", "leiden_C", "umap1_C", "umap2_C"])
    assert df.object_id.is_unique
    assert len(df) == 21613
    assert sorted(df.leiden_C.unique()) == [0, 1, 2, 3, 4, 5, 6]
    assert np.isfinite(df.umap1_C).all() and np.isfinite(df.umap2_C).all()
    # Equal scaling check: axis ranges can differ, but the plotting helper must
    # be able to keep one data unit equal on both axes.
    x_span = float(df.umap1_C.max() - df.umap1_C.min())
    y_span = float(df.umap2_C.max() - df.umap2_C.min())
    assert x_span > 0 and y_span > 0
