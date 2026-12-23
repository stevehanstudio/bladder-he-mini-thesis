"""Whole-slide, ROI, and comparison-field coordinate checks."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from he_mini.spatial_overview import (
    FIELD_SIZE,
    coverage_table,
    field_table,
    field_xy40,
    napari_rectangles,
    validate_spatial_layout,
)


def test_field_coordinates_use_xy_not_yx():
    table = field_table()
    f1 = table[table.field_id == "F1"].iloc[0]
    assert int(f1.x_px) == 1024
    assert int(f1.y_px) == 3072
    f3 = table[table.field_id == "F3"].iloc[0]
    assert int(f3.x_px) == 0 and int(f3.y_px) == 0
    f5 = table[table.field_id == "F5"].iloc[0]
    assert int(f5.x_px) == 2048 and int(f5.y_px) == 2048


def test_fields_do_not_overlap_and_cover_18_75_percent():
    coverage = coverage_table()
    assert not coverage.fields_overlap.any()
    assert np.allclose(coverage.coverage_pct, 18.75)
    assert set(coverage.roi_id) == {"ROI_1", "ROI_2"}


def test_saved_crops_match_parent_roi_pixels():
    report = validate_spatial_layout(ROOT)
    assert report["discrepancies"] == []
    assert all(item["exact_match"] for item in report["fields"])
    f2 = next(item for item in report["fields"] if item["field_id"] == "F2")
    assert f2["swapped_xy_match"] is True  # F2 is on the diagonal, so this is expected
    f1 = next(item for item in report["fields"] if item["field_id"] == "F1")
    assert f1["swapped_xy_match"] is False


def test_napari_rectangles_are_yx_and_match_field_size():
    shapes, labels, colors = napari_rectangles("ROI_1")
    assert labels == ["F1", "F2", "F3"]
    assert len(colors) == 3
    yx = shapes[0]
    spec_x, spec_y = field_xy40({"xy20": (512, 1536)})
    assert yx[0, 0] == spec_y
    assert yx[0, 1] == spec_x
    assert yx[2, 0] - yx[0, 0] == FIELD_SIZE
    assert yx[2, 1] - yx[0, 1] == FIELD_SIZE
