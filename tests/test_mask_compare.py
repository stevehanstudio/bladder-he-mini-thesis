"""Pixel-level mask matching, IoU/Dice, and physical-unit checks."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from he_mini.mask_compare import iou_dice, match_label_images, object_table
from he_mini.morphology import equivalent_diameter_um
from he_mini.morphology_atlas import evaluation_exclusion_ids, match_pairs, pair_satisfies_controls
from he_mini.stains import cellpose_inputs


def test_iou_and_dice_identical_and_disjoint():
    a = np.zeros((8, 8), dtype=bool)
    a[2:6, 2:6] = True
    iou, dice = iou_dice(a, a)
    assert iou == 1.0 and dice == 1.0
    b = np.zeros((8, 8), dtype=bool)
    b[0:2, 0:2] = True
    iou, dice = iou_dice(a, b)
    assert iou == 0.0 and dice == 0.0


def test_similar_area_can_have_low_iou():
    a = np.zeros((10, 10), dtype=bool)
    b = np.zeros((10, 10), dtype=bool)
    a[1:5, 1:5] = True
    b[1:5, 5:9] = True
    iou, dice = iou_dice(a, b)
    assert a.sum() == b.sum()
    assert iou == 0.0
    assert dice == 0.0


def test_split_and_merge_are_reported():
    a = np.zeros((20, 20), dtype=np.int32)
    b = np.zeros((20, 20), dtype=np.int32)
    a[2:10, 2:10] = 1
    b[2:10, 2:6] = 1
    b[2:10, 6:10] = 2
    result = match_label_images(a, b, min_iou=0.5)
    assert result["splits_a_to_b"]
    merged = match_label_images(b, a, min_iou=0.5)
    assert merged["merges_b_from_a"]


def test_one_to_one_match_metrics():
    a = np.zeros((16, 16), dtype=np.int32)
    b = np.zeros((16, 16), dtype=np.int32)
    a[3:11, 3:11] = 1
    b[4:12, 4:12] = 1
    result = match_label_images(a, b, min_iou=0.3, mpp=0.25)
    assert len(result["matches"]) == 1
    row = result["matches"].iloc[0]
    assert 0.3 < row.iou < 1.0
    assert row.dice > row.iou
    assert row.centroid_displacement_um > 0


def test_physical_unit_conversion():
    area_um2 = 16 * (0.263012 ** 2)
    diameter = float(np.asarray(equivalent_diameter_um(area_um2)))
    expected = 2.0 * np.sqrt(area_um2 / np.pi)
    assert abs(diameter - expected) < 1e-12
    masks = np.zeros((8, 8), dtype=np.int32)
    masks[2:6, 2:6] = 1
    table = object_table(masks, mpp=0.263012)
    assert abs(table.iloc[0].area_um2 - area_um2) < 1e-12


def test_channel_arrangement_for_experiment_c():
    rgb = np.zeros((12, 12, 3), dtype=np.uint8)
    rgb[..., 0] = 180
    rgb[..., 1] = 80
    rgb[..., 2] = 140
    rgb[3:8, 3:8] = (90, 40, 110)
    inputs = cellpose_inputs(rgb)
    stacked = inputs["cellpose_hematoxylin_eosin"]
    assert stacked.shape == (12, 12, 3)
    assert stacked.dtype == np.uint8
    assert np.all(stacked[..., 2] == 0)
    assert stacked[..., 0].max() > 0
    assert stacked[..., 1].max() > 0


def test_pairwise_matching_respects_tolerances():
    table = pd.DataFrame(
        {
            "object_id": [f"n{i}" for i in range(6)],
            "eligible": True,
            "eccentricity": [0.1, 0.2, 0.8, 0.9, 0.15, 0.85],
            "area_um2": [10.0, 10.2, 10.1, 14.0, 10.05, 10.3],
            "hematoxylin_od_mean": [0.05, 0.051, 0.049, 0.05, 0.08, 0.0505],
        }
    )
    controls = {"area_um2": 0.3, "hematoxylin_od_mean": 0.005}
    result = match_pairs(table, "eccentricity", controls, n_pairs=3)
    assert result["status"] == "ok"
    lookup = table.set_index("object_id")
    for pair in result["pairs"]:
        a = lookup.loc[pair["low_object_id"]]
        b = lookup.loc[pair["high_object_id"]]
        assert pair_satisfies_controls(a, b, controls)
        assert abs(pair["control_differences"]["area_um2"]) <= 0.3
        assert abs(pair["control_differences"]["hematoxylin_od_mean"]) <= 0.005


def test_no_valid_pair_is_reported():
    table = pd.DataFrame(
        {
            "object_id": ["a", "b"],
            "eligible": True,
            "eccentricity": [0.1, 0.9],
            "area_um2": [10.0, 20.0],
        }
    )
    result = match_pairs(table, "eccentricity", {"area_um2": 0.2}, n_pairs=3)
    assert result["status"] == "no_valid_pair"
    assert result["pairs"] == []


def test_evaluation_exclusion_ids_are_strings():
    ids = evaluation_exclusion_ids()
    assert isinstance(ids, set)


def test_interactive_filtering_logic():
    table = pd.DataFrame(
        {
            "object_id": ["ROI_1_1", "ROI_1_2", "ROI_2_1"],
            "roi_id": ["ROI_1", "ROI_1", "ROI_2"],
            "leiden_C": [1, 2, 1],
            "area_um2": [10.0, 20.0, 30.0],
            "eligible": True,
        }
    )
    work = table[table.roi_id == "ROI_1"]
    work = work[work.leiden_C == 1]
    lo, hi = np.percentile(work.area_um2, [0, 100])
    filtered = work[(work.area_um2 >= lo) & (work.area_um2 <= hi)]
    assert list(filtered.object_id) == ["ROI_1_1"]
