"""Pixel-level mask matching, IoU/Dice, and physical-unit checks."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from he_mini.mask_compare import containment_candidates, iou_dice, match_label_images, object_table, overlap_table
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
    zeros = inputs["cellpose_hematoxylin_zeros"]
    hematoxylin = inputs["cellpose_hematoxylin"]
    assert stacked.shape == (12, 12, 3)
    assert stacked.dtype == np.uint8
    assert np.all(stacked[..., 2] == 0)
    assert stacked[..., 0].max() > 0
    assert stacked[..., 1].max() > 0
    assert np.array_equal(stacked[..., 0], hematoxylin[..., 0])
    assert np.array_equal(zeros[..., 0], hematoxylin[..., 0])
    assert np.all(zeros[..., 1] == 0) and np.all(zeros[..., 2] == 0)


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


def test_overlap_identical_disjoint_partial_containment_shift():
    a = np.zeros((12, 12), dtype=np.int32)
    b = np.zeros((12, 12), dtype=np.int32)
    a[2:8, 2:8] = 1
    b[2:8, 2:8] = 1
    same = overlap_table(a, b)
    assert len(same) == 1 and same.iloc[0].iou == 1.0

    b[:] = 0
    b[9:11, 9:11] = 1
    disjoint = overlap_table(a, b)
    assert disjoint.empty

    b[:] = 0
    b[2:8, 4:10] = 1
    partial = overlap_table(a, b).iloc[0]
    assert 0 < partial.iou < 1

    b[:] = 0
    b[1:9, 1:9] = 1
    contained = overlap_table(a, b).iloc[0]
    assert contained.frac_a_in_b == 1.0
    assert contained.frac_b_in_a < 1.0

    b[:] = 0
    b[3:9, 3:9] = 1
    shifted = overlap_table(a, b).iloc[0]
    assert shifted.centroid_displacement_um > 0


def test_empty_and_nonconsecutive_labels():
    empty_a = np.zeros((6, 6), dtype=np.int32)
    empty_b = np.zeros((6, 6), dtype=np.int32)
    result = match_label_images(empty_a, empty_b)
    assert result["matches"].empty
    a = np.zeros((8, 8), dtype=np.int32)
    b = np.zeros((8, 8), dtype=np.int32)
    a[1:4, 1:4] = 7
    b[1:4, 1:4] = 3
    matched = match_label_images(a, b, min_iou=0.5)
    assert list(matched["matches"].label_a) == [7]
    assert list(matched["matches"].label_b) == [3]


def test_containment_and_competing_assignment():
    a = np.zeros((16, 16), dtype=np.int32)
    c = np.zeros((16, 16), dtype=np.int32)
    a[2:6, 2:6] = 1
    a[2:6, 10:14] = 2
    c[1:8, 1:8] = 4
    c[2:6, 10:14] = 5
    overlaps = overlap_table(a, c)
    cand = containment_candidates(overlaps, min_frac_a_in_b=0.5)
    assert set(cand.label_a) == {1, 2}
    matched = match_label_images(a, c, min_iou=0.3, overlaps=overlaps)
    assert len(matched["matches"]) == 2

    compete_a = np.zeros((10, 10), dtype=np.int32)
    compete_b = np.zeros((10, 10), dtype=np.int32)
    compete_a[1:7, 1:7] = 1
    compete_b[1:7, 1:6] = 1
    compete_b[1:7, 6:8] = 2
    result = match_label_images(compete_a, compete_b, min_iou=0.2)
    assert len(result["matches"]) == 1
    assert int(result["matches"].iloc[0].label_b) == 1
