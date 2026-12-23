"""Atlas crop, sampling, synthetic geometry, and GLCM checks."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from he_mini.morphology_atlas import (
    CROP_UM,
    demo_glcm_matrix,
    ellipse_reference,
    extract_crop,
    glcm_horizontal,
    lookup_object,
    manual_haralick_from_probs,
    normalize_glcm,
    physical_crop_size_px,
    sample_percentile_nuclei,
    synthetic_shape_table,
    thin_boundary_overlay,
)
from he_mini.nuclei import MPP_UM
from he_mini.texture import HARALICK_NAMES


def test_object_lookup_and_roi():
    table = pd.DataFrame(
        {
            "object_id": ["ROI_1_2", "ROI_2_2"],
            "roi_id": ["ROI_1", "ROI_2"],
            "label": [2, 2],
        }
    )
    row = lookup_object(table, "ROI_1_2")
    assert row.roi_id == "ROI_1"
    assert int(row.label) == 2


def test_physical_crop_dimensions_and_edges():
    image = np.arange(20 * 20, dtype=np.int32).reshape(20, 20)
    crop, box = extract_crop(image, cy=1.0, cx=1.0, crop_um=CROP_UM, mpp=MPP_UM)
    expected = physical_crop_size_px(CROP_UM, MPP_UM)
    assert crop.shape == (expected, expected)
    assert crop[0, 0] == 0
    assert expected == 2 * int(round((CROP_UM / MPP_UM) / 2.0))


def test_mask_and_boundary_alignment():
    rgb = np.zeros((9, 9, 3), dtype=np.uint8)
    mask = np.zeros((9, 9), dtype=bool)
    mask[3:6, 3:6] = True
    overlay = thin_boundary_overlay(rgb, mask)
    assert overlay.shape == rgb.shape
    assert np.any(np.all(overlay == [0, 255, 255], axis=-1))
    assert overlay[4, 4].tolist() == [0, 0, 0]


def test_percentile_sampling_is_reproducible():
    rows = []
    for i in range(60):
        rows.append(
            {
                "object_id": f"ROI_{1 + i % 2}_{i+1}",
                "roi_id": f"ROI_{1 + i % 2}",
                "label": i + 1,
                "area_um2": float(i),
                "eligible": True,
            }
        )
    table = pd.DataFrame(rows)
    a = sample_percentile_nuclei(table, "area_um2", seed=42)
    b = sample_percentile_nuclei(table, "area_um2", seed=42)
    assert list(a.object_id) == list(b.object_id)
    assert a.object_id.nunique() == len(a)
    assert set(a.percentile) == {5, 25, 50, 75, 95}


def test_synthetic_circle_measurements():
    table = synthetic_shape_table()
    circle = table[table["shape"] == "circle"].iloc[0]
    elongated = table[table["shape"] == "highly_elongated"].iloc[0]
    assert circle.eccentricity < elongated.eccentricity
    assert circle.circularity > 0.8
    crescent = table[table["shape"] == "crescent"].iloc[0]
    assert crescent.solidity < circle.solidity


def test_ellipse_relationship():
    ref = ellipse_reference((0.0, 0.8))
    assert np.isclose(ref.iloc[0].aspect_ratio, 1.0)
    expected = 1.0 / np.sqrt(1.0 - 0.8 ** 2)
    assert np.isclose(ref.iloc[1].aspect_ratio, expected)


def test_glcm_manual_and_ordering():
    matrix = demo_glcm_matrix()
    counts = glcm_horizontal(matrix, n_levels=4, ignore_zeros=True)
    probs = normalize_glcm(counts[1:, 1:])
    assert np.isclose(probs.sum(), 1.0)
    manual = manual_haralick_from_probs(probs)
    assert manual["asm"] > 0
    assert HARALICK_NAMES[0] == "haralick_angular_second_moment"
    assert HARALICK_NAMES[1] == "haralick_contrast"
    assert HARALICK_NAMES[-1] == "haralick_imc2"
    assert len(HARALICK_NAMES) == 13


def test_display_scale_is_consistent():
    assert physical_crop_size_px(30.0, MPP_UM) == physical_crop_size_px(30.0, MPP_UM)
    assert physical_crop_size_px(60.0, MPP_UM) > physical_crop_size_px(30.0, MPP_UM)
