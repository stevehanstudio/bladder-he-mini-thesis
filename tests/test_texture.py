"""Synthetic checks for Haralick pair counting and background handling."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from he_mini.texture import count_valid_pairs, haralick_for_mask, quantize_channel


def test_uniform_square_pairs_and_low_contrast():
    mask = np.zeros((8, 8), dtype=np.int32)
    mask[2:6, 2:6] = 1
    q = np.zeros((8, 8), dtype=np.uint8)
    q[mask == 1] = 5
    pairs = count_valid_pairs(mask, 1, q)
    assert pairs["haralick_pairs_0"] == 12
    assert pairs["haralick_pairs_90"] == 12
    feats = haralick_for_mask(q, mask, 1, min_pairs=8)
    assert feats["haralick_valid"]
    assert feats["haralick_contrast"] < 1e-6
    assert feats["haralick_entropy"] < 1e-6


def test_adjacent_labels_do_not_share_pairs():
    mask = np.zeros((6, 8), dtype=np.int32)
    mask[1:5, 1:4] = 1
    mask[1:5, 4:7] = 2
    q = np.ones((6, 8), dtype=np.uint8)
    q[mask == 1] = 3
    q[mask == 2] = 9
    pairs_1 = count_valid_pairs(mask, 1, q)
    # 4 rows x 2 horizontal pairs inside label 1
    assert pairs_1["haralick_pairs_0"] == 8


def test_no_wraparound_pairs():
    mask = np.zeros((4, 4), dtype=np.int32)
    mask[0, 0] = 1
    mask[0, 3] = 1
    q = np.ones((4, 4), dtype=np.uint8)
    pairs = count_valid_pairs(mask, 1, q)
    assert pairs["haralick_pairs_0"] == 0


def test_background_and_low_intensity_encoding():
    channel = np.array([[0.0, 0.2], [0.4, 0.8]])
    q = quantize_channel(channel, n_levels=4, vmin=0.0, vmax=0.8)
    assert q.min() >= 1
    mask = np.array([[0, 1], [1, 1]], dtype=np.int32)
    q = q.copy()
    q[mask == 0] = 0
    feats = haralick_for_mask(q, mask, 1, min_pairs=1)
    assert feats["haralick_n_pixels"] == 3


if __name__ == "__main__":
    test_uniform_square_pairs_and_low_contrast()
    test_adjacent_labels_do_not_share_pairs()
    test_no_wraparound_pairs()
    test_background_and_low_intensity_encoding()
    print("texture tests passed")
