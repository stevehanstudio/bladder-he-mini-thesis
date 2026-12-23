"""Checks for directed neighborhoods, mixing matrices, Jaccard, and silhouette."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from he_mini.separation import (
    directed_knn_indices,
    jaccard_worked_example,
    mixing_matrix,
    neighborhood_jaccard,
    neighborhood_label_entropy,
    per_nucleus_mixing,
    same_run_jaccard_is_zero,
    silhouette_samples_chunked,
)


def test_query_nucleus_is_excluded_from_neighbors():
    embedding = np.array(
        [
            [0.0, 0.0],
            [0.1, 0.0],
            [0.0, 0.1],
            [5.0, 5.0],
            [5.1, 5.0],
            [5.0, 5.1],
        ]
    )
    neighbors = directed_knn_indices(embedding, k=2)
    for i, row in enumerate(neighbors):
        assert i not in set(row)
        assert len(row) == 2


def test_mixing_rows_sum_to_100():
    labels = np.array([0, 0, 0, 1, 1, 1])
    embedding = np.array(
        [
            [0.0, 0.0],
            [0.1, 0.0],
            [0.2, 0.0],
            [3.0, 0.0],
            [3.1, 0.0],
            [3.2, 0.0],
        ]
    )
    neighbors = directed_knn_indices(embedding, k=2)
    mixing = mixing_matrix(labels, neighbors, cluster_ids=[0, 1])
    for cluster in [0, 1]:
        assert np.isclose(mixing.loc[cluster].sum(), 100.0)


def test_homogeneous_and_mixed_entropy():
    assert neighborhood_label_entropy(np.array([1, 1, 1, 1]), n_clusters=3) == 0.0
    mixed = neighborhood_label_entropy(np.array([0, 1, 0, 1]), n_clusters=3)
    assert mixed > 0.0


def test_jaccard_worked_example_and_retention():
    example = jaccard_worked_example(k=15, shared=10)
    assert example["union"] == 20
    assert np.isclose(example["jaccard"], 0.5)
    assert np.isclose(example["pca_neighbors_retained_in_umap"], 10 / 15)
    pca_idx = np.array([[1, 2, 3], [0, 2, 3]])
    umap_idx = np.array([[1, 2, 4], [0, 2, 5]])
    jaccard, retained = neighborhood_jaccard(pca_idx, umap_idx)
    assert np.isclose(jaccard[0], 2 / 4)
    assert np.isclose(retained[0], 2 / 3)


def test_same_run_cluster_jaccard_is_zero():
    labels = np.array([0, 0, 1, 1, 3, 3])
    assert same_run_jaccard_is_zero(labels, 0, 1) == 0.0
    assert same_run_jaccard_is_zero(labels, 0, 3) == 0.0


def test_chunked_silhouette_matches_known_separation():
    embedding = np.vstack(
        [
            np.array([[0.0, 0.0], [0.1, 0.0], [0.0, 0.1]]),
            np.array([[5.0, 5.0], [5.1, 5.0], [5.0, 5.1]]),
        ]
    )
    labels = np.array([0, 0, 0, 1, 1, 1])
    sil, nearest = silhouette_samples_chunked(embedding, labels, chunk_size=2)
    assert np.all(sil > 0.8)
    assert set(nearest[:3]) == {1}
    assert set(nearest[3:]) == {0}


def test_per_nucleus_own_fraction():
    labels = np.array([0, 0, 1])
    neighbors = np.array([[1, 2], [0, 2], [0, 1]])
    table = per_nucleus_mixing(labels, neighbors, cluster_ids=[0, 1])
    assert table.loc[0, "own_neighbor_count"] == 1
    assert np.isclose(table.loc[0, "own_neighbor_fraction"], 0.5)
