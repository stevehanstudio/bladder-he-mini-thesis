"""Checks for graph reuse, Jaccard matching, and transition normalization."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from he_mini.clustering import build_knn_graph, graph_checksum, leiden_from_graph
from he_mini.stability import destination_summary, jaccard_sets, match_clusters, transition_tables


def test_graph_checksum_is_reproducible():
    rng = np.random.default_rng(0)
    embedding = rng.normal(size=(80, 4))
    _, edges_a = build_knn_graph(embedding, n_neighbors=5)
    _, edges_b = build_knn_graph(embedding, n_neighbors=5)
    assert edges_a == edges_b
    assert graph_checksum(edges_a, 80) == graph_checksum(edges_b, 80)


def test_fixed_graph_leiden_runs():
    rng = np.random.default_rng(1)
    embedding = np.vstack(
        [
            rng.normal(loc=0.0, scale=0.2, size=(40, 3)),
            rng.normal(loc=3.0, scale=0.2, size=(40, 3)),
        ]
    )
    graph, edges = build_knn_graph(embedding, n_neighbors=8)
    a = leiden_from_graph(graph, resolution=0.5, seed=42)
    b = leiden_from_graph(graph, resolution=0.5, seed=42)
    assert np.array_equal(a, b)
    assert graph_checksum(edges, embedding.shape[0])


def test_transition_rows_sum_to_100():
    baseline = np.array([0, 0, 0, 1, 1, 1, 2, 2])
    other = np.array([5, 5, 7, 7, 7, 8, 8, 8])
    percents, counts, columns = transition_tables(baseline, other)
    assert list(percents.index) == [0, 1, 2]
    assert set(columns) == {5, 7, 8}
    assert np.allclose(percents.sum(axis=1), 100.0)
    assert int(counts.to_numpy().sum()) == len(baseline)


def test_jaccard_and_absorption_are_distinguished():
    baseline = np.array([0, 0, 0, 0, 1, 1])
    absorbed = np.array([3, 3, 3, 3, 3, 3])
    rec = destination_summary(baseline, absorbed, 0)
    assert rec["recovered_fraction_pct"] == 100.0
    assert rec["best_jaccard"] < 1.0
    mapping = match_clusters(baseline, absorbed)
    assert 3 in mapping
    assert jaccard_sets(baseline == 0, absorbed == 3) < 1.0
