"""Leiden resolution sweep and clustering-tree helpers."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score

from he_mini.clustering import build_knn_graph, graph_checksum, leiden_from_graph
from he_mini.interpretation import pca_embedding_for_experiment
from he_mini.stability import DEFAULT_SEEDS, MATCH_JACCARD_MIN, invert_mapping, jaccard_sets, match_clusters

RESOLUTIONS = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.60, 0.70, 0.80, 1.00]
SMALL_CLUSTER_FRACTIONS = (0.01, 0.05)
SILHOUETTE_SAMPLE = 4000
BASELINE_GRAPH_CHECKSUM = "388651ddc5eb0aab2577245730d6b6e36a48f26008b82102a7da557bd80ffb8f"


def resolution_key(resolution: float) -> str:
    return f"{resolution:.2f}"


def prepare_experiment_c_graph(clustered: pd.DataFrame):
    pcs, pca, features, n_pcs = pca_embedding_for_experiment(clustered, "C")
    graph, edges = build_knn_graph(pcs, n_neighbors=15)
    checksum = graph_checksum(edges, pcs.shape[0])
    return {
        "pcs": pcs,
        "pca": pca,
        "features": features,
        "n_pcs": n_pcs,
        "graph": graph,
        "edges": edges,
        "checksum": checksum,
        "matches_baseline": checksum == BASELINE_GRAPH_CHECKSUM,
    }


def labels_path(out_dir: Path, resolution: float, seed: int) -> Path:
    return out_dir / "labels" / f"res_{resolution_key(resolution)}_seed_{seed}.npy"


def load_or_run_labels(graph, out_dir: Path, resolution: float, seed: int) -> np.ndarray:
    path = labels_path(out_dir, resolution, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return np.load(path)
    labels = leiden_from_graph(graph, resolution=resolution, seed=seed)
    np.save(path, labels)
    return labels


def safe_silhouette_sample(embedding: np.ndarray, labels: np.ndarray, sample_idx: np.ndarray) -> float:
    if len(np.unique(labels)) < 2:
        return np.nan
    return float(silhouette_score(embedding[sample_idx], labels[sample_idx]))


def evaluate_resolution_runs(
    embedding: np.ndarray,
    labels_by_seed: dict[int, np.ndarray],
    sample_idx: np.ndarray,
    n: int,
) -> dict:
    seeds = list(labels_by_seed)
    labels = [labels_by_seed[seed] for seed in seeds]
    n_clusters = [int(len(np.unique(lab))) for lab in labels]
    aris = []
    nmis = []
    sils = []
    smallest = []
    largest = []
    largest_pct = []
    small_1 = []
    small_5 = []
    for lab in labels:
        counts = pd.Series(lab).value_counts()
        smallest.append(int(counts.min()))
        largest.append(int(counts.max()))
        largest_pct.append(100.0 * float(counts.max()) / n)
        small_1.append(100.0 * float(counts[counts < SMALL_CLUSTER_FRACTIONS[0] * n].sum()) / n)
        small_5.append(100.0 * float(counts[counts < SMALL_CLUSTER_FRACTIONS[1] * n].sum()) / n)
        sils.append(safe_silhouette_sample(embedding, lab, sample_idx))
    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            aris.append(adjusted_rand_score(labels[i], labels[j]))
            nmis.append(normalized_mutual_info_score(labels[i], labels[j]))
    return {
        "n_clusters_median": float(np.median(n_clusters)),
        "n_clusters_min": int(np.min(n_clusters)),
        "n_clusters_max": int(np.max(n_clusters)),
        "mean_pairwise_ari": float(np.mean(aris)) if aris else np.nan,
        "median_pairwise_ari": float(np.median(aris)) if aris else np.nan,
        "min_pairwise_ari": float(np.min(aris)) if aris else np.nan,
        "max_pairwise_ari": float(np.max(aris)) if aris else np.nan,
        "mean_pairwise_nmi": float(np.mean(nmis)) if nmis else np.nan,
        "median_silhouette": float(np.nanmedian(sils)),
        "smallest_cluster_median": float(np.median(smallest)),
        "largest_cluster_median": float(np.median(largest)),
        "largest_cluster_pct_median": float(np.median(largest_pct)),
        "small_cluster_pct_1pct_median": float(np.median(small_1)),
        "small_cluster_pct_5pct_median": float(np.median(small_5)),
        "seed42_n_clusters": int(len(np.unique(labels_by_seed[42]))),
        "seed42_silhouette": safe_silhouette_sample(embedding, labels_by_seed[42], sample_idx),
    }


def adjacent_flows(source: np.ndarray, dest: np.ndarray, source_res: float, dest_res: float) -> pd.DataFrame:
    rows = []
    n = len(source)
    for src in np.unique(source):
        src_mask = source == src
        src_n = int(src_mask.sum())
        for dst in np.unique(dest):
            shared = int(np.logical_and(src_mask, dest == dst).sum())
            if shared == 0:
                continue
            dst_n = int((dest == dst).sum())
            rows.append(
                {
                    "source_resolution": source_res,
                    "dest_resolution": dest_res,
                    "source_cluster": int(src),
                    "dest_cluster": int(dst),
                    "shared_n": shared,
                    "source_fraction": shared / src_n if src_n else np.nan,
                    "dest_fraction": shared / dst_n if dst_n else np.nan,
                    "population_fraction": shared / n,
                }
            )
    table = pd.DataFrame(rows)
    if int(table.shared_n.sum()) != n:
        raise RuntimeError("Transition counts do not reconcile with the eligible population.")
    return table


def membership_retention(
    baseline: np.ndarray,
    alt_labels: list[np.ndarray],
    match_jaccard_min: float = MATCH_JACCARD_MIN,
) -> tuple[np.ndarray, np.ndarray]:
    """Return retention among adequately matched runs and the number of such runs.

    Unmatched runs are tracked separately and are not counted as successful retention.
    """
    n = len(baseline)
    retained = np.zeros(n, dtype=float)
    matched_runs = np.zeros(n, dtype=int)
    for labels in alt_labels:
        mapping = match_clusters(baseline, labels)
        inverse = invert_mapping(mapping)
        for cluster in np.unique(baseline):
            alt = inverse.get(int(cluster))
            mask = baseline == cluster
            if alt is None:
                continue
            score = jaccard_sets(mask, labels == alt)
            if score < match_jaccard_min:
                continue
            matched_runs[mask] += 1
            retained[mask] += (labels[mask] == alt).astype(float)
    retention = np.divide(retained, matched_runs, out=np.full(n, np.nan), where=matched_runs > 0)
    return retention, matched_runs


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, default=str))
