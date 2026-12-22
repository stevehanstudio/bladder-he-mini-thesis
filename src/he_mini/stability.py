"""Cluster stability, transition, and composition-robustness helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.neighbors import NearestNeighbors

from he_mini.clustering import (
    build_knn_graph,
    graph_checksum,
    leiden_from_graph,
)
from he_mini.interpretation import composition_table, pca_embedding_for_experiment


DEFAULT_SEEDS = [42, 7, 99, 1, 2, 3, 11, 13, 17, 19]
MATCH_JACCARD_MIN = 0.25
SUBSTANTIAL_FRACTION = 0.10


def jaccard_sets(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter / union) if union else np.nan


def match_clusters(reference: np.ndarray, other: np.ndarray) -> dict[int, int]:
    """Maximum-overlap one-to-one matching from alternative IDs to baseline IDs."""
    ref_ids = np.unique(reference)
    oth_ids = np.unique(other)
    cost = np.zeros((len(ref_ids), len(oth_ids)))
    for i, a in enumerate(ref_ids):
        for j, b in enumerate(oth_ids):
            cost[i, j] = -np.sum((reference == a) & (other == b))
    ri, cj = linear_sum_assignment(cost)
    mapping = {int(oth_ids[j]): int(ref_ids[i]) for i, j in zip(ri, cj)}
    return mapping


def invert_mapping(mapping: dict[int, int]) -> dict[int, int]:
    return {dst: src for src, dst in mapping.items()}


def transition_tables(baseline: np.ndarray, other: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame, list[int]]:
    """Row-normalized transition percentages and raw counts.

    Columns are reordered by maximum-overlap matching. Unmatched alternative
    clusters are retained.
    """
    mapping = match_clusters(baseline, other)
    baseline_ids = [int(v) for v in np.unique(baseline)]
    other_ids = [int(v) for v in np.unique(other)]
    matched_order = []
    used = set()
    inverse = invert_mapping(mapping)
    for base in baseline_ids:
        alt = inverse.get(base)
        if alt is not None:
            matched_order.append(int(alt))
            used.add(int(alt))
    unmatched = [cid for cid in other_ids if cid not in used]
    column_ids = matched_order + unmatched
    counts = pd.DataFrame(0, index=baseline_ids, columns=column_ids, dtype=int)
    for i, base in enumerate(baseline):
        counts.loc[int(base), int(other[i])] += 1
    percents = counts.div(counts.sum(axis=1).replace(0, np.nan), axis=0) * 100.0
    counts.index.name = "baseline_cluster"
    percents.index.name = "baseline_cluster"
    return percents, counts, column_ids


def destination_summary(baseline: np.ndarray, other: np.ndarray, cluster: int) -> dict:
    mask = baseline == int(cluster)
    n = int(mask.sum())
    dest = pd.Series(other[mask]).value_counts()
    mapping = match_clusters(baseline, other)
    inverse = invert_mapping(mapping)
    matched_alt = inverse.get(int(cluster))
    matched_jaccard = (
        jaccard_sets(mask, other == matched_alt) if matched_alt is not None else 0.0
    )
    best_alt = None
    best_j = -1.0
    best_overlap = 0
    for alt in np.unique(other):
        score = jaccard_sets(mask, other == alt)
        overlap = int(np.logical_and(mask, other == alt).sum())
        if score > best_j:
            best_j = score
            best_alt = int(alt)
            best_overlap = overlap
    top = dest.index.tolist()
    first = int(top[0]) if top else None
    second = int(top[1]) if len(top) > 1 else None
    first_pct = 100.0 * float(dest.iloc[0]) / n if n and first is not None else np.nan
    second_pct = 100.0 * float(dest.iloc[1]) / n if n and second is not None else np.nan
    substantial = int((dest / n >= SUBSTANTIAL_FRACTION).sum()) if n else 0
    recovered = 100.0 * best_overlap / n if n else np.nan
    if substantial >= 3 or (np.isfinite(second_pct) and second_pct >= 25 and first_pct < 70):
        pattern = "split"
    elif recovered >= 70 and best_j < 0.30:
        pattern = "merged_or_absorbed"
    elif matched_jaccard < 0.15 and best_j >= 0.25:
        pattern = "poor_one_to_one_match"
    elif best_j < 0.15:
        pattern = "poor_separation"
    else:
        pattern = "partially_preserved"
    return {
        "cluster": int(cluster),
        "n": n,
        "largest_destination": first,
        "largest_destination_pct": first_pct,
        "second_destination": second,
        "second_destination_pct": second_pct,
        "n_substantial_destinations": substantial,
        "pattern": pattern,
        "best_overlap_cluster": best_alt,
        "best_jaccard": float(best_j) if best_j >= 0 else np.nan,
        "matched_jaccard": float(matched_jaccard) if matched_alt is not None else 0.0,
        "matched_alternative_cluster": matched_alt,
        "recovered_fraction_pct": recovered,
    }


def neighborhood_stability(
    embedding: np.ndarray,
    label_runs: list[np.ndarray],
    n_neighbors: int = 15,
) -> np.ndarray:
    """Per-nucleus neighborhood co-assignment consistency.

    For nucleus i, let N_i be its k nearest neighbors in the baseline PCA
    embedding, excluding itself. For each alternative labeling L_s,

        c_{i,s} = (1 / |N_i|) * sum_{j in N_i} 1[L_s(i) = L_s(j)]

    The reported stability is the mean of c_{i,s} across the alternative
    seeds. A value of 1 means the nucleus remained co-clustered with all of
    its baseline morphological neighbors in every alternative run.
    """
    nn = NearestNeighbors(n_neighbors=n_neighbors + 1, metric="euclidean")
    nn.fit(embedding)
    neighbors = nn.kneighbors(return_distance=False)[:, 1:]
    scores = []
    for labels in label_runs:
        same = labels[neighbors] == labels[:, None]
        scores.append(same.mean(axis=1))
    return np.mean(np.vstack(scores), axis=0)


def run_fixed_graph_stability(
    clustered: pd.DataFrame,
    experiment: str = "C",
    seeds: list[int] | None = None,
    n_neighbors: int = 15,
    resolution: float = 0.5,
) -> dict:
    seeds = DEFAULT_SEEDS if seeds is None else list(seeds)
    pcs, pca, features, n_pcs = pca_embedding_for_experiment(clustered, experiment)
    graph, edges = build_knn_graph(pcs, n_neighbors=n_neighbors)
    checksum = graph_checksum(edges, pcs.shape[0])
    # Rebuild independently to verify equality.
    graph_b, edges_b = build_knn_graph(pcs, n_neighbors=n_neighbors)
    checksum_b = graph_checksum(edges_b, pcs.shape[0])
    label_runs = [leiden_from_graph(graph, resolution=resolution, seed=seed) for seed in seeds]
    ari = np.eye(len(seeds))
    nmi = np.eye(len(seeds))
    for i in range(len(seeds)):
        for j in range(i + 1, len(seeds)):
            ari[i, j] = ari[j, i] = adjusted_rand_score(label_runs[i], label_runs[j])
            nmi[i, j] = nmi[j, i] = normalized_mutual_info_score(label_runs[i], label_runs[j])
    baseline = label_runs[seeds.index(42)] if 42 in seeds else label_runs[0]
    saved = clustered[f"leiden_{experiment}"].to_numpy()
    return {
        "seeds": seeds,
        "pcs": pcs,
        "n_pcs": n_pcs,
        "features": features,
        "graph_checksum": checksum,
        "graph_checksum_rebuild": checksum_b,
        "graph_equal": bool(checksum == checksum_b and edges == edges_b),
        "n_edges": len(edges),
        "n_neighbors": n_neighbors,
        "resolution": resolution,
        "labels": label_runs,
        "ari": ari,
        "nmi": nmi,
        "baseline": baseline,
        "baseline_matches_saved": bool(np.array_equal(baseline, saved)),
    }


def composition_across_seeds(
    clustered: pd.DataFrame,
    label_runs: list[np.ndarray],
    seeds: list[int],
    experiment: str = "C",
    match_jaccard_min: float = MATCH_JACCARD_MIN,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    baseline = clustered[f"leiden_{experiment}"].to_numpy()
    base_comp = composition_table(clustered, experiment).set_index("cluster")
    run_rows = []
    for seed, labels in zip(seeds, label_runs):
        mapping = match_clusters(baseline, labels)
        inverse = invert_mapping(mapping)
        work = clustered.copy()
        work["_alt"] = labels
        for cluster in sorted(int(v) for v in np.unique(baseline)):
            alt = inverse.get(cluster)
            matched_j = (
                jaccard_sets(baseline == cluster, labels == alt) if alt is not None else 0.0
            )
            adequate = bool(alt is not None and matched_j >= match_jaccard_min)
            rec = {
                "seed": int(seed),
                "baseline_cluster": int(cluster),
                "alternative_cluster": alt,
                "jaccard": matched_j,
                "adequately_matched": adequate,
                "baseline_diff": float(base_comp.loc[cluster, "pct_point_diff_roi1_minus_roi2"]),
            }
            if adequate:
                n1 = int((work.roi_id == "ROI_1").sum())
                n2 = int((work.roi_id == "ROI_2").sum())
                sub = work[work["_alt"] == alt]
                p1 = 100.0 * float((sub.roi_id == "ROI_1").sum()) / n1
                p2 = 100.0 * float((sub.roi_id == "ROI_2").sum()) / n2
                rec["roi1_pct"] = p1
                rec["roi2_pct"] = p2
                rec["diff"] = p1 - p2
                rec["same_direction"] = bool(np.sign(rec["diff"]) == np.sign(rec["baseline_diff"]) or rec["baseline_diff"] == 0)
            else:
                rec["roi1_pct"] = np.nan
                rec["roi2_pct"] = np.nan
                rec["diff"] = np.nan
                rec["same_direction"] = False
            run_rows.append(rec)
    runs = pd.DataFrame(run_rows)
    summary_rows = []
    for cluster, sub in runs.groupby("baseline_cluster"):
        matched = sub[sub.adequately_matched & (sub.seed != 42)]
        diffs = matched["diff"].dropna()
        summary_rows.append(
            {
                "cluster": int(cluster),
                "baseline_diff": float(base_comp.loc[cluster, "pct_point_diff_roi1_minus_roi2"]),
                "median_diff": float(diffs.median()) if len(diffs) else np.nan,
                "min_diff": float(diffs.min()) if len(diffs) else np.nan,
                "max_diff": float(diffs.max()) if len(diffs) else np.nan,
                "iqr_diff": float(diffs.quantile(0.75) - diffs.quantile(0.25)) if len(diffs) else np.nan,
                "n_adequately_matched": int(len(matched)),
                "n_unmatched": int((~sub.loc[sub.seed != 42, "adequately_matched"]).sum()),
                "pct_same_direction": 100.0 * float(matched["same_direction"].mean()) if len(matched) else np.nan,
                "match_jaccard_min": match_jaccard_min,
            }
        )
    return runs, pd.DataFrame(summary_rows)


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    """Cliff's delta: P(X>Y) - P(X<Y). Positive means x tends to be larger."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x = x[np.isfinite(x)]
    y = y[np.isfinite(y)]
    if x.size == 0 or y.size == 0:
        return np.nan
    # Rank-based computation avoids an n1*n2 matrix.
    combined = np.concatenate([x, y])
    ranks = pd.Series(combined).rank(method="average").to_numpy()
    r1 = ranks[: x.size].sum()
    u = r1 - x.size * (x.size + 1) / 2.0
    return float((2.0 * u) / (x.size * y.size) - 1.0)
