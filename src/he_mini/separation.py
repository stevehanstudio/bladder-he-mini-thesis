"""Cluster separation, neighborhood mixing, and UMAP projection fidelity.

These helpers reuse the saved Experiment C Leiden labels, PCA representation,
and UMAP coordinates. They do not recluster nuclei or overwrite baseline files.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import pairwise_distances
from sklearn.neighbors import NearestNeighbors

from he_mini.clustering import FEATURE_SETS, build_knn_graph, graph_checksum
from he_mini.interpretation import pca_embedding_for_experiment
from he_mini.resolution import BASELINE_GRAPH_CHECKSUM
from he_mini.stability import cliffs_delta, jaccard_sets

PRIMARY_K = 15
SENSITIVITY_K = (10, 30)
DISTANCE_METRIC = "euclidean"
EXPERIMENT = "C"
FOCUS_CLUSTERS = (0, 1, 3)


def experiment_c_parameters(df: pd.DataFrame) -> dict:
    """Document the actual Experiment C representation before neighborhood work."""
    pcs, pca, features, n_pcs = pca_embedding_for_experiment(df, EXPERIMENT)
    graph, edges = build_knn_graph(pcs, n_neighbors=PRIMARY_K)
    checksum = graph_checksum(edges, pcs.shape[0])
    return {
        "experiment": EXPERIMENT,
        "n_nuclei": int(len(df)),
        "n_features": int(len(features)),
        "features": list(features),
        "n_pcs": int(n_pcs),
        "explained_variance_ratio": [float(v) for v in pca.explained_variance_ratio_[:n_pcs]],
        "cumulative_explained_variance": float(np.cumsum(pca.explained_variance_ratio_)[n_pcs - 1]),
        "distance_metric": DISTANCE_METRIC,
        "leiden_n_neighbors": PRIMARY_K,
        "preprocessing": {
            "log1p_features": ["area_um2", "aspect_ratio", "haralick_contrast"],
            "standardization": "pooled StandardScaler after optional log1p",
            "eligibility": "exclude boundary-touching nuclei and invalid Haralick measurements",
        },
        "graph_checksum": checksum,
        "matches_baseline_graph": checksum == BASELINE_GRAPH_CHECKSUM,
        "umap_columns": ["umap1_C", "umap2_C"],
        "object_order_first": str(df["object_id"].iloc[0]),
        "object_order_last": str(df["object_id"].iloc[-1]),
        "pcs": pcs,
        "pca": pca,
    }


def directed_knn_indices(embedding: np.ndarray, k: int = PRIMARY_K) -> np.ndarray:
    """Return k directed Euclidean neighbors, excluding the query nucleus.

    This is a fixed-k calculation. It is not the symmetrized Leiden graph.
    """
    embedding = np.asarray(embedding, dtype=float)
    n = embedding.shape[0]
    if k < 1 or k >= n:
        raise ValueError(f"k must be between 1 and n-1, got k={k}, n={n}")
    nn = NearestNeighbors(n_neighbors=k + 1, metric=DISTANCE_METRIC)
    nn.fit(embedding)
    raw = nn.kneighbors(return_distance=False)
    neighbors = np.empty((n, k), dtype=np.int32)
    for i, row in enumerate(raw):
        kept = [int(j) for j in row if int(j) != i]
        if len(kept) < k:
            # Rare tie case: request extra neighbors and drop the query again.
            extra = nn.kneighbors(embedding[i : i + 1], n_neighbors=min(n, k + 8), return_distance=False)[0]
            kept = [int(j) for j in extra if int(j) != i]
        if len(kept) < k:
            raise RuntimeError(f"Could not find {k} neighbors for nucleus {i}")
        neighbors[i] = kept[:k]
        if i in neighbors[i]:
            raise RuntimeError(f"Query nucleus {i} was retained in its own neighborhood")
    return neighbors


def neighborhood_label_entropy(neighbor_labels: np.ndarray, n_clusters: int) -> float:
    """Shannon entropy of neighbor cluster labels, in nats.

    A homogeneous neighborhood has entropy 0. A neighborhood split evenly
    across clusters has higher entropy. The maximum for C clusters is log(C).
    """
    counts = np.bincount(np.asarray(neighbor_labels, dtype=int), minlength=n_clusters).astype(float)
    total = counts.sum()
    if total <= 0:
        return np.nan
    probs = counts[counts > 0] / total
    return float(-(probs * np.log(probs)).sum())


def per_nucleus_mixing(
    labels: np.ndarray,
    neighbor_idx: np.ndarray,
    cluster_ids: list[int] | None = None,
) -> pd.DataFrame:
    """Directed neighborhood composition for every nucleus."""
    labels = np.asarray(labels, dtype=int)
    neighbor_idx = np.asarray(neighbor_idx, dtype=int)
    if cluster_ids is None:
        cluster_ids = [int(v) for v in np.unique(labels)]
    n, k = neighbor_idx.shape
    n_clusters = max(cluster_ids) + 1
    rows = []
    for i in range(n):
        neigh_labels = labels[neighbor_idx[i]]
        own = int(labels[i])
        rec = {
            "own_neighbor_count": int(np.sum(neigh_labels == own)),
            "own_neighbor_fraction": float(np.mean(neigh_labels == own)),
            "neighborhood_entropy": neighborhood_label_entropy(neigh_labels, n_clusters),
        }
        other = neigh_labels[neigh_labels != own]
        if other.size:
            values, counts = np.unique(other, return_counts=True)
            rec["most_frequent_other_cluster"] = int(values[np.argmax(counts)])
            rec["most_frequent_other_fraction"] = float(counts.max() / k)
        else:
            rec["most_frequent_other_cluster"] = -1
            rec["most_frequent_other_fraction"] = 0.0
        for cluster in cluster_ids:
            rec[f"neighbor_count_c{cluster}"] = int(np.sum(neigh_labels == cluster))
            rec[f"neighbor_fraction_c{cluster}"] = float(np.mean(neigh_labels == cluster))
        rows.append(rec)
    return pd.DataFrame(rows)


def mixing_matrix(
    labels: np.ndarray,
    neighbor_idx: np.ndarray,
    cluster_ids: list[int] | None = None,
    source_mask: np.ndarray | None = None,
) -> pd.DataFrame:
    """Row-normalized neighborhood mixing percentages.

    Rows are the source nucleus cluster. Columns are the neighboring cluster.
    Each row sums to 100 percent when the source cluster is present.
    """
    labels = np.asarray(labels, dtype=int)
    if cluster_ids is None:
        cluster_ids = [int(v) for v in np.unique(labels)]
    counts = pd.DataFrame(0.0, index=cluster_ids, columns=cluster_ids)
    source = np.ones(len(labels), dtype=bool) if source_mask is None else np.asarray(source_mask, dtype=bool)
    for i in np.flatnonzero(source):
        src = int(labels[i])
        for dst in labels[neighbor_idx[i]]:
            counts.loc[src, int(dst)] += 1.0
    percents = counts.copy()
    for src in cluster_ids:
        total = float(counts.loc[src].sum())
        percents.loc[src] = 100.0 * counts.loc[src] / total if total else np.nan
    percents.index.name = "source_cluster"
    percents.columns.name = "neighbor_cluster"
    return percents


def mixing_enrichment(mixing_percent: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    """Observed neighbor percentage divided by cluster abundance.

    Large clusters are expected to appear more often among neighbors even
    under random mixing, so raw neighbor percentages favor abundant groups.
    """
    labels = np.asarray(labels, dtype=int)
    abundance = {int(c): float(np.mean(labels == c)) for c in mixing_percent.columns}
    enrich = mixing_percent.copy()
    for col in mixing_percent.columns:
        expected = 100.0 * abundance[int(col)]
        enrich[col] = mixing_percent[col] / expected if expected else np.nan
    return enrich


def cluster_mixing_summary(per_nucleus: pd.DataFrame, labels: np.ndarray, prefix: str) -> pd.DataFrame:
    labels = np.asarray(labels, dtype=int)
    rows = []
    work = per_nucleus.copy()
    work["cluster"] = labels
    for cluster, sub in work.groupby("cluster"):
        rec = {"space": prefix, "cluster": int(cluster), "n": int(len(sub))}
        for col in ["own_neighbor_fraction", "neighborhood_entropy", "most_frequent_other_fraction"]:
            values = sub[col].to_numpy(dtype=float)
            rec[f"{col}_mean"] = float(np.mean(values))
            rec[f"{col}_median"] = float(np.median(values))
            rec[f"{col}_p25"] = float(np.percentile(values, 25))
            rec[f"{col}_p75"] = float(np.percentile(values, 75))
            rec[f"{col}_iqr"] = rec[f"{col}_p75"] - rec[f"{col}_p25"]
            rec[f"{col}_p10"] = float(np.percentile(values, 10))
            rec[f"{col}_p90"] = float(np.percentile(values, 90))
        rows.append(rec)
    return pd.DataFrame(rows).sort_values("cluster")


def neighborhood_jaccard(pca_idx: np.ndarray, umap_idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Jaccard similarity and PCA-neighbor retention for equal-sized neighborhoods."""
    n, k = pca_idx.shape
    jaccard = np.empty(n, dtype=float)
    retained = np.empty(n, dtype=float)
    for i in range(n):
        a = set(int(v) for v in pca_idx[i])
        b = set(int(v) for v in umap_idx[i])
        inter = len(a & b)
        union = len(a | b)
        jaccard[i] = inter / union if union else np.nan
        retained[i] = inter / k if k else np.nan
    return jaccard, retained


def jaccard_worked_example(k: int = 15, shared: int = 10) -> dict:
    """Numerical example: 15 neighbors in each space and `shared` shared neighbors."""
    union = 2 * k - shared
    return {
        "k": k,
        "shared_neighbors": shared,
        "union": union,
        "jaccard": shared / union,
        "pca_neighbors_retained_in_umap": shared / k,
    }


def silhouette_samples_chunked(
    embedding: np.ndarray,
    labels: np.ndarray,
    chunk_size: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-nucleus silhouette coefficients without retaining an n by n matrix.

    a(i) is the mean distance from nucleus i to other members of its cluster.
    b(i) is the smallest mean distance from i to members of any other cluster.
    s(i) = (b(i) - a(i)) / max(a(i), b(i)).
    """
    embedding = np.asarray(embedding, dtype=float)
    labels = np.asarray(labels, dtype=int)
    n = embedding.shape[0]
    clusters = [int(v) for v in np.unique(labels)]
    sil = np.full(n, np.nan, dtype=float)
    nearest_alt = np.full(n, -1, dtype=int)
    index_by_cluster = {c: np.flatnonzero(labels == c) for c in clusters}
    for start in range(0, n, chunk_size):
        stop = min(n, start + chunk_size)
        dist = pairwise_distances(embedding[start:stop], embedding, metric=DISTANCE_METRIC)
        for local, i in enumerate(range(start, stop)):
            own = int(labels[i])
            own_idx = index_by_cluster[own]
            if own_idx.size <= 1:
                sil[i] = 0.0
                continue
            a = float(dist[local, own_idx[own_idx != i]].mean())
            best_b = np.inf
            best_c = -1
            for other in clusters:
                if other == own:
                    continue
                other_idx = index_by_cluster[other]
                if other_idx.size == 0:
                    continue
                mean_d = float(dist[local, other_idx].mean())
                if mean_d < best_b:
                    best_b = mean_d
                    best_c = other
            nearest_alt[i] = best_c
            denom = max(a, best_b)
            sil[i] = 0.0 if denom == 0 else (best_b - a) / denom
    return sil, nearest_alt


def silhouette_cluster_summary(labels: np.ndarray, silhouette: np.ndarray, nearest_alt: np.ndarray) -> pd.DataFrame:
    labels = np.asarray(labels, dtype=int)
    rows = []
    for cluster in sorted(int(v) for v in np.unique(labels)):
        mask = labels == cluster
        values = silhouette[mask]
        alt = nearest_alt[mask]
        alt_counts = pd.Series(alt).value_counts(normalize=True)
        top_alt = int(alt_counts.index[0]) if len(alt_counts) else -1
        rows.append(
            {
                "cluster": cluster,
                "n": int(mask.sum()),
                "median_silhouette": float(np.median(values)),
                "mean_silhouette": float(np.mean(values)),
                "p25_silhouette": float(np.percentile(values, 25)),
                "p75_silhouette": float(np.percentile(values, 75)),
                "pct_negative": 100.0 * float(np.mean(values < 0)),
                "pct_near_zero": 100.0 * float(np.mean(np.abs(values) < 0.05)),
                "most_common_nearest_alternative": top_alt,
                "pct_nearest_alternative": 100.0 * float(alt_counts.iloc[0]) if len(alt_counts) else np.nan,
            }
        )
    return pd.DataFrame(rows)


def cluster3_neighbor_table(per_nucleus: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    labels = np.asarray(labels, dtype=int)
    work = per_nucleus.copy()
    work["leiden_C"] = labels
    sub = work.loc[labels == 3].copy()
    other_cols = [c for c in sub.columns if c.startswith("neighbor_fraction_c") and c not in {
        "neighbor_fraction_c0",
        "neighbor_fraction_c1",
        "neighbor_fraction_c3",
    }]
    sub["neighbor_fraction_other"] = sub[other_cols].sum(axis=1) if other_cols else 0.0
    return sub


def classify_cluster3_neighborhoods(cluster3: pd.DataFrame) -> pd.DataFrame:
    """Assign descriptive PCA-neighborhood categories without assuming two subtypes.

    Categories are defined from observed neighbor fractions:
    - cluster3_core: own-cluster fraction at or above the Cluster 3 75th percentile
      and neither Cluster 0 nor Cluster 1 neighbor fraction reaches the high-neighbor cutoff
    - high_cluster0: Cluster 0 neighbor fraction at or above max(75th percentile, 2/15)
      and greater than the Cluster 1 neighbor fraction
    - high_cluster1: Cluster 1 neighbor fraction at or above max(75th percentile, 2/15)
      and greater than the Cluster 0 neighbor fraction
    - intermediate: remaining Cluster 3 nuclei
    """
    work = cluster3.copy()
    q_own = float(work["neighbor_fraction_c3"].quantile(0.75))
    q0 = float(work["neighbor_fraction_c0"].quantile(0.75))
    q1 = float(work["neighbor_fraction_c1"].quantile(0.75))
    # If the 75th percentile is 0, require at least two of 15 neighbors so a
    # zero threshold does not label every nucleus as a high-C0 or high-C1 case.
    min_high = 2.0 / 15.0
    high0 = max(q0, min_high)
    high1 = max(q1, min_high)
    cats = []
    for row in work.itertuples(index=False):
        f0 = float(row.neighbor_fraction_c0)
        f1 = float(row.neighbor_fraction_c1)
        f3 = float(row.neighbor_fraction_c3)
        if f3 >= q_own and f0 < high0 and f1 < high1:
            cats.append("cluster3_core")
        elif f0 >= high0 and f0 > f1:
            cats.append("high_cluster0")
        elif f1 >= high1 and f1 > f0:
            cats.append("high_cluster1")
        else:
            cats.append("intermediate")
    work["neighborhood_category"] = cats
    work.attrs["q_own"] = q_own
    work.attrs["q0"] = q0
    work.attrs["q1"] = q1
    return work


def pairwise_cluster_effects(
    df: pd.DataFrame,
    features: list[str],
    clusters: tuple[int, ...] = FOCUS_CLUSTERS,
    cluster_col: str = "leiden_C",
) -> pd.DataFrame:
    rows = []
    pairs = [(clusters[i], clusters[j]) for i in range(len(clusters)) for j in range(i + 1, len(clusters))]
    for a, b in pairs:
        left = df[df[cluster_col] == a]
        right = df[df[cluster_col] == b]
        for feature in features:
            if feature not in df.columns:
                continue
            rows.append(
                {
                    "cluster_a": a,
                    "cluster_b": b,
                    "feature": feature,
                    "median_a": float(left[feature].median()),
                    "median_b": float(right[feature].median()),
                    "cliffs_delta_a_minus_b": cliffs_delta(left[feature].to_numpy(), right[feature].to_numpy()),
                    "n_a": int(left[feature].notna().sum()),
                    "n_b": int(right[feature].notna().sum()),
                }
            )
    return pd.DataFrame(rows)


def attach_separation_columns(clustered: pd.DataFrame, per_nucleus: pd.DataFrame) -> pd.DataFrame:
    work = clustered.copy()
    cols = [c for c in per_nucleus.columns if c != "object_id"]
    merged = work.merge(per_nucleus[["object_id"] + cols], on="object_id", how="left")
    if len(merged) != len(work):
        raise ValueError("Separation merge changed the number of nuclei")
    return merged


def same_run_jaccard_is_zero(labels: np.ndarray, a: int, b: int) -> float:
    """Jaccard of two clusters from one partition is 0 because they share no nuclei."""
    return jaccard_sets(np.asarray(labels) == a, np.asarray(labels) == b)
