"""Unsupervised morphology clustering helpers."""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

FEATURE_SETS = {
    "A": [
        "area_um2",
        "aspect_ratio",
        "eccentricity",
        "circularity",
        "solidity",
        "extent",
    ],
    "B": [
        "area_um2",
        "aspect_ratio",
        "eccentricity",
        "circularity",
        "solidity",
        "extent",
        "hematoxylin_od_mean",
        "hematoxylin_od_std",
        "eosin_od_mean",
        "grayscale_mean",
        "grayscale_std",
    ],
    "C": [
        "area_um2",
        "aspect_ratio",
        "eccentricity",
        "circularity",
        "solidity",
        "extent",
        "hematoxylin_od_mean",
        "hematoxylin_od_std",
        "eosin_od_mean",
        "grayscale_mean",
        "grayscale_std",
        "haralick_contrast",
        "haralick_correlation",
        "haralick_entropy",
        "haralick_angular_second_moment",
        "haralick_inverse_difference_moment",
    ],
}

LOG1P_FEATURES = {"area_um2", "aspect_ratio", "haralick_contrast"}


def eligible_mask(df: pd.DataFrame) -> pd.Series:
    ok = ~df["touches_boundary"].astype(bool)
    ok &= df["area_um2"].notna() & (df["area_um2"] > 0)
    ok &= df["equivalent_diameter_um"].notna()
    if "haralick_valid" in df.columns:
        ok &= df["haralick_valid"].astype(bool)
    return ok


def prepare_matrix(df: pd.DataFrame, features: list[str]) -> tuple[np.ndarray, StandardScaler, pd.DataFrame]:
    work = df[features].copy()
    for col in features:
        if col in LOG1P_FEATURES:
            work[col] = np.log1p(work[col].clip(lower=0))
    scaler = StandardScaler()
    scaled = scaler.fit_transform(work.to_numpy(dtype=float))
    return scaled, scaler, work


def run_pca(scaled: np.ndarray, n_components: int | None = None) -> PCA:
    max_comp = min(scaled.shape[0], scaled.shape[1])
    n_components = max_comp if n_components is None else min(n_components, max_comp)
    pca = PCA(n_components=n_components, random_state=42)
    pca.fit(scaled)
    return pca


def knn_edge_list(embedding: np.ndarray, n_neighbors: int = 15) -> list[tuple[int, int]]:
    """Build an undirected Euclidean kNN edge list.

    sklearn NearestNeighbors with the default algorithm is deterministic for a
    fixed embedding. The returned edges are sorted so graph checksums are
    reproducible.
    """
    nn = NearestNeighbors(n_neighbors=n_neighbors, metric="euclidean")
    nn.fit(embedding)
    knn = nn.kneighbors(return_distance=False)
    edges = set()
    for i, neighbors in enumerate(knn):
        for j in neighbors:
            if i == j:
                continue
            edges.add((min(i, int(j)), max(i, int(j))))
    return sorted(edges)


def build_knn_graph(embedding: np.ndarray, n_neighbors: int = 15):
    """Return an igraph Graph and the sorted undirected edge list."""
    import igraph as ig

    edges = knn_edge_list(embedding, n_neighbors=n_neighbors)
    graph = ig.Graph(n=embedding.shape[0], edges=edges, directed=False)
    return graph, edges


def graph_checksum(edges: list[tuple[int, int]], n_nodes: int) -> str:
    """SHA-256 checksum of node count and sorted undirected edges."""
    payload = np.asarray(edges, dtype=np.int32).tobytes()
    digest = hashlib.sha256()
    digest.update(int(n_nodes).to_bytes(8, "little"))
    digest.update(payload)
    return digest.hexdigest()


def leiden_from_graph(graph, resolution: float = 0.5, seed: int = 42) -> np.ndarray:
    import leidenalg

    part = leidenalg.find_partition(
        graph,
        leidenalg.RBConfigurationVertexPartition,
        resolution_parameter=resolution,
        seed=seed,
    )
    return np.asarray(part.membership, dtype=int)


def leiden_from_embedding(embedding: np.ndarray, n_neighbors: int = 15, resolution: float = 0.5, seed: int = 42) -> np.ndarray:
    graph, _ = build_knn_graph(embedding, n_neighbors=n_neighbors)
    return leiden_from_graph(graph, resolution=resolution, seed=seed)


def umap_embedding(embedding: np.ndarray, n_neighbors: int = 15, seed: int = 42) -> np.ndarray:
    import umap

    reducer = umap.UMAP(n_neighbors=n_neighbors, min_dist=0.3, metric="euclidean", random_state=seed)
    return reducer.fit_transform(embedding)


def cluster_stability(embedding: np.ndarray, seeds=(42, 7, 99), n_neighbors: int = 15, resolution: float = 0.5) -> dict:
    graph, edges = build_knn_graph(embedding, n_neighbors=n_neighbors)
    checksum = graph_checksum(edges, embedding.shape[0])
    labels = [leiden_from_graph(graph, resolution=resolution, seed=seed) for seed in seeds]
    aris = []
    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            aris.append(adjusted_rand_score(labels[i], labels[j]))
    return {
        "seeds": list(seeds),
        "mean_ari": float(np.mean(aris)) if aris else np.nan,
        "labels": labels,
        "graph_checksum": checksum,
        "n_edges": len(edges),
        "n_neighbors": n_neighbors,
    }


def compare_labelings(a: np.ndarray, b: np.ndarray) -> dict:
    return {
        "ari": float(adjusted_rand_score(a, b)),
        "nmi": float(normalized_mutual_info_score(a, b)),
    }


def safe_silhouette(embedding: np.ndarray, labels: np.ndarray) -> float:
    if len(np.unique(labels)) < 2:
        return np.nan
    return float(silhouette_score(embedding, labels))
