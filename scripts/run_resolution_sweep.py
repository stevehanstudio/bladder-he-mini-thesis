#!/usr/bin/env python3
"""Fixed-graph Leiden resolution sweep and clustering trees. Does not overwrite the baseline."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from he_mini.clustering import leiden_from_graph
from he_mini.display_names import display_name
from he_mini.interpretation import cluster_median_table, composition_table, pooled_standardize
from he_mini.nuclei import load_clustered, load_rgb
from he_mini.palette import cluster_rgb
from he_mini.resolution import (
    RESOLUTIONS,
    SILHOUETTE_SAMPLE,
    adjacent_flows,
    evaluate_resolution_runs,
    load_or_run_labels,
    membership_retention,
    prepare_experiment_c_graph,
    resolution_key,
)
from he_mini.stability import DEFAULT_SEEDS, MATCH_JACCARD_MIN, invert_mapping, jaccard_sets, match_clusters, neighborhood_stability

OUT = ROOT / "results" / "resolution_sweep"
FIG = ROOT / "figures" / "08_leiden_resolution_analysis"
for folder in [OUT, OUT / "labels", FIG / "sweep", FIG / "umap", FIG / "trees", FIG / "candidates", FIG / "previews", FIG / "tables"]:
    folder.mkdir(parents=True, exist_ok=True)

HEATMAP_FEATURES = [
    "area_um2",
    "equivalent_diameter_um",
    "eccentricity",
    "aspect_ratio",
    "circularity",
    "hematoxylin_od_mean",
    "haralick_contrast",
    "haralick_entropy",
]
CANDIDATE_COMPARE_RES = [0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.70, 1.00]


def save_fig(fig, folder: str, stem: str) -> None:
    fig.savefig(FIG / folder / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG / folder / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIG / "previews" / f"{stem}.png", dpi=120, bbox_inches="tight")
    plt.close(fig)


def align_colors(reference: np.ndarray, labels: np.ndarray) -> dict[int, tuple[float, float, float]]:
    mapping = match_clusters(reference, labels)
    colors = {}
    used = set()
    for alt, base in mapping.items():
        colors[int(alt)] = cluster_rgb(int(base))
        used.add(int(alt))
    next_id = 20
    for alt in np.unique(labels):
        if int(alt) not in colors:
            colors[int(alt)] = cluster_rgb(next_id)
            next_id += 1
    return colors


def draw_tree(nodes: pd.DataFrame, flows: pd.DataFrame, title: str, stem: str, color_col: str | None = None, cmap="viridis"):
    resolutions = sorted(nodes.resolution.unique())
    fig, ax = plt.subplots(figsize=(11.5, 8.2))
    positions = {}
    for i, res in enumerate(resolutions):
        sub = nodes[nodes.resolution == res].sort_values("cluster")
        xs = np.linspace(0.08, 0.92, len(sub) + 2)[1:-1] if len(sub) else []
        y = 1.0 - i / max(len(resolutions) - 1, 1)
        for x, (_, row) in zip(xs, sub.iterrows()):
            positions[(res, int(row.cluster))] = (x, y)
    max_shared = max(flows.shared_n.max(), 1)
    visible = flows[flows.source_fraction >= 0.08]
    for _, edge in visible.iterrows():
        src = positions.get((edge.source_resolution, int(edge.source_cluster)))
        dst = positions.get((edge.dest_resolution, int(edge.dest_cluster)))
        if src is None or dst is None:
            continue
        ax.plot([src[0], dst[0]], [src[1], dst[1]], color="0.35", lw=0.4 + 4.5 * edge.shared_n / max_shared, alpha=0.25 + 0.6 * edge.source_fraction)
    sizes = 40 + 420 * nodes.n / nodes.n.max()
    if color_col is None:
        colors = [cluster_rgb(int(c)) for c in nodes.cluster]
        sc = ax.scatter([positions[(r, int(c))][0] for r, c in zip(nodes.resolution, nodes.cluster)], [positions[(r, int(c))][1] for r, c in zip(nodes.resolution, nodes.cluster)], s=sizes, c=colors, zorder=3)
    else:
        vals = nodes[color_col].to_numpy(dtype=float)
        sc = ax.scatter(
            [positions[(r, int(c))][0] for r, c in zip(nodes.resolution, nodes.cluster)],
            [positions[(r, int(c))][1] for r, c in zip(nodes.resolution, nodes.cluster)],
            s=sizes,
            c=vals,
            cmap=cmap,
            zorder=3,
        )
        fig.colorbar(sc, ax=ax, fraction=0.046, label=color_col)
    for _, row in nodes.iterrows():
        x, y = positions[(row.resolution, int(row.cluster))]
        ax.text(x, y, str(int(row.cluster)), ha="center", va="center", fontsize=7, color="white", zorder=4)
    for i, res in enumerate(resolutions):
        y = 1.0 - i / max(len(resolutions) - 1, 1)
        ax.text(0.01, y, f"{res:.2f}", va="center", fontsize=8)
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.05, 1.05)
    ax.axis("off")
    ax.set_title(title)
    fig.tight_layout()
    save_fig(fig, "trees", stem)


def main() -> None:
    clustered = load_clustered().reset_index(drop=True)
    graph_info = prepare_experiment_c_graph(clustered)
    if not graph_info["matches_baseline"]:
        raise RuntimeError(f"Graph checksum {graph_info['checksum']} does not match the baseline.")
    n = len(clustered)
    rng = np.random.default_rng(42)
    sample_idx = np.sort(rng.choice(n, size=min(SILHOUETTE_SAMPLE, n), replace=False))
    np.save(OUT / "silhouette_sample_idx.npy", sample_idx)

    labels = {}
    metric_rows = []
    for resolution in RESOLUTIONS:
        labels[resolution] = {}
        print(f"resolution {resolution:.2f}", flush=True)
        for seed in DEFAULT_SEEDS:
            labels[resolution][seed] = load_or_run_labels(graph_info["graph"], OUT, resolution, seed)
        if resolution == 0.50 and not np.array_equal(labels[resolution][42], clustered.leiden_C.to_numpy()):
            raise RuntimeError("Resolution 0.50 seed 42 does not match the saved baseline.")
        rec = evaluate_resolution_runs(graph_info["pcs"], labels[resolution], sample_idx, n)
        rec["resolution"] = resolution
        rec["graph_checksum"] = graph_info["checksum"]
        metric_rows.append(rec)
        # per-seed cluster counts
        for seed, lab in labels[resolution].items():
            metric_rows[-1][f"n_clusters_seed_{seed}"] = int(len(np.unique(lab)))

    metrics = pd.DataFrame(metric_rows).sort_values("resolution")
    metrics.to_csv(FIG / "tables" / "resolution_sweep_metrics.csv", index=False)
    metrics.to_csv(OUT / "resolution_sweep_metrics.csv", index=False)

    fig, axes = plt.subplots(2, 4, figsize=(14.5, 7.2))
    plots = [
        ("n_clusters_median", "Median number of clusters"),
        ("mean_pairwise_ari", "Mean pairwise ARI"),
        ("median_silhouette", "Median silhouette"),
        ("mean_pairwise_nmi", "Mean pairwise NMI"),
        ("smallest_cluster_median", "Median smallest cluster size"),
        ("largest_cluster_pct_median", "Median largest-cluster percentage"),
        ("small_cluster_pct_1pct_median", "Nuclei in clusters <1%"),
        ("small_cluster_pct_5pct_median", "Nuclei in clusters <5%"),
    ]
    for ax, (col, title) in zip(axes.ravel(), plots):
        ax.plot(metrics.resolution, metrics[col], marker="o")
        ax.axvline(0.50, color="black", ls="--", lw=0.8)
        ax.set_xlabel("Leiden resolution")
        ax.set_title(title, fontsize=10)
    fig.suptitle("Fixed-graph Leiden resolution sweep, Experiment C")
    fig.tight_layout()
    save_fig(fig, "sweep", "resolution_sweep_summary")

    # UMAP comparison at seed 42
    baseline = labels[0.50][42]
    xlim = (clustered.umap1_C.min() - 0.4, clustered.umap1_C.max() + 0.4)
    ylim = (clustered.umap2_C.min() - 0.4, clustered.umap2_C.max() + 0.4)
    fig, axes = plt.subplots(2, 4, figsize=(14, 7.2))
    for ax, resolution in zip(axes.ravel(), CANDIDATE_COMPARE_RES):
        lab = labels[resolution][42]
        colors = align_colors(baseline, lab)
        for cluster in np.unique(lab):
            hit = lab == cluster
            ax.scatter(clustered.loc[hit, "umap1_C"], clustered.loc[hit, "umap2_C"], s=2, color=colors[int(cluster)], linewidths=0)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"res {resolution:.2f}, {len(np.unique(lab))} clusters")
    fig.suptitle("Seed 42 UMAP across resolutions; colors aligned by overlap with baseline 0.50")
    fig.tight_layout()
    save_fig(fig, "umap", "umap_resolution_comparison")

    # clustering tree for seed 42
    node_rows = []
    flow_tables = []
    stab_cache = {}
    for i, resolution in enumerate(RESOLUTIONS):
        lab = labels[resolution][42]
        work = clustered.copy()
        work["cluster"] = lab
        alt = [labels[resolution][seed] for seed in DEFAULT_SEEDS if seed != 42]
        retention, matched = membership_retention(lab, alt)
        neigh = neighborhood_stability(graph_info["pcs"], alt, n_neighbors=15)
        stab_cache[resolution] = {"retention": retention, "neighborhood": neigh, "matched": matched}
        for cluster, sub in work.groupby("cluster"):
            idx = sub.index.to_numpy()
            node_rows.append(
                {
                    "resolution": resolution,
                    "cluster": int(cluster),
                    "n": int(len(sub)),
                    "median_eccentricity": float(sub.eccentricity.median()),
                    "median_area_um2": float(sub.area_um2.median()),
                    "median_hematoxylin_od_mean": float(sub.hematoxylin_od_mean.median()),
                    "median_haralick_contrast": float(sub.haralick_contrast.median()),
                    "median_neighborhood_stability": float(np.median(neigh[idx])),
                    "roi1_fraction": float((sub.roi_id == "ROI_1").mean()),
                }
            )
        if i + 1 < len(RESOLUTIONS):
            nxt = RESOLUTIONS[i + 1]
            flow_tables.append(adjacent_flows(lab, labels[nxt][42], resolution, nxt))
    nodes = pd.DataFrame(node_rows)
    flows = pd.concat(flow_tables, ignore_index=True)
    nodes.to_csv(FIG / "tables" / "clustering_tree_nodes.csv", index=False)
    flows.to_csv(FIG / "tables" / "clustering_tree_flows.csv", index=False)
    draw_tree(nodes, flows, "Clustering tree, seed 42", "clustering_tree_seed42")
    for col, stem, cmap in [
        ("median_eccentricity", "tree_median_eccentricity", "viridis"),
        ("median_area_um2", "tree_median_area", "viridis"),
        ("median_hematoxylin_od_mean", "tree_median_hematoxylin", "magma"),
        ("median_haralick_contrast", "tree_median_contrast", "inferno"),
        ("median_neighborhood_stability", "tree_median_stability", "cividis"),
        ("roi1_fraction", "tree_roi1_fraction", "coolwarm"),
    ]:
        draw_tree(nodes, flows, f"Clustering tree colored by {col}", stem, color_col=col, cmap=cmap)

    # Trace baseline clusters 1, 5, 6
    trace_rows = []
    for cluster in [0, 1, 5, 6]:
        mask = baseline == cluster
        for resolution in RESOLUTIONS:
            lab = labels[resolution][42]
            dest = pd.Series(lab[mask]).value_counts()
            top = int(dest.index[0])
            sub = clustered.loc[mask]
            dest_mask = lab == top
            trace_rows.append(
                {
                    "baseline_cluster": cluster,
                    "resolution": resolution,
                    "largest_destination": top,
                    "largest_destination_pct": 100.0 * float(dest.iloc[0]) / mask.sum(),
                    "n_destinations": int(len(dest)),
                    "median_eccentricity": float(sub.eccentricity.median()),
                    "roi1_pct": 100.0 * float((sub.roi_id == "ROI_1").mean()),
                    "destination_median_eccentricity": float(clustered.loc[dest_mask, "eccentricity"].median()),
                }
            )
    trace = pd.DataFrame(trace_rows)
    trace.to_csv(FIG / "tables" / "baseline_cluster_trace.csv", index=False)

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2))
    for ax, cluster in zip(axes.ravel(), [0, 1, 5, 6]):
        sub = trace[trace.baseline_cluster == cluster]
        ax.plot(sub.resolution, sub.largest_destination_pct, marker="o")
        ax.set_ylim(0, 105)
        ax.set_title(f"Baseline cluster {cluster}: % in largest destination")
        ax.set_xlabel("Resolution")
        ax.axvline(0.50, color="black", ls="--", lw=0.8)
    fig.tight_layout()
    save_fig(fig, "trees", "baseline_cluster_trace")

    # Cross-seed branch reproducibility for adjacent resolutions around baseline
    branch_rows = []
    for seed in DEFAULT_SEEDS:
        for src_res, dst_res in [(0.40, 0.50), (0.50, 0.60)]:
            flows_seed = adjacent_flows(labels[src_res][seed], labels[dst_res][seed], src_res, dst_res)
            strong = flows_seed[flows_seed.source_fraction >= 0.50]
            branch_rows.append(
                {
                    "seed": seed,
                    "source_resolution": src_res,
                    "dest_resolution": dst_res,
                    "n_strong_flows": int(len(strong)),
                    "mean_strong_source_fraction": float(strong.source_fraction.mean()) if len(strong) else np.nan,
                }
            )
    pd.DataFrame(branch_rows).to_csv(FIG / "tables" / "cross_seed_branch_summary.csv", index=False)

    # Candidate detailed summaries
    candidate_rows = []
    for resolution in [0.30, 0.40, 0.50, 0.70]:
        lab = labels[resolution][42]
        work = clustered.copy()
        work["leiden_tmp"] = lab
        scaled, _ = pooled_standardize(work, HEATMAP_FEATURES)
        med = cluster_median_table(scaled, work.leiden_tmp)
        med.to_csv(FIG / "tables" / f"candidate_res_{resolution_key(resolution)}_standardized_medians.csv")
        fig, ax = plt.subplots(figsize=(8.5, 4.8))
        im = ax.imshow(med.to_numpy().T, cmap="coolwarm", vmin=-1.5, vmax=1.5, aspect="auto")
        ax.set_xticks(range(len(med.index)))
        ax.set_xticklabels([str(int(c)) for c in med.index])
        ax.set_yticks(range(len(med.columns)))
        ax.set_yticklabels([display_name(c) for c in med.columns], fontsize=8)
        ax.set_title(f"Resolution {resolution:.2f} seed 42 heatmap")
        fig.colorbar(im, ax=ax, fraction=0.046)
        fig.tight_layout()
        save_fig(fig, "candidates", f"heatmap_res_{resolution_key(resolution)}")

        n1 = int((work.roi_id == "ROI_1").sum())
        n2 = int((work.roi_id == "ROI_2").sum())
        comp_rows = []
        for cluster, sub in work.groupby("leiden_tmp"):
            comp_rows.append(
                {
                    "cluster": int(cluster),
                    "n": int(len(sub)),
                    "roi1_pct": 100.0 * float((sub.roi_id == "ROI_1").sum()) / n1,
                    "roi2_pct": 100.0 * float((sub.roi_id == "ROI_2").sum()) / n2,
                    "median_eccentricity": float(sub.eccentricity.median()),
                    "median_area_um2": float(sub.area_um2.median()),
                    "median_hematoxylin_od_mean": float(sub.hematoxylin_od_mean.median()),
                    "median_haralick_contrast": float(sub.haralick_contrast.median()),
                }
            )
        comp = pd.DataFrame(comp_rows)
        comp.to_csv(FIG / "tables" / f"candidate_res_{resolution_key(resolution)}_composition.csv", index=False)
        fig, ax = plt.subplots(figsize=(7.2, 4.0))
        x = np.arange(len(comp))
        ax.bar(x - 0.18, comp.roi1_pct, width=0.36, label="ROI 1")
        ax.bar(x + 0.18, comp.roi2_pct, width=0.36, label="ROI 2")
        ax.set_xticks(x)
        ax.set_xticklabels(comp.cluster.astype(int))
        ax.set_title(f"Resolution {resolution:.2f} within-ROI composition")
        ax.legend()
        fig.tight_layout()
        save_fig(fig, "candidates", f"composition_res_{resolution_key(resolution)}")

        images = {roi: load_rgb(roi) for roi in ["ROI_1", "ROI_2"]}
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.8))
        for ax, roi in zip(axes, ["ROI_1", "ROI_2"]):
            sub = work[work.roi_id == roi]
            ax.imshow(images[roi][::4, ::4])
            for cluster, part in sub.groupby("leiden_tmp"):
                ax.scatter(part.centroid_x / 4, part.centroid_y / 4, s=2, color=cluster_rgb(int(cluster)), linewidths=0)
            ax.set_title(f"{roi} res {resolution:.2f}")
            ax.axis("off")
        fig.tight_layout()
        save_fig(fig, "candidates", f"spatial_res_{resolution_key(resolution)}")

        rec = metrics[metrics.resolution == resolution].iloc[0].to_dict()
        rec["n_clusters_seed42"] = int(work.leiden_tmp.nunique())
        rec["median_retention"] = float(np.nanmedian(stab_cache[resolution]["retention"]))
        rec["median_matched_runs"] = float(np.median(stab_cache[resolution]["matched"]))
        candidate_rows.append(rec)

        # Jaccard of seed42 clusters vs other seeds
        jac_rows = []
        for seed in DEFAULT_SEEDS:
            if seed == 42:
                continue
            other = labels[resolution][seed]
            mapping = match_clusters(lab, other)
            inverse = invert_mapping(mapping)
            for cluster in np.unique(lab):
                alt = inverse.get(int(cluster))
                score = jaccard_sets(lab == cluster, other == alt) if alt is not None else 0.0
                jac_rows.append({"seed": seed, "cluster": int(cluster), "jaccard": score, "matched": alt is not None and score >= MATCH_JACCARD_MIN})
        pd.DataFrame(jac_rows).to_csv(FIG / "tables" / f"candidate_res_{resolution_key(resolution)}_jaccard.csv", index=False)

    pd.DataFrame(candidate_rows).to_csv(FIG / "tables" / "candidate_resolution_summary.csv", index=False)

    versions = {}
    try:
        import leidenalg, igraph, sklearn

        versions = {
            "leidenalg": getattr(leidenalg, "__version__", "unknown"),
            "igraph": getattr(igraph, "__version__", "unknown"),
            "sklearn": sklearn.__version__,
            "objective": "RBConfigurationVertexPartition",
            "graph": "unweighted undirected 15-NN",
        }
    except Exception:
        versions = {"note": "package versions unavailable"}
    payload = {
        "graph_checksum": graph_info["checksum"],
        "matches_baseline": graph_info["matches_baseline"],
        "n_pcs": graph_info["n_pcs"],
        "resolutions": RESOLUTIONS,
        "seeds": DEFAULT_SEEDS,
        "silhouette_sample": int(len(sample_idx)),
        "small_cluster_thresholds": [0.01, 0.05],
        "versions": versions,
        "metrics": metrics.to_dict(orient="records"),
    }
    (OUT / "resolution_sweep_summary.json").write_text(json.dumps(payload, indent=2, default=str))
    print(metrics[["resolution", "n_clusters_median", "mean_pairwise_ari", "median_silhouette", "seed42_n_clusters"]].to_string(index=False))


if __name__ == "__main__":
    main()
