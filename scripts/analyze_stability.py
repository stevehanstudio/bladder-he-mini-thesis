#!/usr/bin/env python3
"""Stability, composition robustness, and texture QC without changing baseline labels."""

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

from he_mini.clustering import build_knn_graph, graph_checksum, leiden_from_graph
from he_mini.display_names import display_name
from he_mini.fold_annotation import load_fold_mask, nucleus_overlap
from he_mini.interpretation import pca_embedding_for_experiment
from he_mini.nuclei import load_clustered, load_masks, load_rgb
from he_mini.stability import (
    DEFAULT_SEEDS,
    MATCH_JACCARD_MIN,
    cliffs_delta,
    composition_across_seeds,
    destination_summary,
    neighborhood_stability,
    run_fixed_graph_stability,
    transition_tables,
)
from he_mini.texture_qc import matched_strata_table, pivot_stratum, weighted_stratum_summary

OUT = ROOT / "results" / "interpretation"
FIG = ROOT / "figures" / "07_stability_and_validation"
for sub in ["stability", "composition", "morphology", "texture_qc", "previews", "tables"]:
    (FIG / sub).mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)

COMPARE_FEATURES = [
    "area_um2",
    "equivalent_diameter_um",
    "circularity",
    "eccentricity",
    "aspect_ratio",
    "solidity",
    "hematoxylin_od_mean",
    "eosin_od_mean",
    "haralick_contrast",
    "haralick_entropy",
    "haralick_correlation",
]


def save_fig(fig, folder: str, stem: str) -> None:
    fig.savefig(FIG / folder / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG / folder / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIG / "previews" / f"{stem}.png", dpi=120, bbox_inches="tight")
    plt.close(fig)


def draw_transition(percents: pd.DataFrame, counts: pd.DataFrame, title: str, stem: str) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 6.2))
    im = ax.imshow(percents.to_numpy(), cmap="Blues", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(len(percents.columns)))
    ax.set_xticklabels([str(c) for c in percents.columns], fontsize=10)
    ax.set_yticks(range(len(percents.index)))
    ax.set_yticklabels([str(c) for c in percents.index], fontsize=10)
    ax.set_xlabel("Alternative clustering ID, reordered by maximum overlap")
    ax.set_ylabel("Baseline seed 42 cluster")
    ax.set_title(title)
    for i in range(percents.shape[0]):
        for j in range(percents.shape[1]):
            value = percents.iat[i, j]
            if np.isfinite(value) and value >= 1:
                ax.text(j, i, f"{value:.0f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046, label="Percentage of baseline nuclei")
    fig.tight_layout()
    save_fig(fig, "stability", stem)
    counts.to_csv(FIG / "tables" / f"{stem}_counts.csv")
    percents.to_csv(FIG / "tables" / f"{stem}_percent.csv")


def draw_alluvial(baseline: np.ndarray, other: np.ndarray, title: str, stem: str) -> None:
    percents, counts, columns = transition_tables(baseline, other)
    fig, ax = plt.subplots(figsize=(9.5, 6.5))
    left_ids = list(percents.index)
    right_ids = list(percents.columns)
    left_sizes = counts.sum(axis=1).to_numpy(dtype=float)
    right_sizes = counts.sum(axis=0).to_numpy(dtype=float)
    left_sizes = left_sizes / left_sizes.sum()
    right_sizes = right_sizes / right_sizes.sum()
    left_y = np.concatenate([[0], np.cumsum(left_sizes)])
    right_y = np.concatenate([[0], np.cumsum(right_sizes)])
    left_cursor = left_y[:-1].copy()
    right_cursor = right_y[:-1].copy()
    cmap = plt.cm.tab10
    for i, base in enumerate(left_ids):
        for j, alt in enumerate(right_ids):
            frac = counts.loc[base, alt] / counts.to_numpy().sum()
            if frac <= 0:
                continue
            y0a, y0b = left_cursor[i], left_cursor[i] + left_sizes[i] * (counts.loc[base, alt] / max(counts.loc[base].sum(), 1))
            y1a, y1b = right_cursor[j], right_cursor[j] + right_sizes[j] * (counts.loc[base, alt] / max(counts[alt].sum(), 1))
            left_cursor[i] = y0b
            right_cursor[j] = y1b
            verts_x = [0.15, 0.35, 0.65, 0.85, 0.85, 0.65, 0.35, 0.15]
            verts_y = [y0a, y0a, y1a, y1a, y1b, y1b, y0b, y0b]
            ax.fill(verts_x, verts_y, color=cmap(i % 10), alpha=0.45, lw=0)
    for i, base in enumerate(left_ids):
        ax.text(0.12, 0.5 * (left_y[i] + left_y[i + 1]), f"C{base}", ha="right", va="center", fontsize=9)
    for j, alt in enumerate(right_ids):
        ax.text(0.88, 0.5 * (right_y[j] + right_y[j + 1]), str(alt), ha="left", va="center", fontsize=9)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title(title)
    fig.tight_layout()
    save_fig(fig, "stability", stem)


def draw_heatmap_grid(panels: list[dict], title: str, stem: str):
    n = len(panels)
    fig, axes = plt.subplots(1, n, figsize=(4.4 * n, 4.6))
    axes = np.atleast_1d(axes)
    for ax, panel in zip(axes, panels):
        table = panel["table"]
        im = ax.imshow(
            table.to_numpy(dtype=float),
            cmap=panel.get("cmap", "viridis"),
            vmin=panel.get("vmin"),
            vmax=panel.get("vmax"),
        )
        ax.set_xticks(range(table.shape[1]))
        ax.set_xticklabels(table.columns)
        ax.set_yticks(range(table.shape[0]))
        ax.set_yticklabels(table.index)
        ax.set_xlabel("Hematoxylin OD quartile")
        ax.set_ylabel("Nuclear area quartile")
        ax.set_title(panel["title"], fontsize=10)
        fmt = panel.get("fmt", ".1f")
        for i in range(table.shape[0]):
            for j in range(table.shape[1]):
                value = table.iat[i, j]
                text = "NA" if not np.isfinite(value) else format(value, fmt)
                ax.text(j, i, text, ha="center", va="center", fontsize=8)
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle(title)
    fig.tight_layout()
    save_fig(fig, "texture_qc", stem)


def main() -> None:
    clustered = load_clustered().reset_index(drop=True)
    summary: dict = {"n": int(len(clustered))}

    stability = run_fixed_graph_stability(clustered, experiment="C", seeds=DEFAULT_SEEDS)
    if not stability["graph_equal"]:
        raise RuntimeError("Neighborhood graph was not identical across rebuilds.")
    if not stability["baseline_matches_saved"]:
        raise RuntimeError("Seed 42 labels from the fixed graph do not match the saved baseline.")

    seeds = stability["seeds"]
    labels = stability["labels"]
    baseline = stability["baseline"]
    ari = stability["ari"]
    seed_index = {seed: i for i, seed in enumerate(seeds)}
    baseline_i = seed_index[42]
    ari_vs_baseline = {int(seed): float(ari[baseline_i, i]) for i, seed in enumerate(seeds) if seed != 42}
    ranked = sorted(ari_vs_baseline.items(), key=lambda kv: kv[1])
    lowest_seed, lowest_ari = ranked[0]
    highest_seed, highest_ari = ranked[-1]
    median_target = float(np.median(list(ari_vs_baseline.values())))
    median_seed, median_ari = min(ari_vs_baseline.items(), key=lambda kv: abs(kv[1] - median_target))

    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    im = ax.imshow(ari, cmap="viridis", vmin=0, vmax=1)
    ax.set_xticks(range(len(seeds)))
    ax.set_yticks(range(len(seeds)))
    ax.set_xticklabels(seeds, fontsize=8)
    ax.set_yticklabels(seeds, fontsize=8)
    ax.set_title("Experiment C Leiden ARI, fixed neighborhood graph")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    save_fig(fig, "stability", "experiment_C_fixed_graph_ari")

    selected_runs = {
        "highest": (highest_seed, highest_ari),
        "median": (median_seed, median_ari),
        "lowest": (lowest_seed, lowest_ari),
    }
    dest_rows = []
    for name, (seed, score) in selected_runs.items():
        other = labels[seed_index[seed]]
        percents, counts, _ = transition_tables(baseline, other)
        draw_transition(
            percents,
            counts,
            f"Seed 42 vs seed {seed} (ARI {score:.3f})",
            f"transition_{name}_seed{seed}",
        )
        if name == "median":
            draw_alluvial(baseline, other, f"Baseline clusters redistributed in seed {seed}", f"alluvial_seed{seed}")
        for cluster in np.unique(baseline):
            rec = destination_summary(baseline, other, int(cluster))
            rec["seed"] = int(seed)
            rec["ari_vs_seed42"] = float(score)
            rec["run"] = name
            dest_rows.append(rec)

    # Destination summaries for every alternative seed, with emphasis on 5 and 6.
    all_dest = []
    for seed, other in zip(seeds, labels):
        if seed == 42:
            continue
        for cluster in np.unique(baseline):
            rec = destination_summary(baseline, other, int(cluster))
            rec["seed"] = int(seed)
            rec["ari_vs_seed42"] = float(ari[baseline_i, seed_index[seed]])
            all_dest.append(rec)
    dest_df = pd.DataFrame(all_dest)
    dest_df.to_csv(FIG / "tables" / "cluster_destination_summary.csv", index=False)
    dest_df.to_csv(OUT / "cluster_destination_summary.csv", index=False)

    alt_labels = [lab for seed, lab in zip(seeds, labels) if seed != 42]
    node_stability = neighborhood_stability(stability["pcs"], alt_labels, n_neighbors=15)
    clustered = clustered.copy()
    clustered["neighborhood_stability"] = node_stability
    clustered[["object_id", "roi_id", "leiden_C", "neighborhood_stability"]].to_csv(
        FIG / "tables" / "per_nucleus_stability.csv", index=False
    )

    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    sc = ax.scatter(
        clustered["umap1_C"],
        clustered["umap2_C"],
        c=clustered["neighborhood_stability"],
        s=4,
        cmap="viridis",
        vmin=0,
        vmax=1,
    )
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("UMAP colored by neighborhood stability")
    fig.colorbar(sc, ax=ax, fraction=0.046, label="Mean co-assignment with PCA neighbors")
    fig.tight_layout()
    save_fig(fig, "stability", "umap_neighborhood_stability")

    images = {roi: load_rgb(roi) for roi in ["ROI_1", "ROI_2"]}
    for roi in ["ROI_1", "ROI_2"]:
        sub = clustered[clustered.roi_id == roi]
        fig, ax = plt.subplots(figsize=(6.2, 6.2))
        ax.imshow(images[roi][::4, ::4])
        sc = ax.scatter(
            sub.centroid_x / 4,
            sub.centroid_y / 4,
            c=sub.neighborhood_stability,
            s=3,
            cmap="viridis",
            vmin=0,
            vmax=1,
            alpha=0.8,
        )
        ax.set_title(f"{roi} neighborhood stability")
        ax.axis("off")
        fig.colorbar(sc, ax=ax, fraction=0.046)
        fig.tight_layout()
        save_fig(fig, "stability", f"{roi}_neighborhood_stability")

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    data = [clustered.loc[clustered.leiden_C == c, "neighborhood_stability"] for c in sorted(clustered.leiden_C.unique())]
    ax.boxplot(data, tick_labels=[str(int(c)) for c in sorted(clustered.leiden_C.unique())], showfliers=False)
    ax.set_xlabel("Baseline Experiment C cluster")
    ax.set_ylabel("Neighborhood stability")
    ax.set_title("Stability distributions by baseline cluster")
    fig.tight_layout()
    save_fig(fig, "stability", "stability_by_cluster")

    # Parameter / graph sensitivity, separate from fixed-graph seed stability.
    pcs = stability["pcs"]
    sens_rows = []
    for n_neighbors in [10, 15, 30]:
        graph, edges = build_knn_graph(pcs, n_neighbors=n_neighbors)
        checksum = graph_checksum(edges, pcs.shape[0])
        for resolution in [0.2, 0.5, 1.0]:
            lab = leiden_from_graph(graph, resolution=resolution, seed=42)
            sens_rows.append(
                {
                    "n_neighbors": n_neighbors,
                    "resolution": resolution,
                    "n_clusters": int(len(np.unique(lab))),
                    "ari_vs_baseline": float(adjusted_rand_score(lab, baseline)),
                    "graph_checksum": checksum,
                    "n_edges": len(edges),
                }
            )
    sens = pd.DataFrame(sens_rows)
    sens.to_csv(FIG / "tables" / "graph_parameter_sensitivity.csv", index=False)

    runs, composition_summary = composition_across_seeds(clustered, labels, seeds, match_jaccard_min=MATCH_JACCARD_MIN)
    # Sensitivity to a stricter matching threshold.
    _, composition_strict = composition_across_seeds(clustered, labels, seeds, match_jaccard_min=0.40)
    runs.to_csv(FIG / "tables" / "composition_across_seeds.csv", index=False)
    composition_summary.to_csv(FIG / "tables" / "composition_robustness_summary.csv", index=False)
    composition_strict.to_csv(FIG / "tables" / "composition_robustness_summary_jaccard040.csv", index=False)

    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    clusters = sorted(composition_summary.cluster.unique())
    for i, cluster in enumerate(clusters):
        vals = runs[(runs.baseline_cluster == cluster) & (runs.adequately_matched) & (runs.seed != 42)]["diff"].dropna()
        ax.scatter(np.full(len(vals), i) + np.linspace(-0.12, 0.12, len(vals)), vals, s=28, color="#4c72b0", zorder=3)
        if len(vals):
            ax.boxplot(vals, positions=[i], widths=0.35, showfliers=False)
        ax.scatter([i], [composition_summary.loc[composition_summary.cluster == cluster, "baseline_diff"].iloc[0]], marker="D", color="black", zorder=4)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(range(len(clusters)))
    ax.set_xticklabels(clusters)
    ax.set_xlabel("Baseline Experiment C cluster")
    ax.set_ylabel("ROI 1 minus ROI 2 (percentage points)")
    ax.set_title("Composition differences across seeds\nIntervals show algorithmic variability, not biological confidence intervals")
    fig.tight_layout()
    save_fig(fig, "composition", "composition_difference_across_seeds")

    # Clustering-independent morphology comparisons
    morph_rows = []
    fig, axes = plt.subplots(3, 4, figsize=(13.5, 9.5))
    for ax, feature in zip(axes.ravel(), COMPARE_FEATURES):
        data = [clustered.loc[clustered.roi_id == roi, feature].dropna() for roi in ["ROI_1", "ROI_2"]]
        ax.violinplot(data, showmedians=True, showextrema=False)
        ax.set_xticks([1, 2])
        ax.set_xticklabels(["ROI 1", "ROI 2"])
        ax.set_title(display_name(feature), fontsize=10)
    for ax in axes.ravel()[len(COMPARE_FEATURES) :]:
        ax.axis("off")
    fig.suptitle("Clustering-independent feature distributions")
    fig.tight_layout()
    save_fig(fig, "morphology", "roi_violin_features")

    fig, axes = plt.subplots(2, 3, figsize=(11.5, 7.0))
    for ax, feature in zip(axes.ravel(), ["eccentricity", "aspect_ratio", "area_um2", "hematoxylin_od_mean", "haralick_contrast", "haralick_entropy"]):
        for roi, color in [("ROI_1", "#1f77b4"), ("ROI_2", "#d62728")]:
            values = np.sort(clustered.loc[clustered.roi_id == roi, feature].dropna().to_numpy())
            y = np.linspace(0, 1, len(values), endpoint=True)
            ax.plot(values, y, color=color, label=roi)
        ax.set_title(display_name(feature), fontsize=10)
        ax.set_ylabel("Empirical CDF")
        ax.legend(fontsize=8)
    fig.tight_layout()
    save_fig(fig, "morphology", "roi_ecdf_selected_features")

    for feature in COMPARE_FEATURES:
        rec = {"feature": feature, "display_name": display_name(feature)}
        for roi in ["ROI_1", "ROI_2"]:
            values = clustered.loc[clustered.roi_id == roi, feature]
            rec[f"{roi}_median"] = float(values.median())
            rec[f"{roi}_q25"] = float(values.quantile(0.25))
            rec[f"{roi}_q75"] = float(values.quantile(0.75))
            rec[f"{roi}_iqr"] = rec[f"{roi}_q75"] - rec[f"{roi}_q25"]
        rec["cliffs_delta_roi1_vs_roi2"] = cliffs_delta(
            clustered.loc[clustered.roi_id == "ROI_1", feature],
            clustered.loc[clustered.roi_id == "ROI_2", feature],
        )
        morph_rows.append(rec)
    morph = pd.DataFrame(morph_rows)
    morph.to_csv(FIG / "tables" / "roi_feature_comparison.csv", index=False)

    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    y = np.arange(len(morph))
    ax.axvline(0, color="black", lw=0.8)
    ax.scatter(morph.cliffs_delta_roi1_vs_roi2, y, s=40, color="#1f77b4")
    ax.set_yticks(y)
    ax.set_yticklabels(morph.display_name)
    ax.set_xlabel("Cliff's delta, ROI 1 versus ROI 2")
    ax.set_title("Descriptive effect sizes, not patient-level inference")
    fig.tight_layout()
    save_fig(fig, "morphology", "roi_cliffs_delta")

    elongated = clustered.assign(elongated=clustered.eccentricity >= clustered.eccentricity.quantile(0.75))
    elong_table = (
        elongated.groupby("roi_id")["elongated"].mean().mul(100).rename("pct_above_pooled_ecc_q75").reset_index()
    )
    elong_table.to_csv(FIG / "tables" / "elongated_nuclei_roi.csv", index=False)

    strata = matched_strata_table(clustered)
    strata.to_csv(FIG / "tables" / "texture_matched_strata_expanded.csv", index=False)
    draw_heatmap_grid(
        [
            {
                "title": "Relative contrast difference (%)",
                "table": pivot_stratum(strata, "contrast_rel_diff_pct"),
                "cmap": "coolwarm",
                "vmin": -60,
                "vmax": 60,
                "fmt": ".1f",
            },
            {
                "title": "ROI 1 median contrast",
                "table": pivot_stratum(strata, "ROI_1_median_contrast"),
                "cmap": "magma",
                "fmt": ".2f",
            },
            {
                "title": "ROI 2 median contrast",
                "table": pivot_stratum(strata, "ROI_2_median_contrast"),
                "cmap": "magma",
                "fmt": ".2f",
            },
        ],
        "Haralick contrast in pooled area and hematoxylin strata",
        "matched_contrast_heatmaps",
    )
    draw_heatmap_grid(
        [
            {
                "title": "Absolute contrast difference",
                "table": pivot_stratum(strata, "contrast_abs_diff"),
                "cmap": "coolwarm",
                "vmin": -4,
                "vmax": 4,
                "fmt": ".2f",
            },
            {
                "title": "ROI 1 nuclei",
                "table": pivot_stratum(strata, "ROI_1_n"),
                "cmap": "viridis",
                "fmt": ".0f",
            },
            {
                "title": "ROI 2 nuclei",
                "table": pivot_stratum(strata, "ROI_2_n"),
                "cmap": "viridis",
                "fmt": ".0f",
            },
        ],
        "Matched-strata counts and absolute contrast differences",
        "matched_contrast_counts",
    )
    draw_heatmap_grid(
        [
            {
                "title": "Relative entropy difference (%)",
                "table": pivot_stratum(strata, "entropy_rel_diff_pct"),
                "cmap": "coolwarm",
                "vmin": -20,
                "vmax": 20,
                "fmt": ".1f",
            },
            {
                "title": "ROI 1 median entropy",
                "table": pivot_stratum(strata, "ROI_1_median_entropy"),
                "cmap": "magma",
                "fmt": ".2f",
            },
            {
                "title": "ROI 2 median entropy",
                "table": pivot_stratum(strata, "ROI_2_median_entropy"),
                "cmap": "magma",
                "fmt": ".2f",
            },
        ],
        "Haralick entropy in pooled area and hematoxylin strata",
        "matched_entropy_heatmaps",
    )
    weighted_contrast = weighted_stratum_summary(clustered, strata, "contrast")
    weighted_entropy = weighted_stratum_summary(clustered, strata, "entropy")
    (FIG / "tables" / "weighted_texture_summary.json").write_text(
        json.dumps({"contrast": weighted_contrast, "entropy": weighted_entropy}, indent=2)
    )

    fold_results = {}
    masks = {roi: load_masks(roi) for roi in ["ROI_1", "ROI_2"]}
    for roi in ["ROI_1", "ROI_2"]:
        fold = load_fold_mask(roi, shape=masks[roi].shape)
        preview = images[roi][::4, ::4]
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.imshow(preview)
        ax.set_title(f"{roi} H&E overview for fold review")
        ax.axis("off")
        fig.tight_layout()
        save_fig(fig, "texture_qc", f"{roi}_fold_review_overview")
        if fold is None:
            fold_results[roi] = {
                "annotation_available": False,
                "note": "No reviewed tissue-fold mask is available. Dark regions were not auto-classified as folds.",
            }
            continue
        sub = clustered[clustered.roi_id == roi].copy()
        overlap = nucleus_overlap(sub, masks[roi], fold, min_fraction=0.25)
        kept = sub.loc[~overlap.to_numpy()]
        fold_results[roi] = {
            "annotation_available": True,
            "n_before": int(len(sub)),
            "n_after": int(len(kept)),
            "n_excluded": int(overlap.sum()),
            "exclusion_criterion": "nucleus mask overlap with fold mask >= 25%",
            "median_area_before": float(sub.area_um2.median()),
            "median_area_after": float(kept.area_um2.median()),
            "median_contrast_before": float(sub.haralick_contrast.median()),
            "median_contrast_after": float(kept.haralick_contrast.median()),
        }
    (FIG / "tables" / "tissue_fold_sensitivity.json").write_text(json.dumps(fold_results, indent=2))

    off_diag = ari[np.triu_indices(len(seeds), k=1)]
    cluster_stability = (
        clustered.groupby("leiden_C")["neighborhood_stability"].agg(["median", "mean", "std"]).reset_index()
    )
    cluster_stability.to_csv(FIG / "tables" / "cluster_neighborhood_stability.csv", index=False)
    summary.update(
        {
            "fixed_graph": {
                "checksum": stability["graph_checksum"],
                "rebuild_checksum": stability["graph_checksum_rebuild"],
                "equal": stability["graph_equal"],
                "n_edges": stability["n_edges"],
                "n_neighbors": stability["n_neighbors"],
                "baseline_matches_saved": stability["baseline_matches_saved"],
            },
            "stability": {
                "mean_ari": float(np.mean(off_diag)),
                "median_ari": float(np.median(off_diag)),
                "min_ari": float(np.min(off_diag)),
                "max_ari": float(np.max(off_diag)),
                "highest_vs_seed42": {"seed": highest_seed, "ari": highest_ari},
                "median_vs_seed42": {"seed": median_seed, "ari": median_ari},
                "lowest_vs_seed42": {"seed": lowest_seed, "ari": lowest_ari},
            },
            "composition_robustness": composition_summary.to_dict(orient="records"),
            "weighted_contrast": weighted_contrast,
            "weighted_entropy": weighted_entropy,
            "fold": fold_results,
            "elongated": elong_table.to_dict(orient="records"),
            "match_jaccard_min": MATCH_JACCARD_MIN,
        }
    )
    (OUT / "stability_validation_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary["fixed_graph"], indent=2))
    print(json.dumps(summary["stability"], indent=2))
    print(composition_summary.to_string(index=False))
    print(json.dumps(weighted_contrast, indent=2))
    print(json.dumps(fold_results, indent=2))


if __name__ == "__main__":
    main()
