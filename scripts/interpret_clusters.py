#!/usr/bin/env python3
"""Interpret saved Leiden clusters without changing the baseline partition."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr
from sklearn.metrics import adjusted_rand_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from he_mini.clustering import FEATURE_SETS
from he_mini.display_names import display_name, grouped_features, ordered_grouped_features
from he_mini.interpretation import (
    INTERPRETATION_FEATURES,
    available_features,
    cluster_median_table,
    composition_table,
    lower_quartile_prevalence,
    pca_embedding_for_experiment,
    pooled_standardize,
    upper_quartile_prevalence,
)
from he_mini.nuclei import MPP_UM, load_clustered, load_masks, load_rgb
from he_mini.palette import cluster_rgb
from he_mini.visualization import add_scale_bar_rgb, overlay_boundaries

OUT = ROOT / "results" / "interpretation"
FIG = ROOT / "figures" / "06_cluster_interpretation"
for sub in [
    "heatmaps",
    "dotplots",
    "composition",
    "galleries",
    "pca",
    "texture_qc",
    "stability",
    "previews",
    "tables",
]:
    (FIG / sub).mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)

HEATMAP_LIMIT = 1.5
GALLERY_CROP_UM = 30.0
CONTEXT_CROP_UM = 90.0
SEED = 42


def save_fig(fig, folder: str, stem: str, preview: bool = True) -> None:
    fig.savefig(FIG / folder / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG / folder / f"{stem}.pdf", bbox_inches="tight")
    if preview:
        fig.savefig(FIG / "previews" / f"{stem}.png", dpi=120, bbox_inches="tight")
    plt.close(fig)


def _cluster_tick_labels(cluster_ids, cluster_sizes: dict[int, int], total: int) -> list[str]:
    labels = []
    for cluster in cluster_ids:
        n = int(cluster_sizes.get(int(cluster), 0))
        pct = 100.0 * n / total if total else 0.0
        labels.append(f"{int(cluster)}\nn={n}\n{pct:.1f}%")
    return labels


def draw_heatmap(
    matrix: pd.DataFrame,
    title: str,
    cluster_sizes: dict[int, int],
    clustered: bool = False,
    annotate: bool = False,
):
    data = matrix.copy()
    data = data[ordered_grouped_features(list(data.columns))]
    order = list(data.index)
    if clustered and len(order) > 2:
        order = list(data.index[leaves_list(linkage(data.to_numpy(), method="average", metric="euclidean"))])
        data = data.loc[order]
    n_features = len(data.columns)
    n_clusters = len(data.index)
    fig_w = max(10.0, 1.15 * n_clusters + 4.8)
    fig_h = max(10.0, 0.42 * n_features + 2.8)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    values = data.to_numpy().T
    im = ax.imshow(values, aspect="auto", cmap="coolwarm", vmin=-HEATMAP_LIMIT, vmax=HEATMAP_LIMIT)
    total = int(sum(cluster_sizes.values()))
    ax.set_xticks(range(n_clusters))
    ax.set_xticklabels(_cluster_tick_labels(data.index, cluster_sizes, total), fontsize=11)
    ylabels = []
    group_breaks = []
    cursor = 0
    for group, names in grouped_features(list(data.columns)):
        ylabels.extend(
            [
                display_name(name)
                + (
                    " [" + ",".join(exp for exp, feats in FEATURE_SETS.items() if name in feats) + "]"
                    if any(name in feats for feats in FEATURE_SETS.values())
                    else " [interp.]"
                )
                for name in names
            ]
        )
        cursor += len(names)
        group_breaks.append((cursor - 0.5, group))
    ax.set_yticks(range(n_features))
    ax.set_yticklabels(ylabels, fontsize=11)
    ax.set_xlabel("Leiden cluster", fontsize=13)
    ax.set_title(title, fontsize=15, pad=12)
    ax.tick_params(axis="both", labelsize=11)
    start = 0
    for end, group in group_breaks:
        if start > 0:
            ax.axhline(start - 0.5, color="black", lw=1.1)
        ax.annotate(
            group,
            xy=(1.02, 1.0 - ((start + end - 0.5) / 2.0 + 0.5) / n_features),
            xycoords="axes fraction",
            va="center",
            ha="left",
            fontsize=10,
            rotation=90,
            annotation_clip=False,
        )
        start = int(end + 0.5)
    if annotate:
        for i in range(n_features):
            for j in range(n_clusters):
                value = values[i, j]
                ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=8, color="black")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.08)
    cbar.set_label(
        f"Median standardized value (0 = pooled mean; clipped at ±{HEATMAP_LIMIT})",
        fontsize=11,
    )
    cbar.ax.tick_params(labelsize=10)
    fig.tight_layout()
    return fig


def draw_dotplot(medians: pd.DataFrame, prevalence: pd.DataFrame, title: str, size_label: str, cluster_sizes: dict[int, int] | None = None):
    features = ordered_grouped_features(list(medians.columns))
    clusters = list(medians.index)
    fig, ax = plt.subplots(figsize=(max(11.0, 0.62 * len(features) + 4.0), max(5.5, 0.62 * len(clusters) + 2.8)))
    xs, ys, ss, cs = [], [], [], []
    size_scale = 8.0
    for i, cluster in enumerate(clusters):
        for j, feature in enumerate(features):
            xs.append(j)
            ys.append(i)
            pct = float(prevalence.loc[cluster, feature])
            ss.append(max(pct, 0.0) * size_scale)
            cs.append(float(medians.loc[cluster, feature]))
    sc = ax.scatter(
        xs,
        ys,
        s=ss,
        c=cs,
        cmap="coolwarm",
        vmin=-HEATMAP_LIMIT,
        vmax=HEATMAP_LIMIT,
        edgecolors="k",
        linewidths=0.3,
    )
    ax.set_xticks(range(len(features)))
    ax.set_xticklabels([display_name(name) for name in features], rotation=55, ha="right", fontsize=10)
    ax.set_yticks(range(len(clusters)))
    yticklabels = []
    for cluster in clusters:
        n = None if cluster_sizes is None else cluster_sizes.get(int(cluster))
        yticklabels.append(f"{int(cluster)}" if n is None else f"{int(cluster)} (n={n})")
    ax.set_yticklabels(yticklabels, fontsize=11)
    for tick, cluster in zip(ax.get_yticklabels(), clusters):
        tick.set_color(cluster_rgb(int(cluster)))
    ax.set_ylabel("Leiden cluster", fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.set_xlim(-0.6, len(features) - 0.4)
    ax.set_ylim(-0.6, len(clusters) + 0.55)
    start = 0
    for group, names in grouped_features(features):
        start += len(names)
        if start < len(features):
            ax.axvline(start - 0.5, color="0.4", lw=1.0, ls="--")
        ax.text(start - len(names) / 2.0 - 0.5, len(clusters) + 0.15, group, ha="center", va="bottom", fontsize=9)
    cbar = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Median standardized feature value", fontsize=11)
    for pct, label in [(10, "10%"), (25, "25% reference"), (50, "50%")]:
        ax.scatter([], [], s=pct * size_scale, c="white", edgecolors="k", label=label)
    ax.legend(title=size_label, loc="upper left", bbox_to_anchor=(1.18, 1.0), frameon=False, fontsize=9)
    fig.tight_layout()
    return fig


def crop_nucleus(rgb, mask, row, crop_um: float):
    half = int(round((crop_um / MPP_UM) / 2))
    cy, cx = int(round(row.centroid_y)), int(round(row.centroid_x))
    y0, x0 = max(0, cy - half), max(0, cx - half)
    y1, x1 = min(rgb.shape[0], cy + half), min(rgb.shape[1], cx + half)
    crop = rgb[y0:y1, x0:x1]
    local = mask[y0:y1, x0:x1]
    target = local == int(row.label)
    outlined = overlay_boundaries(crop, target.astype(np.int32), color=(255, 255, 0))
    neighbors = overlay_boundaries(crop, (local > 0).astype(np.int32), color=(180, 180, 180))
    neighbors[target] = outlined[target]
    return add_scale_bar_rgb(crop, MPP_UM, 10.0), add_scale_bar_rgb(neighbors, MPP_UM, 10.0)


def select_gallery_nuclei(sub: pd.DataFrame, pcs: np.ndarray, index: pd.Index, n: int = 10) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(SEED)
    random_idx = rng.choice(sub.index.to_numpy(), size=min(n, len(sub)), replace=False)
    random_df = sub.loc[random_idx]
    loc = index.get_indexer(sub.index)
    cluster_pcs = pcs[loc]
    center = np.median(cluster_pcs, axis=0)
    dist = np.linalg.norm(cluster_pcs - center, axis=1)
    order = np.argsort(dist)
    picked = []
    used = set(random_df.object_id)
    for pos in order:
        row = sub.iloc[int(pos)]
        if row.object_id in used:
            continue
        picked.append(row)
        used.add(row.object_id)
        if len(picked) >= n:
            break
    representative = pd.DataFrame(picked)
    return random_df, representative


def match_clusters(reference: np.ndarray, other: np.ndarray) -> dict[int, int]:
    ref_ids = np.unique(reference)
    oth_ids = np.unique(other)
    cost = np.zeros((len(ref_ids), len(oth_ids)))
    for i, a in enumerate(ref_ids):
        for j, b in enumerate(oth_ids):
            cost[i, j] = -np.sum((reference == a) & (other == b))
    ri, cj = linear_sum_assignment(cost)
    return {int(oth_ids[j]): int(ref_ids[i]) for i, j in zip(ri, cj)}


def jaccard(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter / union) if union else np.nan


def main() -> None:
    clustered = load_clustered()
    features = available_features(clustered)
    scaled, scaler = pooled_standardize(clustered, features)
    summary = {"n": int(len(clustered)), "features": features, "experiments": {}}

    for experiment in ["A", "B", "C"]:
        labels = clustered[f"leiden_{experiment}"]
        sizes = labels.value_counts().to_dict()
        pooled = cluster_median_table(scaled, labels)
        raw = cluster_median_table(clustered[features], labels)
        raw.to_csv(FIG / "tables" / f"experiment_{experiment}_raw_medians.csv")
        pooled.to_csv(FIG / "tables" / f"experiment_{experiment}_standardized_medians.csv")
        fig = draw_heatmap(pooled, f"Experiment {experiment} pooled cluster heatmap", sizes, clustered=False, annotate=False)
        save_fig(fig, "heatmaps", f"experiment_{experiment}_pooled_heatmap")
        fig = draw_heatmap(pooled, f"Experiment {experiment} pooled cluster heatmap, annotated", sizes, clustered=False, annotate=True)
        save_fig(fig, "heatmaps", f"experiment_{experiment}_pooled_heatmap_annotated")
        fig = draw_heatmap(pooled, f"Experiment {experiment} clustered heatmap", sizes, clustered=True, annotate=False)
        save_fig(fig, "heatmaps", f"experiment_{experiment}_clustered_heatmap")
        for roi in ["ROI_1", "ROI_2"]:
            sub_scaled = scaled[clustered.roi_id == roi]
            sub_labels = labels[clustered.roi_id == roi]
            roi_med = cluster_median_table(sub_scaled, sub_labels)
            fig = draw_heatmap(roi_med, f"Experiment {experiment} {roi} heatmap", sub_labels.value_counts().to_dict())
            save_fig(fig, "heatmaps", f"experiment_{experiment}_{roi}_heatmap")
        upper = upper_quartile_prevalence(clustered, features, labels)
        lower = lower_quartile_prevalence(clustered, features, labels)
        fig = draw_dotplot(
            pooled,
            upper,
            f"Experiment {experiment} upper-quartile dot plot",
            "Percentage of nuclei above the pooled 75th percentile",
            cluster_sizes=sizes,
        )
        save_fig(fig, "dotplots", f"experiment_{experiment}_upper_quartile_dotplot")
        fig = draw_dotplot(
            pooled,
            lower,
            f"Experiment {experiment} lower-quartile dot plot",
            "Percentage of nuclei below the pooled 25th percentile",
            cluster_sizes=sizes,
        )
        save_fig(fig, "dotplots", f"experiment_{experiment}_lower_quartile_dotplot")
        summary["experiments"][experiment] = {"n_clusters": int(labels.nunique())}

    composition = composition_table(clustered, "C")
    composition.to_csv(FIG / "tables" / "experiment_C_roi_composition.csv", index=False)
    composition.to_csv(OUT / "experiment_C_roi_composition.csv", index=False)
    assert abs(composition.roi1_pct.sum() - 100) < 1e-6
    assert abs(composition.roi2_pct.sum() - 100) < 1e-6

    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = np.arange(len(composition))
    ax.bar(x - 0.18, composition.roi1_pct, width=0.36, color="#1f77b4", label="ROI 1")
    ax.bar(x + 0.18, composition.roi2_pct, width=0.36, color="#d62728", label="ROI 2")
    ax.set_xticks(x)
    ax.set_xticklabels(composition.cluster.astype(int))
    ax.set_xlabel("Experiment C cluster")
    ax.set_ylabel("Within-ROI percentage")
    ax.set_title("Cluster composition within each ROI")
    ax.legend()
    fig.tight_layout()
    save_fig(fig, "composition", "experiment_C_grouped_percentages")

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    bottom = np.zeros(2)
    for _, row in composition.iterrows():
        vals = np.array([row.roi1_pct, row.roi2_pct])
        ax.bar(["ROI 1", "ROI 2"], vals, bottom=bottom, color=cluster_rgb(int(row.cluster)), label=str(int(row.cluster)))
        bottom += vals
    ax.set_ylabel("Percentage of eligible nuclei")
    ax.set_title("100% stacked cluster composition")
    ax.legend(title="Cluster", ncol=2, fontsize=8)
    fig.tight_layout()
    save_fig(fig, "composition", "experiment_C_stacked_composition")

    fig, ax = plt.subplots(figsize=(7, 4.2))
    diffs = composition.pct_point_diff_roi1_minus_roi2
    colors = ["#1f77b4" if v >= 0 else "#d62728" for v in diffs]
    ax.barh(composition.cluster.astype(int).astype(str), diffs, color=colors)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("ROI 1 minus ROI 2 (percentage points)")
    ax.set_ylabel("Experiment C cluster")
    ax.set_title("Cluster proportion differences")
    fig.tight_layout()
    save_fig(fig, "composition", "experiment_C_percentage_point_difference")

    # PCA loadings for experiment C
    pcs, pca, feat_c, n_pcs = pca_embedding_for_experiment(clustered, "C")
    loadings = pd.DataFrame(pca.components_[: min(5, pca.n_components_)].T, index=feat_c, columns=[f"PC{i+1}" for i in range(min(5, pca.n_components_))])
    loadings.to_csv(FIG / "tables" / "experiment_C_pca_loadings.csv")
    fig, ax = plt.subplots(figsize=(8.5, 8.0))
    im = ax.imshow(loadings.to_numpy(), cmap="coolwarm", vmin=-0.6, vmax=0.6, aspect="auto")
    ax.set_yticks(range(len(loadings.index)))
    ax.set_yticklabels([display_name(name) for name in loadings.index], fontsize=10)
    ax.set_xticks(range(len(loadings.columns)))
    ax.set_xticklabels(loadings.columns, fontsize=11)
    ax.set_title("Experiment C PCA loadings", fontsize=14)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    save_fig(fig, "pca", "experiment_C_pca_loadings")

    # galleries
    images = {roi: load_rgb(roi) for roi in ["ROI_1", "ROI_2"]}
    masks = {roi: load_masks(roi) for roi in ["ROI_1", "ROI_2"]}
    clustered = clustered.reset_index(drop=True)
    pcs, _, _, _ = pca_embedding_for_experiment(clustered, "C")
    gallery_index = []
    for cluster, sub in clustered.groupby("leiden_C"):
        random_df, representative = select_gallery_nuclei(sub, pcs, clustered.index, n=10)
        for kind, table in [("random", random_df), ("pca_representative", representative)]:
            fig, axes = plt.subplots(2, 10, figsize=(16, 3.8))
            for ax, (_, row) in zip(axes[0], table.iterrows()):
                crop, outlined = crop_nucleus(images[row.roi_id], masks[row.roi_id], row, GALLERY_CROP_UM)
                ax.imshow(crop)
                ax.set_title(f"{row.object_id}\n{row.equivalent_diameter_um:.2f} µm", fontsize=6)
                ax.axis("off")
                gallery_index.append({"cluster": int(cluster), "kind": kind, "object_id": row.object_id, "roi_id": row.roi_id, "label": int(row.label)})
            for ax, (_, row) in zip(axes[1], table.iterrows()):
                crop, outlined = crop_nucleus(images[row.roi_id], masks[row.roi_id], row, GALLERY_CROP_UM)
                ax.imshow(outlined)
                ax.axis("off")
            for ax in axes.ravel()[2 * len(table) :]:
                ax.axis("off")
            fig.suptitle(f"Experiment C cluster {int(cluster)}: {kind.replace('_', ' ')}")
            fig.tight_layout()
            save_fig(fig, "galleries", f"cluster_{int(cluster)}_{kind}")
        # tissue context for first 4 representatives
        fig, axes = plt.subplots(1, min(4, len(representative)), figsize=(12, 3.2))
        axes = np.atleast_1d(axes)
        for ax, (_, row) in zip(axes, representative.head(4).iterrows()):
            crop, outlined = crop_nucleus(images[row.roi_id], masks[row.roi_id], row, CONTEXT_CROP_UM)
            ax.imshow(outlined)
            ax.set_title(row.object_id, fontsize=8)
            ax.axis("off")
        fig.suptitle(f"Cluster {int(cluster)} tissue context, {CONTEXT_CROP_UM:.0f} µm crops")
        fig.tight_layout()
        save_fig(fig, "galleries", f"cluster_{int(cluster)}_context")

    for left, right in [(0, 2), (0, 5), (1, 4)]:
        fig, axes = plt.subplots(2, 6, figsize=(12, 4.4))
        for row_i, cluster in enumerate([left, right]):
            sub = clustered[clustered.leiden_C == cluster]
            _, representative = select_gallery_nuclei(sub, pcs, clustered.index, n=6)
            for ax, (_, row) in zip(axes[row_i], representative.iterrows()):
                _, outlined = crop_nucleus(images[row.roi_id], masks[row.roi_id], row, GALLERY_CROP_UM)
                ax.imshow(outlined)
                ax.set_title(f"C{cluster} {row.object_id}", fontsize=7)
                ax.axis("off")
        fig.suptitle(f"Experiment C cluster {left} versus {right}")
        fig.tight_layout()
        save_fig(fig, "galleries", f"compare_C{left}_C{right}")
    pd.DataFrame(gallery_index).to_csv(FIG / "tables" / "gallery_nuclei.csv", index=False)

    # texture QC
    pairs = [
        ("area_um2", "haralick_contrast"),
        ("hematoxylin_od_mean", "haralick_contrast"),
        ("area_um2", "haralick_entropy"),
        ("haralick_total_pairs", "haralick_entropy"),
        ("haralick_total_pairs", "haralick_contrast"),
        ("area_um2", "hematoxylin_od_mean"),
    ]
    corr_rows = []
    for xcol, ycol in pairs:
        rho, p = spearmanr(clustered[xcol], clustered[ycol])
        corr_rows.append(
            {
                "x": xcol,
                "y": ycol,
                "spearman_rho": float(rho),
                "p_value": float(p),
                "p_value_display": "<1e-300" if p == 0.0 else f"{p:.3e}",
            }
        )
        fig, ax = plt.subplots(figsize=(5.2, 4.2))
        for roi, color in [("ROI_1", "#1f77b4"), ("ROI_2", "#d62728")]:
            sub = clustered[clustered.roi_id == roi]
            ax.scatter(sub[xcol], sub[ycol], s=4, alpha=0.25, color=color, label=roi)
        ax.set_xlabel(display_name(xcol), fontsize=11)
        ax.set_ylabel(display_name(ycol), fontsize=11)
        ax.set_title(f"Spearman ρ = {rho:.3f}", fontsize=13)
        ax.legend()
        fig.tight_layout()
        save_fig(fig, "texture_qc", f"{ycol}_vs_{xcol}")
    pd.DataFrame(corr_rows).to_csv(FIG / "tables" / "texture_qc_spearman.csv", index=False)

    corr_features = available_features(clustered)
    corr = clustered[corr_features].corr(method="spearman")
    corr.to_csv(FIG / "tables" / "feature_correlation_spearman.csv")
    fig, ax = plt.subplots(figsize=(10.5, 9.5))
    im = ax.imshow(corr.to_numpy(), cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)))
    ax.set_xticklabels([display_name(name) for name in corr.columns], rotation=55, ha="right", fontsize=9)
    ax.set_yticks(range(len(corr.index)))
    ax.set_yticklabels([display_name(name) for name in corr.index], fontsize=9)
    ax.set_title("Spearman correlation of nuclear measurements", fontsize=14)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    save_fig(fig, "texture_qc", "feature_correlation_heatmap")

    # matched strata
    clustered = clustered.copy()
    clustered["area_bin"] = pd.qcut(clustered.area_um2, 4, duplicates="drop")
    clustered["h_bin"] = pd.qcut(clustered.hematoxylin_od_mean, 4, duplicates="drop")
    strata_rows = []
    for (area_bin, h_bin), sub in clustered.groupby(["area_bin", "h_bin"], observed=True):
        rec = {"area_bin": str(area_bin), "hematoxylin_bin": str(h_bin)}
        for roi in ["ROI_1", "ROI_2"]:
            part = sub[sub.roi_id == roi]
            rec[f"{roi}_n"] = int(len(part))
            rec[f"{roi}_median_contrast"] = float(part.haralick_contrast.median()) if len(part) else np.nan
            rec[f"{roi}_median_entropy"] = float(part.haralick_entropy.median()) if len(part) else np.nan
        if rec["ROI_1_n"] >= 30 and rec["ROI_2_n"] >= 30:
            rec["contrast_abs_diff"] = rec["ROI_1_median_contrast"] - rec["ROI_2_median_contrast"]
            rec["contrast_rel_diff"] = rec["contrast_abs_diff"] / rec["ROI_2_median_contrast"]
        strata_rows.append(rec)
    strata = pd.DataFrame(strata_rows)
    strata.to_csv(FIG / "tables" / "texture_matched_strata.csv", index=False)

    exclusions = {
        "baseline": clustered,
        "exclude_low_support": clustered[~clustered.haralick_low_support.astype(bool)],
        "exclude_small_area": clustered[clustered.area_um2 >= clustered.area_um2.quantile(0.05)],
        "exclude_low_pairs": clustered[clustered.haralick_total_pairs >= 32],
    }
    excl_rows = []
    for name, sub in exclusions.items():
        rec = {"subset": name, "n": int(len(sub))}
        for roi in ["ROI_1", "ROI_2"]:
            part = sub[sub.roi_id == roi]
            rec[f"{roi}_median_contrast"] = float(part.haralick_contrast.median())
            rec[f"{roi}_median_entropy"] = float(part.haralick_entropy.median())
        rec["contrast_rel_diff"] = (
            rec["ROI_1_median_contrast"] - rec["ROI_2_median_contrast"]
        ) / rec["ROI_2_median_contrast"]
        excl_rows.append(rec)
    excl = pd.DataFrame(excl_rows)
    excl.to_csv(FIG / "tables" / "texture_exclusion_sensitivity.csv", index=False)

    # stability: 10 seeds on one verified neighborhood graph
    from he_mini.stability import run_fixed_graph_stability

    seeds = [42, 7, 99, 1, 2, 3, 11, 13, 17, 19]
    stability_run = run_fixed_graph_stability(clustered, experiment="C", seeds=seeds)
    label_runs = stability_run["labels"]
    if not stability_run["graph_equal"]:
        raise RuntimeError("Neighborhood graph checksum changed between rebuilds.")
    ari = np.eye(len(seeds))
    for i in range(len(seeds)):
        for j in range(i + 1, len(seeds)):
            value = adjusted_rand_score(label_runs[i], label_runs[j])
            ari[i, j] = ari[j, i] = value
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(ari, cmap="viridis", vmin=0, vmax=1)
    ax.set_xticks(range(len(seeds)))
    ax.set_yticks(range(len(seeds)))
    ax.set_xticklabels(seeds, fontsize=8)
    ax.set_yticklabels(seeds, fontsize=8)
    ax.set_title("Experiment C Leiden ARI across seeds")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    save_fig(fig, "stability", "experiment_C_seed_ari_heatmap")

    baseline = label_runs[0]
    jaccard_rows = []
    for seed, labels in zip(seeds, label_runs):
        mapping = match_clusters(baseline, labels)
        for cluster in np.unique(baseline):
            matched = [src for src, dst in mapping.items() if dst == int(cluster)]
            if not matched:
                score = 0.0
            else:
                score = jaccard(baseline == cluster, labels == matched[0])
            jaccard_rows.append({"seed": seed, "cluster": int(cluster), "jaccard_to_seed42": score})
    jaccard_df = pd.DataFrame(jaccard_rows)
    jaccard_df.to_csv(FIG / "tables" / "experiment_C_cluster_jaccard.csv", index=False)
    pivot = jaccard_df.pivot(index="cluster", columns="seed", values="jaccard_to_seed42")
    fig, ax = plt.subplots(figsize=(8, 3.8))
    im = ax.imshow(pivot.to_numpy(), cmap="viridis", vmin=0, vmax=1, aspect="auto")
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns)
    ax.set_title("Per-cluster Jaccard similarity to seed 42")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    save_fig(fig, "stability", "experiment_C_cluster_jaccard")

    off_diag = ari[np.triu_indices(len(seeds), k=1)]
    summary["stability"] = {
        "seeds": seeds,
        "mean_ari": float(np.mean(off_diag)),
        "median_ari": float(np.median(off_diag)),
        "min_ari": float(np.min(off_diag)),
        "max_ari": float(np.max(off_diag)),
        "baseline_seed42_matches_saved": bool(np.array_equal(baseline, clustered.leiden_C.to_numpy())),
        "graph_checksum": stability_run["graph_checksum"],
        "graph_equal": stability_run["graph_equal"],
        "n_edges": stability_run["n_edges"],
        "fixed_graph": True,
    }
    summary["composition"] = composition.to_dict(orient="records")
    summary["texture_exclusions"] = excl.to_dict(orient="records")
    summary["largest_composition_diffs"] = (
        composition.reindex(composition.pct_point_diff_roi1_minus_roi2.abs().sort_values(ascending=False).index)
        .head(3)
        .to_dict(orient="records")
    )
    (OUT / "interpretation_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary["stability"], indent=2))
    print(composition.to_string(index=False))


if __name__ == "__main__":
    main()
