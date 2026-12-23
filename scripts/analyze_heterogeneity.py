#!/usr/bin/env python3
"""Within-cluster heterogeneity, cluster 1 case study, continuous UMAPs, and stability links."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Ellipse
from scipy.stats import gaussian_kde, spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from he_mini.clustering import build_knn_graph, leiden_from_graph
from he_mini.display_names import BOUNDED_01_FEATURES, display_name
from he_mini.heterogeneity import (
    ECCENTRICITY_CATEGORIES,
    HETEROGENEITY_FEATURES,
    aspect_ratio_from_eccentricity,
    assign_eccentricity_category,
    cluster_descriptive_table,
    eccentricity_category_table,
    quartile_comparison,
    variability_ratio_table,
)
from he_mini.interpretation import pca_embedding_for_experiment
from he_mini.nuclei import MPP_UM, load_clustered, load_masks, load_rgb
from he_mini.palette import cluster_rgb
from he_mini.resolution import membership_retention
from he_mini.stability import DEFAULT_SEEDS
from he_mini.visualization import add_scale_bar_rgb, overlay_boundaries

FIG = ROOT / "figures" / "06_cluster_interpretation"
FIG7 = ROOT / "figures" / "07_stability_and_validation"
OUT = ROOT / "results" / "interpretation"
for folder in [FIG / "heterogeneity", FIG / "cluster1", FIG / "umap_features", FIG / "tables", FIG / "previews", FIG7 / "tables", FIG7 / "stability", FIG7 / "previews"]:
    folder.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)

SEED = 42
GALLERY_CROP_UM = 30.0
CONTEXT_CROP_UM = 90.0


def save_fig(fig, folder: Path, stem: str, preview_dir: Path) -> None:
    fig.savefig(folder / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(folder / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(preview_dir / f"{stem}.png", dpi=120, bbox_inches="tight")
    plt.close(fig)


def load_analysis_table() -> pd.DataFrame:
    clustered = load_clustered()
    stab = pd.read_csv(FIG7 / "tables" / "per_nucleus_stability.csv")
    clustered = clustered.merge(stab[["object_id", "neighborhood_stability"]], on="object_id", how="left")
    return clustered


def attach_retention(clustered: pd.DataFrame) -> pd.DataFrame:
    cache = OUT / "experiment_C_seed_labels.npz"
    pcs, _, _, _ = pca_embedding_for_experiment(clustered, "C")
    graph, _ = build_knn_graph(pcs, n_neighbors=15)
    labels = {}
    if cache.exists():
        stored = np.load(cache)
        labels = {int(k.replace("seed_", "")): stored[k] for k in stored.files}
    if 42 not in labels or not np.array_equal(labels[42], clustered.leiden_C.to_numpy()):
        labels = {seed: leiden_from_graph(graph, resolution=0.5, seed=seed) for seed in DEFAULT_SEEDS}
        np.savez(cache, **{f"seed_{seed}": lab for seed, lab in labels.items()})
    alt = [labels[seed] for seed in DEFAULT_SEEDS if seed != 42]
    retention, matched = membership_retention(clustered.leiden_C.to_numpy(), alt)
    clustered = clustered.copy()
    clustered["membership_retention"] = retention
    clustered["matched_retention_runs"] = matched
    return clustered


def violin_panel(df: pd.DataFrame, features: list[str], title: str, stem: str, split_roi: bool = False) -> None:
    n = len(features)
    cols = 3
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 3.4 * rows))
    axes = np.atleast_1d(axes).ravel()
    clusters = sorted(int(v) for v in df.leiden_C.unique())
    for ax, feature in zip(axes, features):
        if split_roi:
            positions = []
            data = []
            colors = []
            for i, cluster in enumerate(clusters):
                for j, roi in enumerate(["ROI_1", "ROI_2"]):
                    values = df.loc[(df.leiden_C == cluster) & (df.roi_id == roi), feature].dropna().to_numpy()
                    data.append(values)
                    positions.append(i * 3 + j)
                    colors.append("#1f77b4" if roi == "ROI_1" else "#d62728")
            parts = ax.violinplot(data, positions=positions, widths=0.8, showmedians=True, showextrema=False)
            for body, color in zip(parts["bodies"], colors):
                body.set_facecolor(color)
                body.set_alpha(0.7)
            ax.set_xticks([i * 3 + 0.5 for i in range(len(clusters))])
            ax.set_xticklabels([str(c) for c in clusters])
        else:
            data = [df.loc[df.leiden_C == cluster, feature].dropna().to_numpy() for cluster in clusters]
            parts = ax.violinplot(data, positions=range(len(clusters)), widths=0.8, showmedians=True, showextrema=False)
            for body, cluster in zip(parts["bodies"], clusters):
                body.set_facecolor(cluster_rgb(cluster))
                body.set_alpha(0.75)
            for i, values in enumerate(data):
                if values.size:
                    q1, q3 = np.percentile(values, [25, 75])
                    ax.vlines(i, q1, q3, color="black", lw=2)
            ax.set_xticks(range(len(clusters)))
            ax.set_xticklabels([f"{c}\nn={int((df.leiden_C == c).sum())}" for c in clusters], fontsize=8)
        if feature in BOUNDED_01_FEATURES:
            ax.set_ylim(-0.02, 1.02)
        ax.set_title(display_name(feature), fontsize=10)
        ax.set_xlabel("Leiden cluster")
    for ax in axes[n:]:
        ax.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    save_fig(fig, FIG / "heterogeneity", stem, FIG / "previews")


def ecdf_plot(df: pd.DataFrame, features: list[str]) -> None:
    fig, axes = plt.subplots(3, 3, figsize=(12.5, 10.5))
    clusters = sorted(int(v) for v in df.leiden_C.unique())
    for ax, feature in zip(axes.ravel(), features):
        for cluster in clusters:
            values = np.sort(df.loc[df.leiden_C == cluster, feature].dropna().to_numpy())
            y = np.linspace(0, 1, len(values), endpoint=True)
            ax.plot(values, y, color=cluster_rgb(cluster), label=str(cluster), lw=1.4)
        ax.set_title(display_name(feature), fontsize=10)
        ax.set_ylabel("ECDF")
    axes.ravel()[-1].legend(title="Cluster", fontsize=7, ncol=2)
    for ax in axes.ravel()[len(features) :]:
        ax.axis("off")
    fig.suptitle("Experiment C cluster ECDFs")
    fig.tight_layout()
    save_fig(fig, FIG / "heterogeneity", "experiment_C_cluster_ecdf", FIG / "previews")


def variability_heatmap(table: pd.DataFrame, annotate: bool, stem: str) -> None:
    features = [c for c in table.columns]
    fig, ax = plt.subplots(figsize=(11, 6.2))
    values = table[features].to_numpy(dtype=float)
    im = ax.imshow(values, cmap="coolwarm", vmin=0.4, vmax=1.6, aspect="auto")
    ax.set_xticks(range(len(features)))
    ax.set_xticklabels([display_name(f) for f in features], rotation=55, ha="right", fontsize=8)
    ax.set_yticks(range(len(table.index)))
    ax.set_yticklabels([str(int(c)) for c in table.index])
    ax.set_ylabel("Leiden cluster")
    ax.set_title("Within-cluster IQR / pooled IQR")
    if annotate:
        for i in range(values.shape[0]):
            for j in range(values.shape[1]):
                if np.isfinite(values[i, j]):
                    ax.text(j, i, f"{values[i, j]:.2f}", ha="center", va="center", fontsize=7)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046)
    cbar.set_label("1 = same IQR as the pooled eligible population")
    fig.tight_layout()
    save_fig(fig, FIG / "heterogeneity", stem, FIG / "previews")


def cluster1_shape_plots(df: pd.DataFrame) -> None:
    features = ["eccentricity", "aspect_ratio", "circularity", "solidity", "area_um2"]
    compare = [0, 1, 2, 4, 5]
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 7.5))
    for ax, feature in zip(axes.ravel(), features):
        for cluster in compare:
            values = df.loc[df.leiden_C == cluster, feature].dropna().to_numpy()
            ax.hist(values, bins=40, density=True, histtype="step", color=cluster_rgb(cluster), label=f"C{cluster}")
        ax.set_title(display_name(feature))
        ax.legend(fontsize=7)
    axes.ravel()[-1].axis("off")
    fig.suptitle("Cluster 1 shape distributions compared with clusters 0, 2, 4, and 5")
    fig.tight_layout()
    save_fig(fig, FIG / "cluster1", "cluster1_shape_histograms", FIG / "previews")

    c1 = df[df.leiden_C == 1]
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 7.5))
    for ax, feature in zip(axes.ravel(), features):
        values = c1[feature].dropna().to_numpy()
        ax.hist(values, bins=40, density=True, color="#9ecae1", edgecolor="white")
        if values.size > 10:
            xs = np.linspace(values.min(), values.max(), 200)
            ax.plot(xs, gaussian_kde(values)(xs), color="#08519c")
        for q, ls in [(0.10, ":"), (0.25, "--"), (0.50, "-"), (0.75, "--"), (0.90, ":")]:
            ax.axvline(np.quantile(values, q), color="black", ls=ls, lw=0.9)
        ax.set_title(display_name(feature))
    axes.ravel()[-1].axis("off")
    fig.suptitle("Cluster 1 distributions with median and percentile lines")
    fig.tight_layout()
    save_fig(fig, FIG / "cluster1", "cluster1_shape_density", FIG / "previews")


def crop_triplet(rgb, masks, row, crop_um):
    half = int(round((crop_um / MPP_UM) / 2.0))
    cy, cx = int(round(row.centroid_y)), int(round(row.centroid_x))
    y0, x0 = max(0, cy - half), max(0, cx - half)
    y1, x1 = min(rgb.shape[0], cy + half), min(rgb.shape[1], cx + half)
    crop = rgb[y0:y1, x0:x1]
    local = masks[y0:y1, x0:x1] == int(row.label)
    outlined = overlay_boundaries(crop, local.astype(np.int32), color=(0, 255, 255))
    mask_rgb = np.stack([local.astype(np.uint8) * 255] * 3, axis=-1)
    return add_scale_bar_rgb(crop, MPP_UM, 10.0), add_scale_bar_rgb(outlined, MPP_UM, 10.0), mask_rgb


def sample_category_nuclei(sub: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    picked = []
    for roi in ["ROI_1", "ROI_2"]:
        part = sub[sub.roi_id == roi]
        if part.empty:
            continue
        take = min(max(1, n // 2), len(part))
        picked.append(part.sample(n=take, random_state=int(rng.integers(0, 1_000_000))))
    chosen = pd.concat(picked) if picked else sub.head(0)
    if len(chosen) < min(n, len(sub)):
        remain = sub.drop(index=chosen.index)
        extra = min(n - len(chosen), len(remain))
        if extra:
            chosen = pd.concat([chosen, remain.sample(n=extra, random_state=SEED)])
    return chosen.head(n)


def galleries(df: pd.DataFrame) -> None:
    images = {roi: load_rgb(roi) for roi in ["ROI_1", "ROI_2"]}
    masks = {roi: load_masks(roi) for roi in ["ROI_1", "ROI_2"]}
    c1 = df[df.leiden_C == 1].copy()
    c1["ecc_category"] = assign_eccentricity_category(c1.eccentricity)
    index_rows = []
    for _, _, key, label in ECCENTRICITY_CATEGORIES:
        sub = c1[c1.ecc_category == key]
        chosen = sample_category_nuclei(sub, n=10) if len(sub) else sub
        if chosen.empty:
            continue
        fig, axes = plt.subplots(3, len(chosen), figsize=(1.7 * len(chosen), 5.6))
        axes = np.atleast_2d(axes)
        for i, (_, row) in enumerate(chosen.iterrows()):
            crop, outlined, mask_rgb = crop_triplet(images[row.roi_id], masks[row.roi_id], row, GALLERY_CROP_UM)
            axes[0, i].imshow(crop)
            axes[1, i].imshow(outlined)
            axes[2, i].imshow(mask_rgb)
            axes[0, i].set_title(
                f"{row.object_id}\ne={row.eccentricity:.2f} AR={row.aspect_ratio:.2f}\n"
                f"circ={row.circularity:.2f} A={row.area_um2:.1f}\nstab={row.neighborhood_stability:.2f}",
                fontsize=6,
            )
            for r in range(3):
                axes[r, i].axis("off")
            index_rows.append({"category": key, "object_id": row.object_id, "roi_id": row.roi_id, "eccentricity": row.eccentricity})
        fig.suptitle(f"Cluster 1 {label}: random sample, seed {SEED}")
        fig.tight_layout()
        save_fig(fig, FIG / "cluster1", f"cluster1_gallery_{key}", FIG / "previews")

    ordered = c1.sort_values("eccentricity")
    picks = ordered.iloc[np.linspace(0, len(ordered) - 1, 12, dtype=int)]
    fig, axes = plt.subplots(2, 12, figsize=(18, 3.8))
    for i, (_, row) in enumerate(picks.iterrows()):
        crop, outlined, _ = crop_triplet(images[row.roi_id], masks[row.roi_id], row, GALLERY_CROP_UM)
        axes[0, i].imshow(crop)
        axes[1, i].imshow(outlined)
        axes[0, i].set_title(f"{row.eccentricity:.2f}", fontsize=7)
        axes[0, i].axis("off")
        axes[1, i].axis("off")
    fig.suptitle("Cluster 1 ordered from lowest to highest eccentricity")
    fig.tight_layout()
    save_fig(fig, FIG / "cluster1", "cluster1_eccentricity_continuum", FIG / "previews")

    context = c1.sample(n=min(6, len(c1)), random_state=SEED)
    fig, axes = plt.subplots(1, len(context), figsize=(2.4 * len(context), 2.8))
    axes = np.atleast_1d(axes)
    for ax, (_, row) in zip(axes, context.iterrows()):
        _, outlined, _ = crop_triplet(images[row.roi_id], masks[row.roi_id], row, CONTEXT_CROP_UM)
        ax.imshow(outlined)
        ax.set_title(row.object_id, fontsize=7)
        ax.axis("off")
    fig.suptitle("Cluster 1 tissue-context examples, random seed 42")
    fig.tight_layout()
    save_fig(fig, FIG / "cluster1", "cluster1_context_random", FIG / "previews")
    pd.DataFrame(index_rows).to_csv(FIG / "tables" / "cluster1_gallery_nuclei.csv", index=False)


def umap_feature_plots(df: pd.DataFrame) -> None:
    xlim = (df.umap1_C.min() - 0.4, df.umap1_C.max() + 0.4)
    ylim = (df.umap2_C.min() - 0.4, df.umap2_C.max() + 0.4)
    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(df))
    plot_df = df.iloc[order]

    def scatter_feature(feature, stem, cmap="viridis"):
        values = plot_df[feature].to_numpy(dtype=float)
        finite = values[np.isfinite(values)]
        vmin, vmax = np.percentile(finite, [1, 99]) if finite.size else (0, 1)
        fig, ax = plt.subplots(figsize=(5.4, 4.6))
        sc = ax.scatter(plot_df.umap1_C, plot_df.umap2_C, c=values, s=3, cmap=cmap, vmin=vmin, vmax=vmax, linewidths=0)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(display_name(feature))
        fig.colorbar(sc, ax=ax, fraction=0.046, label=display_name(feature))
        fig.tight_layout()
        save_fig(fig, FIG / "umap_features", stem, FIG / "previews")

    groups = {
        "morphology": ["area_um2", "equivalent_diameter_um", "circularity", "eccentricity", "aspect_ratio", "solidity"],
        "staining": ["hematoxylin_od_mean", "eosin_od_mean", "grayscale_mean", "grayscale_std"],
        "texture": [
            "haralick_contrast",
            "haralick_entropy",
            "haralick_correlation",
            "haralick_angular_second_moment",
            "haralick_inverse_difference_moment",
            "haralick_sum_average",
        ],
        "quality": ["neighborhood_stability", "haralick_total_pairs"],
    }
    for group, features in groups.items():
        n = len(features)
        cols = 3
        rows = int(np.ceil(n / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(4.3 * cols, 3.8 * rows))
        axes = np.atleast_1d(axes).ravel()
        for ax, feature in zip(axes, features):
            values = plot_df[feature].to_numpy(dtype=float)
            finite = values[np.isfinite(values)]
            vmin, vmax = np.percentile(finite, [1, 99]) if finite.size else (0, 1)
            sc = ax.scatter(plot_df.umap1_C, plot_df.umap2_C, c=values, s=2, cmap="viridis", vmin=vmin, vmax=vmax, linewidths=0)
            ax.set_xlim(*xlim)
            ax.set_ylim(*ylim)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(display_name(feature), fontsize=9)
            fig.colorbar(sc, ax=ax, fraction=0.046)
            scatter_feature(feature, f"umap_{feature}")
        for ax in axes[n:]:
            ax.axis("off")
        fig.suptitle(f"Experiment C UMAP colored by {group} features\nColor limits are pooled 1st-99th percentiles")
        fig.tight_layout()
        save_fig(fig, FIG / "umap_features", f"umap_overview_{group}", FIG / "previews")

    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    for cluster, sub in df.groupby("leiden_C"):
        ax.scatter(sub.umap1_C, sub.umap2_C, s=3, color=cluster_rgb(int(cluster)), label=str(int(cluster)), linewidths=0)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.legend(markerscale=3, fontsize=7, ncol=2)
    ax.set_title("Experiment C UMAP by Leiden cluster")
    fig.tight_layout()
    save_fig(fig, FIG / "umap_features", "umap_leiden_reference", FIG / "previews")

    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    for roi, color in [("ROI_1", "#1f77b4"), ("ROI_2", "#d62728")]:
        sub = df[df.roi_id == roi]
        ax.scatter(sub.umap1_C, sub.umap2_C, s=3, color=color, label=roi, linewidths=0, alpha=0.5)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.legend()
    ax.set_title("Experiment C UMAP by ROI")
    fig.tight_layout()
    save_fig(fig, FIG / "umap_features", "umap_roi_reference", FIG / "previews")

    fig, axes = plt.subplots(2, 2, figsize=(10, 8.5))
    other = df[df.leiden_C != 1]
    c1 = df[df.leiden_C == 1]
    for ax, feature in zip(axes.ravel(), ["eccentricity", "hematoxylin_od_mean", "haralick_contrast", "neighborhood_stability"]):
        ax.scatter(other.umap1_C, other.umap2_C, s=2, color="0.85", linewidths=0)
        values = c1[feature].to_numpy(dtype=float)
        vmin, vmax = np.percentile(df[feature].dropna(), [1, 99])
        sc = ax.scatter(c1.umap1_C, c1.umap2_C, c=values, s=5, cmap="viridis", vmin=vmin, vmax=vmax, linewidths=0)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_title(f"Cluster 1 colored by {display_name(feature)}")
        fig.colorbar(sc, ax=ax, fraction=0.046)
    fig.tight_layout()
    save_fig(fig, FIG / "umap_features", "umap_cluster1_feature_views", FIG / "previews")


def ellipse_education() -> None:
    eccs = [0.00, 0.40, 0.70, 0.85, 0.95, 0.99]
    fig, axes = plt.subplots(1, 6, figsize=(12, 2.6))
    area = 1.0
    for ax, ecc in zip(axes, eccs):
        ar = aspect_ratio_from_eccentricity(ecc)
        # equal area: pi * a * b = area, a/b = ar => a = sqrt(area/pi * ar)
        a = np.sqrt(area / np.pi * ar)
        b = a / ar
        ax.add_patch(Ellipse((0, 0), 2 * a, 2 * b, fill=False, lw=2))
        ax.set_xlim(-1.6, 1.6)
        ax.set_ylim(-1.6, 1.6)
        ax.set_aspect("equal")
        ax.set_title(f"e={ecc:.2f}\nAR={ar:.2f}", fontsize=9)
        ax.axis("off")
    fig.suptitle("Equal-area ellipses with increasing eccentricity")
    fig.tight_layout()
    save_fig(fig, FIG / "cluster1", "ellipse_eccentricity_examples", FIG / "previews")

    # Irregular boundary example
    fig, axes = plt.subplots(1, 2, figsize=(6.2, 3.0))
    theta = np.linspace(0, 2 * np.pi, 200)
    axes[0].plot(1.4 * np.cos(theta), 0.8 * np.sin(theta))
    axes[0].set_title("Smooth elongated ellipse")
    r = 1.1 + 0.18 * np.sin(8 * theta)
    axes[1].plot(1.4 * r * np.cos(theta), 0.8 * r * np.sin(theta))
    axes[1].set_title("Same elongation, irregular boundary")
    for ax in axes:
        ax.set_aspect("equal")
        ax.axis("off")
    fig.tight_layout()
    save_fig(fig, FIG / "cluster1", "irregular_boundary_example", FIG / "previews")

    # 3D ellipsoid sections
    fig, axes = plt.subplots(1, 3, figsize=(8.4, 2.8))
    axes[0].add_patch(Ellipse((0, 0), 2.4, 0.8, fill=False, lw=2))
    axes[0].set_title("Section along long axis")
    axes[1].add_patch(Ellipse((0, 0), 1.6, 0.9, fill=False, lw=2))
    axes[1].set_title("Oblique section")
    axes[2].add_patch(Ellipse((0, 0), 1.1, 1.1, fill=False, lw=2))
    axes[2].set_title("Section near the tip")
    for ax in axes:
        ax.set_xlim(-1.6, 1.6)
        ax.set_ylim(-1.6, 1.6)
        ax.set_aspect("equal")
        ax.axis("off")
    fig.suptitle("Illustrative 2D profiles from one elongated 3D ellipsoid")
    fig.tight_layout()
    save_fig(fig, FIG / "cluster1", "ellipsoid_section_examples", FIG / "previews")


def stability_plots(df: pd.DataFrame) -> None:
    features = [
        "eccentricity",
        "aspect_ratio",
        "circularity",
        "solidity",
        "area_um2",
        "hematoxylin_od_mean",
        "haralick_contrast",
        "haralick_entropy",
    ]
    rows = []
    fig, axes = plt.subplots(2, 4, figsize=(13.5, 6.8))
    for ax, feature in zip(axes.ravel(), features):
        ax.hexbin(df[feature], df.neighborhood_stability, gridsize=40, cmap="viridis", mincnt=1)
        rho, p = spearmanr(df[feature], df.neighborhood_stability, nan_policy="omit")
        rows.append({"scope": "pooled", "cluster": "all", "feature": feature, "spearman_rho": float(rho), "p_value": float(p)})
        ax.set_xlabel(display_name(feature), fontsize=8)
        ax.set_ylabel("Neighborhood stability")
        ax.set_title(f"ρ = {rho:.3f}", fontsize=9)
    fig.tight_layout()
    save_fig(fig, FIG7 / "stability", "stability_vs_features_pooled", FIG7 / "previews")

    for cluster in sorted(df.leiden_C.unique()):
        sub = df[df.leiden_C == cluster]
        for feature in features:
            rho, p = spearmanr(sub[feature], sub.neighborhood_stability, nan_policy="omit")
            rows.append({"scope": "cluster", "cluster": int(cluster), "feature": feature, "spearman_rho": float(rho), "p_value": float(p)})
    corr = pd.DataFrame(rows)
    corr["p_value_display"] = corr.p_value.map(lambda p: "<1e-300" if p == 0 else f"{p:.3e}")
    corr.to_csv(FIG7 / "tables" / "stability_feature_spearman.csv", index=False)

    c1 = df[df.leiden_C == 1].copy()
    c1["ecc_category"] = assign_eccentricity_category(c1.eccentricity)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    data = []
    labels = []
    for *_, key, label in ECCENTRICITY_CATEGORIES:
        values = c1.loc[c1.ecc_category == key, "neighborhood_stability"].dropna()
        if len(values):
            data.append(values.to_numpy())
            labels.append(label)
    if data:
        axes[0].violinplot(data, showmedians=True)
        axes[0].set_xticks(range(1, len(labels) + 1))
        axes[0].set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
    axes[0].set_title("Cluster 1 stability by eccentricity category")
    q25, q75 = c1.eccentricity.quantile([0.25, 0.75])
    axes[1].boxplot(
        [
            c1.loc[c1.eccentricity <= q25, "neighborhood_stability"],
            c1.loc[c1.eccentricity >= q75, "neighborhood_stability"],
        ],
        tick_labels=["Lowest quartile", "Highest quartile"],
    )
    axes[1].set_title("Cluster 1 stability by eccentricity quartile")
    fig.tight_layout()
    save_fig(fig, FIG7 / "stability", "cluster1_stability_by_eccentricity", FIG7 / "previews")

    fig, ax = plt.subplots(figsize=(5.4, 4.4))
    ax.hexbin(df.neighborhood_stability, df.membership_retention, gridsize=35, cmap="magma", mincnt=1)
    ax.set_xlabel("Neighborhood stability")
    ax.set_ylabel("Membership retention")
    ax.set_title("Neighborhood stability versus cluster-membership retention")
    fig.tight_layout()
    save_fig(fig, FIG7 / "stability", "stability_vs_retention", FIG7 / "previews")

    summary = (
        df.groupby("leiden_C")[["neighborhood_stability", "membership_retention", "matched_retention_runs"]]
        .agg(["median", "mean"])
        .round(3)
    )
    summary.to_csv(FIG7 / "tables" / "retention_by_cluster.csv")
    df[["object_id", "roi_id", "leiden_C", "neighborhood_stability", "membership_retention", "matched_retention_runs"]].to_csv(
        FIG7 / "tables" / "per_nucleus_retention.csv", index=False
    )


def synthetic_median_example() -> None:
    rng = np.random.default_rng(0)
    a = rng.normal(10, 0.6, 400)
    b = rng.normal(10, 2.2, 400)
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ax.hist(a, bins=30, density=True, histtype="step", label="Narrow, median ≈ 10")
    ax.hist(b, bins=30, density=True, histtype="step", label="Broad, median ≈ 10")
    ax.axvline(np.median(a), color="C0", ls="--")
    ax.axvline(np.median(b), color="C1", ls="--")
    ax.legend()
    ax.set_title("Similar medians can hide different variability")
    fig.tight_layout()
    save_fig(fig, FIG / "heterogeneity", "synthetic_same_median_different_spread", FIG / "previews")


def main() -> None:
    df = attach_retention(load_analysis_table())
    features = [f for f in HETEROGENEITY_FEATURES if f in df.columns]
    pooled = cluster_descriptive_table(df, features)
    roi1 = cluster_descriptive_table(df[df.roi_id == "ROI_1"], features)
    roi2 = cluster_descriptive_table(df[df.roi_id == "ROI_2"], features)
    pooled.to_csv(FIG / "tables" / "cluster_descriptive_pooled.csv", index=False)
    roi1.to_csv(FIG / "tables" / "cluster_descriptive_ROI_1.csv", index=False)
    roi2.to_csv(FIG / "tables" / "cluster_descriptive_ROI_2.csv", index=False)

    morph = ["area_um2", "equivalent_diameter_um", "perimeter_um", "circularity", "eccentricity", "aspect_ratio", "solidity"]
    stain = ["hematoxylin_od_mean", "eosin_od_mean", "grayscale_mean", "grayscale_std"]
    texture = ["haralick_contrast", "haralick_entropy", "haralick_correlation", "haralick_angular_second_moment", "haralick_inverse_difference_moment"]
    violin_panel(df, morph, "Nuclear morphology by Experiment C cluster", "violin_morphology")
    violin_panel(df, stain, "Staining and intensity by Experiment C cluster", "violin_staining")
    violin_panel(df, texture, "Haralick texture by Experiment C cluster", "violin_texture")
    violin_panel(df, ["eccentricity", "aspect_ratio", "circularity", "area_um2", "hematoxylin_od_mean", "haralick_contrast"], "ROI comparison within clusters", "violin_roi_comparison", split_roi=True)

    fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.8))
    for ax, feature in zip(axes.ravel(), ["eccentricity", "aspect_ratio", "circularity", "area_um2", "hematoxylin_od_mean", "haralick_contrast"]):
        data = [df.loc[df.leiden_C == c, feature].dropna() for c in sorted(df.leiden_C.unique())]
        ax.boxplot(data, tick_labels=[str(int(c)) for c in sorted(df.leiden_C.unique())], showfliers=False)
        ax.set_title(display_name(feature), fontsize=10)
    fig.tight_layout()
    save_fig(fig, FIG / "heterogeneity", "boxplots_selected_features", FIG / "previews")
    ecdf_plot(df, ["eccentricity", "aspect_ratio", "circularity", "area_um2", "hematoxylin_od_mean", "haralick_contrast", "haralick_entropy"])

    variability = variability_ratio_table(df, morph + stain + texture)
    variability.to_csv(FIG / "tables" / "cluster_variability_iqr_ratio.csv")
    variability_heatmap(variability, False, "variability_heatmap")
    variability_heatmap(variability, True, "variability_heatmap_annotated")

    c1 = df[df.leiden_C == 1]
    cluster1_shape_plots(df)
    cats = eccentricity_category_table(c1)
    cats.to_csv(FIG / "tables" / "cluster1_eccentricity_categories.csv", index=False)
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    x = np.arange(len(cats))
    ax.bar(x - 0.18, cats.pct_ROI_1, width=0.36, label="ROI 1", color="#1f77b4")
    ax.bar(x + 0.18, cats.pct_ROI_2, width=0.36, label="ROI 2", color="#d62728")
    ax.set_xticks(x)
    ax.set_xticklabels(cats.label, rotation=20, ha="right")
    ax.set_ylabel("Percentage within ROI cluster-1 nuclei")
    ax.set_title("Cluster 1 eccentricity categories by ROI")
    ax.legend()
    fig.tight_layout()
    save_fig(fig, FIG / "cluster1", "cluster1_eccentricity_categories_by_roi", FIG / "previews")

    quantile_rows = []
    for q in [0.1, 0.25, 0.5, 0.75, 0.9]:
        quantile_rows.append(
            {
                "quantile": q,
                "pooled": float(c1.eccentricity.quantile(q)),
                "ROI_1": float(c1.loc[c1.roi_id == "ROI_1", "eccentricity"].quantile(q)),
                "ROI_2": float(c1.loc[c1.roi_id == "ROI_2", "eccentricity"].quantile(q)),
            }
        )
    pd.DataFrame(quantile_rows).to_csv(FIG / "tables" / "cluster1_eccentricity_quantiles.csv", index=False)

    qtable, qmeta = quartile_comparison(
        c1,
        ["area_um2", "hematoxylin_od_mean", "eosin_od_mean", "grayscale_mean", "solidity", "haralick_contrast", "haralick_entropy", "neighborhood_stability", "membership_retention"],
    )
    qtable.to_csv(FIG / "tables" / "cluster1_eccentricity_quartile_comparison.csv", index=False)
    galleries(df)
    umap_feature_plots(df)
    ellipse_education()
    stability_plots(df)
    synthetic_median_example()

    summary = {
        "n": int(len(df)),
        "cluster1_n": int(len(c1)),
        "cluster1_medians": c1[["area_um2", "equivalent_diameter_um", "aspect_ratio", "eccentricity", "circularity", "hematoxylin_od_mean", "haralick_contrast", "haralick_entropy"]].median().to_dict(),
        "cluster1_eccentricity": c1.eccentricity.describe().to_dict(),
        "categories": cats.to_dict(orient="records"),
        "quartile_meta": qmeta,
        "retention_median_by_cluster": df.groupby("leiden_C").membership_retention.median().to_dict(),
        "matched_runs_median_by_cluster": df.groupby("leiden_C").matched_retention_runs.median().to_dict(),
    }
    (OUT / "heterogeneity_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps({k: summary[k] for k in ["cluster1_n", "cluster1_medians"]}, indent=2))
    print(cats[["label", "n", "pct_cluster", "pct_ROI_1", "pct_ROI_2"]].to_string(index=False))
    print(df.groupby("leiden_C")[["neighborhood_stability", "membership_retention", "matched_retention_runs"]].median().round(3))


if __name__ == "__main__":
    main()
