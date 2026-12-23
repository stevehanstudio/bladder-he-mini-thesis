#!/usr/bin/env python3
"""Cluster separation, neighborhood mixing, silhouette, and Cluster 3 review.

This script reads the saved Experiment C baseline. It does not overwrite
Cellpose masks, features, PCA/UMAP coordinates, or Leiden assignments.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from he_mini.clustering import FEATURE_SETS
from he_mini.display_names import display_name
from he_mini.interpretation import pca_embedding_for_experiment
from he_mini.nuclei import MPP_UM, load_clustered, load_masks, load_rgb
from he_mini.palette import cluster_rgb
from he_mini.separation import (
    DISTANCE_METRIC,
    FOCUS_CLUSTERS,
    PRIMARY_K,
    SENSITIVITY_K,
    classify_cluster3_neighborhoods,
    cluster3_neighbor_table,
    cluster_mixing_summary,
    directed_knn_indices,
    experiment_c_parameters,
    jaccard_worked_example,
    mixing_enrichment,
    mixing_matrix,
    neighborhood_jaccard,
    pairwise_cluster_effects,
    per_nucleus_mixing,
    same_run_jaccard_is_zero,
    silhouette_cluster_summary,
    silhouette_samples_chunked,
)
from he_mini.visualization import add_scale_bar_rgb, overlay_boundaries

FIG = ROOT / "figures" / "09_cluster_separation_and_overlap"
OUT = ROOT / "results" / "interpretation"
for folder in [
    FIG / "mixing",
    FIG / "jaccard",
    FIG / "silhouette",
    FIG / "cluster3",
    FIG / "umap",
    FIG / "spatial",
    FIG / "tables",
    FIG / "previews",
]:
    folder.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)

SEED = 42
GALLERY_CROP_UM = 30.0
FOCUS_FEATURES = [
    "area_um2",
    "equivalent_diameter_um",
    "eccentricity",
    "aspect_ratio",
    "solidity",
    "circularity",
    "hematoxylin_od_mean",
    "eosin_od_mean",
    "haralick_contrast",
    "haralick_entropy",
]


def save_fig(fig, folder: Path, stem: str) -> None:
    fig.savefig(folder / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(folder / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIG / "previews" / f"{stem}.png", dpi=120, bbox_inches="tight")
    plt.close(fig)


def heatmap(matrix: pd.DataFrame, title: str, path_stem: str, folder: Path, diverging: bool = False, vmin=None, vmax=None) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    values = matrix.to_numpy(dtype=float)
    if diverging:
        limit = np.nanmax(np.abs(values))
        norm = TwoSlopeNorm(vcenter=0.0, vmin=-limit, vmax=limit)
        image = ax.imshow(values, cmap="coolwarm", norm=norm)
    else:
        image = ax.imshow(values, cmap="viridis", vmin=vmin, vmax=vmax)
    ax.set_xticks(range(len(matrix.columns)))
    ax.set_yticks(range(len(matrix.index)))
    ax.set_xticklabels([str(c) for c in matrix.columns])
    ax.set_yticklabels([str(i) for i in matrix.index])
    ax.set_xlabel("Neighbor cluster")
    ax.set_ylabel("Source nucleus cluster")
    ax.set_title(title)
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            if np.isfinite(values[i, j]):
                ax.text(j, i, f"{values[i, j]:.1f}", ha="center", va="center", fontsize=8, color="black")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    save_fig(fig, folder, path_stem)


def umap_scatter(df: pd.DataFrame, color, title: str, stem: str, cmap=None, vmin=None, vmax=None, categorical=False) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    if categorical:
        ax.scatter(df.umap1_C, df.umap2_C, c=color, s=4, linewidths=0, alpha=0.75)
    else:
        sc = ax.scatter(df.umap1_C, df.umap2_C, c=color, s=4, cmap=cmap or "viridis", vmin=vmin, vmax=vmax, linewidths=0, alpha=0.8)
        fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")
    ax.set_title(title)
    fig.tight_layout()
    save_fig(fig, FIG / "umap", stem)


def spatial_maps(df: pd.DataFrame, column: str, title: str, stem: str, vmin=None, vmax=None) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 5.2))
    for ax, roi in zip(axes, ["ROI_1", "ROI_2"]):
        sub = df[df.roi_id == roi]
        sc = ax.scatter(sub.centroid_x, sub.centroid_y, c=sub[column], s=3, cmap="viridis", vmin=vmin, vmax=vmax, linewidths=0)
        ax.set_aspect("equal")
        ax.invert_yaxis()
        ax.set_title(roi)
        ax.set_xlabel("X (pixels)")
        ax.set_ylabel("Y (pixels)")
    fig.colorbar(sc, ax=axes.ravel().tolist(), fraction=0.03, pad=0.02)
    fig.suptitle(title)
    save_fig(fig, FIG / "spatial", stem)


def crop_pair(rgb, masks, row, crop_um):
    half = int(round((crop_um / MPP_UM) / 2.0))
    cy, cx = int(round(row.centroid_y)), int(round(row.centroid_x))
    y0, x0 = max(0, cy - half), max(0, cx - half)
    y1, x1 = min(rgb.shape[0], cy + half), min(rgb.shape[1], cx + half)
    crop = rgb[y0:y1, x0:x1]
    local = masks[y0:y1, x0:x1] == int(row.label)
    outlined = overlay_boundaries(crop, local.astype(np.int32), color=(0, 255, 255))
    return add_scale_bar_rgb(crop, MPP_UM, 10.0), add_scale_bar_rgb(outlined, MPP_UM, 10.0)


def montage(df: pd.DataFrame, title: str, stem: str) -> list[dict]:
    images = {roi: load_rgb(roi) for roi in ["ROI_1", "ROI_2"]}
    masks = {roi: load_masks(roi) for roi in ["ROI_1", "ROI_2"]}
    n = min(8, len(df))
    chosen = df.sample(n=n, random_state=SEED) if n else df
    if chosen.empty:
        return []
    fig, axes = plt.subplots(2, len(chosen), figsize=(1.8 * len(chosen), 4.2))
    axes = np.atleast_2d(axes)
    records = []
    for i, (_, row) in enumerate(chosen.iterrows()):
        crop, outlined = crop_pair(images[row.roi_id], masks[row.roi_id], row, GALLERY_CROP_UM)
        axes[0, i].imshow(crop)
        axes[1, i].imshow(outlined)
        axes[0, i].set_title(
            f"{row.object_id}\nC{int(row.leiden_C)} A={row.area_um2:.1f}\ne={row.eccentricity:.2f}",
            fontsize=6,
        )
        axes[0, i].axis("off")
        axes[1, i].axis("off")
        records.append(
            {
                "category": stem,
                "object_id": row.object_id,
                "roi_id": row.roi_id,
                "leiden_C": int(row.leiden_C),
                "area_um2": float(row.area_um2),
                "eccentricity": float(row.eccentricity),
                "solidity": float(row.solidity),
            }
        )
    fig.suptitle(title)
    fig.tight_layout()
    save_fig(fig, FIG / "cluster3", stem)
    return records


def small_multiples(df: pd.DataFrame) -> None:
    clusters = sorted(int(v) for v in df.leiden_C.unique())
    fig, axes = plt.subplots(2, 4, figsize=(12.8, 6.6), sharex=True, sharey=True)
    xlim = (df.umap1_C.min() - 0.4, df.umap1_C.max() + 0.4)
    ylim = (df.umap2_C.min() - 0.4, df.umap2_C.max() + 0.4)
    for ax, cluster in zip(axes.ravel(), clusters):
        ax.scatter(df.umap1_C, df.umap2_C, c="0.85", s=3, linewidths=0)
        sub = df[df.leiden_C == cluster]
        ax.scatter(sub.umap1_C, sub.umap2_C, c=[cluster_rgb(cluster)], s=4, linewidths=0)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(f"Cluster {cluster}")
    axes.ravel()[-1].axis("off")
    fig.suptitle("Experiment C UMAP small multiples")
    fig.tight_layout()
    save_fig(fig, FIG / "umap", "umap_small_multiples")


def focused_umap(df: pd.DataFrame, clusters: list[int], stem: str, title: str) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    ax.scatter(df.umap1_C, df.umap2_C, c="0.88", s=3, linewidths=0)
    for cluster in clusters:
        sub = df[df.leiden_C == cluster]
        ax.scatter(sub.umap1_C, sub.umap2_C, c=[cluster_rgb(cluster)], s=6, linewidths=0, label=f"Cluster {cluster}", alpha=0.85)
        if len(sub) > 30:
            try:
                from scipy.stats import gaussian_kde

                kde = gaussian_kde(np.vstack([sub.umap1_C, sub.umap2_C]))
                xmin, xmax = df.umap1_C.min(), df.umap1_C.max()
                ymin, ymax = df.umap2_C.min(), df.umap2_C.max()
                xx, yy = np.meshgrid(np.linspace(xmin, xmax, 80), np.linspace(ymin, ymax, 80))
                zz = kde(np.vstack([xx.ravel(), yy.ravel()])).reshape(xx.shape)
                ax.contour(xx, yy, zz, levels=3, colors=[cluster_rgb(cluster)], linewidths=0.7, alpha=0.7)
            except Exception:
                pass
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")
    ax.set_title(title)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    save_fig(fig, FIG / "umap", stem)


def main() -> None:
    clustered = load_clustered().reset_index(drop=True)
    params = experiment_c_parameters(clustered)
    pcs = params.pop("pcs")
    params.pop("pca")
    labels = clustered.leiden_C.to_numpy(dtype=int)
    umap = clustered[["umap1_C", "umap2_C"]].to_numpy(dtype=float)
    cluster_ids = sorted(int(v) for v in np.unique(labels))

    baseline_labels = clustered.leiden_C.to_numpy()
    baseline_umap = umap.copy()

    pca_neighbors = {k: directed_knn_indices(pcs, k=k) for k in (PRIMARY_K, *SENSITIVITY_K)}
    umap_neighbors = {k: directed_knn_indices(umap, k=k) for k in (PRIMARY_K, *SENSITIVITY_K)}

    pca_mix = per_nucleus_mixing(labels, pca_neighbors[PRIMARY_K], cluster_ids)
    umap_mix = per_nucleus_mixing(labels, umap_neighbors[PRIMARY_K], cluster_ids)
    pca_matrix = mixing_matrix(labels, pca_neighbors[PRIMARY_K], cluster_ids)
    umap_matrix = mixing_matrix(labels, umap_neighbors[PRIMARY_K], cluster_ids)
    diff_matrix = umap_matrix - pca_matrix
    pca_enrich = mixing_enrichment(pca_matrix, labels)
    umap_enrich = mixing_enrichment(umap_matrix, labels)

    jaccard, retained = neighborhood_jaccard(pca_neighbors[PRIMARY_K], umap_neighbors[PRIMARY_K])
    sil_pca, alt_pca = silhouette_samples_chunked(pcs, labels)
    sil_umap, alt_umap = silhouette_samples_chunked(umap, labels)

    per = pd.DataFrame(
        {
            "object_id": clustered.object_id,
            "roi_id": clustered.roi_id,
            "label": clustered.label,
            "leiden_C": labels,
            "pca_neighborhood_purity": pca_mix.own_neighbor_fraction,
            "umap_neighborhood_purity": umap_mix.own_neighbor_fraction,
            "pca_neighborhood_entropy": pca_mix.neighborhood_entropy,
            "umap_neighborhood_entropy": umap_mix.neighborhood_entropy,
            "pca_neighbor_fraction_c0": pca_mix.neighbor_fraction_c0,
            "pca_neighbor_fraction_c1": pca_mix.neighbor_fraction_c1,
            "pca_neighbor_fraction_c3": pca_mix.neighbor_fraction_c3,
            "umap_neighbor_fraction_c0": umap_mix.neighbor_fraction_c0,
            "umap_neighbor_fraction_c1": umap_mix.neighbor_fraction_c1,
            "umap_neighbor_fraction_c3": umap_mix.neighbor_fraction_c3,
            "neighborhood_jaccard": jaccard,
            "pca_neighbors_retained_in_umap": retained,
            "silhouette_pca": sil_pca,
            "silhouette_umap": sil_umap,
            "nearest_alternative_pca": alt_pca,
            "nearest_alternative_umap": alt_umap,
        }
    )
    per.to_csv(OUT / "separation_per_nucleus.csv", index=False)

    pca_matrix.to_csv(FIG / "tables" / "pca_neighborhood_mixing_k15.csv")
    umap_matrix.to_csv(FIG / "tables" / "umap_neighborhood_mixing_k15.csv")
    diff_matrix.to_csv(FIG / "tables" / "umap_minus_pca_mixing_k15.csv")
    pca_enrich.to_csv(FIG / "tables" / "pca_neighborhood_enrichment_k15.csv")
    umap_enrich.to_csv(FIG / "tables" / "umap_neighborhood_enrichment_k15.csv")
    cluster_mixing_summary(pca_mix, labels, "pca").to_csv(FIG / "tables" / "pca_mixing_summary_k15.csv", index=False)
    cluster_mixing_summary(umap_mix, labels, "umap").to_csv(FIG / "tables" / "umap_mixing_summary_k15.csv", index=False)

    sensitivity_rows = []
    for k in (PRIMARY_K, *SENSITIVITY_K):
        for space, neigh in (("pca", pca_neighbors[k]), ("umap", umap_neighbors[k])):
            matrix = mixing_matrix(labels, neigh, cluster_ids)
            matrix.to_csv(FIG / "tables" / f"{space}_neighborhood_mixing_k{k}.csv")
            own = per_nucleus_mixing(labels, neigh, cluster_ids).own_neighbor_fraction
            sensitivity_rows.append(
                {
                    "space": space,
                    "k": k,
                    "median_own_neighbor_fraction": float(np.median(own)),
                    "mean_own_neighbor_fraction": float(np.mean(own)),
                }
            )
    pd.DataFrame(sensitivity_rows).to_csv(FIG / "tables" / "mixing_sensitivity_k.csv", index=False)

    roi_rows = []
    for roi in ["ROI_1", "ROI_2"]:
        mask = clustered.roi_id.to_numpy() == roi
        matrix = mixing_matrix(labels, pca_neighbors[PRIMARY_K], cluster_ids, source_mask=mask)
        matrix.to_csv(FIG / "tables" / f"pca_neighborhood_mixing_k15_{roi}.csv")
        roi_rows.append({"roi_id": roi, "n_source": int(mask.sum())})
    pd.DataFrame(roi_rows).to_csv(FIG / "tables" / "roi_source_counts.csv", index=False)

    jac_summary = []
    for cluster, sub in per.groupby("leiden_C"):
        jac_summary.append(
            {
                "cluster": int(cluster),
                "n": int(len(sub)),
                "median_jaccard": float(sub.neighborhood_jaccard.median()),
                "iqr_jaccard": float(sub.neighborhood_jaccard.quantile(0.75) - sub.neighborhood_jaccard.quantile(0.25)),
                "median_retained": float(sub.pca_neighbors_retained_in_umap.median()),
            }
        )
    pd.DataFrame(jac_summary).to_csv(FIG / "tables" / "jaccard_by_cluster.csv", index=False)
    sil_pca_summary = silhouette_cluster_summary(labels, sil_pca, alt_pca)
    sil_umap_summary = silhouette_cluster_summary(labels, sil_umap, alt_umap)
    sil_pca_summary.to_csv(FIG / "tables" / "silhouette_pca_by_cluster.csv", index=False)
    sil_umap_summary.to_csv(FIG / "tables" / "silhouette_umap_by_cluster.csv", index=False)

    c3 = cluster3_neighbor_table(pca_mix, labels)
    c3["object_id"] = clustered.loc[labels == 3, "object_id"].to_numpy()
    c3 = classify_cluster3_neighborhoods(c3)
    c3.to_csv(FIG / "tables" / "cluster3_pca_neighborhoods.csv", index=False)
    category_counts = c3.neighborhood_category.value_counts().rename_axis("category").reset_index(name="n")
    category_counts.to_csv(FIG / "tables" / "cluster3_neighborhood_categories.csv", index=False)

    effects = pairwise_cluster_effects(clustered, FOCUS_FEATURES)
    effects.to_csv(FIG / "tables" / "cluster_013_cliffs_delta.csv", index=False)

    vmax = float(max(pca_matrix.to_numpy().max(), umap_matrix.to_numpy().max()))
    heatmap(pca_matrix, "PCA-space neighborhood mixing, k=15 (%)", "pca_mixing_heatmap", FIG / "mixing", vmin=0, vmax=vmax)
    heatmap(umap_matrix, "UMAP-space neighborhood mixing, k=15 (%)", "umap_mixing_heatmap", FIG / "mixing", vmin=0, vmax=vmax)
    heatmap(diff_matrix, "UMAP minus PCA neighborhood mixing (percentage points)", "mixing_difference_heatmap", FIG / "mixing", diverging=True)
    heatmap(pca_enrich, "PCA neighborhood enrichment relative to cluster abundance", "pca_enrichment_heatmap", FIG / "mixing")

    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    ax.hist(jaccard, bins=30, color="#4c78a8", edgecolor="white")
    ax.set_xlabel("Neighborhood Jaccard similarity")
    ax.set_ylabel("Number of nuclei")
    ax.set_title("PCA versus UMAP 15-neighbor Jaccard")
    fig.tight_layout()
    save_fig(fig, FIG / "jaccard", "jaccard_histogram")

    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    data = [per.loc[per.leiden_C == c, "neighborhood_jaccard"] for c in cluster_ids]
    ax.boxplot(data, tick_labels=[str(c) for c in cluster_ids], showfliers=False)
    ax.set_xlabel("Leiden cluster")
    ax.set_ylabel("Neighborhood Jaccard similarity")
    ax.set_title("Neighborhood preservation by cluster")
    fig.tight_layout()
    save_fig(fig, FIG / "jaccard", "jaccard_by_cluster")

    umap_scatter(per.assign(umap1_C=clustered.umap1_C, umap2_C=clustered.umap2_C), jaccard, "UMAP colored by neighborhood Jaccard", "umap_neighborhood_jaccard", vmin=0, vmax=1)
    spatial_maps(per.assign(centroid_x=clustered.centroid_x, centroid_y=clustered.centroid_y), "neighborhood_jaccard", "Tissue maps of neighborhood Jaccard", "spatial_neighborhood_jaccard", vmin=0, vmax=1)

    fig, ax = plt.subplots(figsize=(7.2, 8.4))
    y = 0
    yticks = []
    yticklabels = []
    for cluster in cluster_ids:
        values = np.sort(sil_pca[labels == cluster])
        ax.fill_betweenx(np.arange(y, y + len(values)), 0, values, color=cluster_rgb(cluster), alpha=0.85)
        yticks.append(y + len(values) / 2)
        yticklabels.append(str(cluster))
        y += len(values) + 40
    ax.axvline(0, color="black", lw=0.8)
    ax.set_yticks(yticks)
    ax.set_yticklabels(yticklabels)
    ax.set_xlabel("PCA silhouette coefficient")
    ax.set_ylabel("Cluster")
    ax.set_title("PCA silhouette plot, Experiment C")
    fig.tight_layout()
    save_fig(fig, FIG / "silhouette", "silhouette_pca_plot")

    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    ax.boxplot([sil_pca[labels == c] for c in cluster_ids], tick_labels=[str(c) for c in cluster_ids], showfliers=False)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xlabel("Leiden cluster")
    ax.set_ylabel("PCA silhouette coefficient")
    ax.set_title("Per-cluster PCA silhouette distributions")
    fig.tight_layout()
    save_fig(fig, FIG / "silhouette", "silhouette_pca_by_cluster")

    work = clustered.merge(per, on=["object_id", "roi_id", "label", "leiden_C"])
    sub = work[work.leiden_C == 3]
    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    sc = ax.scatter(sub.pca_neighbor_fraction_c0, sub.pca_neighbor_fraction_c1, c=sub.pca_neighbor_fraction_c3, cmap="viridis", s=10, vmin=0, vmax=1)
    ax.set_xlabel("Fraction of PCA neighbors in Cluster 0")
    ax.set_ylabel("Fraction of PCA neighbors in Cluster 1")
    ax.set_title("Cluster 3 PCA neighborhood composition")
    fig.colorbar(sc, ax=ax, label="Fraction of PCA neighbors in Cluster 3")
    fig.tight_layout()
    save_fig(fig, FIG / "cluster3", "cluster3_pca_neighbor_scatter")

    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    sc = ax.scatter(sub.umap_neighbor_fraction_c0, sub.umap_neighbor_fraction_c1, c=sub.umap_neighbor_fraction_c3, cmap="viridis", s=10, vmin=0, vmax=1)
    ax.set_xlabel("Fraction of UMAP neighbors in Cluster 0")
    ax.set_ylabel("Fraction of UMAP neighbors in Cluster 1")
    ax.set_title("Cluster 3 UMAP neighborhood composition")
    fig.colorbar(sc, ax=ax, label="Fraction of UMAP neighbors in Cluster 3")
    fig.tight_layout()
    save_fig(fig, FIG / "cluster3", "cluster3_umap_neighbor_scatter")

    focus = work[work.leiden_C.isin(FOCUS_CLUSTERS)]
    fig, axes = plt.subplots(2, 5, figsize=(14.5, 6.2))
    for ax, feature in zip(axes.ravel(), FOCUS_FEATURES):
        data = [focus.loc[focus.leiden_C == c, feature].dropna() for c in FOCUS_CLUSTERS]
        ax.violinplot(data, showmedians=True)
        ax.set_xticks([1, 2, 3])
        ax.set_xticklabels(["0", "1", "3"])
        ax.set_title(display_name(feature), fontsize=8)
    fig.suptitle("Feature distributions for Clusters 0, 1, and 3")
    fig.tight_layout()
    save_fig(fig, FIG / "cluster3", "cluster_013_violins")

    fig, axes = plt.subplots(2, 5, figsize=(14.5, 6.2))
    for ax, feature in zip(axes.ravel(), FOCUS_FEATURES):
        data = [focus.loc[focus.leiden_C == c, feature].dropna() for c in FOCUS_CLUSTERS]
        ax.boxplot(data, tick_labels=["0", "1", "3"], showfliers=False)
        ax.set_title(display_name(feature), fontsize=8)
    fig.suptitle("Feature boxplots for Clusters 0, 1, and 3")
    fig.tight_layout()
    save_fig(fig, FIG / "cluster3", "cluster_013_boxplots")

    med = focus.groupby("leiden_C")[FOCUS_FEATURES].median()
    scaled = (med - clustered[FOCUS_FEATURES].median()) / clustered[FOCUS_FEATURES].std(ddof=0)
    fig, ax = plt.subplots(figsize=(9.2, 3.4))
    image = ax.imshow(scaled.to_numpy(), cmap="coolwarm", vmin=-2, vmax=2, aspect="auto")
    ax.set_yticks(range(len(scaled.index)))
    ax.set_yticklabels([f"Cluster {int(c)}" for c in scaled.index])
    ax.set_xticks(range(len(FOCUS_FEATURES)))
    ax.set_xticklabels([display_name(f) for f in FOCUS_FEATURES], rotation=45, ha="right", fontsize=8)
    for i in range(scaled.shape[0]):
        for j in range(scaled.shape[1]):
            ax.text(j, i, f"{med.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="Median z-score")
    ax.set_title("Clusters 0, 1, and 3 median heatmap")
    fig.tight_layout()
    save_fig(fig, FIG / "cluster3", "cluster_013_median_heatmap")

    montage_records = []
    core_defs = {
        0: work[(work.leiden_C == 0) & (work.pca_neighborhood_purity >= work.loc[work.leiden_C == 0, "pca_neighborhood_purity"].quantile(0.75))],
        1: work[(work.leiden_C == 1) & (work.pca_neighborhood_purity >= work.loc[work.leiden_C == 1, "pca_neighborhood_purity"].quantile(0.75))],
        3: work[work.object_id.isin(c3.loc[c3.neighborhood_category == "cluster3_core", "object_id"])],
    }
    montage_records += montage(core_defs[0], "Cluster 0 core: high PCA neighborhood purity", "cluster0_core_montage")
    montage_records += montage(core_defs[1], "Cluster 1 core: high PCA neighborhood purity", "cluster1_core_montage")
    montage_records += montage(core_defs[3], "Cluster 3 core: high own-cluster PCA neighbors", "cluster3_core_montage")
    montage_records += montage(
        work[work.object_id.isin(c3.loc[c3.neighborhood_category == "high_cluster0", "object_id"])],
        "Cluster 3 nuclei with relatively high Cluster 0 PCA neighbors",
        "cluster3_high_c0_montage",
    )
    montage_records += montage(
        work[work.object_id.isin(c3.loc[c3.neighborhood_category == "high_cluster1", "object_id"])],
        "Cluster 3 nuclei with relatively high Cluster 1 PCA neighbors",
        "cluster3_high_c1_montage",
    )
    pd.DataFrame(montage_records).to_csv(FIG / "tables" / "montage_object_ids.csv", index=False)

    small_multiples(clustered)
    focused_umap(clustered, [0, 1], "umap_clusters_0_1", "Clusters 0 and 1 on the saved UMAP")
    focused_umap(clustered, [0, 3], "umap_clusters_0_3", "Clusters 0 and 3 on the saved UMAP")
    focused_umap(clustered, [1, 3], "umap_clusters_1_3", "Clusters 1 and 3 on the saved UMAP")
    focused_umap(clustered, [0, 1, 3], "umap_clusters_0_1_3", "Clusters 0, 1, and 3 on the saved UMAP")
    colors = [cluster_rgb(int(v)) for v in labels]
    umap_scatter(clustered, colors, "Experiment C Leiden clusters", "umap_leiden_reference", categorical=True)

    # Confirm baseline arrays were not rewritten.
    reloaded = load_clustered()
    assert np.array_equal(reloaded.leiden_C.to_numpy(), baseline_labels)
    assert np.allclose(reloaded[["umap1_C", "umap2_C"]].to_numpy(), baseline_umap)

    summary = {
        "parameters": params,
        "distance_metric": DISTANCE_METRIC,
        "primary_k": PRIMARY_K,
        "sensitivity_k": list(SENSITIVITY_K),
        "same_run_jaccard_c0_c1": same_run_jaccard_is_zero(labels, 0, 1),
        "same_run_jaccard_c0_c3": same_run_jaccard_is_zero(labels, 0, 3),
        "same_run_jaccard_c1_c3": same_run_jaccard_is_zero(labels, 1, 3),
        "jaccard_example": jaccard_worked_example(),
        "median_neighborhood_jaccard": float(np.median(jaccard)),
        "mean_neighborhood_jaccard": float(np.mean(jaccard)),
        "median_pca_neighbors_retained": float(np.median(retained)),
        "mean_silhouette_pca": float(np.mean(sil_pca)),
        "median_silhouette_pca": float(np.median(sil_pca)),
        "pct_negative_silhouette_pca": 100.0 * float(np.mean(sil_pca < 0)),
        "existing_experiment_c_silhouette_pca": 0.08598879186508651,
        "cluster3_n": int((labels == 3).sum()),
        "cluster3_categories": category_counts.set_index("category")["n"].to_dict(),
        "cluster3_median_pca_neighbor_fraction_c0": float(sub.pca_neighbor_fraction_c0.median()),
        "cluster3_median_pca_neighbor_fraction_c1": float(sub.pca_neighbor_fraction_c1.median()),
        "cluster3_median_pca_neighbor_fraction_c3": float(sub.pca_neighbor_fraction_c3.median()),
        "cluster3_median_umap_neighbor_fraction_c0": float(sub.umap_neighbor_fraction_c0.median()),
        "cluster3_median_umap_neighbor_fraction_c1": float(sub.umap_neighbor_fraction_c1.median()),
        "cluster3_median_umap_neighbor_fraction_c3": float(sub.umap_neighbor_fraction_c3.median()),
        "pca_mixing_diagonal": {str(c): float(pca_matrix.loc[c, c]) for c in cluster_ids},
        "umap_mixing_diagonal": {str(c): float(umap_matrix.loc[c, c]) for c in cluster_ids},
        "baseline_leiden_unchanged": True,
        "baseline_umap_unchanged": True,
        "n_features_documented": FEATURE_SETS["C"],
    }
    (OUT / "separation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (FIG / "tables" / "separation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in summary if k != "parameters"}, indent=2))
    print("parameters", json.dumps(params, indent=2))


if __name__ == "__main__":
    main()
