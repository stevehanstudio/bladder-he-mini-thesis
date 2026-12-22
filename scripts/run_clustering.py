#!/usr/bin/env python3
"""Run morphology, intensity, and texture clustering experiments."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import anndata as ad
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from he_mini.cache import utc_now, write_json
from he_mini.clustering import (
    FEATURE_SETS,
    cluster_stability,
    compare_labelings,
    eligible_mask,
    leiden_from_embedding,
    prepare_matrix,
    run_pca,
    safe_silhouette,
    umap_embedding,
)
from he_mini.visualization import overlay_boundaries

OUT = ROOT / "results" / "clustering"
FIG = ROOT / "figures" / "05_umap_leiden_clustering"
for sub in ["pca", "umap", "cluster_profiles", "cluster_montages", "spatial_maps", "experiment_comparisons", "previews"]:
    (FIG / sub).mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)

COLORS = plt.cm.tab20.colors


def cluster_color(label: int):
    return COLORS[int(label) % len(COLORS)]


def save_preview(fig, stem: str) -> None:
    fig.savefig(FIG / "previews" / f"{stem}.png", dpi=120, bbox_inches="tight")
    fig.savefig(FIG / stem.split("_")[0] / f"{stem}.png", dpi=300, bbox_inches="tight") if False else None
    plt.close(fig)


def main() -> None:
    features = pd.read_csv(ROOT / "results/features/v2_shared_quantization/all_features.csv")
    eligible = features.loc[eligible_mask(features)].copy().reset_index(drop=True)
    print("eligible", len(eligible), "of", len(features), flush=True)

    # AnnData with all original measurements
    numeric = eligible.select_dtypes(include=[np.number]).copy()
    adata = ad.AnnData(numeric)
    adata.obs_names = eligible["object_id"].astype(str).to_numpy()
    for col in ["roi_id", "label", "object_id", "touches_boundary", "haralick_valid", "haralick_low_support", "haralick_total_pairs"]:
        if col in eligible.columns:
            adata.obs[col] = eligible[col].to_numpy()
    adata.obsm["spatial"] = eligible[["centroid_x_um", "centroid_y_um"]].to_numpy()
    adata.obsm["spatial_slide"] = eligible[["slide_x", "slide_y"]].to_numpy()
    adata.uns["created_utc"] = utc_now()
    adata.uns["feature_version"] = "v2_shared_quantization"
    adata.write_h5ad(OUT / "nuclei_v2.h5ad")

    results = {"eligible": int(len(eligible)), "experiments": {}}
    embeddings = {}
    for exp, feats in FEATURE_SETS.items():
        print("experiment", exp, flush=True)
        scaled, scaler, _ = prepare_matrix(eligible, feats)
        pca = run_pca(scaled)
        pcs = pca.transform(scaled)
        n_pcs = int(np.searchsorted(np.cumsum(pca.explained_variance_ratio_), 0.90) + 1)
        n_pcs = max(2, min(n_pcs, pcs.shape[1]))
        used = pcs[:, :n_pcs]
        labels = leiden_from_embedding(used, n_neighbors=15, resolution=0.5, seed=42)
        umap_xy = umap_embedding(used, n_neighbors=15, seed=42)
        stability = cluster_stability(used, seeds=(42, 7, 99))
        sil = safe_silhouette(used, labels)
        eligible[f"leiden_{exp}"] = labels
        eligible[f"umap1_{exp}"] = umap_xy[:, 0]
        eligible[f"umap2_{exp}"] = umap_xy[:, 1]
        embeddings[exp] = {"pcs": used, "umap": umap_xy, "labels": labels, "n_pcs": n_pcs, "pca": pca, "features": feats}
        results["experiments"][exp] = {
            "features": feats,
            "n_features": len(feats),
            "n_pcs": n_pcs,
            "explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
            "n_clusters": int(len(np.unique(labels))),
            "cluster_sizes": pd.Series(labels).value_counts().sort_index().to_dict(),
            "stability_mean_ari": stability["mean_ari"],
            "silhouette_pca": sil,
        }
        # PCA / UMAP figures
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.plot(np.arange(1, len(pca.explained_variance_ratio_) + 1), np.cumsum(pca.explained_variance_ratio_), marker="o")
        ax.set_xlabel("Principal components")
        ax.set_ylabel("Cumulative explained variance")
        ax.set_title(f"Experiment {exp}")
        fig.tight_layout()
        fig.savefig(FIG / "pca" / f"experiment_{exp}_cumulative_variance.png", dpi=300)
        fig.savefig(FIG / "previews" / f"experiment_{exp}_cumulative_variance.png", dpi=120)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        for lab in np.unique(labels):
            hit = labels == lab
            ax.scatter(umap_xy[hit, 0], umap_xy[hit, 1], s=3, alpha=0.5, color=cluster_color(lab), label=str(lab))
        ax.set_title(f"Experiment {exp} UMAP by Leiden")
        ax.set_xlabel("UMAP 1")
        ax.set_ylabel("UMAP 2")
        ax.legend(markerscale=3, fontsize=7, ncol=2)
        fig.tight_layout()
        fig.savefig(FIG / "umap" / f"experiment_{exp}_umap_leiden.png", dpi=300)
        fig.savefig(FIG / "previews" / f"experiment_{exp}_umap_leiden.png", dpi=120)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        for roi, color in [("ROI_1", "#1f77b4"), ("ROI_2", "#d62728")]:
            hit = eligible.roi_id == roi
            ax.scatter(umap_xy[hit, 0], umap_xy[hit, 1], s=3, alpha=0.4, color=color, label=roi)
        ax.set_title(f"Experiment {exp} UMAP by ROI")
        ax.legend()
        fig.tight_layout()
        fig.savefig(FIG / "umap" / f"experiment_{exp}_umap_roi.png", dpi=300)
        plt.close(fig)

    # comparisons
    results["comparisons"] = {
        "A_vs_B": compare_labelings(eligible.leiden_A, eligible.leiden_B),
        "B_vs_C": compare_labelings(eligible.leiden_B, eligible.leiden_C),
        "A_vs_C": compare_labelings(eligible.leiden_A, eligible.leiden_C),
    }

    # limited sensitivity on C
    sens = []
    used = embeddings["C"]["pcs"]
    for n_neighbors in [10, 15, 30]:
        for resolution in [0.2, 0.5, 1.0]:
            labels = leiden_from_embedding(used, n_neighbors=n_neighbors, resolution=resolution, seed=42)
            sens.append({
                "n_neighbors": n_neighbors,
                "resolution": resolution,
                "n_clusters": int(len(np.unique(labels))),
                "ari_vs_baseline": compare_labelings(labels, eligible.leiden_C)["ari"],
            })
    results["sensitivity_C"] = sens

    # cluster summaries for C
    rows = []
    for lab, sub in eligible.groupby("leiden_C"):
        rows.append({
            "cluster": int(lab),
            "n": int(len(sub)),
            "pct": 100.0 * len(sub) / len(eligible),
            "roi1_n": int((sub.roi_id == "ROI_1").sum()),
            "roi2_n": int((sub.roi_id == "ROI_2").sum()),
            "median_area_um2": float(sub.area_um2.median()),
            "median_diameter_um": float(sub.equivalent_diameter_um.median()),
            "median_aspect_ratio": float(sub.aspect_ratio.median()),
            "median_eccentricity": float(sub.eccentricity.median()),
            "median_circularity": float(sub.circularity.median()),
            "median_hematoxylin_od": float(sub.hematoxylin_od_mean.median()),
            "median_haralick_entropy": float(sub.haralick_entropy.median()),
            "median_haralick_contrast": float(sub.haralick_contrast.median()),
        })
    summary = pd.DataFrame(rows).sort_values("cluster")
    summary.to_csv(OUT / "cluster_summary_C.csv", index=False)
    eligible.to_csv(OUT / "eligible_with_clusters.csv", index=False)
    eligible.to_parquet(OUT / "eligible_with_clusters.parquet", index=False)

    # montages and spatial maps for experiment C
    images = {roi: np.array(Image.open(ROOT / "rois/native_40x" / f"{roi}_40x.png").convert("RGB")) for roi in ["ROI_1", "ROI_2"]}
    masks = {roi: np.load(ROOT / "results/segmentation" / f"{roi}_filtered_masks.npy") for roi in ["ROI_1", "ROI_2"]}
    rng = np.random.default_rng(42)
    overview_axes_needed = []
    for lab, sub in eligible.groupby("leiden_C"):
        # medoid-like: closest to median feature vector of set C
        feats = FEATURE_SETS["C"]
        mat = sub[feats].to_numpy(dtype=float)
        center = np.median(mat, axis=0)
        dist = np.linalg.norm(mat - center, axis=1)
        medoid_idx = np.argsort(dist)[:8]
        rand_idx = rng.choice(len(sub), size=min(8, len(sub)), replace=False)
        chosen = pd.concat([sub.iloc[medoid_idx], sub.iloc[rand_idx]]).drop_duplicates("object_id").head(16)
        fig, axes = plt.subplots(2, 8, figsize=(14, 3.8))
        for ax, (_, row) in zip(axes.ravel(), chosen.iterrows()):
            rgb = images[row.roi_id]
            mask = masks[row.roi_id]
            cy, cx = int(row.centroid_y), int(row.centroid_x)
            y0, x0 = max(0, cy - 28), max(0, cx - 28)
            crop = rgb[y0:y0+56, x0:x0+56]
            local = mask[y0:y0+56, x0:x0+56] == int(row.label)
            ax.imshow(overlay_boundaries(crop, local))
            ax.set_title(f"{row.roi_id}\n{int(row.label)}", fontsize=7)
            ax.axis("off")
        for ax in axes.ravel()[len(chosen):]:
            ax.axis("off")
        fig.suptitle(f"Cluster {int(lab)}")
        fig.tight_layout()
        fig.savefig(FIG / "cluster_montages" / f"cluster_{int(lab)}_montage.png", dpi=200)
        fig.savefig(FIG / "previews" / f"cluster_{int(lab)}_montage.png", dpi=110)
        plt.close(fig)

    for roi in ["ROI_1", "ROI_2"]:
        rgb = images[roi]
        sub = eligible[eligible.roi_id == roi]
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.imshow(rgb[::4, ::4])
        for lab, part in sub.groupby("leiden_C"):
            ax.scatter(part.centroid_x / 4, part.centroid_y / 4, s=2, color=cluster_color(lab), alpha=0.7, label=str(lab))
        ax.set_title(f"{roi} Leiden C centroids")
        ax.axis("off")
        fig.tight_layout()
        fig.savefig(FIG / "spatial_maps" / f"{roi}_leiden_C_centroids.png", dpi=200)
        fig.savefig(FIG / "previews" / f"{roi}_leiden_C_centroids.png", dpi=110)
        plt.close(fig)

        # native overlay of cluster-colored boundaries is large; save a downsampled preview and a native centroid map
        overlay = rgb.copy()
        # keep native RGB with colored centroids only for file size control of spatial maps
        Image.fromarray(rgb).save(FIG / "spatial_maps" / f"{roi}_HE_40x.png")

    # comparison UMAP panel
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for ax, exp in zip(axes, ["A", "B", "C"]):
        umap_xy = embeddings[exp]["umap"]
        labels = embeddings[exp]["labels"]
        for lab in np.unique(labels):
            hit = labels == lab
            ax.scatter(umap_xy[hit, 0], umap_xy[hit, 1], s=2, alpha=0.45, color=cluster_color(lab))
        ax.set_title(f"Experiment {exp}")
        ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(FIG / "experiment_comparisons" / "umap_ABC.png", dpi=300)
    fig.savefig(FIG / "previews" / "umap_ABC.png", dpi=120)
    plt.close(fig)

    write_json(OUT / "clustering_results.json", results)
    print(json.dumps({k: results["experiments"][k]["n_clusters"] for k in results["experiments"]}))
    print("comparisons", results["comparisons"])


if __name__ == "__main__":
    main()
