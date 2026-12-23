#!/usr/bin/env python3
"""Generate static nuclear morphology atlas figures from the saved dataset."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Ellipse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from he_mini.display_names import display_name
from he_mini.morphology_atlas import (
    ATLAS_FEATURES,
    CROP_UM,
    MORPHOLOGY_FEATURES,
    PERCENTILES,
    SEED,
    STAIN_FEATURES,
    TEXTURE_FEATURES,
    demo_glcm_matrix,
    ellipse_reference,
    feature_dictionary,
    glcm_horizontal,
    load_atlas_table,
    load_roi_images,
    manual_haralick_from_probs,
    evaluation_exclusion_ids,
    match_pair,
    match_pairs,
    normalize_glcm,
    nucleus_views,
    pooled_display_limits,
    qc_candidate_table,
    reserved_overlap,
    sample_percentile_nuclei,
    synthetic_shape_table,
    synthetic_texture_images,
)
from he_mini.texture import haralick_for_mask, quantize_channel

FIG = ROOT / "figures" / "11_nuclear_morphology_atlas"
for folder in [
    "morphology",
    "staining",
    "texture",
    "relationships",
    "clusters",
    "segmentation_qc",
    "annotation_guide",
    "previews",
    "tables",
    "gallery",
]:
    (FIG / folder).mkdir(parents=True, exist_ok=True)


def save_fig(fig, folder: Path, stem: str) -> None:
    fig.savefig(folder / f"{stem}.png", dpi=220, bbox_inches="tight")
    fig.savefig(folder / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIG / "previews" / f"{stem}.png", dpi=110, bbox_inches="tight")
    plt.close(fig)


def folder_for(feature: str) -> Path:
    if feature in MORPHOLOGY_FEATURES:
        return FIG / "morphology"
    if feature in STAIN_FEATURES:
        return FIG / "staining"
    return FIG / "texture"


def sectioning_figure() -> None:
    fig, axes = plt.subplots(1, 4, figsize=(10.4, 2.8))
    specs = [
        ("Equatorial section", 2.2, 2.2),
        ("Off-center section", 1.7, 1.7),
        ("Oblique section", 2.2, 1.3),
        ("Near-tip section", 1.1, 1.1),
    ]
    for ax, (title, w, h) in zip(axes, specs):
        ax.add_patch(Ellipse((0, 0), w, h, fill=False, lw=2))
        ax.set_xlim(-1.6, 1.6)
        ax.set_ylim(-1.6, 1.6)
        ax.set_aspect("equal")
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    fig.suptitle("The same 3D nucleus can look different in a 2D section")
    fig.tight_layout()
    save_fig(fig, FIG / "morphology", "sectioning_planes")


def synthetic_figures() -> pd.DataFrame:
    table = synthetic_shape_table()
    fig, axes = plt.subplots(3, 3, figsize=(8.4, 8.0))
    for ax, row in zip(axes.ravel(), table.itertuples(index=False)):
        ax.imshow(row.mask, cmap="gray")
        ax.set_title(
            f"{row.shape}\nA={row.area:.0f} e={row.eccentricity:.2f}\nC={row.circularity:.2f} S={row.solidity:.2f}",
            fontsize=8,
        )
        ax.axis("off")
    fig.suptitle("Synthetic shapes measured with the same morphology functions")
    fig.tight_layout()
    save_fig(fig, FIG / "morphology", "synthetic_shapes")
    export = table.drop(columns=["mask"])
    export.to_csv(FIG / "tables" / "synthetic_shape_measurements.csv", index=False)

    ref = ellipse_reference()
    fig, axes = plt.subplots(1, len(ref), figsize=(10.5, 2.6))
    for ax, row in zip(axes, ref.itertuples(index=False)):
        width = 2.4
        height = width / row.aspect_ratio
        ax.add_patch(Ellipse((0, 0), width, height, fill=False, lw=2))
        ax.set_xlim(-1.6, 1.6)
        ax.set_ylim(-1.6, 1.6)
        ax.set_aspect("equal")
        ax.set_title(f"e={row.eccentricity:.2f}\nAR={row.aspect_ratio:.2f}", fontsize=8)
        ax.axis("off")
    fig.suptitle("Ideal ellipses: eccentricity becomes less intuitive near 1")
    fig.tight_layout()
    save_fig(fig, FIG / "morphology", "ellipse_eccentricity_chart")
    ref.to_csv(FIG / "tables" / "ellipse_reference.csv", index=False)
    return export


def histogram_figure(table: pd.DataFrame, feature: str) -> None:
    values = table.loc[table.eligible, feature].dropna()
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    ax.hist(values, bins=40, color="#4c78a8", edgecolor="white")
    for pct, color in zip(PERCENTILES, ["#9e9e9e", "#1f77b4", "#d62728", "#1f77b4", "#9e9e9e"]):
        ax.axvline(np.percentile(values, pct), color=color, lw=1.0, label=f"p{pct}")
    ax.set_xlabel(display_name(feature))
    ax.set_ylabel("Eligible nuclei")
    ax.set_title(display_name(feature))
    ax.legend(fontsize=7, ncol=5, frameon=False)
    fig.tight_layout()
    save_fig(fig, folder_for(feature), f"{feature}_histogram")


def montage_figure(table: pd.DataFrame, sample: pd.DataFrame, feature: str, overlay: bool, limits: dict) -> None:
    lookup = table.set_index("object_id")
    fig, axes = plt.subplots(len(PERCENTILES), 5, figsize=(11.5, 12.2))
    for r, pct in enumerate(PERCENTILES):
        rows = sample[sample.percentile == pct].sort_values("rank")
        for c in range(5):
            ax = axes[r, c]
            if c >= len(rows):
                ax.axis("off")
                continue
            rec = lookup.loc[rows.iloc[c].object_id].copy()
            rec["object_id"] = rows.iloc[c].object_id
            views = nucleus_views(rec, crop_um=CROP_UM, show_boundary=overlay, display_limits=limits)
            image = views["overlay"] if overlay else views["rgb"]
            ax.imshow(image)
            ax.set_title(f"{rec.object_id}\n{rec[feature]:.3g}", fontsize=6)
            ax.axis("off")
            if c == 0:
                ax.set_ylabel(f"p{pct}", fontsize=8)
    kind = "overlay" if overlay else "he"
    fig.suptitle(f"{display_name(feature)} percentile montage ({kind})")
    fig.tight_layout()
    save_fig(fig, folder_for(feature), f"{feature}_{kind}_montage")


def stain_overview(limits: dict) -> None:
    images = load_roi_images("ROI_1")
    y0, x0, size = 1600, 1600, 400
    rgb = images["rgb"][y0 : y0 + size, x0 : x0 + size]
    h = images["hematoxylin_od"][y0 : y0 + size, x0 : x0 + size]
    e = images["eosin_od"][y0 : y0 + size, x0 : x0 + size]
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.3))
    axes[0].imshow(rgb)
    axes[0].set_title("RGB H&E")
    axes[1].imshow(h, cmap="magma", vmin=limits["hematoxylin_od"][0], vmax=limits["hematoxylin_od"][1])
    axes[1].set_title("Hematoxylin OD")
    axes[2].imshow(e, cmap="magma", vmin=limits["eosin_od"][0], vmax=limits["eosin_od"][1])
    axes[2].set_title("Eosin OD")
    for ax in axes:
        ax.axis("off")
    fig.suptitle("ROI 1 stain separation with shared display limits")
    fig.tight_layout()
    save_fig(fig, FIG / "staining", "stain_separation_roi1")


def glcm_demo() -> dict:
    matrix = demo_glcm_matrix()
    counts = glcm_horizontal(matrix, n_levels=4, ignore_zeros=True)
    probs = normalize_glcm(counts[1:, 1:])
    manual = manual_haralick_from_probs(probs)
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.4))
    axes[0].imshow(matrix, cmap="gray", vmin=1, vmax=4)
    for i in range(4):
        for j in range(4):
            axes[0].text(j, i, str(matrix[i, j]), ha="center", va="center", color="cyan")
    axes[0].set_title("Demonstration matrix")
    im = axes[1].imshow(probs, cmap="viridis")
    axes[1].set_title("Normalized horizontal GLCM")
    fig.colorbar(im, ax=axes[1], fraction=0.046)
    fig.tight_layout()
    save_fig(fig, FIG / "texture", "glcm_walkthrough")
    payload = {"matrix": matrix.tolist(), "counts": counts.tolist(), "manual": manual}
    (FIG / "tables" / "glcm_walkthrough.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def synthetic_texture_figure() -> pd.DataFrame:
    images = synthetic_texture_images()
    rows = []
    fig, axes = plt.subplots(2, 5, figsize=(11.5, 4.8))
    for ax, (name, image) in zip(axes.ravel(), images.items()):
        mask = np.ones_like(image, dtype=np.int32)
        feats = haralick_for_mask(image, mask, 1, min_pairs=16)
        rec = {"name": name, **{k: feats[k] for k in TEXTURE_FEATURES}}
        rows.append(rec)
        ax.imshow(image, cmap="gray")
        ax.set_title(f"{name}\nC={feats['haralick_contrast']:.2f}\nE={feats['haralick_entropy']:.2f}", fontsize=7)
        ax.axis("off")
    fig.suptitle("Synthetic texture examples, not histopathology")
    fig.tight_layout()
    save_fig(fig, FIG / "texture", "synthetic_texture_examples")
    table = pd.DataFrame(rows)
    table.to_csv(FIG / "tables" / "synthetic_texture_measurements.csv", index=False)
    return table


def texture_qc_figures(table: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(5.8, 3.6))
    ax.hist(table.loc[table.eligible, "haralick_total_pairs"], bins=40, color="#4c78a8", edgecolor="white")
    ax.axvline(16, color="#d62728", label="min pairs = 16")
    ax.set_xlabel("Valid texture pixel pairs")
    ax.set_ylabel("Eligible nuclei")
    ax.set_title("Texture pair-count distribution")
    ax.legend(frameon=False)
    fig.tight_layout()
    save_fig(fig, FIG / "texture", "texture_pair_counts")

    images = load_roi_images("ROI_1")
    row = table[(table.roi_id == "ROI_1") & table.eligible].iloc[len(table) // 5]
    views = nucleus_views(row, crop_um=CROP_UM)
    h = views["hematoxylin"]
    fig, axes = plt.subplots(1, 4, figsize=(9.6, 2.6))
    for ax, levels in zip(axes, [8, 16, 32, 64]):
        q = quantize_channel(h, n_levels=levels, vmin=0.0, vmax=1.0)
        ax.imshow(q, cmap="gray")
        ax.set_title(f"{levels} levels")
        ax.axis("off")
    fig.suptitle(f"Quantization demonstration on {row.object_id}, not a baseline recalculation")
    fig.tight_layout()
    save_fig(fig, FIG / "texture", "quantization_demo")


def matched_figures(table: pd.DataFrame, limits: dict) -> pd.DataFrame:
    specs = [
        ("eccentricity", {"area_um2": 1.5, "hematoxylin_od_mean": 0.008}),
        ("hematoxylin_od_mean", {"area_um2": 1.5, "eccentricity": 0.08}),
        ("haralick_contrast", {"area_um2": 1.5, "hematoxylin_od_mean": 0.008}),
        ("haralick_entropy", {"area_um2": 1.5, "grayscale_mean": 0.04}),
        ("solidity", {"eccentricity": 0.08}),
        ("perimeter_um", {"area_um2": 1.2}),
        ("grayscale_std", {"grayscale_mean": 0.03}),
    ]
    lookup = table.set_index("object_id")
    rows = []
    for vary, controls in specs:
        result = match_pairs(table, vary, controls, n_pairs=4)
        if result["status"] != "ok":
            rows.append(
                {
                    "vary": vary,
                    "controls": controls,
                    "status": "no_valid_pair",
                    "pair_rank": 0,
                    "low_object_id": None,
                    "high_object_id": None,
                    "low_value": np.nan,
                    "high_value": np.nan,
                    "control_differences": {},
                    "matching_tolerances": controls,
                }
            )
            continue
        for rank, match in enumerate(result["pairs"], start=1):
            rec = {
                "vary": vary,
                "controls": controls,
                "status": "ok",
                "pair_rank": rank,
                "matching_tolerances": controls,
                "n_candidate_pairs": result["n_candidate_pairs"],
                **match,
            }
            rows.append(rec)
            if rank != 1:
                continue
            fig, axes = plt.subplots(2, 2, figsize=(6.2, 6.0))
            for col, object_id in enumerate([match["low_object_id"], match["high_object_id"]]):
                item = lookup.loc[object_id].copy()
                item["object_id"] = object_id
                views = nucleus_views(item, display_limits=limits)
                axes[0, col].imshow(views["rgb"])
                axes[1, col].imshow(views["overlay"])
                axes[0, col].set_title(f"{object_id}\n{vary}={item[vary]:.3g}", fontsize=8)
                axes[0, col].axis("off")
                axes[1, col].axis("off")
            diffs = ", ".join(f"|Δ{k}|={abs(v):.3g}" for k, v in match["control_differences"].items())
            fig.suptitle(f"Matched comparison: {display_name(vary)}\n{diffs}")
            fig.tight_layout()
            save_fig(fig, FIG / "relationships", f"matched_{vary}")
    out = pd.DataFrame(rows)
    out.to_csv(FIG / "tables" / "matched_pairs.csv", index=False)
    return out


def relationship_figures(table: pd.DataFrame) -> pd.DataFrame:
    features = [f for f in ATLAS_FEATURES if f in table.columns]
    eligible = table[table.eligible]
    corr = eligible[features].corr(method="spearman")
    corr.to_csv(FIG / "tables" / "spearman_correlation.csv")
    labels = [display_name(f) for f in features]
    for annotated, stem in [(False, "spearman_heatmap"), (True, "spearman_heatmap_annotated")]:
        fig, ax = plt.subplots(figsize=(11.5, 10.2))
        im = ax.imshow(corr.to_numpy(), cmap="coolwarm", vmin=-1, vmax=1)
        ax.set_xticks(range(len(labels)))
        ax.set_yticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=90, fontsize=6)
        ax.set_yticklabels(labels, fontsize=6)
        if annotated:
            for i in range(len(features)):
                for j in range(len(features)):
                    ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=4)
        fig.colorbar(im, ax=ax, fraction=0.046)
        ax.set_title("Spearman correlation of atlas features")
        fig.tight_layout()
        save_fig(fig, FIG / "relationships", stem)

    pairs = [
        ("area_um2", "equivalent_diameter_um"),
        ("eccentricity", "aspect_ratio"),
        ("eccentricity", "circularity"),
        ("area_um2", "perimeter_um"),
        ("area_um2", "hematoxylin_od_mean"),
        ("hematoxylin_od_mean", "haralick_contrast"),
        ("haralick_contrast", "haralick_entropy"),
        ("haralick_entropy", "haralick_angular_second_moment"),
        ("haralick_contrast", "haralick_inverse_difference_moment"),
    ]
    colors = {"ROI_1": "#1f77b4", "ROI_2": "#d62728"}
    for x, y in pairs:
        fig, ax = plt.subplots(figsize=(5.4, 4.4))
        for roi, sub in eligible.groupby("roi_id"):
            ax.scatter(sub[x], sub[y], s=4, alpha=0.25, c=colors[roi], label=roi, linewidths=0)
        ax.set_xlabel(display_name(x))
        ax.set_ylabel(display_name(y))
        ax.legend(frameon=False)
        ax.set_title(f"{display_name(x)} versus {display_name(y)}")
        fig.tight_layout()
        save_fig(fig, FIG / "relationships", f"scatter_{x}_vs_{y}")
    return corr


def cluster_figures(table: pd.DataFrame, limits: dict) -> pd.DataFrame:
    eligible = table[table.eligible].copy()
    rows = []
    fig, axes = plt.subplots(7, 6, figsize=(12.5, 14.5))
    for cluster in range(7):
        sub = eligible[eligible.leiden_C == cluster]
        core = sub
        if "pca_neighborhood_purity" in sub.columns:
            core = sub[sub.pca_neighborhood_purity >= sub.pca_neighborhood_purity.quantile(0.75)]
        typical = sub.sample(n=min(2, len(sub)), random_state=SEED)
        extremes = pd.concat([sub.nsmallest(1, "area_um2"), sub.nlargest(1, "eccentricity")])
        chosen = pd.concat([core.head(2), typical, extremes]).drop_duplicates("object_id").head(6)
        for col in range(6):
            ax = axes[cluster, col]
            if col >= len(chosen):
                ax.axis("off")
                continue
            rec = chosen.iloc[col]
            views = nucleus_views(rec, display_limits=limits)
            ax.imshow(views["overlay"])
            ax.set_title(f"{rec.object_id}\nC{int(rec.leiden_C)}", fontsize=6)
            ax.axis("off")
            rows.append({"cluster": cluster, "object_id": rec.object_id, "role": "cluster_gallery"})
        axes[cluster, 0].set_ylabel(f"C{cluster}", fontsize=8)
    fig.suptitle("Experiment C cluster galleries")
    fig.tight_layout()
    save_fig(fig, FIG / "clusters", "cluster_galleries")

    c1 = eligible[eligible.leiden_C == 1]
    picks = pd.concat(
        [
            c1.nsmallest(4, "eccentricity"),
            c1.iloc[(c1.eccentricity - c1.eccentricity.median()).abs().argsort()[:4]],
            c1.nlargest(4, "eccentricity"),
        ]
    ).drop_duplicates("object_id")
    fig, axes = plt.subplots(2, 6, figsize=(12.0, 4.4))
    for ax, rec in zip(axes.ravel(), picks.itertuples(index=False)):
        views = nucleus_views(pd.Series(rec._asdict()), display_limits=limits)
        ax.imshow(views["overlay"])
        ax.set_title(f"{rec.object_id}\ne={rec.eccentricity:.2f}", fontsize=6)
        ax.axis("off")
    fig.suptitle("Cluster 1 visual diversity from rounder to more elongated nuclei")
    fig.tight_layout()
    save_fig(fig, FIG / "clusters", "cluster1_shape_diversity")

    summary = []
    for cluster, sub in eligible.groupby("leiden_C"):
        rec = {
            "cluster": int(cluster),
            "n": int(len(sub)),
            "pct": 100.0 * len(sub) / len(eligible),
            "roi1_pct": 100.0 * float((sub.roi_id == "ROI_1").mean()),
            "median_area_um2": float(sub.area_um2.median()),
            "median_eccentricity": float(sub.eccentricity.median()),
            "median_hematoxylin_od_mean": float(sub.hematoxylin_od_mean.median()),
            "median_haralick_contrast": float(sub.haralick_contrast.median()),
        }
        if "pca_neighborhood_purity" in sub.columns:
            rec["median_pca_purity"] = float(sub.pca_neighborhood_purity.median())
        if "neighborhood_stability" in sub.columns:
            rec["median_stability"] = float(sub.neighborhood_stability.median())
        summary.append(rec)
    summary_table = pd.DataFrame(summary)
    summary_table.to_csv(FIG / "tables" / "cluster_atlas_summary.csv", index=False)
    pd.DataFrame(rows).to_csv(FIG / "tables" / "cluster_gallery_ids.csv", index=False)
    return summary_table


def qc_figures(table: pd.DataFrame, limits: dict) -> pd.DataFrame:
    candidates = qc_candidate_table(table)
    candidates.to_csv(FIG / "tables" / "segmentation_qc_candidates.csv", index=False)
    lookup = table.set_index("object_id")
    categories = list(candidates.category.unique())
    fig, axes = plt.subplots(len(categories), 4, figsize=(8.8, 2.2 * len(categories)))
    axes = np.atleast_2d(axes)
    for r, category in enumerate(categories):
        rows = candidates[candidates.category == category].head(4)
        for c in range(4):
            ax = axes[r, c]
            if c >= len(rows):
                ax.axis("off")
                continue
            rec = lookup.loc[rows.iloc[c].object_id].copy()
            rec["object_id"] = rows.iloc[c].object_id
            views = nucleus_views(rec, display_limits=limits)
            ax.imshow(views["overlay"])
            ax.set_title(f"{rec.object_id}\nunreviewed", fontsize=6)
            ax.axis("off")
        axes[r, 0].set_ylabel(category, fontsize=7)
    fig.suptitle("Automatically selected segmentation QC candidates, not expert-confirmed errors")
    fig.tight_layout()
    save_fig(fig, FIG / "segmentation_qc", "qc_candidate_gallery")
    return candidates


def annotation_guide_figures(table: pd.DataFrame, limits: dict) -> None:
    eligible = table[table.eligible]
    examples = {
        "small_nucleus": eligible.nsmallest(1, "area_um2").iloc[0],
        "large_nucleus": eligible.nlargest(1, "area_um2").iloc[0],
        "round_nucleus": eligible.nsmallest(1, "eccentricity").iloc[0],
        "elongated_nucleus": eligible.nlargest(1, "eccentricity").iloc[0],
        "dark_nucleus": eligible.nlargest(1, "hematoxylin_od_mean").iloc[0],
        "light_nucleus": eligible.nsmallest(1, "hematoxylin_od_mean").iloc[0],
        "textured_nucleus": eligible.nlargest(1, "haralick_entropy").iloc[0],
        "smooth_nucleus": eligible.nsmallest(1, "haralick_entropy").iloc[0],
    }
    fig, axes = plt.subplots(2, 4, figsize=(10.4, 5.4))
    rows = []
    for ax, (name, rec) in zip(axes.ravel(), examples.items()):
        views = nucleus_views(rec, display_limits=limits)
        ax.imshow(views["overlay"])
        ax.set_title(f"{name}\n{rec.object_id}", fontsize=7)
        ax.axis("off")
        rows.append({"example": name, "object_id": rec.object_id})
    fig.suptitle("Annotation reference examples from measured extremes")
    fig.tight_layout()
    save_fig(fig, FIG / "annotation_guide", "annotation_reference_examples")
    pd.DataFrame(rows).to_csv(FIG / "tables" / "annotation_guide_ids.csv", index=False)

    pdf_path = FIG / "annotation_guide" / "nuclear_morphology_reference.pdf"
    with PdfPages(pdf_path) as pdf:
        fig, ax = plt.subplots(figsize=(8.5, 11))
        ax.axis("off")
        text = (
            "Nuclear morphology reference\n\n"
            "These examples are descriptive. They are not cell-type labels.\n"
            "Look at size, shape, staining, texture, and segmentation quality separately.\n"
            "A large nucleus is not automatically malignant.\n"
            "A small dark round nucleus is not automatically a lymphocyte.\n"
        )
        ax.text(0.05, 0.95, text, va="top", fontsize=12)
        pdf.savefig(fig)
        plt.close(fig)
        img = plt.imread(FIG / "previews" / "annotation_reference_examples.png")
        fig, ax = plt.subplots(figsize=(8.5, 11))
        ax.imshow(img)
        ax.axis("off")
        pdf.savefig(fig)
        plt.close(fig)


def main() -> None:
    table = load_atlas_table()
    limits = pooled_display_limits()
    dictionary = feature_dictionary(table)
    dictionary.to_csv(FIG / "tables" / "feature_dictionary.csv", index=False)
    inventory = {
        "n_rois": 2,
        "image_shape": [4096, 4096],
        "mpp_um": 0.263012,
        "roi_width_um": 4096 * 0.263012,
        "n_segmented": int(len(table)),
        "n_eligible": int(table.eligible.sum()),
        "n_excluded": int((~table.eligible).sum()),
        "n_morphology_features": len(MORPHOLOGY_FEATURES),
        "n_staining_features": len(STAIN_FEATURES),
        "n_texture_features": len(TEXTURE_FEATURES),
        "crop_um": CROP_UM,
        "seed": SEED,
    }
    (FIG / "tables" / "dataset_inventory.json").write_text(json.dumps(inventory, indent=2), encoding="utf-8")

    sectioning_figure()
    synthetic_figures()
    stain_overview(limits)
    glcm_demo()
    synthetic_texture_figure()
    texture_qc_figures(table)

    sample_rows = []
    for feature in ATLAS_FEATURES:
        if feature not in table.columns:
            continue
        print("atlas", feature, flush=True)
        histogram_figure(table, feature)
        sample = sample_percentile_nuclei(table, feature)
        sample_rows.append(sample)
        montage_figure(table, sample, feature, overlay=False, limits=limits)
        montage_figure(table, sample, feature, overlay=True, limits=limits)
    samples = pd.concat(sample_rows, ignore_index=True)
    samples.to_csv(FIG / "tables" / "percentile_montage_ids.csv", index=False)

    matched_figures(table, limits)
    relationship_figures(table)
    cluster_figures(table, limits)
    qc_figures(table, limits)
    annotation_guide_figures(table, limits)
    original_overlap = FIG / "tables" / "atlas_reserved_overlap.json"
    preserved = FIG / "tables" / "atlas_reserved_overlap_original.json"
    if original_overlap.exists() and not preserved.exists():
        preserved.write_text(original_overlap.read_text(encoding="utf-8"), encoding="utf-8")
    overlap = reserved_overlap(set(samples.object_id))
    original_overlap.write_text(json.dumps(overlap, indent=2), encoding="utf-8")
    exclusion = sorted(evaluation_exclusion_ids())
    pd.DataFrame({"object_id": exclusion, "reason": "reserved_evaluation_block"}).to_csv(
        FIG / "tables" / "evaluation_exclusion_ids.csv", index=False
    )
    print("wrote atlas figures", FIG)
    print("montage nuclei", samples.object_id.nunique(), "rows", len(samples))
    print("reserved overlap", overlap["n_overlap"])


if __name__ == "__main__":
    main()
