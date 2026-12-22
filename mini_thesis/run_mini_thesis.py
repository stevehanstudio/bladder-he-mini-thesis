#!/usr/bin/env python3
"""Bladder H&E mini-thesis pipeline: Cellpose, Haralick features, RF, spatial scores."""

from __future__ import annotations

import json
from pathlib import Path

import mahotas as mt
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from cellpose import models
from PIL import Image
from scipy.spatial import cKDTree
from skimage.color import rgb2gray
from skimage.measure import regionprops, regionprops_table
from skimage.morphology import binary_dilation, disk
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
ROI_DIR = ROOT / "rois"
FIG_DIR = ROOT / "figures"
RES_DIR = ROOT / "results"
FIG_DIR.mkdir(exist_ok=True)
RES_DIR.mkdir(exist_ok=True)

MPP_UM = 0.526024
CELLPOSE_DIAMETER = 25
MIN_AREA = 25
NEST_DILATION_UM = 15.0
NEST_SEED_MIN_AREA = 80
INTERACTION_RADIUS_UM = 20.0
RF_TREES = 100
RANDOM_STATE = 42


def load_rgb(path: Path) -> np.ndarray:
    return np.array(Image.open(path).convert("RGB"))


def tissue_mask(img: np.ndarray) -> np.ndarray:
    return img.mean(axis=2) < 230


def segment(img: np.ndarray, model: models.CellposeModel) -> np.ndarray:
    masks = model.eval(img, diameter=CELLPOSE_DIAMETER, channel_axis=-1)[0]
    return masks.astype(np.int32)


def extract_features(img: np.ndarray, masks: np.ndarray) -> pd.DataFrame:
    gray = (rgb2gray(img) * 255).astype(np.uint8)
    props = regionprops_table(
        masks,
        intensity_image=gray,
        properties=["label", "area", "mean_intensity", "eccentricity", "centroid"],
    )
    df = pd.DataFrame(props)
    tex_rows = []
    keep = []
    tissue = tissue_mask(img)
    for region in regionprops(masks, intensity_image=gray):
        y, x = region.centroid
        yi, xi = int(round(y)), int(round(x))
        if not (0 <= yi < img.shape[0] and 0 <= xi < img.shape[1]):
            continue
        if not tissue[yi, xi]:
            continue
        if region.area < MIN_AREA:
            continue
        patch = region.intensity_image.astype(np.uint8)
        try:
            tex = mt.features.haralick(patch, ignore_zeros=True).mean(axis=0)
        except Exception:
            tex = np.zeros(13)
        tex_rows.append(tex)
        keep.append(region.label)
    feat = df[df["label"].isin(keep)].copy().reset_index(drop=True)
    tex_df = pd.DataFrame(tex_rows, columns=[f"Haralick_{i}" for i in range(13)])
    if len(feat) != len(tex_df):
        raise RuntimeError(f"Feature alignment failed: {len(feat)} vs {len(tex_df)}")
    return pd.concat([feat, tex_df], axis=1)


def save_overlay(img: np.ndarray, masks: np.ndarray, path: Path, title: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    axes[0].imshow(img)
    axes[0].set_title("Original H&E")
    axes[0].axis("off")
    axes[1].imshow(img)
    axes[1].imshow(np.ma.masked_where(masks == 0, masks), cmap="nipy_spectral", alpha=0.45)
    axes[1].set_title(title)
    axes[1].axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def save_eda(df: pd.DataFrame, path: Path, area_thresh: float | None, intensity_thresh: float | None) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    axes[0].hist(df["area"], bins=50, color="skyblue", edgecolor="black")
    axes[0].set_title("Nuclear area")
    axes[0].set_xlabel("Area (pixels)")
    axes[0].set_ylabel("Nuclei")
    axes[1].hist(df["mean_intensity"], bins=50, color="lightgreen", edgecolor="black")
    axes[1].set_title("Mean nuclear intensity")
    axes[1].set_xlabel("Mean intensity (0-255)")
    axes[1].set_ylabel("Nuclei")
    axes[2].scatter(df["area"], df["mean_intensity"], alpha=0.35, s=8, color="purple")
    axes[2].set_title("Area vs intensity")
    axes[2].set_xlabel("Area (pixels)")
    axes[2].set_ylabel("Mean intensity")
    if area_thresh is not None:
        axes[0].axvline(area_thresh, color="red", linestyle="--", label=f"Area {area_thresh:.0f}")
        axes[2].axvline(area_thresh, color="red", linestyle="--")
        axes[0].legend()
    if intensity_thresh is not None:
        axes[1].axvline(intensity_thresh, color="red", linestyle="--", label=f"Intensity {intensity_thresh:.0f}")
        axes[2].axhline(intensity_thresh, color="red", linestyle="--")
        axes[1].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def choose_label_thresholds(df: pd.DataFrame) -> tuple[float, float]:
    """Pick bladder-specific TIL cutoffs from the training ROI histograms.

    Lymphocytes are the small, dark nuclear population. Thresholds are taken
    from the training distribution rather than the breast-workshop cutoffs.
    """
    area_thresh = float(np.percentile(df["area"], 40))
    dark = df.loc[df["area"] <= area_thresh, "mean_intensity"]
    intensity_thresh = float(np.percentile(dark, 70)) if len(dark) else float(np.percentile(df["mean_intensity"], 35))
    return area_thresh, intensity_thresh


def simulated_labels(df: pd.DataFrame, area_thresh: float, intensity_thresh: float) -> np.ndarray:
    return np.where((df["area"] < area_thresh) & (df["mean_intensity"] < intensity_thresh), 1, 0)


def feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    cols = ["area", "mean_intensity", "eccentricity"] + [f"Haralick_{i}" for i in range(13)]
    return df[cols]


def classify_overlay(img: np.ndarray, df: pd.DataFrame, path: Path, title: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    axes[0].imshow(img)
    axes[0].set_title("Original H&E")
    axes[0].axis("off")
    tumor = df[df["Predicted_Class"] == 0]
    til = df[df["Predicted_Class"] == 1]
    axes[1].imshow(img)
    axes[1].scatter(
        tumor["centroid-1"], tumor["centroid-0"], s=5, c="red",
        label=f"Tumor-class ({len(tumor)})", alpha=0.75,
    )
    axes[1].scatter(
        til["centroid-1"], til["centroid-0"], s=5, c="blue",
        label=f"TIL ({len(til)})", alpha=0.75,
    )
    axes[1].set_title(title)
    axes[1].axis("off")
    axes[1].legend(loc="lower right", markerscale=2, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def importance_plot(clf: RandomForestClassifier, columns: list[str], path: Path) -> pd.Series:
    imp = pd.Series(clf.feature_importances_, index=columns).sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(8, 5))
    imp.head(10).iloc[::-1].plot(kind="barh", ax=ax, color="steelblue")
    ax.set_xlabel("Random forest importance")
    ax.set_title("Top predictive features")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return imp


def spatial_analysis(img: np.ndarray, df: pd.DataFrame) -> dict:
    nest_px = max(1, int(round(NEST_DILATION_UM / MPP_UM)))
    interact_px = INTERACTION_RADIUS_UM / MPP_UM
    tumor = df[df["Predicted_Class"] == 0]
    til = df[df["Predicted_Class"] == 1]
    # Binary labels force stromal nuclei into the tumor class. Nest seeds are
    # therefore restricted to larger predicted-tumor nuclei, which are more
    # epithelial-like on this 20x export.
    nest_seeds = tumor[tumor["area"] >= NEST_SEED_MIN_AREA]
    result = {
        "nest_dilation_um": NEST_DILATION_UM,
        "nest_dilation_px": nest_px,
        "nest_seed_min_area_px": NEST_SEED_MIN_AREA,
        "n_nest_seeds": int(len(nest_seeds)),
        "interaction_radius_um": INTERACTION_RADIUS_UM,
        "interaction_radius_px": interact_px,
        "n_tumor": int(len(tumor)),
        "n_til": int(len(til)),
    }
    if len(nest_seeds) == 0 or len(til) == 0:
        result["status"] = "Need nest seeds and TIL predictions for spatial analysis."
        return result

    tumor_mask = np.zeros(img.shape[:2], dtype=bool)
    ys = nest_seeds["centroid-0"].round().astype(int).clip(0, img.shape[0] - 1)
    xs = nest_seeds["centroid-1"].round().astype(int).clip(0, img.shape[1] - 1)
    tumor_mask[ys, xs] = True
    nest_mask = binary_dilation(tumor_mask, disk(nest_px))

    til = til.copy()
    tumor = tumor.copy()
    til_y = til["centroid-0"].round().astype(int).clip(0, img.shape[0] - 1)
    til_x = til["centroid-1"].round().astype(int).clip(0, img.shape[1] - 1)
    til["Intratumoral"] = nest_mask[til_y, til_x]
    intra = int(til["Intratumoral"].sum())
    stromal = int(len(til) - intra)

    til_coords = til[["centroid-0", "centroid-1"]].to_numpy()
    tumor_coords = tumor[["centroid-0", "centroid-1"]].to_numpy()
    dists, _ = cKDTree(til_coords).query(tumor_coords)
    tumor["Nearest_TIL_Distance_px"] = dists
    tumor["Nearest_TIL_Distance_um"] = dists * MPP_UM
    tumor["Interacting"] = tumor["Nearest_TIL_Distance_px"] <= interact_px
    engaged = int(tumor["Interacting"].sum())
    isolated = int(len(tumor) - engaged)

    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    axes[0].imshow(img)
    axes[0].scatter(
        til.loc[til["Intratumoral"], "centroid-1"],
        til.loc[til["Intratumoral"], "centroid-0"],
        s=8, c="gold", label=f"Intratumoral TIL ({intra})",
    )
    axes[0].scatter(
        til.loc[~til["Intratumoral"], "centroid-1"],
        til.loc[~til["Intratumoral"], "centroid-0"],
        s=8, c="blue", label=f"Stromal TIL ({stromal})",
    )
    axes[0].set_title("TIL spatial class")
    axes[0].axis("off")
    axes[0].legend(loc="lower right", markerscale=2)

    axes[1].imshow(img)
    axes[1].scatter(
        tumor.loc[tumor["Interacting"], "centroid-1"],
        tumor.loc[tumor["Interacting"], "centroid-0"],
        s=8, c="magenta", label=f"Immune-engaged tumor ({engaged})",
    )
    axes[1].scatter(
        tumor.loc[~tumor["Interacting"], "centroid-1"],
        tumor.loc[~tumor["Interacting"], "centroid-0"],
        s=8, c="red", label=f"Isolated tumor ({isolated})",
    )
    axes[1].set_title(f"Tumor proximity to nearest TIL ({INTERACTION_RADIUS_UM:.0f} um)")
    axes[1].axis("off")
    axes[1].legend(loc="lower right", markerscale=2)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_spatial_roi2.png", dpi=140)
    plt.close(fig)

    result.update(
        {
            "status": "ok",
            "intratumoral_tils": intra,
            "stromal_tils": stromal,
            "immune_engaged_tumor": engaged,
            "isolated_tumor": isolated,
            "median_nearest_til_um": float(np.median(tumor["Nearest_TIL_Distance_um"])),
        }
    )
    til.to_csv(RES_DIR / "roi2_til_spatial.csv", index=False)
    tumor.to_csv(RES_DIR / "roi2_tumor_spatial.csv", index=False)
    return result


def process_roi(name: str, model: models.CellposeModel) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    img = load_rgb(ROI_DIR / f"{name}.png")
    print(f"{name}: segmenting {img.shape} ...", flush=True)
    masks = segment(img, model)
    print(f"{name}: Cellpose objects {int(masks.max())}", flush=True)
    save_overlay(img, masks, FIG_DIR / f"{name.lower()}_cellpose.png", f"Cellpose nuclei: {int(masks.max())}")
    df = extract_features(img, masks)
    print(f"{name}: nuclei after tissue/area filter {len(df)}", flush=True)
    df.to_csv(RES_DIR / f"{name.lower()}_features.csv", index=False)
    np.save(RES_DIR / f"{name.lower()}_masks.npy", masks)
    return img, masks, df


def main() -> None:
    meta = json.loads((ROOT / "roi_metadata.json").read_text())
    model = models.CellposeModel(gpu=False)

    img1, masks1, df1 = process_roi("ROI_1", model)
    img2, masks2, df2 = process_roi("ROI_2", model)

    area_thresh, intensity_thresh = choose_label_thresholds(df1)
    save_eda(df1, FIG_DIR / "fig_eda_roi1.png", area_thresh, intensity_thresh)
    save_eda(df2, FIG_DIR / "fig_eda_roi2.png", area_thresh, intensity_thresh)

    y1 = simulated_labels(df1, area_thresh, intensity_thresh)
    X1 = feature_matrix(df1)
    X_train, X_test, y_train, y_test = train_test_split(
        X1, y1, test_size=0.2, random_state=RANDOM_STATE, stratify=y1 if len(np.unique(y1)) > 1 else None
    )
    clf = RandomForestClassifier(n_estimators=RF_TREES, random_state=RANDOM_STATE)
    clf.fit(X_train, y_train)
    y_hat = clf.predict(X_test)
    acc = float(accuracy_score(y_test, y_hat))
    report = classification_report(y_test, y_hat, target_names=["Tumor", "TIL"], output_dict=True)
    cm = confusion_matrix(y_test, y_hat).tolist()

    df1 = df1.copy()
    df1["Simulated_Label"] = y1
    df1["Predicted_Class"] = clf.predict(X1)
    df2 = df2.copy()
    df2["Predicted_Class"] = clf.predict(feature_matrix(df2))
    df1.to_csv(RES_DIR / "roi1_classified.csv", index=False)
    df2.to_csv(RES_DIR / "roi2_classified.csv", index=False)

    classify_overlay(img1, df1, FIG_DIR / "fig2_classified_roi1.png", "ROI 1 classification (training field)")
    classify_overlay(img2, df2, FIG_DIR / "fig2_classified_roi2.png", "ROI 2 classification (unseen field)")
    imp = importance_plot(clf, list(X1.columns), FIG_DIR / "fig3_feature_importance.png")

    spatial = spatial_analysis(img2, df2)

    def counts(df: pd.DataFrame) -> dict:
        n = len(df)
        n_til = int((df["Predicted_Class"] == 1).sum())
        n_tumor = n - n_til
        return {
            "n_nuclei": n,
            "n_tumor": n_tumor,
            "n_til": n_til,
            "pct_tumor": round(100.0 * n_tumor / n, 1) if n else 0.0,
            "pct_til": round(100.0 * n_til / n, 1) if n else 0.0,
        }

    summary = {
        "slide": meta["slide"],
        "export_magnification": meta["export_magnification"],
        "mpp_um": MPP_UM,
        "cellpose_diameter_px": CELLPOSE_DIAMETER,
        "min_area_px": MIN_AREA,
        "label_rule": {
            "area_thresh_px": area_thresh,
            "intensity_thresh": intensity_thresh,
            "rule": "TIL if area < area_thresh AND mean_intensity < intensity_thresh; otherwise tumor",
            "note": "Simulated labels from nuclear size and darkness, not pathologist cell labels.",
        },
        "roi1_simulated_label_counts": {
            "n_til": int(y1.sum()),
            "n_tumor": int(len(y1) - y1.sum()),
        },
        "rf": {
            "n_estimators": RF_TREES,
            "train_test_split": "80/20 stratified on ROI 1 simulated labels",
            "held_out_accuracy": acc,
            "confusion_matrix": cm,
            "classification_report": report,
            "top_features": [{"feature": k, "importance": float(v)} for k, v in imp.head(5).items()],
        },
        "roi1_predictions": counts(df1),
        "roi2_predictions": counts(df2),
        "spatial_roi2": spatial,
        "feature_summary_roi1": {
            "area_median": float(df1["area"].median()),
            "area_p25": float(df1["area"].quantile(0.25)),
            "area_p75": float(df1["area"].quantile(0.75)),
            "intensity_median": float(df1["mean_intensity"].median()),
        },
    }
    (RES_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
