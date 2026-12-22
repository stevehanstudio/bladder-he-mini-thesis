"""Cluster interpretation helpers that reuse the saved Leiden assignments."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from he_mini.clustering import FEATURE_SETS, LOG1P_FEATURES, prepare_matrix

HEATMAP_FEATURES = {
    "Morphology": [
        "area_um2",
        "equivalent_diameter_um",
        "perimeter_um",
        "circularity",
        "eccentricity",
        "aspect_ratio",
        "solidity",
        "extent",
    ],
    "Staining and intensity": [
        "hematoxylin_od_mean",
        "hematoxylin_od_std",
        "eosin_od_mean",
        "grayscale_mean",
        "grayscale_std",
    ],
    "Texture": [
        "haralick_contrast",
        "haralick_entropy",
        "haralick_correlation",
        "haralick_angular_second_moment",
        "haralick_inverse_difference_moment",
    ],
}

# Unique ordered feature list for interpretation displays.
INTERPRETATION_FEATURES = []
for group in HEATMAP_FEATURES.values():
    for name in group:
        if name not in INTERPRETATION_FEATURES:
            INTERPRETATION_FEATURES.append(name)


def available_features(df: pd.DataFrame, names: list[str] | None = None) -> list[str]:
    names = INTERPRETATION_FEATURES if names is None else names
    return [name for name in names if name in df.columns]


def transform_for_display(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    work = df[features].copy()
    for col in features:
        if col in LOG1P_FEATURES:
            work[col] = np.log1p(work[col].clip(lower=0))
    return work


def pooled_standardize(df: pd.DataFrame, features: list[str]) -> tuple[pd.DataFrame, StandardScaler]:
    work = transform_for_display(df, features)
    scaler = StandardScaler()
    scaled = pd.DataFrame(scaler.fit_transform(work.to_numpy(dtype=float)), columns=features, index=df.index)
    return scaled, scaler


def cluster_median_table(values: pd.DataFrame, labels: pd.Series) -> pd.DataFrame:
    rows = []
    for cluster, idx in labels.groupby(labels).groups.items():
        med = values.loc[idx].median()
        med.name = int(cluster)
        rows.append(med)
    return pd.DataFrame(rows).sort_index()


def composition_table(df: pd.DataFrame, experiment: str = "C") -> pd.DataFrame:
    column = f"leiden_{experiment}"
    n1 = int((df.roi_id == "ROI_1").sum())
    n2 = int((df.roi_id == "ROI_2").sum())
    rows = []
    for cluster, sub in df.groupby(column):
        roi1_n = int((sub.roi_id == "ROI_1").sum())
        roi2_n = int((sub.roi_id == "ROI_2").sum())
        p1 = 100.0 * roi1_n / n1 if n1 else np.nan
        p2 = 100.0 * roi2_n / n2 if n2 else np.nan
        ratio = (p1 / p2) if p2 else np.nan
        rows.append(
            {
                "cluster": int(cluster),
                "roi1_n": roi1_n,
                "roi1_pct": p1,
                "roi2_n": roi2_n,
                "roi2_pct": p2,
                "pct_point_diff_roi1_minus_roi2": p1 - p2,
                "proportion_ratio_roi1_over_roi2": ratio,
            }
        )
    return pd.DataFrame(rows).sort_values("cluster")


def upper_quartile_prevalence(df: pd.DataFrame, features: list[str], labels: pd.Series) -> pd.DataFrame:
    thresholds = df[features].quantile(0.75)
    rows = []
    for cluster, sub in df.groupby(labels):
        rec = {"cluster": int(cluster)}
        for feature in features:
            rec[feature] = 100.0 * float((sub[feature] > thresholds[feature]).mean())
        rows.append(rec)
    return pd.DataFrame(rows).set_index("cluster").sort_index()


def lower_quartile_prevalence(df: pd.DataFrame, features: list[str], labels: pd.Series) -> pd.DataFrame:
    thresholds = df[features].quantile(0.25)
    rows = []
    for cluster, sub in df.groupby(labels):
        rec = {"cluster": int(cluster)}
        for feature in features:
            rec[feature] = 100.0 * float((sub[feature] < thresholds[feature]).mean())
        rows.append(rec)
    return pd.DataFrame(rows).set_index("cluster").sort_index()


def clustering_feature_flags(experiment: str, features: list[str]) -> dict[str, bool]:
    used = set(FEATURE_SETS[experiment])
    return {name: name in used for name in features}


def pca_embedding_for_experiment(df: pd.DataFrame, experiment: str) -> tuple[np.ndarray, object, list[str], int]:
    from he_mini.clustering import run_pca

    features = FEATURE_SETS[experiment]
    scaled, _, _ = prepare_matrix(df, features)
    pca = run_pca(scaled)
    pcs = pca.transform(scaled)
    n_pcs = int(np.searchsorted(np.cumsum(pca.explained_variance_ratio_), 0.90) + 1)
    n_pcs = max(2, min(n_pcs, pcs.shape[1]))
    return pcs[:, :n_pcs], pca, features, n_pcs
