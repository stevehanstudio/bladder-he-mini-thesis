"""Within-cluster descriptive statistics and cluster-1 shape helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd

from he_mini.display_names import RATIO_SCALE_FEATURES, display_name, grouped_features
from he_mini.stability import cliffs_delta

ECCENTRICITY_CATEGORIES = [
    (0.00, 0.40, "nearly_circular", "Nearly circular"),
    (0.40, 0.70, "mildly_elongated", "Mildly elongated"),
    (0.70, 0.85, "moderately_elongated", "Moderately elongated"),
    (0.85, 0.95, "highly_elongated", "Highly elongated"),
    (0.95, 1.01, "very_highly_elongated", "Very highly elongated"),
]

HETEROGENEITY_FEATURES = [
    "area_um2",
    "equivalent_diameter_um",
    "perimeter_um",
    "circularity",
    "eccentricity",
    "aspect_ratio",
    "solidity",
    "hematoxylin_od_mean",
    "eosin_od_mean",
    "grayscale_mean",
    "grayscale_std",
    "haralick_contrast",
    "haralick_entropy",
    "haralick_correlation",
    "haralick_angular_second_moment",
    "haralick_inverse_difference_moment",
    "haralick_sum_of_squares_variance",
    "haralick_sum_average",
    "haralick_sum_variance",
    "haralick_sum_entropy",
    "haralick_difference_variance",
    "haralick_difference_entropy",
    "haralick_imc1",
    "haralick_imc2",
]


def mad(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return np.nan
    return float(np.median(np.abs(values - np.median(values))))


def coefficient_of_variation(values: np.ndarray, feature: str) -> float:
    if feature not in RATIO_SCALE_FEATURES:
        return np.nan
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return np.nan
    mean = float(np.mean(values))
    if abs(mean) < 1e-8:
        return np.nan
    return float(np.std(values, ddof=1) / mean) if values.size > 1 else np.nan


def describe_feature(values: pd.Series, feature: str) -> dict:
    arr = values.to_numpy(dtype=float)
    finite = arr[np.isfinite(arr)]
    rec = {
        "feature": feature,
        "display_name": display_name(feature),
        "n_valid": int(finite.size),
        "mean": float(np.mean(finite)) if finite.size else np.nan,
        "std": float(np.std(finite, ddof=1)) if finite.size > 1 else np.nan,
        "min": float(np.min(finite)) if finite.size else np.nan,
        "p05": float(np.percentile(finite, 5)) if finite.size else np.nan,
        "p10": float(np.percentile(finite, 10)) if finite.size else np.nan,
        "p25": float(np.percentile(finite, 25)) if finite.size else np.nan,
        "median": float(np.median(finite)) if finite.size else np.nan,
        "p75": float(np.percentile(finite, 75)) if finite.size else np.nan,
        "p90": float(np.percentile(finite, 90)) if finite.size else np.nan,
        "p95": float(np.percentile(finite, 95)) if finite.size else np.nan,
        "max": float(np.max(finite)) if finite.size else np.nan,
        "iqr": float(np.percentile(finite, 75) - np.percentile(finite, 25)) if finite.size else np.nan,
        "mad": mad(finite),
        "cv": coefficient_of_variation(finite, feature),
    }
    return rec


def cluster_descriptive_table(df: pd.DataFrame, features: list[str], cluster_col: str = "leiden_C") -> pd.DataFrame:
    rows = []
    for cluster, sub in df.groupby(cluster_col):
        for feature in features:
            if feature not in sub.columns:
                continue
            rec = describe_feature(sub[feature], feature)
            rec["cluster"] = int(cluster)
            rec["n_cluster"] = int(len(sub))
            rows.append(rec)
    table = pd.DataFrame(rows)
    group_lookup = {}
    for group, names in grouped_features(features):
        for name in names:
            group_lookup[name] = group
    table["feature_group"] = table["feature"].map(group_lookup).fillna("Other")
    return table.sort_values(["cluster", "feature_group", "feature"]).reset_index(drop=True)


def variability_ratio_table(df: pd.DataFrame, features: list[str], cluster_col: str = "leiden_C") -> pd.DataFrame:
    rows = []
    pooled_iqr = {}
    for feature in features:
        values = df[feature].to_numpy(dtype=float)
        values = values[np.isfinite(values)]
        iqr = float(np.percentile(values, 75) - np.percentile(values, 25)) if values.size else np.nan
        pooled_iqr[feature] = iqr
    for cluster, sub in df.groupby(cluster_col):
        rec = {"cluster": int(cluster)}
        for feature in features:
            values = sub[feature].to_numpy(dtype=float)
            values = values[np.isfinite(values)]
            cluster_iqr = float(np.percentile(values, 75) - np.percentile(values, 25)) if values.size else np.nan
            denom = pooled_iqr[feature]
            if not np.isfinite(denom) or abs(denom) < 1e-12:
                rec[feature] = np.nan
            else:
                rec[feature] = cluster_iqr / denom
        rows.append(rec)
    return pd.DataFrame(rows).sort_values("cluster").set_index("cluster")


def assign_eccentricity_category(values: pd.Series) -> pd.Series:
    labels = pd.Series(index=values.index, dtype=object)
    for low, high, key, _ in ECCENTRICITY_CATEGORIES:
        labels[(values >= low) & (values < high)] = key
    return labels


def eccentricity_category_table(df: pd.DataFrame) -> pd.DataFrame:
    work = df.copy()
    work["ecc_category"] = assign_eccentricity_category(work["eccentricity"])
    n1 = int((work.roi_id == "ROI_1").sum())
    n2 = int((work.roi_id == "ROI_2").sum())
    rows = []
    for low, high, key, label in ECCENTRICITY_CATEGORIES:
        sub = work[work.ecc_category == key]
        rec = {
            "category": key,
            "label": label,
            "ecc_low": low,
            "ecc_high": high,
            "n": int(len(sub)),
            "pct_cluster": 100.0 * len(sub) / len(work) if len(work) else np.nan,
            "pct_ROI_1": 100.0 * int((sub.roi_id == "ROI_1").sum()) / n1 if n1 else np.nan,
            "pct_ROI_2": 100.0 * int((sub.roi_id == "ROI_2").sum()) / n2 if n2 else np.nan,
            "n_ROI_1": int((sub.roi_id == "ROI_1").sum()),
            "n_ROI_2": int((sub.roi_id == "ROI_2").sum()),
        }
        for feature in [
            "area_um2",
            "aspect_ratio",
            "circularity",
            "solidity",
            "hematoxylin_od_mean",
            "haralick_contrast",
            "haralick_entropy",
            "neighborhood_stability",
        ]:
            rec[f"median_{feature}"] = float(sub[feature].median()) if len(sub) and feature in sub.columns else np.nan
        rows.append(rec)
    return pd.DataFrame(rows)


def quartile_comparison(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    q25 = float(df.eccentricity.quantile(0.25))
    q75 = float(df.eccentricity.quantile(0.75))
    low = df[df.eccentricity <= q25]
    high = df[df.eccentricity >= q75]
    rows = []
    for feature in features:
        if feature not in df.columns:
            continue
        rows.append(
            {
                "feature": feature,
                "display_name": display_name(feature),
                "low_n": int(low[feature].notna().sum()),
                "high_n": int(high[feature].notna().sum()),
                "low_median": float(low[feature].median()),
                "high_median": float(high[feature].median()),
                "low_iqr": float(low[feature].quantile(0.75) - low[feature].quantile(0.25)),
                "high_iqr": float(high[feature].quantile(0.75) - high[feature].quantile(0.25)),
                "cliffs_delta_high_vs_low": cliffs_delta(high[feature], low[feature]),
            }
        )
    rec = {
        "q25": q25,
        "q75": q75,
        "low_n": int(len(low)),
        "high_n": int(len(high)),
        "low_roi1_pct": 100.0 * float((low.roi_id == "ROI_1").mean()),
        "high_roi1_pct": 100.0 * float((high.roi_id == "ROI_1").mean()),
    }
    return pd.DataFrame(rows), rec


def aspect_ratio_from_eccentricity(eccentricity: float) -> float:
    eccentricity = float(np.clip(eccentricity, 0.0, 0.999999))
    return float(1.0 / np.sqrt(1.0 - eccentricity ** 2))
