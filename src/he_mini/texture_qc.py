"""Matched-strata and weighted texture comparisons."""

from __future__ import annotations

import numpy as np
import pandas as pd

MIN_STRATUM_N = 30


def add_pooled_quartiles(df: pd.DataFrame) -> pd.DataFrame:
    work = df.copy()
    work["area_quartile"] = pd.qcut(work["area_um2"], 4, labels=["Q1", "Q2", "Q3", "Q4"], duplicates="drop")
    work["hematoxylin_quartile"] = pd.qcut(
        work["hematoxylin_od_mean"], 4, labels=["Q1", "Q2", "Q3", "Q4"], duplicates="drop"
    )
    return work


def matched_strata_table(df: pd.DataFrame, min_n: int = MIN_STRATUM_N) -> pd.DataFrame:
    work = add_pooled_quartiles(df)
    rows = []
    for (area_q, h_q), sub in work.groupby(["area_quartile", "hematoxylin_quartile"], observed=True):
        rec = {
            "area_quartile": str(area_q),
            "hematoxylin_quartile": str(h_q),
            "pooled_n": int(len(sub)),
        }
        for roi in ["ROI_1", "ROI_2"]:
            part = sub[sub.roi_id == roi]
            rec[f"{roi}_n"] = int(len(part))
            rec[f"{roi}_median_contrast"] = float(part.haralick_contrast.median()) if len(part) else np.nan
            rec[f"{roi}_median_entropy"] = float(part.haralick_entropy.median()) if len(part) else np.nan
        rec["eligible"] = rec["ROI_1_n"] >= min_n and rec["ROI_2_n"] >= min_n
        if rec["eligible"] and rec["ROI_2_median_contrast"]:
            rec["contrast_abs_diff"] = rec["ROI_1_median_contrast"] - rec["ROI_2_median_contrast"]
            rec["contrast_rel_diff_pct"] = 100.0 * rec["contrast_abs_diff"] / rec["ROI_2_median_contrast"]
        else:
            rec["contrast_abs_diff"] = np.nan
            rec["contrast_rel_diff_pct"] = np.nan
        if rec["eligible"] and rec["ROI_2_median_entropy"]:
            rec["entropy_abs_diff"] = rec["ROI_1_median_entropy"] - rec["ROI_2_median_entropy"]
            rec["entropy_rel_diff_pct"] = 100.0 * rec["entropy_abs_diff"] / rec["ROI_2_median_entropy"]
        else:
            rec["entropy_abs_diff"] = np.nan
            rec["entropy_rel_diff_pct"] = np.nan
        rows.append(rec)
    return pd.DataFrame(rows)


def weighted_stratum_summary(df: pd.DataFrame, strata: pd.DataFrame, value: str = "contrast") -> dict:
    eligible = strata[strata.eligible].copy()
    if eligible.empty:
        return {"n_eligible_strata": 0}
    weights = eligible["pooled_n"].to_numpy(dtype=float)
    weights = weights / weights.sum()
    key = f"median_{value}"
    roi1 = np.average(eligible[f"ROI_1_{key}"], weights=weights)
    roi2 = np.average(eligible[f"ROI_2_{key}"], weights=weights)
    represented = int(eligible["pooled_n"].sum())
    crude1 = float(df.loc[df.roi_id == "ROI_1", f"haralick_{value}"].median())
    crude2 = float(df.loc[df.roi_id == "ROI_2", f"haralick_{value}"].median())
    return {
        "feature": value,
        "n_eligible_strata": int(len(eligible)),
        "n_represented": represented,
        "pct_represented": 100.0 * represented / len(df),
        "crude_ROI_1_median": crude1,
        "crude_ROI_2_median": crude2,
        "crude_rel_diff_pct": 100.0 * (crude1 - crude2) / crude2,
        "weighted_ROI_1": float(roi1),
        "weighted_ROI_2": float(roi2),
        "weighted_rel_diff_pct": 100.0 * (roi1 - roi2) / roi2,
        "weighting": "pooled proportion of nuclei in each eligible area-by-hematoxylin stratum",
    }


def pivot_stratum(strata: pd.DataFrame, column: str) -> pd.DataFrame:
    table = strata.pivot(index="area_quartile", columns="hematoxylin_quartile", values=column)
    return table.reindex(index=["Q1", "Q2", "Q3", "Q4"], columns=["Q1", "Q2", "Q3", "Q4"])
