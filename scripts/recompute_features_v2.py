#!/usr/bin/env python3
"""Recompute nuclear features with shared Haralick quantization limits."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from he_mini.cache import utc_now, write_json
from he_mini.features import extract_feature_matrix
from he_mini.paths import load_metadata
from he_mini.stains import separate_stains
from he_mini.texture import shared_intensity_limits

META = load_metadata()
OUT = ROOT / "results" / "features" / "v2_shared_quantization"
OUT.mkdir(parents=True, exist_ok=True)


def main() -> None:
    channels = []
    masks = []
    images = {}
    for roi_id in ("ROI_1", "ROI_2"):
        rgb = np.array(Image.open(ROOT / "rois/native_40x" / f"{roi_id}_40x.png").convert("RGB"))
        mask = np.load(ROOT / "results/segmentation" / f"{roi_id}_filtered_masks.npy")
        images[roi_id] = (rgb, mask)
        channels.append(separate_stains(rgb)["hematoxylin_od"])
        masks.append(mask)
    limits = shared_intensity_limits(channels, masks=masks)
    write_json(OUT / "quantization_limits.json", limits)
    print("shared limits", limits, flush=True)

    frames = []
    mpp = float(META["native_mpp_um"])
    for roi_id, (rgb, mask) in images.items():
        print("extracting", roi_id, flush=True)
        df = extract_feature_matrix(
            rgb,
            mask,
            mpp,
            roi_id,
            tuple(META[roi_id]["level0_xy"]),
            vmin=limits["vmin"],
            vmax=limits["vmax"],
            n_levels=32,
            min_pairs=16,
        )
        df.to_csv(OUT / f"{roi_id}_features.csv", index=False)
        df.to_parquet(OUT / f"{roi_id}_features.parquet", index=False)
        frames.append(df)
        print(roi_id, len(df), "low_support", int(df.haralick_low_support.sum()), flush=True)
    all_df = pd.concat(frames, ignore_index=True)
    all_df.to_csv(OUT / "all_features.csv", index=False)
    all_df.to_parquet(OUT / "all_features.parquet", index=False)
    # Keep a current pointer for notebooks without deleting v1.
    all_df.to_csv(ROOT / "results/features/all_features.csv", index=False)
    all_df.to_parquet(ROOT / "results/features/all_features.parquet", index=False)
    write_json(
        OUT / "feature_metadata.json",
        {
            "created_utc": utc_now(),
            "version": "v2_shared_quantization",
            "quantization": limits,
            "n_levels": 32,
            "min_pairs": 16,
            "n_rows": int(len(all_df)),
        },
    )
    print("wrote", OUT, "rows", len(all_df))


if __name__ == "__main__":
    main()
