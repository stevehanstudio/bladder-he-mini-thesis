#!/usr/bin/env python3
"""Create manual-validation reference sheets and candidate GeoJSON points."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT / "src"))
from he_mini.visualization import overlay_boundaries

OUT = ROOT / "figures" / "validation"
OUT.mkdir(parents=True, exist_ok=True)
CAND = pd.read_csv(ROOT / "results/validation/manual_validation_candidates.csv")
features = pd.read_csv(ROOT / "results/features/v2_shared_quantization/all_features.csv")
merged = CAND.merge(features, on=["roi_id", "label"], how="left", suffixes=("", "_feat"))

images = {roi: np.array(Image.open(ROOT / "rois/native_40x" / f"{roi}_40x.png").convert("RGB")) for roi in ["ROI_1", "ROI_2"]}
masks = {roi: np.load(ROOT / "results/segmentation" / f"{roi}_filtered_masks.npy") for roi in ["ROI_1", "ROI_2"]}

for with_boundary, name in [(False, "candidates_he_only"), (True, "candidates_with_predicted_boundaries")]:
    fig, axes = plt.subplots(5, 6, figsize=(12, 10))
    for ax, (_, row) in zip(axes.ravel(), merged.iterrows()):
        rgb = images[row.roi_id]
        cy = int(row.slide_y - { "ROI_1": 72952, "ROI_2": 73156 }[row.roi_id])
        cx = int(row.slide_x - { "ROI_1": 76356, "ROI_2": 65155 }[row.roi_id])
        y0, x0 = max(0, cy - 28), max(0, cx - 28)
        crop = rgb[y0:y0+56, x0:x0+56]
        if with_boundary:
            local = masks[row.roi_id][y0:y0+56, x0:x0+56] == int(row.label)
            crop = overlay_boundaries(crop, local)
        ax.imshow(crop)
        ax.set_title(f"{row.candidate_group[:8]}\n{row.roi_id} {int(row.label)}", fontsize=7)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.png", dpi=200)
    plt.close(fig)

geo = {"type": "FeatureCollection", "features": []}
for _, row in merged.iterrows():
    geo["features"].append({
        "type": "Feature",
        "geometry": {"type": "Point", "coordinates": [float(row.slide_x), float(row.slide_y)]},
        "properties": {
            "roi_id": row.roi_id,
            "label": int(row.label),
            "candidate_group": row.candidate_group,
            "note": "Candidate review point only. Not a manual nuclear boundary.",
        },
    })
(ROOT / "results/validation/manual_validation_candidates.geojson").write_text(json.dumps(geo))
print("wrote validation sheets", len(merged))
