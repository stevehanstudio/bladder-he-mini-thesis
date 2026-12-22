#!/usr/bin/env python3
"""Rebuild spatial figures and summary fields from saved classifications."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from PIL import Image
import numpy as np

from run_mini_thesis import FIG_DIR, RES_DIR, ROOT, spatial_analysis

img2 = np.array(Image.open(ROOT / "rois" / "ROI_2.png").convert("RGB"))
df2 = pd.read_csv(RES_DIR / "roi2_classified.csv")
spatial = spatial_analysis(img2, df2)
summary_path = RES_DIR / "summary.json"
summary = json.loads(summary_path.read_text())
summary["spatial_roi2"] = spatial
summary_path.write_text(json.dumps(summary, indent=2))
print(json.dumps(spatial, indent=2))
print("updated", FIG_DIR / "fig4_spatial_roi2.png")
