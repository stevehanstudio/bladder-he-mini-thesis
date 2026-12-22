"""Optional comparison of predicted masks with manual reference annotations."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from skimage.measure import regionprops

from he_mini.matching import match_masks


def geojson_to_mask(geojson_path: Path, shape: tuple[int, int], origin_xy: tuple[int, int] = (0, 0)) -> np.ndarray:
    """Rasterize QuPath-style polygon annotations into a label mask.

    Coordinates are assumed to be whole-slide pixels. origin_xy is the ROI origin
    in the same coordinate system.
    """
    data = json.loads(Path(geojson_path).read_text())
    features = data["features"] if isinstance(data, dict) and "features" in data else data
    mask = np.zeros(shape, dtype=np.int32)
    ox, oy = origin_xy
    label = 1
    for feat in features:
        geom = feat.get("geometry", feat)
        if geom.get("type") != "Polygon":
            continue
        ring = geom["coordinates"][0]
        poly = [(x - ox, y - oy) for x, y in ring]
        canvas = Image.new("L", (shape[1], shape[0]), 0)
        ImageDraw.Draw(canvas).polygon(poly, outline=1, fill=1)
        local = np.array(canvas, dtype=bool)
        mask[local] = label
        label += 1
    return mask


def detection_scores(pred: np.ndarray, ref: np.ndarray, iou_threshold: float = 0.5) -> dict:
    matched = match_masks(pred, ref, min_iou=iou_threshold)
    n_pred = int(len(regionprops(pred)))
    n_ref = int(len(regionprops(ref)))
    tp = int(len(matched))
    fp = n_pred - tp
    fn = n_ref - tp
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    area_err = []
    diam_err = []
    if len(matched):
        for row in matched.itertuples():
            area_err.append(row.area_a_px - row.area_b_px)
            diam_err.append(
                2 * np.sqrt(row.area_a_px / np.pi) - 2 * np.sqrt(row.area_b_px / np.pi)
            )
    return {
        "n_pred": n_pred,
        "n_ref": n_ref,
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "median_iou": float(matched["iou"].median()) if len(matched) else np.nan,
        "median_dice": float(matched["dice"].median()) if len(matched) else np.nan,
        "median_area_error_px": float(np.median(area_err)) if area_err else np.nan,
        "median_diameter_error_px": float(np.median(diam_err)) if diam_err else np.nan,
        "matches": matched,
    }
