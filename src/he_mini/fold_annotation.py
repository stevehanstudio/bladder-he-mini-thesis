"""Save and load optional tissue-fold exclusion annotations.

A fold mask is used only after a human review. Dark staining alone is not
treated as evidence of a fold.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from he_mini.paths import project_root


def annotation_dir(root: Path | None = None) -> Path:
    root = project_root() if root is None else Path(root)
    path = root / "results" / "annotations"
    path.mkdir(parents=True, exist_ok=True)
    return path


def mask_path(roi_id: str, root: Path | None = None) -> Path:
    return annotation_dir(root) / f"{roi_id}_tissue_fold_mask.npy"


def metadata_path(roi_id: str, root: Path | None = None) -> Path:
    return annotation_dir(root) / f"{roi_id}_tissue_fold_annotation.json"


def load_fold_mask(roi_id: str, shape: tuple[int, int] | None = None, root: Path | None = None) -> np.ndarray | None:
    path = mask_path(roi_id, root)
    if not path.exists():
        return None
    mask = np.load(path).astype(bool)
    if shape is not None and mask.shape != tuple(shape):
        raise ValueError(f"{path} shape {mask.shape} does not match {shape}")
    return mask


def save_fold_mask(
    roi_id: str,
    mask: np.ndarray,
    notes: str,
    source: str,
    root: Path | None = None,
) -> Path:
    path = mask_path(roi_id, root)
    np.save(path, np.asarray(mask, dtype=bool))
    metadata_path(roi_id, root).write_text(
        json.dumps(
            {
                "roi_id": roi_id,
                "source": source,
                "notes": notes,
                "n_excluded_pixels": int(np.asarray(mask).astype(bool).sum()),
                "reviewed": True,
            },
            indent=2,
        )
    )
    return path


def polygons_to_mask(polygons: list[np.ndarray], shape: tuple[int, int]) -> np.ndarray:
    image = Image.new("L", (shape[1], shape[0]), 0)
    draw = ImageDraw.Draw(image)
    for polygon in polygons:
        coords = [(float(x), float(y)) for y, x in np.asarray(polygon)]
        if len(coords) >= 3:
            draw.polygon(coords, outline=1, fill=1)
    return np.array(image, dtype=bool)


def nucleus_overlap(table: pd.DataFrame, masks: np.ndarray, fold_mask: np.ndarray, min_fraction: float = 0.25) -> pd.Series:
    """Flag nuclei whose mask overlaps the exclusion region by at least min_fraction."""
    flags = []
    for row in table.itertuples(index=False):
        pixels = masks == int(row.label)
        area = int(pixels.sum())
        if area == 0:
            flags.append(False)
            continue
        overlap = int(np.logical_and(pixels, fold_mask).sum())
        flags.append((overlap / area) >= min_fraction)
    return pd.Series(flags, index=table.index, name="overlaps_fold")
