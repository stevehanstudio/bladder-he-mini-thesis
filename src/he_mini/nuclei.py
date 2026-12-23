"""Load ROI images, masks, and nucleus tables using object_id keys."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from he_mini.paths import project_root
from he_mini.stains import percentile_scale, separate_stains

MPP_UM = 0.263012
ROI_IDS = ("ROI_1", "ROI_2")


def roi_image_path(roi_id: str, root: Path | None = None) -> Path:
    root = project_root() if root is None else root
    return root / "rois" / "native_40x" / f"{roi_id}_40x.png"


def roi_mask_path(roi_id: str, root: Path | None = None) -> Path:
    root = project_root() if root is None else root
    return root / "results" / "segmentation" / f"{roi_id}_filtered_masks.npy"


def load_rgb(roi_id: str, root: Path | None = None) -> np.ndarray:
    return np.array(Image.open(roi_image_path(roi_id, root)).convert("RGB"))


def load_masks(roi_id: str, root: Path | None = None) -> np.ndarray:
    return np.load(roi_mask_path(roi_id, root))


def load_features(root: Path | None = None) -> pd.DataFrame:
    root = project_root() if root is None else root
    path = root / "results" / "features" / "v2_shared_quantization" / "all_features.csv"
    return pd.read_csv(path)


def load_clustered(root: Path | None = None) -> pd.DataFrame:
    root = project_root() if root is None else root
    path = root / "results" / "clustering" / "eligible_with_clusters.csv"
    return pd.read_csv(path)


def load_stain_channels(roi_id: str, rgb: np.ndarray | None = None, root: Path | None = None) -> dict[str, np.ndarray]:
    """Return display-ready hematoxylin and eosin channels.

    Prefer cached optical-density arrays written by the feature pipeline.
    Fall back to the shared rgb2hed implementation.
    """
    root = project_root() if root is None else root
    h_path = root / "results" / "stains" / f"{roi_id}_hematoxylin_od.npy"
    e_path = root / "results" / "stains" / f"{roi_id}_eosin_od.npy"
    if h_path.exists() and e_path.exists():
        hematoxylin = np.load(h_path, mmap_mode="r")
        eosin = np.load(e_path, mmap_mode="r")
    else:
        if rgb is None:
            rgb = load_rgb(roi_id, root)
        stains = separate_stains(rgb)
        hematoxylin = stains["hematoxylin_od"]
        eosin = stains["eosin_od"]
    return {
        "hematoxylin_od": hematoxylin,
        "eosin_od": eosin,
        "display_hematoxylin": percentile_scale(hematoxylin),
        "display_eosin": percentile_scale(eosin),
    }


def lookup_nucleus(table: pd.DataFrame, roi_id: str, label: int) -> pd.Series | None:
    if table is None or table.empty or label <= 0:
        return None
    hit = table[(table["roi_id"] == roi_id) & (table["label"] == int(label))]
    if hit.empty:
        return None
    return hit.iloc[0]


def lookup_object(table: pd.DataFrame, object_id: str) -> pd.Series | None:
    hit = table[table["object_id"] == object_id]
    if hit.empty:
        return None
    return hit.iloc[0]


def cluster_label_image(masks: np.ndarray, table: pd.DataFrame, experiment: str) -> np.ndarray:
    """Map instance labels to Leiden IDs + 1. Background and unclustered nuclei stay 0."""
    column = f"leiden_{experiment}"
    lut = np.zeros(int(masks.max()) + 1, dtype=np.int32)
    labels = table["label"].to_numpy(dtype=int)
    clusters = table[column].to_numpy(dtype=int)
    valid = (labels >= 0) & (labels < len(lut))
    lut[labels[valid]] = clusters[valid] + 1
    return lut[masks]


def cluster_binary_image(
    masks: np.ndarray, table: pd.DataFrame, experiment: str, cluster_id: int
) -> np.ndarray:
    """Return a 0/1 image for nuclei assigned to one Leiden cluster."""
    column = f"leiden_{experiment}"
    lut = np.zeros(int(masks.max()) + 1, dtype=np.uint8)
    selected = table.loc[table[column] == int(cluster_id), "label"].to_numpy(dtype=int)
    valid = (selected >= 0) & (selected < len(lut))
    lut[selected[valid]] = 1
    return lut[masks]


def qc_label_image(masks: np.ndarray, features: pd.DataFrame) -> np.ndarray:
    """Encode QC flags: 1 retained, 2 boundary, 3 low Haralick support, 4 invalid Haralick."""
    lut = np.zeros(int(masks.max()) + 1, dtype=np.uint8)
    for row in features.itertuples(index=False):
        label = int(row.label)
        if label <= 0 or label >= len(lut):
            continue
        code = 1
        if bool(getattr(row, "touches_boundary", False)):
            code = 2
        elif not bool(getattr(row, "haralick_valid", True)):
            code = 4
        elif bool(getattr(row, "haralick_low_support", False)):
            code = 3
        lut[label] = code
    return lut[masks]


def points_yx(table: pd.DataFrame) -> np.ndarray:
    return np.column_stack([table["centroid_y"].to_numpy(), table["centroid_x"].to_numpy()])
