"""Educational nuclear morphology atlas helpers.

These functions display existing segmented nuclei and calculate teaching
examples. They do not change baseline masks, features, PCA, UMAP, or Leiden
assignments.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from skimage.draw import disk, ellipse, polygon
from skimage.measure import regionprops
from skimage.segmentation import find_boundaries

from he_mini.clustering import FEATURE_SETS, LOG1P_FEATURES
from he_mini.display_names import display_name
from he_mini.morphology import circularity, equivalent_diameter_um, extract_morphology
from he_mini.nuclei import MPP_UM, load_clustered, load_features, load_masks, load_rgb, load_stain_channels
from he_mini.paths import project_root
from he_mini.texture import HARALICK_NAMES, glcm_horizontal, haralick_for_mask, quantize_channel
from he_mini.visualization import add_scale_bar_rgb, as_rgb_uint8

SEED = 42
CROP_UM = 30.0
CONTEXT_UM = 80.0
PERCENTILES = (5, 25, 50, 75, 95)
N_PER_PERCENTILE = 5
BOUNDARY_COLOR = (0, 255, 255)

MORPHOLOGY_FEATURES = [
    "area_um2",
    "equivalent_diameter_um",
    "perimeter_um",
    "major_axis_um",
    "minor_axis_um",
    "aspect_ratio",
    "eccentricity",
    "circularity",
    "solidity",
    "extent",
    "convex_area",
    "orientation",
]
STAIN_FEATURES = [
    "hematoxylin_od_mean",
    "hematoxylin_od_std",
    "eosin_od_mean",
    "grayscale_mean",
    "grayscale_std",
    "red_mean",
    "green_mean",
    "blue_mean",
]
TEXTURE_FEATURES = list(HARALICK_NAMES)
ATLAS_FEATURES = MORPHOLOGY_FEATURES + STAIN_FEATURES + TEXTURE_FEATURES

FEATURE_META = {
    "area_um2": {"category": "morphology", "units": "µm²", "range": "> 0", "formula": r"A = N_{\mathrm{pixels}} \times mpp^{2}"},
    "equivalent_diameter_um": {"category": "morphology", "units": "µm", "range": "> 0", "formula": r"d = 2\sqrt{A/\pi}"},
    "perimeter_um": {"category": "morphology", "units": "µm", "range": "> 0", "formula": r"P = P_{\mathrm{Crofton}} \times mpp"},
    "major_axis_um": {"category": "morphology", "units": "µm", "range": "> 0", "formula": r"major axis of the fitted ellipse"},
    "minor_axis_um": {"category": "morphology", "units": "µm", "range": "> 0", "formula": r"minor axis of the fitted ellipse"},
    "aspect_ratio": {"category": "morphology", "units": "none", "range": ">= 1", "formula": r"AR = L_{\mathrm{major}} / L_{\mathrm{minor}}"},
    "eccentricity": {"category": "morphology", "units": "none", "range": "0 to 1", "formula": r"e = \sqrt{1 - (b/a)^{2}}"},
    "circularity": {"category": "morphology", "units": "none", "range": "0 to 1 for simple shapes", "formula": r"C = 4\pi A / P^{2}"},
    "solidity": {"category": "morphology", "units": "none", "range": "0 to 1", "formula": r"S = A / A_{\mathrm{convex}}"},
    "extent": {"category": "morphology", "units": "none", "range": "0 to 1", "formula": r"E = A / A_{\mathrm{bbox}}"},
    "convex_area": {"category": "morphology", "units": "pixels", "range": "> 0", "formula": r"area of the convex hull"},
    "orientation": {"category": "morphology", "units": "radians", "range": "-π/2 to π/2", "formula": r"angle of the major axis"},
    "hematoxylin_od_mean": {"category": "staining", "units": "OD", "range": "typically >= 0", "formula": r"mean hematoxylin optical density"},
    "hematoxylin_od_std": {"category": "staining", "units": "OD", "range": ">= 0", "formula": r"SD of hematoxylin optical density"},
    "eosin_od_mean": {"category": "staining", "units": "OD", "range": "typically near 0 in nuclei", "formula": r"mean eosin optical density"},
    "grayscale_mean": {"category": "staining", "units": "0 to 1", "range": "0 to 1", "formula": r"mean rgb2gray intensity"},
    "grayscale_std": {"category": "staining", "units": "0 to 1", "range": ">= 0", "formula": r"SD of grayscale intensity"},
    "red_mean": {"category": "staining", "units": "0 to 255", "range": "0 to 255", "formula": r"mean red channel"},
    "green_mean": {"category": "staining", "units": "0 to 255", "range": "0 to 255", "formula": r"mean green channel"},
    "blue_mean": {"category": "staining", "units": "0 to 255", "range": "0 to 255", "formula": r"mean blue channel"},
}


def crop_half_px(crop_um: float = CROP_UM, mpp: float = MPP_UM) -> int:
    return int(round((crop_um / mpp) / 2.0))


def physical_crop_size_px(crop_um: float = CROP_UM, mpp: float = MPP_UM) -> int:
    return 2 * crop_half_px(crop_um, mpp)


@lru_cache(maxsize=4)
def load_roi_images(roi_id: str, root_str: str | None = None) -> dict:
    root = Path(root_str) if root_str else project_root()
    rgb = load_rgb(roi_id, root)
    masks = load_masks(roi_id, root)
    stains = load_stain_channels(roi_id, rgb=rgb, root=root)
    gray = np.dot(rgb[..., :3], [0.2125, 0.7154, 0.0721]) / 255.0 if rgb.dtype == np.uint8 else None
    from skimage.color import rgb2gray

    return {
        "rgb": rgb,
        "masks": masks,
        "hematoxylin_od": stains["hematoxylin_od"],
        "eosin_od": stains["eosin_od"],
        "grayscale": rgb2gray(rgb),
        "mpp": MPP_UM,
    }


def load_atlas_table(root: Path | None = None) -> pd.DataFrame:
    root = project_root() if root is None else Path(root)
    features = load_features(root)
    clustered = load_clustered(root)
    keep = ["object_id", "leiden_C", "umap1_C", "umap2_C"]
    table = features.merge(clustered[keep], on="object_id", how="left")
    sep_path = root / "results" / "interpretation" / "separation_per_nucleus.csv"
    if sep_path.exists():
        sep = pd.read_csv(sep_path)
        cols = [c for c in sep.columns if c not in table.columns or c == "object_id"]
        table = table.merge(sep[cols], on="object_id", how="left")
    stab_path = root / "figures" / "07_stability_and_validation" / "tables" / "per_nucleus_stability.csv"
    if stab_path.exists() and "neighborhood_stability" not in table.columns:
        stab = pd.read_csv(stab_path)
        table = table.merge(stab[["object_id", "neighborhood_stability"]], on="object_id", how="left")
    table["eligible"] = table["object_id"].isin(set(clustered.object_id))
    return table


def lookup_object(table: pd.DataFrame, object_id: str) -> pd.Series:
    hit = table[table.object_id == object_id]
    if hit.empty:
        raise KeyError(object_id)
    if hit.roi_id.nunique() != 1:
        raise ValueError(f"{object_id} maps to multiple ROIs")
    return hit.iloc[0]


def extract_crop(image: np.ndarray, cy: float, cx: float, crop_um: float = CROP_UM, mpp: float = MPP_UM) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    half = crop_half_px(crop_um, mpp)
    y = int(round(cy))
    x = int(round(cx))
    y0, x0 = y - half, x - half
    y1, x1 = y + half, x + half
    pad_y0, pad_x0 = max(0, -y0), max(0, -x0)
    src_y0, src_x0 = max(0, y0), max(0, x0)
    src_y1, src_x1 = min(image.shape[0], y1), min(image.shape[1], x1)
    crop = image[src_y0:src_y1, src_x0:src_x1]
    out_h, out_w = 2 * half, 2 * half
    if image.ndim == 3:
        canvas = np.zeros((out_h, out_w, image.shape[2]), dtype=image.dtype)
    else:
        canvas = np.zeros((out_h, out_w), dtype=image.dtype)
    canvas[pad_y0 : pad_y0 + crop.shape[0], pad_x0 : pad_x0 + crop.shape[1]] = crop
    return canvas, (y0, x0, y1, x1)


def thin_boundary_overlay(rgb: np.ndarray, mask: np.ndarray, color=BOUNDARY_COLOR) -> np.ndarray:
    out = as_rgb_uint8(rgb).copy()
    boundary = find_boundaries(mask.astype(bool), mode="outer")
    out[boundary] = color
    return out


def scale_channel(channel: np.ndarray, vmin: float, vmax: float) -> np.ndarray:
    scaled = (channel.astype(float) - vmin) / (vmax - vmin + 1e-8)
    return np.clip(scaled, 0.0, 1.0)


def nucleus_views(
    row: pd.Series,
    crop_um: float = CROP_UM,
    show_boundary: bool = True,
    mask_surroundings: bool = False,
    display_limits: dict | None = None,
    root: Path | None = None,
) -> dict:
    images = load_roi_images(str(row.roi_id), None if root is None else str(root))
    rgb, box = extract_crop(images["rgb"], row.centroid_y, row.centroid_x, crop_um, images["mpp"])
    masks, _ = extract_crop(images["masks"], row.centroid_y, row.centroid_x, crop_um, images["mpp"])
    target = masks == int(row.label)
    he = thin_boundary_overlay(rgb, target) if show_boundary else as_rgb_uint8(rgb)
    isolated = as_rgb_uint8(rgb).copy()
    isolated[~target] = 0
    limits = display_limits or {}
    h = extract_crop(images["hematoxylin_od"], row.centroid_y, row.centroid_x, crop_um, images["mpp"])[0]
    e = extract_crop(images["eosin_od"], row.centroid_y, row.centroid_x, crop_um, images["mpp"])[0]
    g = extract_crop(images["grayscale"], row.centroid_y, row.centroid_x, crop_um, images["mpp"])[0]
    h_lim = limits.get("hematoxylin_od", (float(np.nanpercentile(h, 1)), float(np.nanpercentile(h, 99))))
    e_lim = limits.get("eosin_od", (float(np.nanpercentile(e, 1)), float(np.nanpercentile(e, 99))))
    g_lim = limits.get("grayscale", (0.0, 1.0))
    return {
        "rgb": add_scale_bar_rgb(as_rgb_uint8(rgb), images["mpp"], 10.0),
        "overlay": add_scale_bar_rgb(he, images["mpp"], 10.0),
        "mask": target.astype(np.uint8) * 255,
        "isolated": isolated,
        "hematoxylin": scale_channel(h, *h_lim),
        "eosin": scale_channel(e, *e_lim),
        "grayscale": scale_channel(g, *g_lim),
        "crop_px": rgb.shape[0],
        "crop_um": crop_um,
        "box": box,
        "object_id": row.object_id if "object_id" in row.index else row.name,
        "roi_id": row.roi_id,
        "label": int(row.label),
    }


def pooled_display_limits(root: Path | None = None) -> dict:
    limits = {}
    values = {"hematoxylin_od": [], "eosin_od": []}
    for roi in ("ROI_1", "ROI_2"):
        images = load_roi_images(roi, None if root is None else str(root))
        values["hematoxylin_od"].append(images["hematoxylin_od"][::8, ::8].ravel())
        values["eosin_od"].append(images["eosin_od"][::8, ::8].ravel())
    for key, parts in values.items():
        pooled = np.concatenate(parts)
        limits[key] = (float(np.percentile(pooled, 1)), float(np.percentile(pooled, 99)))
    limits["grayscale"] = (0.0, 1.0)
    return limits


def feature_dictionary(table: pd.DataFrame, features: list[str] | None = None) -> pd.DataFrame:
    features = ATLAS_FEATURES if features is None else features
    eligible = table[table.eligible] if "eligible" in table.columns else table
    rows = []
    for feature in features:
        if feature not in eligible.columns:
            continue
        values = eligible[feature].to_numpy(dtype=float)
        finite = values[np.isfinite(values)]
        meta = FEATURE_META.get(feature, {"category": "texture", "units": "none", "range": "implementation-defined", "formula": "see Haralick notes"})
        rows.append(
            {
                "column": feature,
                "display_name": display_name(feature),
                "category": meta["category"] if feature in FEATURE_META else "texture",
                "formula": meta.get("formula", ""),
                "units": meta.get("units", ""),
                "theoretical_range": meta.get("range", ""),
                "min": float(np.min(finite)) if finite.size else np.nan,
                "p05": float(np.percentile(finite, 5)) if finite.size else np.nan,
                "p25": float(np.percentile(finite, 25)) if finite.size else np.nan,
                "median": float(np.median(finite)) if finite.size else np.nan,
                "p75": float(np.percentile(finite, 75)) if finite.size else np.nan,
                "p95": float(np.percentile(finite, 95)) if finite.size else np.nan,
                "max": float(np.max(finite)) if finite.size else np.nan,
                "used_in_experiment_C": feature in FEATURE_SETS["C"],
                "transform_before_clustering": "log1p then z-score" if feature in LOG1P_FEATURES else ("z-score" if feature in FEATURE_SETS["C"] else "none"),
            }
        )
    return pd.DataFrame(rows)


def evaluation_exclusion_ids(root: Path | None = None) -> set[str]:
    """Nuclei in reserved evaluation blocks. Previous atlas exposure does not remove them."""
    root = project_root() if root is None else Path(root)
    reserved_path = root / "results" / "annotations" / "nuclear_morphology" / "reserved_evaluation_blocks.csv"
    blocks_path = root / "results" / "annotations" / "nuclear_morphology" / "spatial_blocks.csv"
    if not reserved_path.exists() or not blocks_path.exists():
        return set()
    reserved = set(pd.read_csv(reserved_path).spatial_block_id)
    blocks = pd.read_csv(blocks_path)
    return set(blocks.loc[blocks.spatial_block_id.isin(reserved), "object_id"].astype(str))


def educational_pool(table: pd.DataFrame, root: Path | None = None, exclude_evaluation: bool = True) -> pd.DataFrame:
    work = table[table.eligible].copy() if "eligible" in table.columns else table.copy()
    if exclude_evaluation:
        excluded = evaluation_exclusion_ids(root)
        work = work[~work.object_id.isin(excluded)]
    return work


def sample_percentile_nuclei(
    table: pd.DataFrame,
    feature: str,
    percentiles: tuple[int, ...] = PERCENTILES,
    n_per: int = N_PER_PERCENTILE,
    seed: int = SEED,
    eligible_only: bool = True,
    exclude_evaluation: bool = True,
) -> pd.DataFrame:
    work = educational_pool(table, exclude_evaluation=exclude_evaluation) if eligible_only else table.copy()
    work = work[np.isfinite(work[feature])]
    rng = np.random.default_rng(seed)
    used = set()
    rows = []
    for pct in percentiles:
        target = float(np.percentile(work[feature], pct))
        cand = work.copy()
        cand["_dist"] = (cand[feature] - target).abs()
        cand = cand.sort_values(["_dist", "object_id"])
        picked = []
        for roi in ("ROI_1", "ROI_2"):
            roi_cand = cand[(cand.roi_id == roi) & (~cand.object_id.isin(used))]
            if not roi_cand.empty:
                picked.append(roi_cand.iloc[0])
                used.add(roi_cand.iloc[0].object_id)
        remain = cand[~cand.object_id.isin(used)]
        need = n_per - len(picked)
        if need > 0 and not remain.empty:
            close = remain.head(max(need * 4, need))
            take = min(need, len(close))
            chosen_idx = rng.choice(close.index.to_numpy(), size=take, replace=False)
            for idx in chosen_idx:
                picked.append(close.loc[idx])
                used.add(close.loc[idx].object_id)
        for rank, row in enumerate(picked[:n_per], start=1):
            rows.append(
                {
                    "feature": feature,
                    "percentile": pct,
                    "target_value": target,
                    "rank": rank,
                    "object_id": row.object_id,
                    "roi_id": row.roi_id,
                    "label": int(row.label),
                    "value": float(row[feature]),
                    "sampling": "nearest unused nuclei to the percentile, preferring both ROIs",
                }
            )
    return pd.DataFrame(rows)


def pair_satisfies_controls(a: pd.Series, b: pd.Series, controls: dict[str, float]) -> bool:
    return all(abs(float(b[feature]) - float(a[feature])) <= float(tol) for feature, tol in controls.items())


def match_pairs(
    table: pd.DataFrame,
    vary: str,
    controls: dict[str, float],
    n_pairs: int = 4,
    seed: int = SEED,
    candidate_n: int = 2500,
) -> dict:
    """Find distinct pairs that satisfy pairwise control tolerances.

    Tolerances are never relaxed. If no valid pair exists, the result records that
    explicitly.
    """
    work = table[table.eligible].copy() if "eligible" in table.columns else table.copy()
    work = work.dropna(subset=[vary, *controls]).reset_index(drop=True)
    # Search beyond the most extreme nuclei. Extreme target values often fail the
    # pairwise control tolerances even when valid, less extreme pairs exist.
    pool_n = min(max(candidate_n, 2500), len(work))
    low = work.nsmallest(pool_n, vary)
    high = work.nlargest(pool_n, vary)
    high_ids = high.object_id.to_numpy()
    high_vary = high[vary].to_numpy(dtype=float)
    candidates = []
    for a in low.itertuples(index=False):
        mask = high_ids != a.object_id
        mask &= high_vary > float(getattr(a, vary))
        for feature, tol in controls.items():
            mask &= np.abs(high[feature].to_numpy(dtype=float) - float(getattr(a, feature))) <= float(tol)
        if not np.any(mask):
            continue
        hits = high.loc[mask]
        for b in hits.itertuples(index=False):
            candidates.append(
                {
                    "low_object_id": a.object_id,
                    "high_object_id": b.object_id,
                    "low_value": float(getattr(a, vary)),
                    "high_value": float(getattr(b, vary)),
                    "vary_difference": float(getattr(b, vary) - getattr(a, vary)),
                    "control_differences": {feature: float(getattr(b, feature) - getattr(a, feature)) for feature in controls},
                    "control_abs_differences": {feature: abs(float(getattr(b, feature) - getattr(a, feature))) for feature in controls},
                }
            )
    candidates.sort(key=lambda rec: rec["vary_difference"], reverse=True)
    picked = []
    used = set()
    for rec in candidates:
        if rec["low_object_id"] in used or rec["high_object_id"] in used:
            continue
        picked.append(rec)
        used.add(rec["low_object_id"])
        used.add(rec["high_object_id"])
        if len(picked) >= n_pairs:
            break
    return {
        "vary": vary,
        "controls": controls,
        "n_candidate_pairs": len(candidates),
        "n_returned_pairs": len(picked),
        "status": "ok" if picked else "no_valid_pair",
        "pairs": picked,
        "seed": seed,
    }


def match_pair(
    table: pd.DataFrame,
    vary: str,
    controls: dict[str, float],
    seed: int = SEED,
) -> dict:
    """Return the strongest valid pair, or an explicit no-match record."""
    result = match_pairs(table, vary, controls, n_pairs=1, seed=seed)
    if not result["pairs"]:
        return {
            "vary": vary,
            "controls": controls,
            "status": "no_valid_pair",
            "low_object_id": None,
            "high_object_id": None,
            "low_value": np.nan,
            "high_value": np.nan,
            "control_differences": {},
        }
    pair = result["pairs"][0]
    return {
        "vary": vary,
        "controls": controls,
        "status": "ok",
        **pair,
    }


def synthetic_shape_table() -> pd.DataFrame:
    canvas = 81
    shapes = {}
    rr, cc = disk((40, 40), 18, shape=(canvas, canvas))
    img = np.zeros((canvas, canvas), dtype=np.int32)
    img[rr, cc] = 1
    shapes["circle"] = img
    img = np.zeros((canvas, canvas), dtype=np.int32)
    rr, cc = ellipse(40, 40, 12, 20, shape=(canvas, canvas))
    img[rr, cc] = 1
    shapes["slightly_oval"] = img
    img = np.zeros((canvas, canvas), dtype=np.int32)
    rr, cc = ellipse(40, 40, 8, 24, shape=(canvas, canvas))
    img[rr, cc] = 1
    shapes["moderately_elongated"] = img
    img = np.zeros((canvas, canvas), dtype=np.int32)
    rr, cc = ellipse(40, 40, 5, 28, shape=(canvas, canvas))
    img[rr, cc] = 1
    shapes["highly_elongated"] = img
    img = np.zeros((canvas, canvas), dtype=np.int32)
    rr, cc = polygon([20, 25, 55, 60, 35], [20, 60, 55, 25, 40], shape=(canvas, canvas))
    img[rr, cc] = 1
    shapes["irregular_polygon"] = img
    img = np.zeros((canvas, canvas), dtype=np.int32)
    rr, cc = disk((40, 40), 20, shape=(canvas, canvas))
    img[rr, cc] = 1
    rr, cc = disk((40, 48), 14, shape=(canvas, canvas))
    img[rr, cc] = 0
    shapes["crescent"] = img
    img = np.zeros((canvas, canvas), dtype=np.int32)
    rr, cc = disk((40, 40), 18, shape=(canvas, canvas))
    img[rr, cc] = 1
    img[40, 40:58] = 0
    shapes["concave"] = img
    img = np.zeros((canvas, canvas), dtype=np.int32)
    rr, cc = disk((40, 30), 12, shape=(canvas, canvas))
    img[rr, cc] = 1
    rr, cc = disk((40, 50), 12, shape=(canvas, canvas))
    img[rr, cc] = 1
    shapes["two_touching"] = img
    img = shapes["circle"].copy()
    img[40, 40] = 0
    img[28:32, 28:32] = 0
    shapes["fragmented"] = img
    rows = []
    for name, mask in shapes.items():
        labeled = (mask > 0).astype(np.int32)
        table = extract_morphology(labeled, mpp=1.0)
        rec = table.iloc[0].to_dict()
        rec["shape"] = name
        rec["mask"] = labeled
        rows.append(rec)
    return pd.DataFrame(rows)


def ellipse_reference(eccentricities=(0.0, 0.4, 0.7, 0.85, 0.95)) -> pd.DataFrame:
    rows = []
    for e in eccentricities:
        e = float(np.clip(e, 0.0, 0.999))
        aspect = 1.0 / np.sqrt(1.0 - e ** 2)
        rows.append({"eccentricity": e, "aspect_ratio": aspect})
    return pd.DataFrame(rows)


def demo_glcm_matrix() -> np.ndarray:
    return np.array(
        [
            [1, 1, 2, 2],
            [1, 1, 2, 2],
            [3, 3, 4, 4],
            [3, 3, 4, 4],
        ],
        dtype=np.uint8,
    )


def normalize_glcm(counts: np.ndarray) -> np.ndarray:
    total = counts.sum()
    if total == 0:
        return counts.astype(float)
    return counts.astype(float) / float(total)


def manual_haralick_from_probs(p: np.ndarray) -> dict:
    """Manual ASM, contrast, entropy, and IDM from a probability GLCM.

    Levels are 1-based in the demonstration matrix, matching the pipeline
    convention that 0 is background.
    """
    levels = np.arange(p.shape[0])
    ii, jj = np.meshgrid(levels, levels, indexing="ij")
    asm = float(np.sum(p ** 2))
    contrast = float(np.sum(((ii - jj) ** 2) * p))
    entropy = float(-np.sum(p[p > 0] * np.log2(p[p > 0])))
    idm = float(np.sum(p / (1.0 + (ii - jj) ** 2)))
    return {"asm": asm, "contrast": contrast, "entropy": entropy, "idm": idm}


def synthetic_texture_images(size: int = 32, seed: int = SEED) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:size, :size]
    images = {
        "uniform": np.full((size, size), 8, dtype=np.uint8),
        "gradient": np.clip((xx / max(size - 1, 1) * 15) + 1, 1, 16).astype(np.uint8),
        "checkerboard": (((xx // 2) + (yy // 2)) % 2 * 10 + 3).astype(np.uint8),
        "random_noise": rng.integers(1, 17, size=(size, size), dtype=np.uint8),
        "fine_granular": (((xx + yy) % 3) * 4 + 4).astype(np.uint8),
        "coarse_granular": (((xx // 6) + (yy // 6)) % 2 * 10 + 3).astype(np.uint8),
        "clustered_dark": np.where((xx - 16) ** 2 + (yy - 16) ** 2 < 36, 3, 12).astype(np.uint8),
    }
    base = rng.integers(1, 17, size=(size, size), dtype=np.uint8)
    rearranged = np.sort(base, axis=1)
    images["same_histogram_a"] = base
    images["same_histogram_b"] = rearranged
    return images


def qc_candidate_table(table: pd.DataFrame) -> pd.DataFrame:
    work = table.copy()
    rows = []

    def add(category, subset, cue):
        for row in subset.head(6).itertuples(index=False):
            rows.append(
                {
                    "category": category,
                    "object_id": row.object_id,
                    "roi_id": row.roi_id,
                    "label": int(row.label),
                    "review_status": "unreviewed_candidate",
                    "visual_cue": cue,
                }
            )

    add("edge_truncated", work[work.touches_boundary.astype(bool)], "Mask touches the ROI border")
    add("low_texture_support", work[work.haralick_low_support.astype(bool)], "Few valid texture pixel pairs")
    add("low_solidity_candidate", work.nsmallest(20, "solidity"), "Concave or irregular outline")
    add("very_small_candidate", work.nsmallest(20, "area_um2"), "Very small mask")
    add("very_large_candidate", work.nlargest(20, "area_um2"), "Very large mask")
    add("high_eccentricity_candidate", work.nlargest(20, "eccentricity"), "Highly elongated outline")
    return pd.DataFrame(rows)


def reserved_overlap(sample_ids: set[str], root: Path | None = None) -> dict:
    root = project_root() if root is None else Path(root)
    reserved_path = root / "results" / "annotations" / "nuclear_morphology" / "reserved_evaluation_blocks.csv"
    blocks_path = root / "results" / "annotations" / "nuclear_morphology" / "spatial_blocks.csv"
    if not reserved_path.exists() or not blocks_path.exists():
        return {"n_overlap": 0, "overlap_ids": []}
    reserved = set(pd.read_csv(reserved_path).spatial_block_id)
    blocks = pd.read_csv(blocks_path)
    overlap = blocks[blocks.object_id.isin(sample_ids) & blocks.spatial_block_id.isin(reserved)]
    return {"n_overlap": int(len(overlap)), "overlap_ids": overlap.object_id.tolist()}
