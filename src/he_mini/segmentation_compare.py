"""Load Notebook 12 fields and compare existing A/B/C/D segmentation masks.

This module does not rerun Cellpose. Masks are filtered with the same tissue
centroid and area rules used by the four-experiment analysis, then relabeled
so object IDs match the saved Notebook 12 tables.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image
from skimage.measure import regionprops
from skimage.morphology import binary_dilation, disk
from skimage.segmentation import find_boundaries

from he_mini.coordinates import MPP_UM, label_at_world
from he_mini.mask_compare import (
    containment_candidates,
    match_label_images,
    overlap_table,
)
from he_mini.morphology import circularity, equivalent_diameter_um, tissue_mask
from he_mini.paths import project_root
from he_mini.stains import cellpose_inputs, percentile_scale

FIELDS = (
    "r1_dense_lymph",
    "r1_epithelial_vessel",
    "r1_sparse_rbc",
    "r2_dense_fold",
    "r2_mixed_nuclei",
    "r2_stroma_sparse",
)
EXPERIMENTS = ("A", "B", "C", "D")
EXPERIMENT_LABELS = {
    "A": "A RGB",
    "B": "B [H,H,H]",
    "C": "C [H,E,0]",
    "D": "D [H,0,0]",
}
BOUNDARY_COLORS = {
    "A": (0.00, 0.86, 1.00),
    "B": (1.00, 0.82, 0.00),
    "C": (1.00, 0.00, 0.86),
    "D": (0.00, 0.78, 0.27),
}
MIN_AREA = 100
DEFAULT_FIELD = "r2_mixed_nuclei"
DEFAULT_REFERENCE = "A"
DEFAULT_COMPARISON = "C"
REVIEW_CATEGORIES = (
    "A appears to better approximate the nucleus",
    "C appears to better approximate the nucleus",
    "C appears to extend beyond the nucleus",
    "Possible merged objects",
    "Possible partial segmentation",
    "Possible non-nuclear detection",
    "Uncertain",
)
REVIEW_FILTERS = (
    "Random objects",
    "Small nuclear masks",
    "Large nuclear masks",
    "Elongated nuclear masks",
    "Round nuclear masks",
    "High A-C overlap",
    "Low A-C overlap",
    "Large C expansion",
    "Minimal C expansion",
    "Potential merged objects",
    "Potential red-blood-cell-like objects",
    "Unmatched objects",
)
MEASUREMENT_ROWS = (
    "Object ID",
    "Area (µm²)",
    "Equivalent diameter (µm)",
    "Eccentricity",
    "Circularity",
    "Mean hematoxylin OD",
    "Mean eosin OD",
)
PAIR_ROWS = (
    "IoU",
    "Reference containment (%)",
    "Comparison containment (%)",
    "Area difference (µm²)",
    "Area ratio",
    "Equivalent radial expansion (µm)",
    "Matching status",
    "Best-overlap candidate",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def crop_path(field: str, root: Path | None = None) -> Path:
    root = project_root() if root is None else Path(root)
    return root / "experiments" / "resolution_compare" / "crops" / f"{field}_40x.png"


def mask_path(field: str, experiment: str, root: Path | None = None) -> Path:
    root = project_root() if root is None else Path(root)
    if experiment == "A":
        return root / "experiments" / "stain_compare" / "masks" / f"{field}_rgb_masks.npy"
    if experiment == "B":
        return root / "experiments" / "stain_compare" / "masks" / f"{field}_hematoxylin_masks.npy"
    if experiment in {"C", "D"}:
        return root / "experiments" / "nuclear_vs_cell" / "masks" / f"{field}_{experiment}_masks.npy"
    raise ValueError(f"Unknown experiment {experiment}")


def review_notes_path(root: Path | None = None) -> Path:
    root = project_root() if root is None else Path(root)
    return root / "results" / "annotations" / "segmentation_review" / "review_notes.csv"


def export_dir(root: Path | None = None) -> Path:
    root = project_root() if root is None else Path(root)
    return root / "figures" / "12_nuclear_vs_whole_cell" / "napari_examples"


def filter_field(rgb: np.ndarray, masks: np.ndarray, min_area: int = MIN_AREA) -> np.ndarray:
    """Keep tissue-centroid objects of at least min_area and relabel from 1."""
    tissue = tissue_mask(rgb)
    keep = np.zeros_like(masks, dtype=np.uint32)
    next_label = 1
    for region in regionprops(masks):
        y, x = region.centroid
        yi, xi = int(round(y)), int(round(x))
        if 0 <= yi < rgb.shape[0] and 0 <= xi < rgb.shape[1] and tissue[yi, xi] and region.area >= min_area:
            keep[masks == region.label] = next_label
            next_label += 1
    return keep


def load_rgb_field(field: str, root: Path | None = None) -> np.ndarray:
    path = crop_path(field, root)
    if not path.exists():
        raise FileNotFoundError(f"Missing comparison field image: {path}")
    return np.array(Image.open(path).convert("RGB"))


def load_experiment_mask(field: str, experiment: str, rgb: np.ndarray, root: Path | None = None) -> np.ndarray:
    path = mask_path(field, experiment, root)
    if not path.exists():
        raise FileNotFoundError(f"Missing Experiment {experiment} mask for {field}: {path}")
    raw = np.load(path)
    if raw.shape != rgb.shape[:2]:
        raise ValueError(f"Mask shape {raw.shape} does not match image {rgb.shape[:2]} for {field} {experiment}")
    return filter_field(rgb, raw)


def rbc_like_flags(rgb: np.ndarray, masks: np.ndarray) -> pd.DataFrame:
    """Provisional red-dominant color screen. Not a confirmed red-cell label."""
    rows = []
    for region in regionprops(masks):
        pix = rgb[masks == region.label]
        red, green, blue = pix.mean(axis=0)
        rbc_like = bool(red > 140 and red > green + 15 and red > blue + 15 and blue > 80)
        rows.append({"label": int(region.label), "rbc_like": rbc_like, "mean_r": float(red)})
    return pd.DataFrame(rows)


def object_measurements(
    masks: np.ndarray,
    rgb: np.ndarray,
    stains: dict[str, np.ndarray],
    experiment: str,
    mpp: float = MPP_UM,
) -> pd.DataFrame:
    rows = []
    h = stains["hematoxylin_od"]
    e = stains["eosin_od"]
    rbc = rbc_like_flags(rgb, masks)
    rbc_map = dict(zip(rbc["label"], rbc["rbc_like"])) if not rbc.empty else {}
    for region in regionprops(masks):
        area_um2 = float(region.area) * mpp ** 2
        peri_px = float(region.perimeter) if region.perimeter else np.nan
        major = float(getattr(region, "axis_major_length", region.major_axis_length) or np.nan)
        minor = float(getattr(region, "axis_minor_length", region.minor_axis_length) or np.nan)
        aspect = major / minor if minor and minor > 0 else np.nan
        mask = masks == region.label
        rows.append(
            {
                "label": int(region.label),
                "experiment": experiment,
                "area_px": int(region.area),
                "area_um2": area_um2,
                "equivalent_diameter_um": float(np.asarray(equivalent_diameter_um(area_um2))),
                "perimeter_um": peri_px * mpp if np.isfinite(peri_px) else np.nan,
                "eccentricity": float(region.eccentricity),
                "aspect_ratio": float(aspect) if np.isfinite(aspect) else np.nan,
                "circularity": float(np.asarray(circularity(region.area, peri_px))) if peri_px and peri_px > 0 else np.nan,
                "solidity": float(region.solidity),
                "hematoxylin_od_mean": float(h[mask].mean()),
                "eosin_od_mean": float(e[mask].mean()),
                "centroid_y": float(region.centroid[0]),
                "centroid_x": float(region.centroid[1]),
                "rbc_like": bool(rbc_map.get(int(region.label), False)),
            }
        )
    return pd.DataFrame(rows)


def boundary_image(masks: np.ndarray, thickness: int = 1) -> np.ndarray:
    boundaries = find_boundaries(masks, mode="outer")
    if thickness > 1:
        boundaries = binary_dilation(boundaries, disk(int(thickness) - 1))
    return boundaries.astype(np.uint8)


def additional_pixel_masks(mask_ref: np.ndarray, mask_cmp: np.ndarray) -> dict[str, np.ndarray]:
    ref = mask_ref > 0
    cmp = mask_cmp > 0
    return {
        "shared": (ref & cmp).astype(np.uint8),
        "comparison_only": (cmp & ~ref).astype(np.uint8),
        "reference_only": (ref & ~cmp).astype(np.uint8),
    }


def pair_key(reference: str, comparison: str) -> str:
    return f"{reference}_vs_{comparison}"


def labels_of(masks: np.ndarray) -> list[int]:
    return [int(x) for x in np.unique(masks) if x > 0]


def load_field_bundle(field: str, root: Path | None = None, mpp: float = MPP_UM) -> dict[str, Any]:
    if field not in FIELDS:
        raise ValueError(f"Unknown field {field}. Choose one of {FIELDS}")
    root = project_root() if root is None else Path(root)
    rgb = load_rgb_field(field, root)
    inputs = cellpose_inputs(rgb)
    stains = {
        "hematoxylin_od": inputs["hematoxylin_od"],
        "eosin_od": inputs["eosin_od"],
        "display_hematoxylin": percentile_scale(inputs["hematoxylin_od"]),
        "display_eosin": percentile_scale(inputs["eosin_od"]),
    }
    masks = {exp: load_experiment_mask(field, exp, rgb, root) for exp in EXPERIMENTS}
    objects = {exp: object_measurements(masks[exp], rgb, stains, exp, mpp=mpp) for exp in EXPERIMENTS}
    overlaps = {}
    matches = {}
    containment = {}
    for left in EXPERIMENTS:
        for right in EXPERIMENTS:
            if left == right:
                continue
            key = pair_key(left, right)
            table = overlap_table(masks[left], masks[right], mpp=mpp)
            overlaps[key] = table
            matches[key] = match_label_images(masks[left], masks[right], min_iou=0.5, mpp=mpp, overlaps=table)
            containment[key] = containment_candidates(table, min_frac_a_in_b=0.5)
    return {
        "field": field,
        "root": root,
        "rgb": rgb,
        "stains": stains,
        "inputs": inputs,
        "masks": masks,
        "objects": objects,
        "overlaps": overlaps,
        "matches": matches,
        "containment": containment,
        "tissue": tissue_mask(rgb),
        "mpp": mpp,
        "shape": rgb.shape[:2],
    }


def lookup_object(bundle: dict[str, Any], experiment: str, label: int) -> pd.Series | None:
    table = bundle["objects"][experiment]
    if table.empty or label <= 0:
        return None
    hit = table[table.label == int(label)]
    if hit.empty:
        return None
    return hit.iloc[0]


def _overlap_row(overlaps: pd.DataFrame, label_a: int, label_b: int) -> pd.Series | None:
    if overlaps is None or overlaps.empty:
        return None
    hit = overlaps[(overlaps.label_a == int(label_a)) & (overlaps.label_b == int(label_b))]
    if hit.empty:
        return None
    return hit.iloc[0]


def correspondence(
    bundle: dict[str, Any],
    reference: str,
    comparison: str,
    reference_label: int,
) -> dict[str, Any]:
    """Return IoU match, containment candidates, and ambiguity for one object.

    Missing matches stay unmatched. Correspondence is never forced.
    """
    key = pair_key(reference, comparison)
    matches = bundle["matches"][key]["matches"]
    unmatched = set(bundle["matches"][key]["unmatched_a"])
    contain = bundle["containment"][key]
    overlaps = bundle["overlaps"][key]
    iou_label = None
    if matches is not None and not matches.empty:
        hit = matches[matches.label_a == int(reference_label)]
        if not hit.empty:
            iou_label = int(hit.iloc[0].label_b)
    contain_rows = contain[contain.label_a == int(reference_label)] if contain is not None and not contain.empty else pd.DataFrame()
    contain_labels = [int(x) for x in contain_rows.label_b.tolist()] if not contain_rows.empty else []
    contain_merge = bool((not contain_rows.empty) and (contain_rows.n_a_for_b > 1).any())
    contain_split = bool((not contain_rows.empty) and (contain_rows.n_b_for_a > 1).any())
    overlap_rows = (
        overlaps[(overlaps.label_a == int(reference_label)) & (overlaps.iou >= 0.1)]
        if overlaps is not None and not overlaps.empty
        else pd.DataFrame()
    )
    partners = [int(x) for x in overlap_rows.label_b.tolist()] if not overlap_rows.empty else []
    n_ref_for_cmp = 0
    if iou_label is not None and overlaps is not None and not overlaps.empty:
        n_ref_for_cmp = int(((overlaps.label_b == iou_label) & (overlaps.iou >= 0.1)).sum())
    ambiguous = len(contain_labels) > 1 or len(partners) > 1 or n_ref_for_cmp > 1 or contain_merge or contain_split
    merge_split = "none"
    if (len(partners) > 1 or contain_split) and (n_ref_for_cmp > 1 or contain_merge):
        merge_split = "complex"
    elif len(partners) > 1 or contain_split:
        merge_split = "split"
    elif n_ref_for_cmp > 1 or contain_merge:
        merge_split = "merge"
    if iou_label is not None:
        status = "ambiguous IoU match" if ambiguous else "IoU match"
        pair = _overlap_row(overlaps, reference_label, iou_label)
    elif contain_labels:
        status = "containment candidate only" if not ambiguous else "ambiguous containment candidate"
        pair = _overlap_row(overlaps, reference_label, contain_labels[0]) if len(contain_labels) == 1 else None
    else:
        status = "unmatched"
        pair = None
    return {
        "reference": reference,
        "comparison": comparison,
        "reference_label": int(reference_label),
        "iou_label": iou_label,
        "containment_labels": contain_labels,
        "overlap_partners": partners,
        "status": status,
        "unmatched": int(reference_label) in unmatched and iou_label is None,
        "ambiguous": bool(ambiguous),
        "merge_split": merge_split,
        "pair": None if pair is None else pair.to_dict(),
        "containment_only": iou_label is None and bool(contain_labels),
    }


def corresponding_labels(
    bundle: dict[str, Any],
    source_experiment: str,
    source_label: int,
    reference: str = DEFAULT_REFERENCE,
) -> dict[str, int | None]:
    """Map a clicked object onto A-D using IoU matches. Missing stays None."""
    labels: dict[str, int | None] = {exp: None for exp in EXPERIMENTS}
    labels[source_experiment] = int(source_label)
    if source_experiment != reference:
        back = correspondence(bundle, source_experiment, reference, source_label)
        labels[reference] = back["iou_label"]
    ref_label = labels[reference]
    if ref_label is None:
        return labels
    for exp in EXPERIMENTS:
        if exp == reference:
            continue
        if labels[exp] is not None:
            continue
        labels[exp] = correspondence(bundle, reference, exp, ref_label)["iou_label"]
    return labels


def format_value(value: Any, digits: int = 3) -> str:
    if value is None:
        return "N/A"
    if isinstance(value, str):
        return value
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "N/A"
    if not np.isfinite(number):
        return "N/A"
    if abs(number - round(number)) < 1e-9 and abs(number) >= 10:
        return str(int(round(number)))
    return f"{number:.{digits}f}"


def inspector_table(bundle: dict[str, Any], labels: dict[str, int | None]) -> pd.DataFrame:
    rows = {name: {} for name in MEASUREMENT_ROWS}
    for exp in EXPERIMENTS:
        label = labels.get(exp)
        rec = lookup_object(bundle, exp, int(label)) if label else None
        if rec is None:
            for name in MEASUREMENT_ROWS:
                rows[name][exp] = "N/A"
            continue
        rows["Object ID"][exp] = str(int(rec.label))
        rows["Area (µm²)"][exp] = format_value(rec.area_um2)
        rows["Equivalent diameter (µm)"][exp] = format_value(rec.equivalent_diameter_um)
        rows["Eccentricity"][exp] = format_value(rec.eccentricity)
        rows["Circularity"][exp] = format_value(rec.circularity)
        rows["Mean hematoxylin OD"][exp] = format_value(rec.hematoxylin_od_mean, 4)
        rows["Mean eosin OD"][exp] = format_value(rec.eosin_od_mean, 4)
    return pd.DataFrame(rows).T.reset_index().rename(columns={"index": "Measurement"})


def best_overlap_candidate(bundle: dict[str, Any], reference: str, comparison: str, reference_label: int) -> dict[str, Any] | None:
    overlaps = bundle["overlaps"][pair_key(reference, comparison)]
    if overlaps is None or overlaps.empty:
        return None
    rows = overlaps[overlaps.label_a == int(reference_label)]
    if rows.empty:
        return None
    best = rows.sort_values(["iou", "intersection_px"], ascending=False).iloc[0]
    return best.to_dict()


def pairwise_summary(bundle: dict[str, Any], reference: str, comparison: str, reference_label: int) -> dict[str, str]:
    info = correspondence(bundle, reference, comparison, reference_label)
    pair = info["pair"]
    best = best_overlap_candidate(bundle, reference, comparison, reference_label)
    out = {name: "N/A" for name in PAIR_ROWS}
    if info["iou_label"] is not None and pair is not None:
        out["Matching status"] = info["status"]
        out["Best-overlap candidate"] = str(int(info["iou_label"]))
    elif best is not None:
        out["Matching status"] = (
            f"No IoU 0.50 match. Best candidate {comparison}{int(best['label_b'])} "
            f"has IoU {float(best['iou']):.3f}, below the matching threshold."
        )
        out["Best-overlap candidate"] = (
            f"{comparison}{int(best['label_b'])} (IoU {float(best['iou']):.3f}, below 0.50)"
        )
        pair = best
    else:
        out["Matching status"] = "Unmatched: no overlapping comparison object"
        return out
    area_ref = float(pair["area_a_um2"])
    area_cmp = float(pair["area_b_um2"])
    out["IoU"] = format_value(pair["iou"])
    out["Reference containment (%)"] = format_value(100.0 * pair["frac_a_in_b"], 1)
    out["Comparison containment (%)"] = format_value(100.0 * pair["frac_b_in_a"], 1)
    out["Area difference (µm²)"] = format_value(area_cmp - area_ref)
    out["Area ratio"] = format_value(pair.get("area_ratio_b_over_a", area_cmp / area_ref if area_ref else np.nan))
    out["Equivalent radial expansion (µm)"] = format_value(pair["equivalent_radial_expansion_um"])
    return out


def select_label_from_world(layer, world_position, masks: np.ndarray) -> int:
    return label_at_world(layer, world_position, masks)


def _queue_item(experiment: str, label: int) -> dict[str, int | str]:
    return {"experiment": experiment, "label": int(label)}


def review_queue(
    bundle: dict[str, Any],
    category: str,
    seed: int = 42,
    reference: str = DEFAULT_REFERENCE,
    comparison: str = DEFAULT_COMPARISON,
) -> list[dict[str, int | str]]:
    """Deterministic review lists for the selected experiment pair."""
    objects = bundle["objects"][reference].copy()
    if objects.empty and category not in {"Unmatched objects", "Potential red-blood-cell-like objects"}:
        return []
    labels = objects.label.astype(int).tolist() if not objects.empty else []
    pair_info = [correspondence(bundle, reference, comparison, lab) for lab in labels]
    pair_map = {item["reference_label"]: item for item in pair_info}
    if category == "Random objects":
        rng = np.random.default_rng(seed)
        order = rng.permutation(labels).tolist()
        return [_queue_item(reference, int(x)) for x in order]
    if category == "Small nuclear masks":
        cut = objects.equivalent_diameter_um.quantile(0.25)
        return [_queue_item(reference, int(x)) for x in objects.loc[objects.equivalent_diameter_um <= cut, "label"]]
    if category == "Large nuclear masks":
        cut = objects.equivalent_diameter_um.quantile(0.75)
        return [_queue_item(reference, int(x)) for x in objects.loc[objects.equivalent_diameter_um >= cut, "label"]]
    if category == "Elongated nuclear masks":
        cut = objects.eccentricity.quantile(0.75)
        return [_queue_item(reference, int(x)) for x in objects.loc[objects.eccentricity >= cut, "label"]]
    if category == "Round nuclear masks":
        cut = objects.eccentricity.quantile(0.25)
        return [_queue_item(reference, int(x)) for x in objects.loc[objects.eccentricity <= cut, "label"]]
    if category == "High A-C overlap":
        chosen = [lab for lab, item in pair_map.items() if item["pair"] and item["pair"]["iou"] >= 0.5]
        return [_queue_item(reference, lab) for lab in sorted(chosen)]
    if category == "Low A-C overlap":
        chosen = []
        for lab, item in pair_map.items():
            if item["iou_label"] is None:
                chosen.append(lab)
            elif item["pair"] and item["pair"]["iou"] < 0.35:
                chosen.append(lab)
        return [_queue_item(reference, lab) for lab in sorted(chosen)]
    if category == "Large C expansion":
        chosen = [
            lab
            for lab, item in pair_map.items()
            if item["pair"] and item["pair"]["equivalent_radial_expansion_um"] >= 0.8
        ]
        return [_queue_item(reference, lab) for lab in sorted(chosen)]
    if category == "Minimal C expansion":
        chosen = [
            lab
            for lab, item in pair_map.items()
            if item["pair"] and abs(item["pair"]["equivalent_radial_expansion_um"]) <= 0.2
        ]
        return [_queue_item(reference, lab) for lab in sorted(chosen)]
    if category == "Potential merged objects":
        return [
            _queue_item(reference, lab)
            for lab in sorted(lab for lab, item in pair_map.items() if item["merge_split"] in {"merge", "complex", "split"})
        ]
    if category == "Potential red-blood-cell-like objects":
        items = []
        seen = set()
        for exp in (reference, comparison):
            table = bundle["objects"][exp]
            if table.empty:
                continue
            for lab in table.loc[table.rbc_like, "label"].astype(int):
                key = (exp, int(lab))
                if key not in seen:
                    items.append(_queue_item(exp, int(lab)))
                    seen.add(key)
        return items
    if category == "Unmatched objects":
        items = [_queue_item(reference, lab) for lab in sorted(lab for lab, item in pair_map.items() if item["iou_label"] is None)]
        unmatched_cmp = bundle["matches"][pair_key(reference, comparison)]["unmatched_b"]
        items.extend(_queue_item(comparison, int(lab)) for lab in unmatched_cmp)
        return items
    raise ValueError(f"Unknown review category {category}")


def unmatched_image(bundle: dict[str, Any], reference: str, comparison: str) -> np.ndarray:
    info = bundle["matches"][pair_key(reference, comparison)]
    out = np.zeros(bundle["shape"], dtype=np.uint8)
    for lab in info["unmatched_a"]:
        out[bundle["masks"][reference] == int(lab)] = 1
    for lab in info["unmatched_b"]:
        out[bundle["masks"][comparison] == int(lab)] = 2
    return out


def merge_split_image(bundle: dict[str, Any], reference: str, comparison: str) -> np.ndarray:
    out = np.zeros(bundle["shape"], dtype=np.uint8)
    for lab in labels_of(bundle["masks"][reference]):
        info = correspondence(bundle, reference, comparison, lab)
        if info["merge_split"] != "none":
            out[bundle["masks"][reference] == lab] = 1
            if info["iou_label"] is not None:
                out[bundle["masks"][comparison] == int(info["iou_label"])] = 2
    return out


def rbc_image(bundle: dict[str, Any]) -> np.ndarray:
    out = np.zeros(bundle["shape"], dtype=np.uint8)
    for i, exp in enumerate(EXPERIMENTS, start=1):
        table = bundle["objects"][exp]
        if table.empty:
            continue
        for lab in table.loc[table.rbc_like, "label"].astype(int):
            out[bundle["masks"][exp] == int(lab)] = i
    return out


def crop_bounds(centroid_y: float, centroid_x: float, shape: tuple[int, int], pad_px: int) -> tuple[int, int, int, int]:
    y0 = max(0, int(round(centroid_y)) - pad_px)
    x0 = max(0, int(round(centroid_x)) - pad_px)
    y1 = min(shape[0], int(round(centroid_y)) + pad_px)
    x1 = min(shape[1], int(round(centroid_x)) + pad_px)
    return y0, y1, x0, x1


def overlay_boundaries(rgb: np.ndarray, masks: np.ndarray, color: tuple[int, int, int], thickness: int = 1) -> np.ndarray:
    out = rgb.copy()
    bounds = boundary_image(masks, thickness=thickness).astype(bool)
    out[bounds] = color
    return out


def draw_scale_bar(rgb: np.ndarray, length_um: float = 10.0, mpp: float = MPP_UM) -> np.ndarray:
    out = rgb.copy()
    length_px = max(1, int(round(length_um / mpp)))
    y = out.shape[0] - 8
    x0 = 8
    out[max(0, y - 1) : min(out.shape[0], y + 3), max(0, x0 - 1) : min(out.shape[1], x0 + length_px + 1)] = (0, 0, 0)
    out[y : y + 2, x0 : x0 + length_px] = (255, 255, 255)
    return out


def _rgb_color(experiment: str) -> tuple[int, int, int]:
    rgb = BOUNDARY_COLORS[experiment]
    return tuple(int(round(c * 255)) for c in rgb)


def preview_panels(
    bundle: dict[str, Any],
    labels: dict[str, int | None],
    pad_um: float = 16.0,
    reference: str = DEFAULT_REFERENCE,
    comparison: str = DEFAULT_COMPARISON,
) -> dict[str, np.ndarray]:
    source = next((e for e in (reference, comparison, *EXPERIMENTS) if labels.get(e)), None)
    rec = lookup_object(bundle, source, int(labels[source])) if source else None
    if rec is None:
        cy, cx = bundle["shape"][0] / 2, bundle["shape"][1] / 2
    else:
        cy, cx = rec.centroid_y, rec.centroid_x
    pad_px = max(16, int(round(pad_um / bundle["mpp"])))
    y0, y1, x0, x1 = crop_bounds(cy, cx, bundle["shape"], pad_px)
    rgb = bundle["rgb"][y0:y1, x0:x1]
    h = (bundle["stains"]["display_hematoxylin"][y0:y1, x0:x1] * 255).astype(np.uint8)
    e = (bundle["stains"]["display_eosin"][y0:y1, x0:x1] * 255).astype(np.uint8)
    mask_ref = bundle["masks"][reference][y0:y1, x0:x1]
    mask_cmp = bundle["masks"][comparison][y0:y1, x0:x1]
    ref_rgb = overlay_boundaries(rgb, mask_ref, _rgb_color(reference))
    cmp_rgb = overlay_boundaries(rgb, mask_cmp, _rgb_color(comparison))
    both = overlay_boundaries(ref_rgb, mask_cmp, _rgb_color(comparison))
    return {
        "Original H&E": draw_scale_bar(rgb, mpp=bundle["mpp"]),
        "Hematoxylin": draw_scale_bar(np.stack([h, h, h], axis=-1), mpp=bundle["mpp"]),
        "Eosin": draw_scale_bar(np.stack([e, e, e], axis=-1), mpp=bundle["mpp"]),
        f"Experiment {reference} boundary": draw_scale_bar(ref_rgb, mpp=bundle["mpp"]),
        f"Experiment {comparison} boundary": draw_scale_bar(cmp_rgb, mpp=bundle["mpp"]),
        f"Combined {reference} and {comparison}": draw_scale_bar(both, mpp=bundle["mpp"]),
    }


def export_comparison_figures(
    bundle: dict[str, Any],
    labels: dict[str, int | None],
    out_dir: Path | None = None,
    pad_um: float = 16.0,
    reference: str = DEFAULT_REFERENCE,
    comparison: str = DEFAULT_COMPARISON,
) -> dict[str, Path]:
    out_dir = export_dir(bundle["root"]) if out_dir is None else Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    source = reference if labels.get(reference) else next((e for e in EXPERIMENTS if labels.get(e)), None)
    if source is None:
        rec_y, rec_x = bundle["shape"][0] / 2, bundle["shape"][1] / 2
        tag = "field"
    else:
        rec = lookup_object(bundle, source, int(labels[source]))
        rec_y, rec_x = rec.centroid_y, rec.centroid_x
        tag = f"{source}{int(labels[source])}"
    pad_px = max(16, int(round(pad_um / bundle["mpp"])))
    y0, y1, x0, x1 = crop_bounds(rec_y, rec_x, bundle["shape"], pad_px)
    rgb = bundle["rgb"][y0:y1, x0:x1]
    mask_ref = bundle["masks"][reference][y0:y1, x0:x1]
    mask_cmp = bundle["masks"][comparison][y0:y1, x0:x1]
    extras = additional_pixel_masks(mask_ref, mask_cmp)
    clean = draw_scale_bar(rgb, mpp=bundle["mpp"])
    annotated = overlay_boundaries(rgb, mask_ref, _rgb_color(reference))
    annotated = overlay_boundaries(annotated, mask_cmp, _rgb_color(comparison))
    extra = annotated.copy()
    extra[extras["comparison_only"].astype(bool)] = (
        0.55 * extra[extras["comparison_only"].astype(bool)] + 0.45 * np.array(_rgb_color(comparison))
    ).astype(np.uint8)
    extra = overlay_boundaries(extra, mask_ref, _rgb_color(reference))
    extra = overlay_boundaries(extra, mask_cmp, _rgb_color(comparison))
    annotated = draw_scale_bar(annotated, mpp=bundle["mpp"])
    extra = draw_scale_bar(extra, mpp=bundle["mpp"])
    stem = f"{bundle['field']}_{reference}{comparison}_{tag}"
    paths = {
        "clean": out_dir / f"{stem}_he_clean.png",
        "annotated": out_dir / f"{stem}_boundaries.png",
        "additional": out_dir / f"{stem}_additional_pixels.png",
    }
    Image.fromarray(clean).save(paths["clean"])
    Image.fromarray(annotated).save(paths["annotated"])
    Image.fromarray(extra).save(paths["additional"])
    return paths


def load_review_notes(path: Path | None = None, root: Path | None = None) -> pd.DataFrame:
    path = review_notes_path(root) if path is None else Path(path)
    columns = [
        "field_id",
        "experiment_pair",
        "reference_object_id",
        "comparison_object_id",
        "object_ids",
        "review_category",
        "notes",
        "timestamp",
    ]
    if not path.exists():
        return pd.DataFrame(columns=columns)
    return pd.read_csv(path)


def save_review_note(
    field_id: str,
    experiment_pair: str,
    object_ids: dict[str, int | None],
    review_category: str,
    notes: str = "",
    path: Path | None = None,
    root: Path | None = None,
) -> Path:
    path = review_notes_path(root) if path is None else Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    current = load_review_notes(path)
    ref, cmp = experiment_pair.split("_vs_")
    row = {
        "field_id": field_id,
        "experiment_pair": experiment_pair,
        "reference_object_id": object_ids.get(ref),
        "comparison_object_id": object_ids.get(cmp),
        "object_ids": ";".join(f"{exp}:{object_ids.get(exp) if object_ids.get(exp) is not None else 'NA'}" for exp in EXPERIMENTS),
        "review_category": review_category,
        "notes": notes,
        "timestamp": utc_now(),
    }
    updated = pd.concat([current, pd.DataFrame([row])], ignore_index=True)
    updated.to_csv(path, index=False)
    return path


def iou_containment_examples() -> pd.DataFrame:
    """Geometric IoU and containment values used by the Notebook 12 illustration."""

    def metrics(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
        inter = np.logical_and(a, b).sum()
        union = np.logical_or(a, b).sum()
        iou = float(inter / union) if union else 0.0
        ca = float(inter / a.sum()) if a.sum() else 0.0
        cb = float(inter / b.sum()) if b.sum() else 0.0
        return iou, ca, cb

    rows = []
    a = np.zeros((40, 40), dtype=bool)
    b = np.zeros((40, 40), dtype=bool)
    a[10:30, 10:30] = True
    b[10:30, 10:30] = True
    iou, ca, cb = metrics(a, b)
    rows.append({"case": "Identical masks", "iou": iou, "frac_a_in_b": ca, "frac_b_in_a": cb})
    a[:] = False
    b[:] = False
    a[14:26, 14:26] = True
    b[8:32, 8:32] = True
    iou, ca, cb = metrics(a, b)
    rows.append({"case": "Larger mask contains smaller mask", "iou": iou, "frac_a_in_b": ca, "frac_b_in_a": cb})
    a[:] = False
    b[:] = False
    a[10:28, 8:26] = True
    b[10:28, 16:34] = True
    iou, ca, cb = metrics(a, b)
    rows.append({"case": "Partial overlap", "iou": iou, "frac_a_in_b": ca, "frac_b_in_a": cb})
    a[:] = False
    b[:] = False
    a[6:18, 6:18] = True
    b[22:34, 22:34] = True
    iou, ca, cb = metrics(a, b)
    rows.append({"case": "No overlap", "iou": iou, "frac_a_in_b": ca, "frac_b_in_a": cb})
    return pd.DataFrame(rows)


def matching_percentages(root: Path | None = None) -> pd.DataFrame:
    """Field-level and pooled A-to-C matching percentages from saved tables."""
    root = project_root() if root is None else Path(root)
    path = root / "figures" / "12_nuclear_vs_whole_cell" / "tables" / "four_experiment_iou_sensitivity.csv"
    table = pd.read_csv(path)
    rows = []
    for min_iou in (0.3, 0.5, 0.7):
        sub = table[(table.pair == "A_vs_C") & (table.min_iou == min_iou)]
        rows.append(
            {
                "min_iou": min_iou,
                "median_field_pct": float(sub.pct_left_retained.median()),
                "pooled_pct": float(100.0 * sub.n_matches.sum() / sub.n_left.sum()),
                "n_matches": int(sub.n_matches.sum()),
                "n_left": int(sub.n_left.sum()),
                "excluding_blood_rich_field": False,
            }
        )
        excl = sub[sub.field != "r1_sparse_rbc"]
        rows.append(
            {
                "min_iou": min_iou,
                "median_field_pct": float(excl.pct_left_retained.median()),
                "pooled_pct": float(100.0 * excl.n_matches.sum() / excl.n_left.sum()),
                "n_matches": int(excl.n_matches.sum()),
                "n_left": int(excl.n_left.sum()),
                "excluding_blood_rich_field": True,
            }
        )
    return pd.DataFrame(rows)
