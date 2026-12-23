"""Manual nuclear morphology annotation storage, sampling, and agreement.

Annotations are independent human judgments. They are not Leiden cluster IDs
and they are not pathologist-confirmed cell types. Files stay local.

Current records are keyed by object_id, reviewer_id, review_pass, and
protocol_version so a repeated blinded review cannot overwrite the first pass.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from he_mini.paths import project_root

PROTOCOL_VERSION = "morphology_qc_v1"
MORPHOLOGY_CATEGORIES = [
    "small_round_dark",
    "large_round_or_oval",
    "elongated_or_spindle",
    "uncertain_or_ambiguous",
    "artifact_or_segmentation_failure",
]
MORPHOLOGY_LABELS = {
    "small_round_dark": "Small round dark nucleus",
    "large_round_or_oval": "Large round or oval nucleus",
    "elongated_or_spindle": "Elongated or spindle-shaped nucleus",
    "uncertain_or_ambiguous": "Uncertain or ambiguous morphology",
    "artifact_or_segmentation_failure": "Artifact or segmentation failure",
}
SEGMENTATION_QC = [
    "acceptable",
    "partial_or_undersized",
    "merged_nuclei",
    "over_segmented",
    "false_positive",
    "other_artifact",
    "uncertain",
]
SEGMENTATION_QC_LABELS = {
    "acceptable": "Acceptable",
    "partial_or_undersized": "Partial nuclear mask",
    "merged_nuclei": "Merged nuclei",
    "over_segmented": "Split nucleus",
    "false_positive": "Non-nuclear object",
    "other_artifact": "Other artifact",
    "uncertain": "Uncertain segmentation",
}
CONFIDENCE_LEVELS = ["high", "medium", "low"]
SHAPE_ATTRIBUTES = ["round", "oval", "elongated", "irregular", "uncertain"]
SIZE_ATTRIBUTES = ["small", "medium", "large", "uncertain"]
STAIN_ATTRIBUTES = ["light", "intermediate", "dark", "uncertain"]
TRAINING_MORPHOLOGY = {
    "small_round_dark",
    "large_round_or_oval",
    "elongated_or_spindle",
}
BLOCK_GRID = 8
PILOT_PER_ROI = 50
REPEAT_N = 20
SUPPLEMENTAL_N = 40
RANDOM_SEED = 42
ANNOTATION_KEY = ["object_id", "reviewer_id", "review_pass", "protocol_version"]
OPTIONAL_ATTRIBUTE_COLUMNS = ["shape_attribute", "size_attribute", "stain_attribute"]


class MissingAnnotationQueue(FileNotFoundError):
    """Raised when a requested annotation queue has not been generated."""


def annotation_root(root: Path | None = None) -> Path:
    root = project_root() if root is None else Path(root)
    path = root / "results" / "annotations" / "nuclear_morphology"
    path.mkdir(parents=True, exist_ok=True)
    return path


def current_path(root: Path | None = None) -> Path:
    return annotation_root(root) / "annotations_current.csv"


def history_path(root: Path | None = None) -> Path:
    return annotation_root(root) / "annotations_history.jsonl"


def session_path(root: Path | None = None) -> Path:
    return annotation_root(root) / "session_state.json"


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def empty_annotation_table() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "object_id",
            "roi_id",
            "label",
            "morphology_annotation",
            "segmentation_qc",
            "annotation_confidence",
            "reviewer_id",
            "timestamp",
            "notes",
            "protocol_version",
            "review_pass",
            "spatial_block_id",
            "sample_set",
            *OPTIONAL_ATTRIBUTE_COLUMNS,
        ]
    )


def _normalize_table(table: pd.DataFrame) -> pd.DataFrame:
    if table.empty:
        return empty_annotation_table()
    work = table.copy()
    work["object_id"] = work["object_id"].astype(str)
    if "reviewer_id" not in work.columns:
        work["reviewer_id"] = "reviewer"
    work["reviewer_id"] = work["reviewer_id"].fillna("reviewer").astype(str)
    if "review_pass" not in work.columns:
        work["review_pass"] = 1
    work["review_pass"] = work["review_pass"].fillna(1).astype(int)
    if "protocol_version" not in work.columns:
        work["protocol_version"] = PROTOCOL_VERSION
    work["protocol_version"] = work["protocol_version"].fillna(PROTOCOL_VERSION).astype(str)
    for column in OPTIONAL_ATTRIBUTE_COLUMNS:
        if column not in work.columns:
            work[column] = ""
        work[column] = work[column].fillna("")
    return work


def load_current_annotations(root: Path | None = None) -> pd.DataFrame:
    path = current_path(root)
    if not path.exists():
        return empty_annotation_table()
    return _normalize_table(pd.read_csv(path))


def annotation_key(record: dict) -> tuple[str, str, int, str]:
    return (
        str(record["object_id"]),
        str(record.get("reviewer_id") or "reviewer"),
        int(record.get("review_pass") or 1),
        str(record.get("protocol_version") or PROTOCOL_VERSION),
    )


def lookup_annotation(
    table: pd.DataFrame,
    object_id: str,
    reviewer_id: str,
    review_pass: int,
    protocol_version: str = PROTOCOL_VERSION,
) -> pd.Series | None:
    if table.empty:
        return None
    work = _normalize_table(table)
    hit = work[
        (work.object_id == str(object_id))
        & (work.reviewer_id == str(reviewer_id))
        & (work.review_pass == int(review_pass))
        & (work.protocol_version == str(protocol_version))
    ]
    if hit.empty:
        return None
    return hit.iloc[0]


def _append_history(record: dict, root: Path | None = None) -> None:
    path = history_path(root)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=True) + "\n")


def _payload_from_record(record: dict, review_pass: int = 1) -> dict:
    required = ["object_id", "roi_id", "label", "morphology_annotation", "segmentation_qc"]
    missing = [key for key in required if key not in record or record[key] in (None, "")]
    if missing:
        raise ValueError(f"Missing annotation fields: {missing}")
    if record["morphology_annotation"] not in MORPHOLOGY_CATEGORIES:
        raise ValueError(f"Unknown morphology category: {record['morphology_annotation']}")
    if record["segmentation_qc"] not in SEGMENTATION_QC:
        raise ValueError(f"Unknown segmentation QC category: {record['segmentation_qc']}")
    payload = {
        "object_id": str(record["object_id"]),
        "roi_id": str(record["roi_id"]),
        "label": int(record["label"]),
        "morphology_annotation": record["morphology_annotation"],
        "segmentation_qc": record["segmentation_qc"],
        "annotation_confidence": record.get("annotation_confidence") or "",
        "reviewer_id": record.get("reviewer_id") or "reviewer",
        "timestamp": record.get("timestamp") or utc_now(),
        "notes": record.get("notes") or "",
        "protocol_version": record.get("protocol_version") or PROTOCOL_VERSION,
        "review_pass": int(record.get("review_pass") or review_pass),
        "spatial_block_id": record.get("spatial_block_id") or "",
        "sample_set": record.get("sample_set") or "",
        "shape_attribute": record.get("shape_attribute") or "",
        "size_attribute": record.get("size_attribute") or "",
        "stain_attribute": record.get("stain_attribute") or "",
    }
    return payload


def _mask_key(table: pd.DataFrame, key: tuple[str, str, int, str]) -> pd.Series:
    work = _normalize_table(table)
    object_id, reviewer_id, review_pass, protocol_version = key
    return (
        (work.object_id == object_id)
        & (work.reviewer_id == reviewer_id)
        & (work.review_pass == review_pass)
        & (work.protocol_version == protocol_version)
    )


def save_annotation(record: dict, root: Path | None = None, review_pass: int = 1) -> pd.DataFrame:
    """Insert or revise one annotation for a specific review pass."""
    current = load_current_annotations(root)
    payload = _payload_from_record(record, review_pass=review_pass)
    key = annotation_key(payload)
    existing = lookup_annotation(current, *key)
    if existing is not None:
        for column in OPTIONAL_ATTRIBUTE_COLUMNS:
            if not payload.get(column):
                previous = existing.get(column)
                payload[column] = "" if pd.isna(previous) else str(previous)
    history = dict(payload)
    history["action"] = "revise" if existing is not None else "create"
    if existing is not None:
        history["previous"] = existing.to_dict()
    _append_history(history, root)
    if not current.empty:
        current = current.loc[~_mask_key(current, key)].copy()
    current = pd.concat([current, pd.DataFrame([payload])], ignore_index=True)
    current.to_csv(current_path(root), index=False)
    return current


def delete_annotation(
    object_id: str,
    reviewer_id: str,
    review_pass: int,
    protocol_version: str = PROTOCOL_VERSION,
    root: Path | None = None,
) -> pd.DataFrame:
    """Remove one review-pass record. Used when undoing a newly created annotation."""
    current = load_current_annotations(root)
    key = (str(object_id), str(reviewer_id), int(review_pass), str(protocol_version))
    existing = lookup_annotation(current, *key)
    if existing is None:
        return current
    history = existing.to_dict()
    history["action"] = "undo_create"
    _append_history(history, root)
    current = current.loc[~_mask_key(current, key)].copy()
    current.to_csv(current_path(root), index=False)
    return current


def restore_annotation(previous: dict | None, current_record: dict, root: Path | None = None) -> pd.DataFrame:
    """Undo a create or a revision while preserving history."""
    if previous is None:
        return delete_annotation(
            current_record["object_id"],
            current_record.get("reviewer_id") or "reviewer",
            int(current_record.get("review_pass") or 1),
            current_record.get("protocol_version") or PROTOCOL_VERSION,
            root=root,
        )
    restored = dict(previous)
    restored["timestamp"] = utc_now()
    history = dict(restored)
    history["action"] = "undo_revise"
    history["undone"] = current_record
    _append_history(history, root)
    current = load_current_annotations(root)
    key = annotation_key(restored)
    if not current.empty:
        current = current.loc[~_mask_key(current, key)].copy()
    current = pd.concat([current, pd.DataFrame([_payload_from_record(restored)])], ignore_index=True)
    current.to_csv(current_path(root), index=False)
    return current


def session_key(
    reviewer_id: str,
    roi_id: str,
    sample_set: str,
    protocol_version: str = PROTOCOL_VERSION,
    review_pass: int = 1,
) -> str:
    return "|".join([str(reviewer_id), str(roi_id), str(sample_set), str(protocol_version), str(int(review_pass))])


def save_session_state(state: dict, root: Path | None = None) -> Path:
    path = session_path(root)
    stored = load_session_state(root)
    sessions = stored.get("sessions", {})
    key = session_key(
        state.get("reviewer_id") or "reviewer",
        state.get("roi_id") or "",
        state.get("sample_set") or "",
        state.get("protocol_version") or PROTOCOL_VERSION,
        int(state.get("review_pass") or 1),
    )
    sessions[key] = state
    path.write_text(json.dumps({"sessions": sessions}, indent=2), encoding="utf-8")
    return path


def load_session_state(root: Path | None = None) -> dict:
    path = session_path(root)
    if not path.exists():
        return {"sessions": {}}
    payload = json.loads(path.read_text(encoding="utf-8"))
    if "sessions" not in payload:
        # Backward-compatible single-session file.
        return {"sessions": {}, "legacy": payload}
    return payload


def load_session_for(
    reviewer_id: str,
    roi_id: str,
    sample_set: str,
    protocol_version: str = PROTOCOL_VERSION,
    review_pass: int = 1,
    root: Path | None = None,
) -> dict:
    stored = load_session_state(root)
    key = session_key(reviewer_id, roi_id, sample_set, protocol_version, review_pass)
    if key in stored.get("sessions", {}):
        return stored["sessions"][key]
    legacy = stored.get("legacy") or {}
    if (
        legacy.get("roi_id") == roi_id
        and legacy.get("sample_set") == sample_set
        and (legacy.get("reviewer_id") or "reviewer") == reviewer_id
    ):
        return legacy
    return {}


def queue_path(sample_set: str, root: Path | None = None) -> Path:
    return annotation_root(root) / f"{sample_set}_nuclei.csv"


def load_annotation_queue(
    sample_set: str,
    roi_id: str,
    clustered: pd.DataFrame,
    root: Path | None = None,
    allow_full_roi: bool = False,
) -> pd.DataFrame:
    """Load a named queue. Full-ROI review requires an explicit mode."""
    if sample_set == "roi_all":
        if not allow_full_roi:
            raise MissingAnnotationQueue(
                "Full-ROI review is available only when sample_set='roi_all' is selected explicitly."
            )
        fallback = clustered[clustered.roi_id == roi_id].copy()
        fallback["sample_set"] = "roi_all"
        fallback["spatial_block_id"] = ""
        return fallback.reset_index(drop=True)
    path = queue_path(sample_set, root)
    if not path.exists():
        raise MissingAnnotationQueue(
            f"Annotation queue '{sample_set}' was not found at {path}. "
            "Run python scripts/prepare_annotation_sets.py, or launch with --sample-set roi_all "
            "only if you intentionally want to review the entire ROI."
        )
    sample = pd.read_csv(path)
    sample = sample[sample.roi_id == roi_id].copy()
    merged = sample.merge(clustered, on=["object_id", "roi_id", "label"], how="left", suffixes=("", "_feat"))
    return merged.reset_index(drop=True)


QUEUE_DISPLAY_COLUMNS = (
    "object_id",
    "roi_id",
    "label",
    "centroid_y",
    "centroid_x",
    "spatial_block_id",
    "sample_set",
)


def load_annotation_queue_lite(
    sample_set: str,
    roi_id: str,
    root: Path | None = None,
    allow_full_roi: bool = False,
) -> pd.DataFrame:
    """Load only the identifiers and centroids needed for blinded annotation."""
    root = project_root() if root is None else Path(root)
    if sample_set == "roi_all":
        if not allow_full_roi:
            raise MissingAnnotationQueue(
                "Full-ROI review is available only when sample_set='roi_all' is selected explicitly."
            )
        path = root / "results" / "clustering" / "eligible_with_clusters.csv"
        table = pd.read_csv(path, usecols=["object_id", "roi_id", "label", "centroid_y", "centroid_x"])
        table = table[table.roi_id == roi_id].copy()
        table["sample_set"] = "roi_all"
        table["spatial_block_id"] = ""
        return table.reset_index(drop=True)
    path = queue_path(sample_set, root)
    if not path.exists():
        raise MissingAnnotationQueue(
            f"Annotation queue '{sample_set}' was not found at {path}. "
            "Run python scripts/prepare_annotation_sets.py, or launch with --sample-set roi_all "
            "only if you intentionally want to review the entire ROI."
        )
    sample = pd.read_csv(path)
    sample = sample[sample.roi_id == roi_id].copy()
    keep = [column for column in QUEUE_DISPLAY_COLUMNS if column in sample.columns]
    return sample[keep].reset_index(drop=True)


def should_reveal_previous_answers(blinded: bool, review_pass: int) -> bool:
    """Repeated blinded review must not show an earlier pass."""
    return not (bool(blinded) and int(review_pass) > 1)


def pair_repeat_annotations(
    table: pd.DataFrame,
    reviewer_id: str,
    protocol_version: str = PROTOCOL_VERSION,
    first_pass: int = 1,
    second_pass: int = 2,
) -> pd.DataFrame:
    work = _normalize_table(table)
    left = work[
        (work.reviewer_id == reviewer_id)
        & (work.protocol_version == protocol_version)
        & (work.review_pass == first_pass)
    ]
    right = work[
        (work.reviewer_id == reviewer_id)
        & (work.protocol_version == protocol_version)
        & (work.review_pass == second_pass)
    ]
    return left.merge(right, on="object_id", suffixes=("_pass1", "_pass2"))


def assign_spatial_blocks(
    table: pd.DataFrame,
    grid: int = BLOCK_GRID,
    image_size: int = 4096,
) -> pd.DataFrame:
    """Assign spatial block IDs from ROI centroids. Blocks support later spatial splits."""
    work = table.copy()
    row = np.clip((work["centroid_y"].to_numpy(dtype=float) / image_size * grid).astype(int), 0, grid - 1)
    col = np.clip((work["centroid_x"].to_numpy(dtype=float) / image_size * grid).astype(int), 0, grid - 1)
    work["spatial_block_row"] = row
    work["spatial_block_col"] = col
    work["spatial_block_id"] = [
        f"{roi}_r{r}_c{c}" for roi, r, c in zip(work["roi_id"], row, col)
    ]
    return work


def reserved_evaluation_blocks(grid: int = BLOCK_GRID) -> list[str]:
    """Reserve a checkerboard of blocks before model development."""
    reserved = []
    for roi in ("ROI_1", "ROI_2"):
        for r in range(grid):
            for c in range(grid):
                if (r + c) % 2 == 1:
                    reserved.append(f"{roi}_r{r}_c{c}")
    return reserved


def spatially_distributed_sample(
    table: pd.DataFrame,
    n_per_roi: int = PILOT_PER_ROI,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Sample nuclei across occupied spatial blocks without using morphology features."""
    rng = np.random.default_rng(seed)
    work = assign_spatial_blocks(table)
    reserved = set(reserved_evaluation_blocks())
    work = work[~work["spatial_block_id"].isin(reserved)].copy()
    picked = []
    for roi, sub in work.groupby("roi_id"):
        blocks = list(sub["spatial_block_id"].unique())
        rng.shuffle(blocks)
        chosen_idx = []
        block_members = {block: sub.index[sub.spatial_block_id == block].to_numpy() for block in blocks}
        for members in block_members.values():
            rng.shuffle(members)
        remaining = n_per_roi
        cursor = {block: 0 for block in blocks}
        while remaining > 0 and any(cursor[b] < len(block_members[b]) for b in blocks):
            for block in blocks:
                if remaining <= 0:
                    break
                pos = cursor[block]
                if pos < len(block_members[block]):
                    chosen_idx.append(int(block_members[block][pos]))
                    cursor[block] = pos + 1
                    remaining -= 1
        picked.append(work.loc[chosen_idx])
    sample = pd.concat(picked, ignore_index=True)
    sample["sample_set"] = "pilot_random"
    return sample


def supplemental_review_set(
    table: pd.DataFrame,
    exclude_ids: set[str],
    n: int = SUPPLEMENTAL_N,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Optional difficult-example set. Kept separate from the random evaluation sample."""
    rng = np.random.default_rng(seed + 1)
    work = assign_spatial_blocks(table)
    reserved = set(reserved_evaluation_blocks())
    work = work[~work["spatial_block_id"].isin(reserved)].copy()
    work = work[~work["object_id"].isin(exclude_ids)].copy()
    pools = []
    if "haralick_low_support" in work.columns:
        pools.append(work[work["haralick_low_support"].astype(bool)])
    if "solidity" in work.columns:
        pools.append(work[work["solidity"] <= work["solidity"].quantile(0.05)])
    if "area_um2" in work.columns:
        pools.append(work[work["area_um2"] >= work["area_um2"].quantile(0.98)])
        pools.append(work[work["area_um2"] <= work["area_um2"].quantile(0.02)])
    if not pools:
        pools = [work]
    candidates = pd.concat(pools).drop_duplicates("object_id")
    if candidates.empty:
        candidates = work
    take = min(n, len(candidates))
    chosen = candidates.sample(n=take, random_state=int(rng.integers(0, 1_000_000)))
    chosen = chosen.copy()
    chosen["sample_set"] = "supplemental_review"
    return chosen.reset_index(drop=True)


def repeat_blinded_subset(pilot: pd.DataFrame, n: int = REPEAT_N, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Take a balanced, shuffled repeat subset from the pilot queue."""
    reserved = set(reserved_evaluation_blocks())
    work = pilot.copy()
    if "spatial_block_id" in work.columns:
        work = work[~work["spatial_block_id"].isin(reserved)].copy()
    per_roi = max(1, int(n) // 2)
    parts = []
    for i, roi in enumerate(("ROI_1", "ROI_2")):
        sub = work[work.roi_id == roi]
        take = min(per_roi, len(sub))
        if take:
            parts.append(sub.sample(n=take, random_state=seed + 2 + i))
    chosen = pd.concat(parts, ignore_index=True) if parts else work.head(0).copy()
    chosen = chosen.sample(frac=1.0, random_state=seed + 4).reset_index(drop=True)
    chosen["sample_set"] = "repeat_blinded"
    return chosen


def percent_agreement(a: pd.Series, b: pd.Series) -> float:
    a = a.astype(str)
    b = b.astype(str)
    if len(a) == 0:
        return np.nan
    return float((a.to_numpy() == b.to_numpy()).mean())


def cohens_kappa(a: pd.Series, b: pd.Series) -> float:
    """Cohen's kappa for two categorical labelings of the same nuclei."""
    a = a.astype(str).to_numpy()
    b = b.astype(str).to_numpy()
    if a.size == 0:
        return np.nan
    labels = sorted(set(a) | set(b))
    observed = float(np.mean(a == b))
    expected = 0.0
    for label in labels:
        expected += (np.mean(a == label) * np.mean(b == label))
    if expected == 1.0:
        return 1.0 if observed == 1.0 else 0.0
    return float((observed - expected) / (1.0 - expected))


def eligible_training_rows(annotations: pd.DataFrame) -> pd.DataFrame:
    """Keep reviewed morphology classes with acceptable masks. Do not invent labels."""
    if annotations.empty:
        return annotations.copy()
    keep = annotations["morphology_annotation"].isin(TRAINING_MORPHOLOGY)
    keep &= annotations["segmentation_qc"].eq("acceptable")
    if "review_pass" in annotations.columns:
        keep &= annotations["review_pass"].fillna(1).astype(int).eq(1)
    return annotations.loc[keep].copy()


def write_sampling_tables(clustered: pd.DataFrame, root: Path | None = None, overwrite: bool = False) -> dict[str, Path]:
    root_dir = annotation_root(root)
    current = current_path(root)
    existing_annotations = current.exists() and current.stat().st_size > 0
    if existing_annotations and not overwrite:
        paths = {
            name: root_dir / f"{name}_nuclei.csv"
            for name in ("pilot_random", "supplemental_review", "repeat_blinded")
        }
        paths["plan"] = root_dir / "sampling_plan.json"
        return paths
    blocked = assign_spatial_blocks(clustered)
    blocked[["object_id", "roi_id", "label", "centroid_y", "centroid_x", "spatial_block_id"]].to_csv(
        root_dir / "spatial_blocks.csv", index=False
    )
    reserved = pd.DataFrame({"spatial_block_id": reserved_evaluation_blocks(), "reserved_for": "evaluation"})
    reserved.to_csv(root_dir / "reserved_evaluation_blocks.csv", index=False)
    pilot = spatially_distributed_sample(blocked)
    supplemental = supplemental_review_set(blocked, set(pilot["object_id"]))
    repeat = repeat_blinded_subset(pilot)
    paths = {}
    for name, table in {
        "pilot_random": pilot,
        "supplemental_review": supplemental,
        "repeat_blinded": repeat,
    }.items():
        cols = [
            "object_id",
            "roi_id",
            "label",
            "centroid_y",
            "centroid_x",
            "spatial_block_id",
            "sample_set",
        ]
        path = root_dir / f"{name}_nuclei.csv"
        table[cols].to_csv(path, index=False)
        paths[name] = path
    plan = {
        "protocol_version": PROTOCOL_VERSION,
        "pilot_n": int(len(pilot)),
        "pilot_per_roi": pilot.groupby("roi_id").size().to_dict(),
        "supplemental_n": int(len(supplemental)),
        "repeat_n": int(len(repeat)),
        "block_grid": BLOCK_GRID,
        "n_reserved_evaluation_blocks": int(len(reserved)),
        "expansion_target": "300 to 600 reviewed nuclei, depending on class availability and reviewer consistency",
        "notes": [
            "The pilot set is a random spatially distributed sample from development blocks only.",
            "Reserved checkerboard evaluation blocks are excluded from the pilot and repeat queues.",
            "The supplemental set is separate and is not part of the evaluation population.",
            "No morphology class was preassigned from Leiden IDs or extracted features.",
            "These counts are planning targets, not statistically established sample-size requirements.",
        ],
    }
    plan_path = root_dir / "sampling_plan.json"
    plan_path.write_text(json.dumps(plan, indent=2), encoding="utf-8")
    paths["plan"] = plan_path
    return paths
