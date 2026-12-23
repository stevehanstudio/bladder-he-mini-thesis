"""Manual nuclear morphology annotation storage, sampling, and agreement.

Annotations are independent human judgments. They are not Leiden cluster IDs
and they are not pathologist-confirmed cell types. Files stay local.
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
    "partial_or_undersized": "Partial or undersized mask",
    "merged_nuclei": "Merged nuclei",
    "over_segmented": "Over-segmented nucleus",
    "false_positive": "False positive",
    "other_artifact": "Other artifact",
    "uncertain": "Uncertain",
}
CONFIDENCE_LEVELS = ["high", "medium", "low"]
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
        ]
    )


def load_current_annotations(root: Path | None = None) -> pd.DataFrame:
    path = current_path(root)
    if not path.exists():
        return empty_annotation_table()
    table = pd.read_csv(path)
    if table.empty:
        return empty_annotation_table()
    table["object_id"] = table["object_id"].astype(str)
    return table


def _append_history(record: dict, root: Path | None = None) -> None:
    path = history_path(root)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=True) + "\n")


def save_annotation(record: dict, root: Path | None = None, review_pass: int = 1) -> pd.DataFrame:
    """Insert or revise one annotation. Duplicate object IDs do not create extra rows."""
    required = ["object_id", "roi_id", "label", "morphology_annotation", "segmentation_qc"]
    missing = [key for key in required if key not in record or record[key] in (None, "")]
    if missing:
        raise ValueError(f"Missing annotation fields: {missing}")
    if record["morphology_annotation"] not in MORPHOLOGY_CATEGORIES:
        raise ValueError(f"Unknown morphology category: {record['morphology_annotation']}")
    if record["segmentation_qc"] not in SEGMENTATION_QC:
        raise ValueError(f"Unknown segmentation QC category: {record['segmentation_qc']}")
    current = load_current_annotations(root)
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
    }
    history = dict(payload)
    history["action"] = "revise" if payload["object_id"] in set(current["object_id"]) else "create"
    _append_history(history, root)
    current = current[current["object_id"] != payload["object_id"]]
    current = pd.concat([current, pd.DataFrame([payload])], ignore_index=True)
    current.to_csv(current_path(root), index=False)
    return current


def save_session_state(state: dict, root: Path | None = None) -> Path:
    path = session_path(root)
    path.write_text(json.dumps(state, indent=2), encoding="utf-8")
    return path


def load_session_state(root: Path | None = None) -> dict:
    path = session_path(root)
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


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
    picked = []
    for roi, sub in work.groupby("roi_id"):
        blocks = list(sub["spatial_block_id"].unique())
        rng.shuffle(blocks)
        chosen_idx = []
        # Round-robin across blocks so the sample is spatially distributed.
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
    """Optional difficult-example set. Kept separate from the random evaluation sample.

    Selection uses QC-like flags already stored with the features, not proposed
    morphology classes. Leiden IDs are not used as labels.
    """
    rng = np.random.default_rng(seed + 1)
    work = assign_spatial_blocks(table)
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
    take = min(n, len(pilot))
    chosen = pilot.sample(n=take, random_state=seed + 2).copy()
    chosen["sample_set"] = "repeat_blinded"
    return chosen.reset_index(drop=True)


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
    n = a.size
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
    return annotations.loc[keep].copy()


def write_sampling_tables(clustered: pd.DataFrame, root: Path | None = None) -> dict[str, Path]:
    root_dir = annotation_root(root)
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
            "The pilot set is a random spatially distributed sample.",
            "The supplemental set is separate and is not part of the evaluation population.",
            "No morphology class was preassigned from Leiden IDs or extracted features.",
            "These counts are planning targets, not statistically established sample-size requirements.",
        ],
    }
    plan_path = root_dir / "sampling_plan.json"
    plan_path.write_text(json.dumps(plan, indent=2), encoding="utf-8")
    paths["plan"] = plan_path
    return paths
