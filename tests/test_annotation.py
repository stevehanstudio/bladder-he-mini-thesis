"""Annotation save, reload, correction, sampling, and agreement checks."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from he_mini.annotation import (
    assign_spatial_blocks,
    cohens_kappa,
    eligible_training_rows,
    load_current_annotations,
    percent_agreement,
    save_annotation,
    spatially_distributed_sample,
)


def test_save_reload_and_correction():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        record = {
            "object_id": "ROI_1_5",
            "roi_id": "ROI_1",
            "label": 5,
            "morphology_annotation": "small_round_dark",
            "segmentation_qc": "acceptable",
            "annotation_confidence": "high",
            "reviewer_id": "tester",
            "notes": "first pass",
        }
        save_annotation(record, root=root)
        loaded = load_current_annotations(root)
        assert len(loaded) == 1
        assert loaded.iloc[0].morphology_annotation == "small_round_dark"
        record["morphology_annotation"] = "elongated_or_spindle"
        record["notes"] = "corrected"
        save_annotation(record, root=root)
        loaded = load_current_annotations(root)
        assert len(loaded) == 1
        assert loaded.iloc[0].morphology_annotation == "elongated_or_spindle"
        history = (root / "results" / "annotations" / "nuclear_morphology" / "annotations_history.jsonl").read_text()
        assert "create" in history and "revise" in history


def test_duplicate_object_id_does_not_create_two_training_rows():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        record = {
            "object_id": "ROI_2_9",
            "roi_id": "ROI_2",
            "label": 9,
            "morphology_annotation": "large_round_or_oval",
            "segmentation_qc": "acceptable",
        }
        save_annotation(record, root=root)
        save_annotation(record, root=root)
        loaded = load_current_annotations(root)
        assert list(loaded.object_id) == ["ROI_2_9"]


def test_spatial_sampling_does_not_use_cluster_labels():
    rows = []
    for roi in ("ROI_1", "ROI_2"):
        for i in range(80):
            rows.append(
                {
                    "object_id": f"{roi}_{i+1}",
                    "roi_id": roi,
                    "label": i + 1,
                    "centroid_y": float((i * 47) % 4000),
                    "centroid_x": float((i * 91) % 4000),
                    "leiden_C": i % 7,
                    "area_um2": 10 + i,
                }
            )
    table = pd.DataFrame(rows)
    sample = spatially_distributed_sample(table, n_per_roi=20, seed=42)
    assert len(sample) == 40
    assert set(sample.roi_id) == {"ROI_1", "ROI_2"}
    blocked = assign_spatial_blocks(table)
    assert blocked.spatial_block_id.nunique() > 4
    train = eligible_training_rows(
        pd.DataFrame(
            {
                "morphology_annotation": ["small_round_dark", "uncertain_or_ambiguous"],
                "segmentation_qc": ["acceptable", "acceptable"],
            }
        )
    )
    assert len(train) == 1


def test_agreement_metrics():
    a = pd.Series(["a", "a", "b", "b"])
    b = pd.Series(["a", "b", "b", "b"])
    assert percent_agreement(a, b) == 0.75
    kappa = cohens_kappa(a, a)
    assert kappa == 1.0
