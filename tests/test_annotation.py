"""Annotation save, reload, correction, sampling, and agreement checks."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from he_mini.annotation import (
    MissingAnnotationQueue,
    assign_spatial_blocks,
    cohens_kappa,
    eligible_training_rows,
    load_annotation_queue,
    load_current_annotations,
    load_session_for,
    lookup_annotation,
    pair_repeat_annotations,
    percent_agreement,
    restore_annotation,
    save_annotation,
    save_session_state,
    should_reveal_previous_answers,
    spatially_distributed_sample,
)


def _record(**overrides):
    rec = {
        "object_id": "ROI_1_5",
        "roi_id": "ROI_1",
        "label": 5,
        "morphology_annotation": "small_round_dark",
        "segmentation_qc": "acceptable",
        "annotation_confidence": "high",
        "reviewer_id": "tester",
        "notes": "first pass",
        "review_pass": 1,
        "protocol_version": "morphology_qc_v1",
    }
    rec.update(overrides)
    return rec


def test_save_reload_and_correction():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        save_annotation(_record(), root=root)
        loaded = load_current_annotations(root)
        assert len(loaded) == 1
        assert loaded.iloc[0].morphology_annotation == "small_round_dark"
        save_annotation(_record(morphology_annotation="elongated_or_spindle", notes="corrected"), root=root)
        loaded = load_current_annotations(root)
        assert len(loaded) == 1
        assert loaded.iloc[0].morphology_annotation == "elongated_or_spindle"
        history = (root / "results" / "annotations" / "nuclear_morphology" / "annotations_history.jsonl").read_text()
        assert "create" in history and "revise" in history


def test_duplicate_object_id_does_not_create_two_training_rows():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        record = _record(object_id="ROI_2_9", roi_id="ROI_2", label=9, morphology_annotation="large_round_or_oval")
        save_annotation(record, root=root)
        save_annotation(record, root=root)
        loaded = load_current_annotations(root)
        assert list(loaded.object_id) == ["ROI_2_9"]


def test_review_pass_independence_and_pairing():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        save_annotation(_record(review_pass=1, morphology_annotation="small_round_dark"), root=root)
        save_annotation(_record(review_pass=2, morphology_annotation="elongated_or_spindle"), root=root)
        loaded = load_current_annotations(root)
        assert len(loaded) == 2
        first = lookup_annotation(loaded, "ROI_1_5", "tester", 1)
        second = lookup_annotation(loaded, "ROI_1_5", "tester", 2)
        assert first.morphology_annotation == "small_round_dark"
        assert second.morphology_annotation == "elongated_or_spindle"
        paired = pair_repeat_annotations(loaded, "tester")
        assert len(paired) == 1
        assert paired.iloc[0].morphology_annotation_pass1 == "small_round_dark"
        assert paired.iloc[0].morphology_annotation_pass2 == "elongated_or_spindle"


def test_undo_create_and_revise():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        save_annotation(_record(), root=root)
        restore_annotation(None, _record(), root=root)
        assert load_current_annotations(root).empty
        save_annotation(_record(), root=root)
        previous = lookup_annotation(load_current_annotations(root), "ROI_1_5", "tester", 1).to_dict()
        save_annotation(_record(morphology_annotation="large_round_or_oval"), root=root)
        restore_annotation(previous, _record(morphology_annotation="large_round_or_oval"), root=root)
        restored = lookup_annotation(load_current_annotations(root), "ROI_1_5", "tester", 1)
        assert restored.morphology_annotation == "small_round_dark"


def test_optional_attributes_survive_save_reload_and_blank_revision():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        save_annotation(
            _record(shape_attribute="oval", size_attribute="small", stain_attribute="dark"),
            root=root,
        )
        loaded = lookup_annotation(load_current_annotations(root), "ROI_1_5", "tester", 1)
        assert loaded.shape_attribute == "oval"
        assert loaded.size_attribute == "small"
        assert loaded.stain_attribute == "dark"
        save_annotation(_record(notes="revised without optional fields"), root=root)
        revised = lookup_annotation(load_current_annotations(root), "ROI_1_5", "tester", 1)
        assert revised.notes == "revised without optional fields"
        assert revised.shape_attribute == "oval"
        assert revised.size_attribute == "small"
        assert revised.stain_attribute == "dark"
        save_annotation(
            _record(shape_attribute="elongated", size_attribute="medium", stain_attribute="light", notes="explicit edit"),
            root=root,
        )
        edited = lookup_annotation(load_current_annotations(root), "ROI_1_5", "tester", 1)
        assert edited.shape_attribute == "elongated"
        previous = loaded.to_dict()
        restore_annotation(previous, edited.to_dict(), root=root)
        restored = lookup_annotation(load_current_annotations(root), "ROI_1_5", "tester", 1)
        assert restored.shape_attribute == "oval"
        assert restored.size_attribute == "small"
        assert restored.stain_attribute == "dark"


def test_session_positions_are_separate():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        save_session_state(
            {"reviewer_id": "tester", "roi_id": "ROI_1", "sample_set": "pilot_random", "review_pass": 1, "index": 4},
            root=root,
        )
        save_session_state(
            {"reviewer_id": "tester", "roi_id": "ROI_1", "sample_set": "repeat_blinded", "review_pass": 2, "index": 1},
            root=root,
        )
        first = load_session_for("tester", "ROI_1", "pilot_random", review_pass=1, root=root)
        second = load_session_for("tester", "ROI_1", "repeat_blinded", review_pass=2, root=root)
        assert first["index"] == 4
        assert second["index"] == 1


def test_missing_queue_does_not_fall_back():
    clustered = pd.DataFrame({"object_id": ["ROI_1_1"], "roi_id": ["ROI_1"], "label": [1]})
    with tempfile.TemporaryDirectory() as tmp:
        try:
            load_annotation_queue("pilot_random", "ROI_1", clustered, root=Path(tmp))
        except MissingAnnotationQueue as exc:
            assert "prepare_annotation_sets.py" in str(exc)
        else:
            raise AssertionError("missing queue should not fall back to the full ROI")
        full = load_annotation_queue("roi_all", "ROI_1", clustered, root=Path(tmp), allow_full_roi=True)
        assert len(full) == 1


def test_optional_attributes_are_backward_compatible():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        save_annotation(_record(), root=root)
        loaded = load_current_annotations(root)
        assert loaded.iloc[0].shape_attribute == ""
        save_annotation(_record(shape_attribute="oval", size_attribute="small", stain_attribute="dark"), root=root)
        loaded = load_current_annotations(root)
        assert loaded.iloc[0].shape_attribute == "oval"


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
    reserved = set()
    from he_mini.annotation import reserved_evaluation_blocks

    reserved = set(reserved_evaluation_blocks())
    blocked = assign_spatial_blocks(sample)
    assert reserved.isdisjoint(set(blocked.spatial_block_id))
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


def test_blinded_repeat_hides_previous_answers():
    assert should_reveal_previous_answers(True, 1) is True
    assert should_reveal_previous_answers(True, 2) is False
    assert should_reveal_previous_answers(False, 2) is True


def test_agreement_metrics():
    a = pd.Series(["a", "a", "b", "b"])
    b = pd.Series(["a", "b", "b", "b"])
    assert percent_agreement(a, b) == 0.75
    kappa = cohens_kappa(a, a)
    assert kappa == 1.0
