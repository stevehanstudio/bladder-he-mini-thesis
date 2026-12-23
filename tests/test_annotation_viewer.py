"""Annotation viewer selection, queues, and save validation."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from he_mini.annotation import (
    load_annotation_queue,
    reserved_evaluation_blocks,
    save_annotation,
    load_current_annotations,
)
from he_mini.annotation import load_annotation_queue_lite
from he_mini.napari_annotation_viewer import (
    annotation_title,
    load_annotation_bundle,
    paint_label_outline,
    selected_outline_image,
)


def test_annotation_title_and_outline():
    title = annotation_title("ROI_1", "pilot_random", 1)
    assert title == "Bladder H&E — Manual Nuclear Annotation — ROI 1 — Pilot — Pass 1"
    masks = np.zeros((12, 12), dtype=np.int32)
    masks[3:8, 3:8] = 4
    outline = selected_outline_image(masks, 4, thickness=1)
    assert outline.sum() > 0
    assert outline[5, 5] == 0
    local = np.zeros_like(outline)
    paint_label_outline(local, masks, 4, thickness=1)
    assert np.array_equal(local, outline)


def test_pilot_and_repeat_queues_are_balanced_and_development_only():
    folder = ROOT / "results" / "annotations" / "nuclear_morphology"
    pilot = pd.read_csv(folder / "pilot_random_nuclei.csv")
    repeat = pd.read_csv(folder / "repeat_blinded_nuclei.csv")
    reserved = set(reserved_evaluation_blocks())
    assert pilot.groupby("roi_id").size().to_dict() == {"ROI_1": 50, "ROI_2": 50}
    assert repeat.groupby("roi_id").size().to_dict() == {"ROI_1": 10, "ROI_2": 10}
    assert reserved.isdisjoint(set(pilot.spatial_block_id))
    assert reserved.isdisjoint(set(repeat.spatial_block_id))
    assert set(repeat.object_id).issubset(set(pilot.object_id))
    assert pilot.iloc[0].object_id == "ROI_1_9346" or "ROI_1_9346" in set(pilot.object_id)


def test_save_requires_temp_dir_and_does_not_touch_real_annotations():
    real = ROOT / "results" / "annotations" / "nuclear_morphology" / "annotations_current.csv"
    existed = real.exists()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        save_annotation(
            {
                "object_id": "ROI_1_1",
                "roi_id": "ROI_1",
                "label": 1,
                "morphology_annotation": "small_round_dark",
                "segmentation_qc": "acceptable",
                "annotation_confidence": "high",
                "reviewer_id": "tester",
                "notes": "",
                "protocol_version": "morphology_qc_v1",
                "review_pass": 1,
                "shape_attribute": "round",
                "size_attribute": "small",
                "stain_attribute": "dark",
            },
            root=root,
        )
        loaded = load_current_annotations(root)
        assert len(loaded) == 1
        assert loaded.iloc[0].shape_attribute == "round"
    assert real.exists() is existed


def test_annotation_queue_lite_excludes_measurements_and_clusters():
    queue = load_annotation_queue_lite("pilot_random", "ROI_1", root=ROOT)
    assert list(queue.columns) == [
        "object_id",
        "roi_id",
        "label",
        "centroid_y",
        "centroid_x",
        "spatial_block_id",
        "sample_set",
    ]
    assert "leiden_C" not in queue.columns
    assert "area_um2" not in queue.columns
    assert queue.iloc[0].object_id == "ROI_1_9346"


def test_annotation_bundle_loads_only_required_arrays():
    bundle = load_annotation_bundle("ROI_1", sample_set="pilot_random", root=ROOT)
    assert set(bundle) >= {"roi_id", "rgb", "masks", "queue", "label_slices", "mpp", "root"}
    assert "stains" not in bundle
    assert "features" not in bundle
    assert "clustered" not in bundle
    assert "tissue" not in bundle
    assert bundle["rgb"].dtype == np.uint8
    assert bundle["queue"].iloc[0].object_id == "ROI_1_9346"
