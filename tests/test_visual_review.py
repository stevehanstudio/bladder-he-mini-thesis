"""Visual-review tables, field titles, and annotation-guide exclusions."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from he_mini.annotation import reserved_evaluation_blocks
from he_mini.segmentation_compare import pairwise_summary
from he_mini.spatial_overview import field_by_crop
from he_mini.visual_review import REVIEW_FIELDS


def test_comparison_title_includes_field_and_roi():
    spec = field_by_crop("r1_sparse_rbc")
    title = f"Segmentation comparison — {spec['field_id']} — r1_sparse_rbc — {spec['roi'].replace('_', ' ')}"
    assert title == "Segmentation comparison — F3 — r1_sparse_rbc — ROI 1"


def test_below_threshold_overlap_is_explained():
    import numpy as np
    from he_mini.coordinates import MPP_UM
    from he_mini.mask_compare import containment_candidates, match_label_images, overlap_table
    from he_mini.segmentation_compare import object_measurements

    rgb = np.full((24, 24, 3), 180, dtype=np.uint8)
    mask_a = np.zeros((24, 24), dtype=np.uint32)
    mask_c = np.zeros((24, 24), dtype=np.uint32)
    mask_a[4:12, 4:12] = 1
    mask_c[8:16, 8:16] = 1
    stains = {
        "hematoxylin_od": np.full((24, 24), 0.3),
        "eosin_od": np.full((24, 24), 0.2),
        "display_hematoxylin": np.zeros((24, 24)),
        "display_eosin": np.zeros((24, 24)),
    }
    masks = {"A": mask_a, "B": mask_a.copy(), "C": mask_c, "D": mask_a.copy()}
    objects = {exp: object_measurements(masks[exp], rgb, stains, exp) for exp in masks}
    overlaps, matches, containment = {}, {}, {}
    for left in masks:
        for right in masks:
            if left == right:
                continue
            key = f"{left}_vs_{right}"
            table = overlap_table(masks[left], masks[right])
            overlaps[key] = table
            matches[key] = match_label_images(masks[left], masks[right], min_iou=0.5, overlaps=table)
            containment[key] = containment_candidates(table)
    bundle = {
        "field": "synthetic",
        "root": ROOT,
        "rgb": rgb,
        "stains": stains,
        "inputs": {},
        "masks": masks,
        "objects": objects,
        "overlaps": overlaps,
        "matches": matches,
        "containment": containment,
        "shape": (24, 24),
        "mpp": MPP_UM,
    }
    pair = pairwise_summary(bundle, "A", "C", 1)
    iou = float(pair["IoU"]) if pair["IoU"] != "N/A" else 0.0
    if iou < 0.5:
        assert "below the matching threshold" in pair["Matching status"]
        assert pair["Best-overlap candidate"] != "N/A"


def test_visual_review_outputs_if_present():
    summary = ROOT / "figures/12_nuclear_vs_whole_cell/visual_review/tables/field_level_A_vs_C_summary.csv"
    rbc = ROOT / "figures/12_nuclear_vs_whole_cell/visual_review/tables/f3_rbc_like_summary.csv"
    if not summary.exists() or not rbc.exists():
        return
    fields = pd.read_csv(summary)
    assert set(fields.field_id) == {"F1", "F2", "F3", "F4", "F5", "F6"}
    table = pd.read_csv(rbc)
    a = table[table.Experiment == "A"].iloc[0]
    assert int(a["Total detected objects"]) == 83
    assert int(a["RBC-like candidates"]) == 0
    b = table[table.Experiment == "B"].iloc[0]
    assert int(b["RBC-like candidates"]) == 269
    for field in REVIEW_FIELDS:
        spec = field_by_crop(field)
        overview = ROOT / f"figures/12_nuclear_vs_whole_cell/visual_review/{spec['field_id']}_{field}_overview.png"
        assert overview.exists()


def test_annotation_guide_excludes_reserved_blocks():
    path = ROOT / "figures/10_manual_annotation/annotation_guide/annotation_guide_examples.csv"
    if not path.exists():
        return
    examples = pd.read_csv(path)
    reserved = set(reserved_evaluation_blocks())
    assert reserved.isdisjoint(set(examples.spatial_block_id))
    assert examples.guide_key.nunique() >= 8
