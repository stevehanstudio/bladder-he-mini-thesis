"""Segmentation-comparison mapping, matching, units, and review notes."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from he_mini.coordinates import AffineLayer, MPP_UM, label_at_world, physical_distance_um
from he_mini.morphology import equivalent_diameter_um
from he_mini.segmentation_compare import (
    additional_pixel_masks,
    correspondence,
    corresponding_labels,
    export_comparison_figures,
    filter_field,
    inspector_table,
    iou_containment_examples,
    load_experiment_mask,
    load_field_bundle,
    load_review_notes,
    matching_percentages,
    mask_path,
    pairwise_summary,
    review_queue,
    save_review_note,
    select_label_from_world,
)


def _tiny_bundle():
    rgb = np.full((32, 32, 3), 180, dtype=np.uint8)
    mask_a = np.zeros((32, 32), dtype=np.uint32)
    mask_c = np.zeros((32, 32), dtype=np.uint32)
    mask_a[8:16, 8:16] = 1
    mask_c[7:17, 7:17] = 1
    mask_a[8:16, 22:28] = 2
    mask_c[8:16, 22:28] = 2
    # unmatched A object
    mask_a[24:29, 4:9] = 3
    # ambiguous: one C covering two A objects
    mask_a[22:26, 20:24] = 4
    mask_a[22:26, 25:29] = 5
    mask_c[21:28, 19:30] = 3
    stains = {
        "hematoxylin_od": np.linspace(0.1, 0.8, 32 * 32).reshape(32, 32),
        "eosin_od": np.linspace(0.2, 0.6, 32 * 32).reshape(32, 32),
        "display_hematoxylin": np.zeros((32, 32)),
        "display_eosin": np.zeros((32, 32)),
    }
    from he_mini.segmentation_compare import object_measurements
    from he_mini.mask_compare import containment_candidates, match_label_images, overlap_table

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
    return {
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
        "shape": (32, 32),
        "mpp": MPP_UM,
    }


def test_coordinate_mapping_uses_layer_transform():
    masks = np.zeros((10, 10), dtype=np.int32)
    masks[4:7, 4:7] = 3
    layer = AffineLayer(scale=(MPP_UM, MPP_UM), translate=(1.5, -2.0))
    world = layer.data_to_world((5.0, 5.0))
    assert label_at_world(layer, world, masks) == 3
    naive = masks[int(round(world[0])), int(round(world[1]))] if 0 <= int(round(world[0])) < 10 else 0
    assert naive != 3
    assert select_label_from_world(layer, world, masks) == 3


def test_experiment_mask_paths_and_filter():
    assert mask_path("r2_mixed_nuclei", "A").name == "r2_mixed_nuclei_rgb_masks.npy"
    assert mask_path("r2_mixed_nuclei", "B").name == "r2_mixed_nuclei_hematoxylin_masks.npy"
    assert mask_path("r2_mixed_nuclei", "C").name == "r2_mixed_nuclei_C_masks.npy"
    assert mask_path("r2_mixed_nuclei", "D").name == "r2_mixed_nuclei_D_masks.npy"
    rgb_path = ROOT / "experiments/resolution_compare/crops/r2_mixed_nuclei_40x.png"
    if not rgb_path.exists():
        return
    from PIL import Image

    rgb = np.array(Image.open(rgb_path).convert("RGB"))
    masks = {exp: load_experiment_mask("r2_mixed_nuclei", exp, rgb) for exp in "ABCD"}
    assert masks["A"].shape == rgb.shape[:2]
    assert masks["C"].max() > 0
    table = pd.read_csv(ROOT / "figures/12_nuclear_vs_whole_cell/tables/four_experiment_objects.csv")
    n_a = int(((table.field == "r2_mixed_nuclei") & (table.experiment == "A")).sum())
    assert int(masks["A"].max()) == n_a
    raw = np.zeros((8, 8), dtype=np.int32)
    raw[1:4, 1:4] = 7
    rgb_small = np.full((8, 8, 3), 100, dtype=np.uint8)
    filtered = filter_field(rgb_small, raw, min_area=4)
    assert filtered.max() == 1


def test_object_correspondence_and_unmatched():
    bundle = _tiny_bundle()
    matched = correspondence(bundle, "A", "C", 1)
    assert matched["iou_label"] == 1
    unmatched = correspondence(bundle, "A", "C", 3)
    assert unmatched["iou_label"] is None
    assert unmatched["status"] == "unmatched"
    pair = pairwise_summary(bundle, "A", "C", 3)
    assert pair["IoU"] == "N/A"
    assert "Unmatched" in pair["Matching status"]
    labels = corresponding_labels(bundle, "A", 3, "A")
    table = inspector_table(bundle, labels)
    assert table.loc[table.Measurement == "Object ID", "C"].iloc[0] == "N/A"
    assert list(table.Measurement) == [
        "Object ID",
        "Area (µm²)",
        "Equivalent diameter (µm)",
        "Eccentricity",
        "Circularity",
        "Mean hematoxylin OD",
        "Mean eosin OD",
    ]


def test_ambiguous_matches_are_reported():
    bundle = _tiny_bundle()
    info = correspondence(bundle, "A", "C", 4)
    assert info["ambiguous"] or info["merge_split"] in {"merge", "split", "complex"}
    pair = pairwise_summary(bundle, "A", "C", 4)
    assert "ambiguous" in pair["Matching status"] or pair["Matching status"] != "IoU match"


def test_additional_pixel_calculations_and_units():
    a = np.zeros((10, 10), dtype=np.uint32)
    c = np.zeros((10, 10), dtype=np.uint32)
    a[2:6, 2:6] = 1
    c[1:8, 1:8] = 1
    extras = additional_pixel_masks(a, c)
    assert extras["shared"].sum() == 16
    assert extras["comparison_only"].sum() == 49 - 16
    assert extras["reference_only"].sum() == 0
    area_um2 = 16 * MPP_UM ** 2
    diam = float(np.asarray(equivalent_diameter_um(area_um2)))
    assert abs(diam - 2.0 * np.sqrt(area_um2 / np.pi)) < 1e-9
    assert abs(physical_distance_um(0, 0, 0, 10) - 10 * MPP_UM) < 1e-9


def test_field_switching_loads_distinct_masks():
    crop = ROOT / "experiments/resolution_compare/crops/r1_sparse_rbc_40x.png"
    if not crop.exists():
        return
    first = load_field_bundle("r2_stroma_sparse")
    second = load_field_bundle("r1_sparse_rbc")
    assert first["field"] != second["field"]
    assert first["masks"]["A"].max() != second["masks"]["A"].max()
    assert first["rgb"].shape == second["rgb"].shape == (1024, 1024, 3)


def test_review_notes_persist_separately(tmp_path=None):
    path = (tmp_path or Path("/tmp")) / "segmentation_review_notes_test.csv"
    if path.exists():
        path.unlink()
    save_review_note(
        field_id="r2_mixed_nuclei",
        experiment_pair="A_vs_C",
        object_ids={"A": 1, "B": 2, "C": 3, "D": None},
        review_category="Uncertain",
        notes="rim around nucleus",
        path=path,
    )
    notes = load_review_notes(path)
    assert len(notes) == 1
    assert notes.iloc[0].field_id == "r2_mixed_nuclei"
    assert "formal" not in str(path)
    path.unlink()


def test_matching_percentages_from_saved_tables():
    path = ROOT / "figures/12_nuclear_vs_whole_cell/tables/four_experiment_iou_sensitivity.csv"
    if not path.exists():
        return
    table = matching_percentages()
    row = table[(table.min_iou == 0.5) & (table.get("excluding_blood_rich_field").isna() if "excluding_blood_rich_field" in table.columns else True)]
    # first IoU 0.5 row is the all-field summary
    pooled = table[(table.min_iou == 0.5) & (~table.excluding_blood_rich_field)].iloc[0]
    assert abs(pooled.median_field_pct - 44.531) < 0.02
    assert abs(pooled.pooled_pct - 38.776) < 0.02
    assert int(pooled.n_matches) == 1743
    assert int(pooled.n_left) == 4495
    iou30 = table[(table.min_iou == 0.3) & (~table.excluding_blood_rich_field)].iloc[0]
    assert abs(iou30.pooled_pct - 93.370) < 0.02


def test_iou_illustration_values():
    table = iou_containment_examples()
    contained = table[table.case.str.contains("contains")].iloc[0]
    assert abs(contained.iou - 0.25) < 1e-9
    assert contained.frac_a_in_b == 1.0


def test_review_queue_is_deterministic():
    bundle = _tiny_bundle()
    first = review_queue(bundle, "Random objects", seed=42)
    second = review_queue(bundle, "Random objects", seed=42)
    assert first == second
    unmatched = review_queue(bundle, "Unmatched objects", reference="A", comparison="C")
    assert any(item["experiment"] == "A" for item in unmatched)
    rbc = review_queue(bundle, "Potential red-blood-cell-like objects", reference="B", comparison="C")
    assert isinstance(rbc, list)


def test_export_writes_native_png(tmp_path=None):
    bundle = _tiny_bundle()
    out = (tmp_path or Path("/tmp")) / "napari_examples_test"
    paths = export_comparison_figures(bundle, {"A": 1, "B": 1, "C": 1, "D": 1}, out_dir=out)
    assert paths["clean"].exists()
    assert paths["annotated"].exists()
