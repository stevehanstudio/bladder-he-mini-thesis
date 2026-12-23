#!/usr/bin/env python3
"""Launch the optional napari viewer for one or both native 40x ROIs."""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _early_runtime(argv: list[str]) -> tuple[int | None, bool]:
    threads = None
    profile = "--profile-startup" in argv
    if "--cpu-threads" in argv:
        index = argv.index("--cpu-threads")
        if index + 1 < len(argv):
            threads = int(argv[index + 1])
    if threads is not None:
        from he_mini.runtime import apply_cpu_thread_limit

        apply_cpu_thread_limit(threads)
    return threads, profile


CPU_THREADS, PROFILE_STARTUP = _early_runtime(sys.argv[1:])


def check_viewer(roi_id: str, experiment: str) -> dict:
    """Build layers without claiming interactive GUI verification."""
    from he_mini.coordinate_validation import (
        select_validation_nuclei,
        validate_background_and_bounds,
        validate_layer_mapping,
    )
    from he_mini.coordinates import data_yx_to_world
    from he_mini.napari_viewer import (
        build_viewer,
        cluster_layer_name,
        load_roi_bundle,
        nuclear_boundary_image,
        select_label_from_world,
        tissue_outline_image,
    )
    from he_mini.nuclei import cluster_binary_image, cluster_label_image, lookup_nucleus

    bundle = load_roi_bundle(roi_id)
    masks = bundle["masks"]
    clustered = bundle["clustered"]
    cluster_img = cluster_label_image(masks, clustered, experiment)
    sample = clustered.iloc[len(clustered) // 2]
    y = int(round(sample.centroid_y))
    x = int(round(sample.centroid_x))
    mapped = lookup_nucleus(clustered, roi_id, int(sample.label))
    assert mapped is not None
    assert int(mapped[f"leiden_{experiment}"]) == int(sample[f"leiden_{experiment}"])
    cluster_id = int(sample[f"leiden_{experiment}"])
    cluster_mask = cluster_binary_image(masks, clustered, experiment, cluster_id)
    tissue = bundle["tissue"]
    assert tissue.dtype == bool and tissue.any() and (~tissue).any()
    boundaries = nuclear_boundary_image(masks)
    assert boundaries.any()
    outline = tissue_outline_image(tissue)
    assert outline.any()
    print(
        f"{roi_id}: image {bundle['rgb'].shape}, masks {masks.shape}, "
        f"features {len(bundle['features'])}, clustered {len(clustered)}, "
        f"sample {sample.object_id} cluster {cluster_id}, "
        f"tissue_frac {float(tissue.mean()):.3f}, boundary_px {int(boundaries.sum())}"
    )

    mapping = {"n_tested": 0, "n_failures": 0, "failures": []}
    try:
        viewer = build_viewer(roi_id, experiment=experiment, show=False)
        names = [layer.name for layer in viewer.layers]
        print("layers:", names)
        assert "Tissue mask" in names
        assert "Tissue outline" in names
        assert "Nuclear boundaries" in names
        assert "Nuclear boundaries (black)" in names
        assert "Instance masks" in names
        assert "Selected nucleus outline" in names
        assert "Segmentation comparison fields" in names
        assert viewer.layers["Segmentation comparison fields"].visible is False
        assert cluster_layer_name(cluster_id) in names
        tissue_layer = viewer.layers["Tissue mask"]
        boundary_layer = viewer.layers["Nuclear boundaries"]
        black_boundary_layer = viewer.layers["Nuclear boundaries (black)"]
        cluster_layer = viewer.layers[cluster_layer_name(cluster_id)]
        mask_layer = viewer.layers["Instance masks"]
        assert tissue_layer.data.max() == 1
        assert boundary_layer.data.max() == 1
        assert black_boundary_layer.data.max() == 1
        assert cluster_layer.data.max() == 1
        for layer in (tissue_layer, boundary_layer, black_boundary_layer, cluster_layer):
            mode = getattr(layer._color_mode, "value", layer._color_mode)
            assert str(mode).lower() == "direct", f"{layer.name} color_mode={layer._color_mode}"

        nuclei = select_validation_nuclei(masks, clustered, tissue)
        mapping = validate_layer_mapping(
            mask_layer,
            masks,
            bundle["features"],
            clustered,
            roi_id,
            experiment=experiment,
            nuclei=nuclei,
            tissue=tissue,
        )
        bounds = validate_background_and_bounds(mask_layer, masks)
        mapping["n_failures"] += bounds["n_failures"]
        mapping["failures"].extend(bounds["failures"])

        from he_mini.coordinate_validation import interior_pixel

        gui_failures = 0
        for row in nuclei.itertuples(index=False):
            pixel = interior_pixel(masks, int(row.label))
            world = data_yx_to_world(mask_layer, pixel[0], pixel[1])
            observed = select_label_from_world(viewer, world)
            if observed != int(row.label):
                gui_failures += 1
                mapping["failures"].append(
                    {"object_id": row.object_id, "reason": "gui_selection_mismatch", "observed": observed}
                )
        mapping["n_failures"] += gui_failures
        print(
            f"{roi_id} coordinate mapping: tested {mapping['n_tested']} nuclei, "
            f"failures {mapping['n_failures']}"
        )
        if mapping["n_failures"]:
            print(mapping["failures"])
        viewer.close()
    except Exception as exc:
        print("GUI construction failed:", type(exc).__name__, exc)
        mapping["n_failures"] = max(int(mapping.get("n_failures", 0)), 1)
        mapping["gui_error"] = f"{type(exc).__name__}: {exc}"
        raise
    return mapping


def _opengl_info() -> dict:
    info = {}
    try:
        from vispy import gloo

        info["GL_VENDOR"] = str(gloo.gl.glGetParameter(gloo.gl.GL_VENDOR))
        info["GL_RENDERER"] = str(gloo.gl.glGetParameter(gloo.gl.GL_RENDERER))
        info["GL_VERSION"] = str(gloo.gl.glGetParameter(gloo.gl.GL_VERSION))
    except Exception as exc:
        info["error"] = f"{type(exc).__name__}: {exc}"
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roi", default="ROI_1", choices=["ROI_1", "ROI_2"])
    parser.add_argument("--experiment", default=None, choices=["A", "B", "C"])
    parser.add_argument("--both", action="store_true", help="Open ROI_1 and ROI_2 in separate windows")
    parser.add_argument("--check", action="store_true", help="Validate data mapping without a long GUI session")
    parser.add_argument("--annotate", action="store_true", help="Open blinded manual nuclear annotation mode")
    parser.add_argument(
        "--sample-set",
        default="pilot_random",
        choices=["pilot_random", "supplemental_review", "repeat_blinded", "roi_all"],
    )
    parser.add_argument("--review-pass", type=int, default=None, help="Independent annotation pass. Repeat blinded review defaults to pass 2.")
    parser.add_argument("--segmentation-compare", action="store_true", help="Open Notebook 12 segmentation comparison mode")
    parser.add_argument("--field", default="r2_mixed_nuclei", help="Comparison field ID")
    parser.add_argument("--cpu-threads", type=int, default=None, help="Limit numerical library threads for this process")
    parser.add_argument("--profile-startup", action="store_true", help="Write startup diagnostics to results/diagnostics/")
    args = parser.parse_args()
    if args.cpu_threads is not None:
        from he_mini.runtime import apply_cpu_thread_limit

        apply_cpu_thread_limit(args.cpu_threads)
    if args.experiment is None:
        args.experiment = "A" if args.annotate else "C"

    profile = {
        "mode": "annotate" if args.annotate else ("compare" if args.segmentation_compare else "exploratory"),
        "roi": args.roi,
        "sample_set": args.sample_set,
        "cpu_threads": args.cpu_threads if args.cpu_threads is not None else CPU_THREADS,
        "started": time.perf_counter(),
    }
    if args.profile_startup or PROFILE_STARTUP:
        from he_mini.runtime import process_snapshot

        profile["snapshot_start"] = process_snapshot()

    if args.segmentation_compare:
        from he_mini.napari_segmentation_compare import check_compare, launch_compare
        from he_mini.segmentation_compare import FIELDS

        if args.field not in FIELDS:
            raise SystemExit(f"Unknown field {args.field}. Choose one of {FIELDS}")
        if args.check:
            result = check_compare(args.field)
            print(result)
            if result["missing_layers"] or result["failures"] or not result["aligned"] or not result["scale_ok"]:
                raise SystemExit(1)
            return
        launch_compare(args.field)
        return
    if args.check and args.annotate:
        from he_mini.napari_annotation_viewer import check_annotation_viewer

        t0 = time.perf_counter()
        result = check_annotation_viewer(args.roi, sample_set=args.sample_set, review_pass=args.review_pass)
        result["check_seconds"] = round(time.perf_counter() - t0, 4)
        print(result)
        if args.profile_startup or PROFILE_STARTUP:
            from he_mini.runtime import process_snapshot, write_startup_log

            profile["check"] = result
            profile["opengl"] = _opengl_info()
            profile["snapshot_end"] = process_snapshot()
            profile["elapsed_s"] = round(time.perf_counter() - profile["started"], 4)
            print("wrote", write_startup_log(ROOT, profile, "startup_profile_check.json"))
        if (
            result["object_id"] is None
            or result["outline_pixels"] <= 0
            or result["selected_label"] != result["label"]
            or result["camera_delta"] is None
            or max(abs(v) for v in result["camera_delta"]) > 0.05
            or result["docks"] != ["Manual annotation"]
        ):
            raise SystemExit(1)
        return
    if args.check:
        rois = ["ROI_1", "ROI_2"] if args.both else [args.roi]
        total_tested = 0
        total_failures = 0
        for roi in rois:
            result = check_viewer(roi, args.experiment)
            total_tested += int(result.get("n_tested", 0))
            total_failures += int(result.get("n_failures", 0))
        print(f"TOTAL nuclei tested: {total_tested}")
        print(f"TOTAL mapping failures: {total_failures}")
        if total_failures:
            raise SystemExit(1)
        return
    if args.annotate:
        from he_mini.napari_annotation_viewer import start_annotation_viewer
        import napari

        ready = {}

        def on_ready(viewer, session, state):
            ready.update(state)
            ready["object_id"] = None if session.annotation.current_row() is None else str(session.annotation.current_row().object_id)
            if args.profile_startup or PROFILE_STARTUP:
                from he_mini.runtime import process_snapshot, write_startup_log

                profile["time_until_ready_s"] = round(state.get("ready_s", 0.0), 4)
                profile["object_id"] = ready.get("object_id")
                profile["opengl"] = _opengl_info()
                profile["snapshot_ready"] = process_snapshot()
                profile["bundle_keys"] = sorted(session.bundle.keys())
                print("wrote", write_startup_log(ROOT, profile, "startup_profile.json"))

        rois = ("ROI_1", "ROI_2") if args.both else (args.roi,)
        viewers = [
            start_annotation_viewer(
                roi,
                sample_set=args.sample_set,
                review_pass=args.review_pass,
                on_ready=on_ready,
            )
            for roi in rois
        ]
        profile["time_until_window_s"] = round(time.perf_counter() - profile["started"], 4)
        napari.run()
        return
    from he_mini.napari_viewer import launch

    launch(
        roi_id=args.roi,
        experiment=args.experiment,
        both=args.both,
        annotate=False,
        sample_set=args.sample_set,
        review_pass=args.review_pass,
    )


if __name__ == "__main__":
    main()
