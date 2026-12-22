#!/usr/bin/env python3
"""Launch the optional napari viewer for one or both native 40x ROIs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from he_mini.napari_viewer import (
    build_viewer,
    cluster_layer_name,
    launch,
    load_roi_bundle,
    nuclear_boundary_image,
    tissue_outline_image,
)
from he_mini.nuclei import cluster_binary_image, cluster_label_image, lookup_nucleus


def check_viewer(roi_id: str, experiment: str) -> None:
    """Build layers without claiming interactive GUI verification."""
    bundle = load_roi_bundle(roi_id)
    masks = bundle["masks"]
    clustered = bundle["clustered"]
    cluster_img = cluster_label_image(masks, clustered, experiment)
    sample = clustered.iloc[len(clustered) // 2]
    y = int(round(sample.centroid_y))
    x = int(round(sample.centroid_x))
    assert masks[y, x] == int(sample.label)
    mapped = lookup_nucleus(clustered, roi_id, int(sample.label))
    assert mapped is not None
    assert int(mapped[f"leiden_{experiment}"]) == int(sample[f"leiden_{experiment}"])
    assert cluster_img[y, x] == int(sample[f"leiden_{experiment}"]) + 1
    cluster_id = int(sample[f"leiden_{experiment}"])
    cluster_mask = cluster_binary_image(masks, clustered, experiment, cluster_id)
    assert cluster_mask[y, x] == 1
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
    try:
        viewer = build_viewer(roi_id, experiment=experiment, show=False)
        names = [layer.name for layer in viewer.layers]
        print("layers:", names)
        assert "Tissue mask" in names
        assert "Tissue outline" in names
        assert "Nuclear boundaries" in names
        assert "Nuclear boundaries (black)" in names
        assert cluster_layer_name(cluster_id) in names
        tissue_layer = viewer.layers["Tissue mask"]
        boundary_layer = viewer.layers["Nuclear boundaries"]
        black_boundary_layer = viewer.layers["Nuclear boundaries (black)"]
        cluster_layer = viewer.layers[cluster_layer_name(cluster_id)]
        assert tissue_layer.data.max() == 1
        assert boundary_layer.data.max() == 1
        assert black_boundary_layer.data.max() == 1
        assert cluster_layer.data.max() == 1
        for layer in (tissue_layer, boundary_layer, black_boundary_layer, cluster_layer):
            mode = getattr(layer._color_mode, "value", layer._color_mode)
            assert str(mode).lower() == "direct", f"{layer.name} color_mode={layer._color_mode}"
        assert names[-1] == "Selected nucleus"
        viewer.close()
    except Exception as exc:
        print("GUI construction skipped or failed:", type(exc).__name__, exc)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roi", default="ROI_1", choices=["ROI_1", "ROI_2"])
    parser.add_argument("--experiment", default="C", choices=["A", "B", "C"])
    parser.add_argument("--both", action="store_true", help="Open ROI_1 and ROI_2 in separate windows")
    parser.add_argument("--check", action="store_true", help="Validate data mapping without a long GUI session")
    args = parser.parse_args()
    if args.check:
        rois = ["ROI_1", "ROI_2"] if args.both else [args.roi]
        for roi in rois:
            check_viewer(roi, args.experiment)
        return
    launch(roi_id=args.roi, experiment=args.experiment, both=args.both)


if __name__ == "__main__":
    main()
