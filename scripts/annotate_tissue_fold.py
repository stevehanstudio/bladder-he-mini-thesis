#!/usr/bin/env python3
"""Manually annotate a suspected tissue fold and save a reusable mask.

Dark staining is not used as an automatic fold detector. Draw polygons only
after visual review. The saved mask stays in results/annotations/.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from he_mini.fold_annotation import polygons_to_mask, save_fold_mask
from he_mini.nuclei import MPP_UM, load_rgb


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roi", default="ROI_2", choices=["ROI_1", "ROI_2"])
    parser.add_argument("--notes", default="Manual tissue-fold annotation")
    args = parser.parse_args()

    try:
        import napari
    except ImportError as exc:
        raise SystemExit("Activate napari-env before running this annotation tool.") from exc

    rgb = load_rgb(args.roi)
    viewer = napari.Viewer(title=f"{args.roi} tissue-fold annotation")
    viewer.add_image(rgb, name="H&E RGB", rgb=True, scale=(MPP_UM, MPP_UM))
    shapes = viewer.add_shapes(
        name="Suspected fold polygons",
        scale=(MPP_UM, MPP_UM),
        edge_color="yellow",
        face_color=[1.0, 1.0, 0.0, 0.25],
    )
    print("Draw polygons around suspected fold regions, then close the viewer to save.")
    napari.run()
    polygons = []
    for shape, kind in zip(shapes.data, shapes.shape_type):
        if kind in {"polygon", "path"}:
            polygons.append(np.asarray(shape))
    if not polygons:
        raise SystemExit("No polygons were drawn. No mask was saved.")
    mask = polygons_to_mask(polygons, rgb.shape[:2])
    path = save_fold_mask(args.roi, mask, notes=args.notes, source="napari_manual_polygon")
    print(f"Saved {path} with {int(mask.sum())} excluded pixels")


if __name__ == "__main__":
    main()
