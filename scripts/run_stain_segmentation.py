#!/usr/bin/env python3
"""Run 40x RGB, hematoxylin, and grayscale Cellpose comparisons on cached crops."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from he_mini.cache import count_objects, fingerprint_array, utc_now, write_json
from he_mini.stains import cellpose_inputs

CROP_DIR = ROOT / "experiments" / "resolution_compare" / "crops"
OUT = ROOT / "experiments" / "stain_compare" / "masks"
OUT.mkdir(parents=True, exist_ok=True)

FIELDS = [
    "r1_dense_lymph",
    "r1_epithelial_vessel",
    "r1_sparse_rbc",
    "r2_dense_fold",
    "r2_mixed_nuclei",
    "r2_stroma_sparse",
]
EXPERIMENTS = {
    "rgb": "rgb",
    "hematoxylin": "cellpose_hematoxylin",
    "grayscale": "cellpose_grayscale",
}


def main() -> None:
    import torch
    from cellpose import models

    use_gpu = bool(torch.cuda.is_available())
    model = models.CellposeModel(gpu=use_gpu)
    records = []
    for field in FIELDS:
        rgb = np.array(Image.open(CROP_DIR / f"{field}_40x.png").convert("RGB"))
        inputs = cellpose_inputs(rgb)
        np.save(OUT / f"{field}_hematoxylin_od.npy", inputs["hematoxylin_od"])
        Image.fromarray(inputs["cellpose_hematoxylin"]).save(OUT / f"{field}_cellpose_hematoxylin.png")
        Image.fromarray(inputs["cellpose_grayscale"]).save(OUT / f"{field}_cellpose_grayscale.png")
        for exp_name, key in EXPERIMENTS.items():
            img = inputs[key]
            t0 = time.perf_counter()
            masks = model.eval(
                img,
                diameter=50,
                channel_axis=-1,
                normalize=True,
                flow_threshold=0.4,
                cellprob_threshold=0.0,
                min_size=15,
            )[0].astype(np.int32)
            if use_gpu:
                torch.cuda.synchronize()
            runtime = time.perf_counter() - t0
            stem = f"{field}_{exp_name}"
            np.save(OUT / f"{stem}_masks.npy", masks)
            rec = {
                "field": field,
                "experiment": exp_name,
                "input_key": key,
                "n_detected": count_objects(masks),
                "runtime_s": runtime,
                "device": "cuda" if use_gpu else "cpu",
                "cellpose_gpu": use_gpu,
                "diameter": 50,
                "mask_fingerprint": fingerprint_array(masks),
                "created_utc": utc_now(),
            }
            write_json(OUT / f"{stem}_meta.json", rec)
            records.append(rec)
            print(json.dumps(rec), flush=True)
    write_json(OUT / "stain_segmentation_manifest.json", {"records": records})


if __name__ == "__main__":
    main()
