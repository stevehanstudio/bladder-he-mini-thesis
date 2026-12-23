#!/usr/bin/env python3
"""Run Experiment C Cellpose-SAM on six existing 40x fields. Analysis is separate."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from he_mini.cache import count_objects, fingerprint_array, utc_now, write_json
from he_mini.stains import cellpose_inputs

CROPS = [
    {"id": "r1_dense_lymph"},
    {"id": "r1_epithelial_vessel"},
    {"id": "r1_sparse_rbc"},
    {"id": "r2_dense_fold"},
    {"id": "r2_mixed_nuclei"},
    {"id": "r2_stroma_sparse"},
]

CROP_DIR = ROOT / "experiments" / "resolution_compare" / "crops"
MASK_DIR = ROOT / "experiments" / "nuclear_vs_cell" / "masks"
MASK_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    import torch
    from cellpose import models

    use_gpu = bool(torch.cuda.is_available())
    model = models.CellposeModel(gpu=use_gpu)
    records = []
    for crop in CROPS:
        field = crop["id"]
        path = MASK_DIR / f"{field}_C_masks.npy"
        if path.exists():
            masks = np.load(path)
            print(field, "reused", int(masks.max()), flush=True)
            continue
        rgb = np.array(Image.open(CROP_DIR / f"{field}_40x.png").convert("RGB"))
        img = cellpose_inputs(rgb)["cellpose_hematoxylin_eosin"]
        masks = model.eval(
            img,
            diameter=50,
            channel_axis=-1,
            normalize=True,
            flow_threshold=0.4,
            cellprob_threshold=0.0,
            min_size=15,
        )[0].astype(np.uint32)
        if use_gpu:
            torch.cuda.synchronize()
        np.save(path, masks)
        rec = {
            "field": field,
            "experiment": "C",
            "input": "channel0=hematoxylin_od scaled, channel1=eosin_od scaled, channel2=zeros",
            "channel_axis": -1,
            "diameter": 50,
            "normalize": True,
            "flow_threshold": 0.4,
            "cellprob_threshold": 0.0,
            "min_size": 15,
            "n_detected": count_objects(masks),
            "mask_fingerprint": fingerprint_array(masks),
            "device": "cuda" if use_gpu else "cpu",
            "created_utc": utc_now(),
        }
        write_json(MASK_DIR / f"{field}_C_meta.json", rec)
        records.append(rec)
        print(field, rec["n_detected"], flush=True)
    write_json(MASK_DIR / "experiment_C_manifest.json", {"records": records, "created_utc": utc_now()})


if __name__ == "__main__":
    main()
