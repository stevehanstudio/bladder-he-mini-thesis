#!/usr/bin/env python3
"""Extract native 40x ROIs and run GPU Cellpose-SAM segmentation."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from he_mini.cache import fingerprint_array, fingerprint_file, utc_now, write_json
from he_mini.paths import load_metadata, slide_path

ROI_DIR = ROOT / "rois" / "native_40x"
MASK_DIR = ROOT / "results" / "segmentation"
ROI_DIR.mkdir(parents=True, exist_ok=True)
MASK_DIR.mkdir(parents=True, exist_ok=True)


def extract_rois() -> dict:
    import openslide

    meta = load_metadata()
    slide = openslide.OpenSlide(str(slide_path()))
    mpp = float(slide.properties.get("openslide.mpp-x", meta["native_mpp_um"]))
    extracted = {}
    for roi_id in ("ROI_1", "ROI_2"):
        x, y = meta[roi_id]["level0_xy"]
        size = int(meta[roi_id]["level0_size"])
        out = ROI_DIR / f"{roi_id}_40x.png"
        if not out.exists():
            img = np.array(slide.read_region((int(x), int(y)), 0, (size, size)).convert("RGB"))
            Image.fromarray(img).save(out)
        extracted[roi_id] = {
            "path": str(out),
            "level0_xy": [int(x), int(y)],
            "size": size,
            "mpp_um": mpp,
            "fingerprint": fingerprint_file(out),
        }
    write_json(ROI_DIR / "roi_extract_metadata.json", extracted)
    return extracted


def segment_rois(extracted: dict) -> None:
    import torch
    from cellpose import models

    use_gpu = bool(torch.cuda.is_available())
    model = models.CellposeModel(gpu=use_gpu)
    records = []
    for roi_id, info in extracted.items():
        rgb = np.array(Image.open(info["path"]).convert("RGB"))
        t0 = time.perf_counter()
        masks = model.eval(
            rgb,
            diameter=50,
            channel_axis=-1,
            normalize=True,
            flow_threshold=0.4,
            cellprob_threshold=0.0,
            min_size=15,
        )[0].astype(np.uint32)
        if use_gpu:
            torch.cuda.synchronize()
        runtime = time.perf_counter() - t0
        raw_path = MASK_DIR / f"{roi_id}_raw_masks.npy"
        np.save(raw_path, masks)
        rec = {
            "roi_id": roi_id,
            "n_detected": int(masks.max()),
            "runtime_s": runtime,
            "device": "cuda" if use_gpu else "cpu",
            "gpu_name": torch.cuda.get_device_name(0) if use_gpu else None,
            "diameter": 50,
            "image_shape": list(rgb.shape),
            "mask_fingerprint": fingerprint_array(masks),
            "image_fingerprint": info["fingerprint"],
            "created_utc": utc_now(),
            "peak_cuda_mb": float(torch.cuda.max_memory_allocated() / 1e6) if use_gpu else None,
        }
        write_json(MASK_DIR / f"{roi_id}_segmentation_meta.json", rec)
        records.append(rec)
        print(json.dumps(rec), flush=True)
    write_json(MASK_DIR / "segmentation_manifest.json", {"records": records})


def main() -> None:
    extracted = extract_rois()
    segment_rois(extracted)


if __name__ == "__main__":
    main()
