# GPU and container investigation

This note records the local execution-environment review for the bladder H&E mini-thesis. No drivers, system CUDA packages, Docker daemon settings, or existing containers were modified.

## Host

- Ubuntu 24.04.5 LTS, kernel `7.0.0-1027-nvidia`
- Architecture: `aarch64`
- GPU: NVIDIA GB10, compute capability 12.1
- Driver: 580.196.07, CUDA compatibility reported by `nvidia-smi`: 13.0
- CUDA toolkit directory present: `/usr/local/cuda-13.0` (`nvcc` is not on `PATH`)
- Unified memory: 121 GiB visible to the OS
- Docker 29.6.2 with NVIDIA Container Toolkit 1.20.3 and the `nvidia` runtime

## Current workshop environment

- Environment: `comp_path_workshop`
- Python 3.10.20
- PyTorch 2.10.0+cpu, CUDA unavailable
- Cellpose 4.0.9

This remains the CPU analysis environment. It was not replaced.

## Existing GPU options

### A. Continue on CPU

Works, but 40x Cellpose inference on a 1024 x 1024 crop is about 7.5 s in the GPU-capable environment when forced onto CPU.

### B. Existing `cellpose-nvidia` container

- Image: `cellpose-nvidia:latest`, built from NVIDIA PyTorch 25.12
- GPU tensor allocation succeeded
- Cellpose 4.0.8 segmented a 40x crop on CUDA in about 1.9 s
- The image does not currently include scikit-image, pandas, OpenSlide, or Matplotlib

### C. Existing `cellpose_arm64` conda environment

- PyTorch 2.11.0.dev20260115+cu130
- CUDA available on NVIDIA GB10
- Cellpose 4.0.8
- GPU tensor allocation and matrix multiplication succeeded
- Cellpose initialized on `cuda:0`

This is the preferred existing GPU environment for new segmentation experiments.

### D / E. New container or native PyTorch install

Not required for this iteration. Official PyTorch builds now support aarch64 CUDA, and this machine already has working GPU environments.

## CPU versus GPU test

Same 40x crop, Cellpose-SAM, diameter 50, Cellpose 4.0.8, `cellpose_arm64`:

| Device | Init s | Median inference s | Detected | Retained | Median diameter um |
|---|---:|---:|---:|---:|---:|
| GPU | 1.24 | 0.75 | 474 | 435 | 4.36 |
| CPU | 0.81 | 7.46 | 473 | 434 | 4.37 |

Foreground IoU between CPU and GPU masks was 0.995. The masks were not pixel-identical.

## Recommended launch procedure

Use `comp_path_workshop` for notebook review and CPU analysis.

Use `cellpose_arm64` for GPU segmentation:

```bash
conda activate cellpose_arm64
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

To run the existing NVIDIA Cellpose container without modifying it:

```bash
docker run --rm --gpus all --ipc=host \
  -v "$PWD":/workspace \
  -v /home/steve/Projects/HeLab/BladderDIVE/raw:/slides:ro \
  cellpose-nvidia:latest bash
```

Stop a container with `exit` or `docker stop`. Do not delete existing images.

Jupyter can stay in the CPU workshop environment and load cached GPU masks. A later step can register a `cellpose_arm64` Jupyter kernel if interactive GPU execution from notebooks is needed.

## Version note

The original resolution-comparison masks were generated with Cellpose 4.0.9 on CPU. New GPU experiments use Cellpose 4.0.8. Those historical CPU masks are preserved and are not silently mixed with GPU results.
