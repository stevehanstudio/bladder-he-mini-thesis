#!/usr/bin/env bash
# Launch blinded nuclear annotation with reduced CPU priority and thread limits.
# Usage:
#   bash scripts/launch_annotation.sh ROI_1 pilot_random
#   CPU_THREADS=2 NICE_LEVEL=10 bash scripts/launch_annotation.sh ROI_2 repeat_blinded
#   BACKGROUND=1 bash scripts/launch_annotation.sh ROI_1 pilot_random

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ROI="${1:-ROI_1}"
SAMPLE_SET="${2:-pilot_random}"
REVIEW_PASS="${REVIEW_PASS:-}"
CPU_THREADS="${CPU_THREADS:-2}"
NICE_LEVEL="${NICE_LEVEL:-10}"
PYTHON="${PYTHON:-}"
LOG_DIR="${ROOT}/results/diagnostics"
mkdir -p "${LOG_DIR}"
STAMP="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="${LOG_DIR}/annotation_launch_${ROI}_${SAMPLE_SET}_${STAMP}.log"

if [[ -z "${PYTHON}" ]]; then
  if [[ -x "${HOME}/miniforge3/envs/napari-env/bin/python" ]]; then
    PYTHON="${HOME}/miniforge3/envs/napari-env/bin/python"
  else
    PYTHON="python"
  fi
fi

export OMP_NUM_THREADS="${CPU_THREADS}"
export OPENBLAS_NUM_THREADS="${CPU_THREADS}"
export MKL_NUM_THREADS="${CPU_THREADS}"
export NUMEXPR_NUM_THREADS="${CPU_THREADS}"
export NUMBA_NUM_THREADS="${CPU_THREADS}"

CMD=(
  nice -n "${NICE_LEVEL}"
  "${PYTHON}" "${ROOT}/scripts/launch_napari.py"
  --roi "${ROI}"
  --annotate
  --sample-set "${SAMPLE_SET}"
  --cpu-threads "${CPU_THREADS}"
)
if [[ -n "${REVIEW_PASS}" ]]; then
  CMD+=(--review-pass "${REVIEW_PASS}")
fi
if [[ "${PROFILE_STARTUP:-0}" == "1" ]]; then
  CMD+=(--profile-startup)
fi

cd "${ROOT}"
echo "Logging to ${LOG_FILE}"
if [[ "${BACKGROUND:-0}" == "1" ]]; then
  nohup "${CMD[@]}" >"${LOG_FILE}" 2>&1 &
  echo "Started annotation viewer in background with PID $!"
else
  "${CMD[@]}" 2>&1 | tee "${LOG_FILE}"
fi
