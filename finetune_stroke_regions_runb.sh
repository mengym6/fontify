#!/usr/bin/env bash
# Experiment B: original RGB model, patch masks and the frozen 70-epoch teacher.
set -euo pipefail
cd "$(dirname "$0")"
export STROKE_REGION_WEIGHTS="${STROKE_REGION_WEIGHTS:-stroke_extraction/weights}"
export OUTPUT_DIR="${OUTPUT_DIR:-models/fontify-stroke-v2}"
export NPROC="${NPROC:-2}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
exec bash finetune_dual_view_runb.sh "$@"
