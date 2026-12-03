#!/usr/bin/env bash
# Experiment B: original RGB model, patch masks and the frozen 70-epoch teacher.
set -euo pipefail
cd "$(dirname "$0")"
export STROKE_REGION_WEIGHTS="${STROKE_REGION_WEIGHTS:-stroke_extraction/weights}"
export DATA_PATH="${DATA_PATH:-fontdata_example}"
export TRAIN_MANIFEST="${TRAIN_MANIFEST:-$DATA_PATH/train_json_dual_complete/train_dual.json}"
export TARGET_CACHE="${TARGET_CACHE:-$DATA_PATH/dual_targets_complete}"
export DUAL_ROOT="${DUAL_ROOT:-models/dual_view_complete}"
export OUTPUT_DIR="${OUTPUT_DIR:-models/fontify-stroke-v2-complete-labels}"
export NPROC="${NPROC:-2}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
exec bash finetune_dual_view_runb.sh "$@"
