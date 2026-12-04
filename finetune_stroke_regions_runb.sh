#!/usr/bin/env bash
# Experiment B: original RGB model, patch masks and the frozen v3 epoch-30 teacher.
set -euo pipefail
cd "$(dirname "$0")"
export STROKE_REGION_WEIGHTS="${STROKE_REGION_WEIGHTS:-stroke_extraction/weights_v3_ep30}"
export DATA_PATH="${DATA_PATH:-fontdata_runb_reviewed}"
export TRAIN_MANIFEST="${TRAIN_MANIFEST:-$DATA_PATH/train_json_dual_complete/train_dual.json}"
export TARGET_CACHE="${TARGET_CACHE:-$DATA_PATH/dual_targets_complete}"
export DUAL_ROOT="${DUAL_ROOT:-models/dual_view_reviewed}"
export OUTPUT_DIR="${OUTPUT_DIR:-models/fontify-stroke-v4-reviewed}"
if [[ ! -f "$STROKE_REGION_WEIGHTS/stage_relocalizer_v3.pth" ]]; then
    echo "v4 requires the selected v3 epoch-30 teacher bundle" >&2
    exit 2
fi
export NPROC="${NPROC:-2}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
exec bash finetune_dual_view_runb.sh "$@"
