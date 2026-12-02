#!/usr/bin/env bash
# Train with the frozen teacher and the regional calibration.
set -euo pipefail
cd "$(dirname "$0")"
export STROKE_REGION_WEIGHTS="${STROKE_REGION_WEIGHTS:-stroke_extraction/weights}"
exec bash finetune_dual_view_runb.sh "$@"
