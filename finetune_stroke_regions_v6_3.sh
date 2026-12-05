#!/usr/bin/env bash
# v6.3: local Stroke defect directions plus global F2 excess-ink weighting.
set -euo pipefail
cd "$(dirname "$0")"
export BF_EXTRA_INK_WEIGHT=1.0
export BF_DEFECT_INK_WEIGHT="${BF_DEFECT_INK_WEIGHT:-1.5}"
export F2_EXTRA_INK_WEIGHT="${F2_EXTRA_INK_WEIGHT:-1.5}"
export BF_OVERLAP_POLICY="${BF_OVERLAP_POLICY:-independent}"
export OUTPUT_DIR="${OUTPUT_DIR:-models/fontify-stroke-v6.3}"
export MASTER_PORT="${MASTER_PORT:-29563}"
exec bash finetune_stroke_regions_v6.sh "$@"
