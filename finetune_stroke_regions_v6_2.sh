#!/usr/bin/env bash
# Run B v6.2: v6.1 with asymmetric F2 local BF Smooth L1 only.
set -euo pipefail
cd "$(dirname "$0")"
export BF_EXTRA_INK_WEIGHT="${BF_EXTRA_INK_WEIGHT:-1.5}"
export OUTPUT_DIR="${OUTPUT_DIR:-models/fontify-stroke-v6.2}"
export MASTER_PORT="${MASTER_PORT:-29562}"
exec bash finetune_stroke_regions_v6.sh "$@"
