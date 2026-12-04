#!/usr/bin/env bash
# Run B v6: F1 alone for 30 epochs, then v5 dual-view training through epoch 51.
set -euo pipefail
cd "$(dirname "$0")"
if (( $# )); then
    echo 'Configure this launcher with F1_ONLY_EPOCHS, F1_FULL_PROBABILITY and OUTPUT_DIR environment variables.' >&2
    exit 2
fi
export F1_ONLY_EPOCHS="${F1_ONLY_EPOCHS:-30}"
export F1_FULL_PROBABILITY="${F1_FULL_PROBABILITY:-0.1}"
export OUTPUT_DIR="${OUTPUT_DIR:-models/fontify-stroke-v6}"
export MASTER_PORT="${MASTER_PORT:-29558}"
exec bash finetune_stroke_regions_runb.sh
