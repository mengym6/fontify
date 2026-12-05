#!/usr/bin/env bash
# Independent local/torchrun entry. Existing output directories require explicit --resume.
set -euo pipefail
cd "$(dirname "$0")"
exec "${PYTHON:-python}" -m torch.distributed.run --nproc_per_node="${NPROC:-2}" \
    --master_port="${MASTER_PORT:-29567}" train_runb_v7.py \
    --data-path "${DATA_PATH:-fontdata_runb_reviewed}" \
    --parent "${PARENT_CHECKPOINT:-models/vit_base_font/checkpoint-14.pth}" \
    --teacher "${STROKE_REGION_WEIGHTS:-stroke_extraction/weights_v3_ep30}" \
    --batch-size "${BATCH_SIZE:-2}" --output "${OUTPUT_DIR:-models/fontify-stroke-v7}" "$@"
