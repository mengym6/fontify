#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 7 ]]; then
  echo "Usage: verify_after_training.sh PYTHON UPSTREAM ARCHIVE RUN TRAIN_LOG TRAIN_PID_FILE DELIVERY" >&2
  exit 2
fi

python_exe="$1"
upstream="$2"
archive="$3"
run="$4"
train_log="$5"
pid_file="$6"
delivery="$7"
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

pid="$(cat "$pid_file")"
while ! grep -q '^Finished all three stages$' "$train_log"; do
  state="$(ps -p "$pid" -o stat= || true)"
  if [[ -z "$state" || "$state" == *Z* ]]; then
    if grep -q '^Generating registration priors$' "$train_log" &&
       ! grep -q '^Training SegNet$' "$train_log" &&
       grep -q 'zero-size array to reduction operation' "$train_log"; then
      echo "An empty warped prior stopped the upstream diagnostic. Continuing from final SDNet."
      assets_dir="$(dirname "$archive")"
      "$python_exe" "$script_dir/train.py" --upstream "$upstream" --archive "$archive"         --vgg "$assets_dir/vgg.pth" --content "$assets_dir/content.pth"         --output "$run" --resume-after-sdnet >> "$train_log" 2>&1
      break
    fi
    echo "Training exited before completing all stages. See $train_log" >&2
    exit 1
  fi
  sleep 45
done

mkdir "$delivery"
mkdir "$delivery/weights"
cp "$run/out/SDNet_RHSEDB/model/sdnet_model.pth" "$delivery/weights/"
cp "$run/out/SegNet_RHSEDB/model/model.pth" "$delivery/weights/"
cp "$run/out/ExtractNet_RHSEDB/model/model_extract.pth" "$delivery/weights/"
cp "$run/training.json" "$delivery/"
cp "$train_log" "$delivery/training.log"
cp "$run/dataset_forSegNet_ExtractNet_RHSEDB/qualitative_result.txt" "$delivery/sdnet_qualitative_result.txt"

"$python_exe" - "$delivery/weights" <<'PY'
from pathlib import Path
import sys
import torch
weights = Path(sys.argv[1])
expected = {"sdnet_model.pth": 39, "model.pth": 9, "model_extract.pth": 19}
for name, epoch in expected.items():
    state = torch.load(weights / name, map_location="cpu")
    if state["start_epoch"] != epoch:
        raise SystemExit(f"{name}: expected zero-based epoch {epoch}, received {state['start_epoch']}")
    print(f"{name}: verified final epoch {epoch + 1}")
PY

"$python_exe" "$script_dir/test_rhsedb.py" --upstream "$upstream" --archive "$archive" \
  --weights "$delivery/weights" --device cuda --output "$delivery/test"
(
  cd "$delivery"
  sha256sum weights/*.pth training.json test/metrics.json test/test_per_glyph.csv > SHA256SUMS
)
date -u '+%Y-%m-%dT%H:%M:%SZ' > "$delivery/COMPLETE"
