"""Predict from GT, GEN and reference regions; optional overlay on the input pair."""

import argparse
import json
from pathlib import Path

from calliphase_io import export_result, inputs, preview
from calliphase_specialist import load_pipeline


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("upstream", "weights", "data", "input", "output"):
        p.add_argument("--" + k, required=True, type=Path)
    p.add_argument("--pair-id", help="Select one record from an indexed JSONL")
    p.add_argument("--overlay", type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument("--local-missing", action="store_true", help="Also query lost ink segments on GT")
    a = p.parse_args()
    if a.pair_id:
        with a.input.open() as stream:
            row = next((v for line in stream if (v := json.loads(line))["pair_id"] == a.pair_id), None)
        if row is None:
            p.error("pair ID is absent from the index")
    else:
        row = json.loads(a.input.read_text())
    s = inputs(a.data, row.get("inputs", row))
    pipeline = load_pipeline(a.upstream, a.weights, a.device)
    result = pipeline.predict(s)
    if a.local_missing:
        result["missing_segments"] = pipeline.missing_segments(s)
    result["pair_id"] = row.get("pair_id")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(export_result(result, s["wh"]), ensure_ascii=False, indent=2) + "\n")
    if a.overlay:
        a.overlay.parent.mkdir(parents=True, exist_ok=True)
        preview(s, result).save(a.overlay)


if __name__ == "__main__":
    main()
