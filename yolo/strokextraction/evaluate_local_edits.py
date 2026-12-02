"""Score added GEN ink and lost GT ink on the independent local-edit challenge."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from torch.utils.tensorboard import SummaryWriter

from calliphase_io import inputs, mask_iou, rows, target_ink
from calliphase_model_io import PairPipeline


def score(truth, pred):
    hits = 0
    if truth and pred:
        matrix = np.asarray([[mask_iou(x, y) for y in pred] for x in truth])
        i, j = linear_sum_assignment(-(matrix + (1 + min(matrix.shape)) * (matrix >= 0.5)))
        hits = int((matrix[i, j] >= 0.5).sum())
    return Counter(hits=hits, truth=len(truth), predicted=len(pred))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("upstream", "weights", "data", "out"):
        p.add_argument("--" + key, required=True, type=Path)
    p.add_argument("--tb", type=Path)
    p.add_argument("--step", type=int, default=0)
    a = p.parse_args()
    model = PairPipeline(a.upstream, a.weights, "cuda")
    model.stage(-1)
    counts = defaultdict(Counter)
    challenge = rows(a.data / "challenge.jsonl")
    test = rows(a.data / "test.jsonl")
    controls = []
    for recipe in ("appearance", "phase_shift", "component_warp"):
        pool = sorted(
            (r for r in test if r["domain"] == "synthetic_gen" and r["provenance"]["recipe"] == recipe),
            key=lambda r: r["pair_id"],
        )
        controls.extend(pool[:20])
    control_ids = {r["pair_id"] for r in controls}
    for row in challenge + controls:
        s = inputs(a.data, row["inputs"])
        lab = row["supervision"]
        recipe = row["provenance"]["recipe"]
        result = model.predict(s)
        missing = model.missing_segments(s)
        for kind, pred in [("extra", result["extras"]), ("missing_segment", missing)]:
            field = "extras" if kind == "extra" else "missing_segments"
            truth = [target_ink(s, x) for x in lab.get(field, [])]
            v = score(truth, [x["target_mask"] for x in pred])
            group = "unaltered_or_warped_control" if row["pair_id"] in control_ids else "all"
            v["pairs"] = 1
            counts[group + "/" + kind].update(v)
            counts[recipe + "/" + kind].update(v)
    out = {}
    writer = SummaryWriter(str(a.tb)) if a.tb else None
    for k, v in sorted(counts.items()):
        out[k] = dict(v)
        for name, den in [("recall", "truth"), ("precision", "predicted")]:
            if v[den]:
                out[k][name] = v["hits"] / v[den]
        if writer:
            for tag, val in out[k].items():
                writer.add_scalar("local_challenge/" + k + "/" + tag, val, a.step)
    if writer:
        writer.close()
    a.out.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k.startswith("all/")}))


if __name__ == "__main__":
    main()
