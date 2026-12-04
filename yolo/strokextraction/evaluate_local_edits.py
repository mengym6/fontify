"""Score added GEN ink and lost GT ink on the independent local-edit challenge."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
from torch.nn import functional as F
from torch.utils.tensorboard import SummaryWriter

from calliphase_io import SIZE, inputs, mask_iou, rows, target_ink
from calliphase_specialist import load_pipeline


def score(truth, pred):
    hits = 0
    if truth and pred:
        matrix = np.asarray([[mask_iou(x, y) for y in pred] for x in truth])
        i, j = linear_sum_assignment(-(matrix + (1 + min(matrix.shape)) * (matrix >= 0.5)))
        hits = int((matrix[i, j] >= 0.5).sum())
    # Fontify consumes the union of ink pixels, including when a single edit splits
    # into several predicted components. Keep the original instance counts as well.
    target = np.zeros((SIZE, SIZE), dtype=bool)
    region = np.zeros_like(target)
    for mask in truth:
        target |= np.asarray(mask, dtype=bool)
    for mask in pred:
        region |= np.asarray(mask, dtype=bool)
    return Counter(hits=hits, truth=len(truth), predicted=len(pred),
                   true_pixels=int(target.sum()), predicted_pixels=int(region.sum()),
                   overlap_pixels=int((target & region).sum()))


@torch.no_grad()
def registration_drift(model, data, challenge, test):
    """Compare GT-indexed sampling coordinates before and after same-geometry ink edits."""
    parents = {r["pair_id"]: r for r in test}
    ink_shifts, affected_shifts = [], []
    probed = moved_to_ink = removals = 0
    for row in challenge:
        parent = parents[row["provenance"]["parent_pair_id"]]
        fields = row["inputs"]
        if any(fields[k] != parent["inputs"][k] for k in ("gt_image", "ref_regions")):
            raise ValueError(f"Cannot compare grids with different reference prompts: {row['pair_id']}")
        clean = inputs(data, parent["inputs"])
        edited = inputs(data, fields)
        before, _ = model.registration_grid(clean)
        after, _ = model.registration_grid(edited)
        shifts = torch.linalg.vector_norm(after - before, dim=-1)[0] * ((SIZE - 1) / 2)
        shifts = shifts.cpu().numpy()
        ink_shifts.append(shifts[edited["gt"] > 0.5])
        segments = row["supervision"].get("missing_segments", [])
        if not segments:
            continue
        removals += 1
        # Both grids map fixed GT points to GEN. Probe only anchor points that the
        # clean grid maps into ink the edit actually erased, using the exact edit mask.
        for segment in segments:
            k = next(i for i, ref in enumerate(edited["refs"])
                     if ref["id"] == segment["gt_region_id"])
            anchor = edited["anchors"][k].astype(bool)
            affected_shifts.append(shifts[anchor])
            removed = torch.as_tensor(target_ink(edited, segment), device=before.device, dtype=before.dtype)[None, None]
            remaining = torch.as_tensor(edited["gen"] > 0.5, device=after.device, dtype=after.dtype)[None, None]
            sampled_removed = F.grid_sample(removed, before, mode="nearest", align_corners=True)
            sampled_remaining = F.grid_sample(remaining, after, mode="nearest", align_corners=True)
            eligible = anchor & sampled_removed[0, 0].bool().cpu().numpy()
            probed += int(eligible.sum())
            moved_to_ink += int((eligible & sampled_remaining[0, 0].bool().cpu().numpy()).sum())
    result = dict(pairs=len(challenge), removal_pairs=removals, erased_points_probed=probed,
                  erased_points_now_on_surviving_ink=moved_to_ink)
    for name, parts in (("gt_ink", ink_shifts), ("affected_BF_anchor", affected_shifts)):
        if parts:
            pixels = np.concatenate(parts)
            result[name + "_mean_shift_px"] = float(pixels.mean())
            result[name + "_p95_shift_px"] = float(np.percentile(pixels, 95))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("upstream", "weights", "data", "out"):
        p.add_argument("--" + key, required=True, type=Path)
    p.add_argument("--tb", type=Path)
    p.add_argument("--step", type=int, default=0)
    p.add_argument("--registration-drift", action="store_true",
                   help="Also compare frozen SDNet fields on edited images and their clean parents")
    a = p.parse_args()
    model = load_pipeline(a.upstream, a.weights, "cuda")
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
        result = model.predict(s, include_local_missing=True)
        missing = result["missing_segments"]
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
        for name, den in [("pixel_recall", "true_pixels"), ("pixel_precision", "predicted_pixels")]:
            if v[den]:
                out[k][name] = v["overlap_pixels"] / v[den]
        if writer:
            for tag, val in out[k].items():
                writer.add_scalar("local_challenge/" + k + "/" + tag, val, a.step)
    if a.registration_drift:
        out["registration_drift"] = registration_drift(model, a.data, challenge, test)
        if writer:
            for tag, val in out["registration_drift"].items():
                writer.add_scalar("registration_drift/" + tag, val, a.step)
    if writer:
        writer.close()
    a.out.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k.startswith("all/")}))


if __name__ == "__main__":
    main()
