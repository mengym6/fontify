#!/usr/bin/env python3
"""Score a Run B v8 HPO trial on 448px native resolution with sealed lockbox & hard constraints.

Supports two modes:
1. GPU inference + scoring (`--ckpt PATH`): imports `diag_capacity` directly (identical metric math,
   supports `--n-train 0` cleanly for fast Wave 1 screening) and saves `<label>_per_sample.json`.
2. Pure-CPU offline scoring (`--per-sample-json PATH`): scores an existing per-sample JSON file.
"""

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SPACE = Path(__file__).resolve().parent / "search_space.json"
DEFAULT_SPLIT = Path(__file__).resolve().parent / "val_split_148_81.json"
WIDTH_BINS = ((0, 8), (8, 14), (14, 20), (20, 30), (30, 999))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_val_split(data_root: Path, seed: int = 20261208) -> dict[str, Any]:
    """Build deterministic target-glyph-grouped stratified val_select / val_lockbox split."""
    sys.path.insert(0, str(ROOT))
    from data.dual_dataset import DualDataset
    from util.masking_generator import MaskingGenerator
    from util.runb_data import validation_files

    fixed_path = data_root / "val_pairs_fixed_clean.json"
    mg = MaskingGenerator((56, 28), 784, max_num_patches=392)
    val = DualDataset(
        data_root,
        validation_files(data_root),
        data_root / "dual_targets_complete",
        mg,
        is_train=False,
        fixed_pair_path=fixed_path,
        stroke_references=True,
    )

    def author_of(target_path: str) -> str:
        parts = target_path.split("/")
        folder = parts[3] if len(parts) > 3 else target_path
        for suf in ("BF", "JT"):
            if folder.endswith(suf):
                return folder[: -len(suf)]
        return folder

    expected_paths = [val._fixed_pairs[p["target_path"]]["target_path"] for p in val.pairs]
    by_author: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    for idx, tp in enumerate(expected_paths):
        by_author[author_of(tp)][tp].append(idx)

    rng = random.Random(seed)
    select_idx: list[int] = []
    lockbox_idx: list[int] = []
    by_author_counts: dict[str, dict[str, int]] = {}
    for author in sorted(by_author):
        groups = sorted(by_author[author].items())
        rng.shuffle(groups)
        total_rows = sum(len(v) for _, v in groups)
        target_lock = round(total_rows / 3)
        cur = 0
        a_sel: list[int] = []
        a_lock: list[int] = []
        for _, idxs in groups:
            if cur < target_lock and abs((cur + len(idxs)) - target_lock) <= abs(cur - target_lock):
                a_lock.extend(idxs)
                cur += len(idxs)
            else:
                a_sel.extend(idxs)
        select_idx.extend(a_sel)
        lockbox_idx.extend(a_lock)
        by_author_counts[author] = {
            "total": total_rows,
            "unique_targets": len(groups),
            "select": len(a_sel),
            "lockbox": len(a_lock),
        }

    select_idx.sort()
    lockbox_idx.sort()
    sel_targets = {expected_paths[i] for i in select_idx}
    lock_targets = {expected_paths[i] for i in lockbox_idx}
    if sel_targets & lock_targets:
        raise RuntimeError("target_path leakage between select and lockbox")
    if len(select_idx) + len(lockbox_idx) != 229 or set(select_idx) & set(lockbox_idx):
        raise RuntimeError("split indices must partition 0..228")

    return {
        "seed": seed,
        "grouping": "partner_target_path_stratified_by_author",
        "val_pairs_sha256": sha256_file(fixed_path),
        "n_total": 229,
        "n_select": len(select_idx),
        "n_lockbox": len(lockbox_idx),
        "shared_target_paths": 0,
        "by_author": by_author_counts,
        "select_indices": select_idx,
        "lockbox_indices": lockbox_idx,
        "expected_target_paths": expected_paths,
    }


def aggregate_rows(rows: list[dict[str, Any]], objective_cfg: dict[str, Any]) -> dict[str, Any]:
    """Aggregate diag_capacity per-sample rows and compute J_HPO."""
    if not rows:
        raise ValueError("cannot aggregate empty per-sample rows")
    scalar_keys = (
        "iou@0.3",
        "iou@0.5",
        "iou@0.7",
        "prec",
        "rec",
        "inkR",
        "tolR@2",
        "tolP@2",
        "tolR@4",
        "tolP@4",
        "tolR@8",
        "tolR@16",
        "iou_dil6",
        "bF@2",
        "perim_ratio",
        "sk_missing4",
    )
    out: dict[str, Any] = {"n": len(rows)}
    for k in scalar_keys:
        vals = [float(r[k]) for r in rows if k in r and math.isfinite(float(r[k]))]
        if vals:
            out[k] = float(np.mean(vals))
    for lo, hi in WIDTH_BINS:
        n_key, h_key = f"skN_{lo}_{hi}", f"skHit_{lo}_{hi}"
        if n_key in rows[0] and h_key in rows[0]:
            tot_n = sum(int(r[n_key]) for r in rows)
            tot_h = sum(int(r[h_key]) for r in rows)
            out[f"skRecall_w{lo}-{hi}"] = float(tot_h / max(tot_n, 1))

    by_auth_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_auth_rows[r["author"]].append(r)
    by_author: dict[str, dict[str, Any]] = {}
    for author, arows in sorted(by_auth_rows.items()):
        by_author[author] = {
            "n": len(arows),
            "iou@0.5": float(np.mean([r["iou@0.5"] for r in arows])),
            "bF@2": float(np.mean([r["bF@2"] for r in arows])),
            "inkR": float(np.mean([r["inkR"] for r in arows])),
        }
    out["by_author"] = by_author
    out["macro9_iou"] = float(np.mean([v["iou@0.5"] for v in by_author.values()]))

    w = objective_cfg["weights"]
    deadzone = float(objective_cfg.get("ink_deadzone", 0.02))
    ink_pen_w = float(objective_cfg.get("ink_penalty", 0.50))
    ink_pen = ink_pen_w * max(0.0, abs(out["inkR"] - 1.0) - deadzone)
    out["ink_penalty"] = float(ink_pen)
    out["j_hpo"] = float(
        w["iou@0.5"] * out["iou@0.5"]
        + w["macro9_iou"] * out["macro9_iou"]
        + w["bF@2"] * out["bF@2"]
        + w["skRecall_w0-8"] * out["skRecall_w0-8"]
        - ink_pen
    )
    return out


def read_epoch_telemetry(run_dir: Path | None, epoch: int | None = None) -> dict[str, Any]:
    """Read training-loop scalar diagnostics and tail-3-epoch GAN health from epochs/*.json."""
    if run_dir is None:
        return {}
    ep_dir = run_dir / "epochs"
    if not ep_dir.is_dir():
        return {}
    ep_files = sorted(ep_dir.glob("epoch-*.json"))
    if not ep_files:
        return {}
    if epoch is not None:
        target = ep_dir / f"epoch-{int(epoch):03d}.json"
        if not target.is_file():
            raise FileNotFoundError(f"missing epoch telemetry: {target}")
        sel_idx = ep_files.index(target)
    else:
        sel_idx = len(ep_files) - 1
    rep = json.loads(ep_files[sel_idx].read_text(encoding="utf-8"))
    val = rep.get("validation", {})
    out: dict[str, Any] = {
        "epoch": int(rep["epoch"]),
        "train_loss": float(rep["train_loss"]),
        "val_l1": float(val["loss"]),
        "val_iou_log": float(val["IoU"]),
        "mid_gray": float(val["mid_gray"]),
        "bf_match_rate": float(val["BF_match_rate"]),
        "ink_ratio_log": float(val["ink_ratio"]),
    }
    tail = [json.loads(p.read_text(encoding="utf-8")) for p in ep_files[max(0, sel_idx - 2) : sel_idx + 1]]
    gan_rows = [t["gan"] for t in tail if t.get("gan") and t["gan"].get("d_steps", 0) > 0]
    if gan_rows:
        out["gan_tail3"] = {
            "d_loss": float(np.mean([g["d_loss"] for g in gan_rows])),
            "d_real": float(np.mean([g["d_real"] for g in gan_rows])),
            "d_fake": float(np.mean([g["d_fake"] for g in gan_rows])),
            "adv_weight": float(gan_rows[-1].get("adv_weight", 0.0)),
        }
    return out


def check_constraints(
    metrics: dict[str, Any],
    telemetry: dict[str, Any],
    constraints: dict[str, Any],
    control_by_author: dict[str, dict[str, Any]] | None = None,
) -> tuple[bool, list[str]]:
    """Evaluate all hard feasibility gates; any violation marks the design point infeasible."""
    violations: list[str] = []
    ink = metrics["inkR"]
    if ink < constraints["inkR_min"] or ink > constraints["inkR_max"]:
        violations.append(
            f"inkR={ink:.4f} outside [{constraints['inkR_min']}, {constraints['inkR_max']}]"
        )
    perim = metrics.get("perim_ratio")
    if perim is not None and perim > constraints["perim_ratio_max"]:
        violations.append(f"perim_ratio={perim:.4f} > {constraints['perim_ratio_max']}")
    if "mid_gray" in telemetry:
        cutoff = int(constraints.get("short_horizon_epoch_cutoff", 20))
        mg_limit = (
            float(constraints.get("mid_gray_max_short", constraints["mid_gray_max"]))
            if telemetry.get("epoch") is not None and int(telemetry["epoch"]) < cutoff
            else float(constraints["mid_gray_max"])
        )
        if telemetry["mid_gray"] > mg_limit:
            violations.append(f"mid_gray={telemetry['mid_gray']:.4f} > {mg_limit}")
    if "bf_match_rate" in telemetry and telemetry["bf_match_rate"] < constraints["bf_match_rate_min"]:
        violations.append(
            f"bf_match_rate={telemetry['bf_match_rate']:.4f} < {constraints['bf_match_rate_min']}"
        )
    gan = telemetry.get("gan_tail3")
    if gan and gan.get("adv_weight", 0.0) > 0.0:
        dl = gan["d_loss"]
        if dl < constraints["d_loss_min"] or dl > constraints["d_loss_max"]:
            violations.append(
                f"d_loss_tail3={dl:.4f} outside [{constraints['d_loss_min']}, {constraints['d_loss_max']}]"
            )
        if constraints.get("require_d_real_gt_fake", True) and not (gan["d_real"] > gan["d_fake"]):
            violations.append(
                f"d_real={gan['d_real']:.4f} <= d_fake={gan['d_fake']:.4f}"
            )
    if control_by_author:
        max_drop = float(constraints["max_author_drop"])
        for author, cstats in sorted(control_by_author.items()):
            if author in metrics["by_author"]:
                delta = metrics["by_author"][author]["iou@0.5"] - float(cstats["iou@0.5"])
                if delta < -max_drop:
                    violations.append(f"author_drop:{author}={delta:+.4f} < -{max_drop:.4f}")
    return len(violations) == 0, violations


def run_gpu_inference(
    ckpt: Path,
    label: str,
    out_dir: Path,
    data_root: Path,
    n_train: int = 0,
    batch_size: int = 8,
) -> Path:
    """Run read-only 448px FULL evaluation reusing diag_capacity.py metric definitions."""
    import torch

    sys.path.insert(0, str(ROOT / "codex_help/diag-v7.6-arch"))
    sys.path.insert(0, str(ROOT))
    import diag_capacity as dc
    from data.dual_dataset import DualDataset
    from data.v7_dataset import V7TrainDataset
    from util.masking_generator import MaskingGenerator
    from util.runb_data import validation_files

    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache = data_root / "dual_targets_complete"
    mg = MaskingGenerator((56, 28), 784, max_num_patches=392)
    val = DualDataset(
        data_root,
        validation_files(data_root),
        cache,
        mg,
        is_train=False,
        fixed_pair_path=data_root / "val_pairs_fixed_clean.json",
        stroke_references=True,
    )
    val_samples = [val[i] for i in range(len(val))]
    model = dc.load_model(str(ckpt), device)
    rv, _ = dc.run_full(model, val_samples, device, bs=batch_size)
    payload: dict[str, Any] = {"val": rv}
    if n_train > 0:
        train = V7TrainDataset(
            data_root,
            [data_root / "train_json_dual_complete/train_dual.json"],
            cache,
            mg,
            augment_bf=False,
            color_jitter=False,
            pixel_masking=False,
        )
        rng = random.Random(20261207)
        elig = [i for i, r in enumerate(train.pairs) if r["has_bf"]]
        pick = sorted(rng.sample(elig, min(int(n_train), len(elig))))
        ts = [train[(i, "FULL", 100000 + i)] for i in pick]
        rt, _ = dc.run_full(model, ts, device, bs=batch_size)
        payload["train"] = rt
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    per_sample_path = out_dir / f"{label}_per_sample.json"
    per_sample_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return per_sample_path


def score_per_sample(
    per_sample_path: Path,
    space_cfg: dict[str, Any],
    split_cfg: dict[str, Any],
    *,
    run_dir: Path | None = None,
    epoch: int | None = None,
    control_score: dict[str, Any] | None = None,
    reveal_lockbox: bool = False,
) -> dict[str, Any]:
    """Compute select / (sealed or revealed) lockbox / all229 metrics and feasibility."""
    raw = json.loads(per_sample_path.read_text(encoding="utf-8"))
    val_rows = raw["val"]
    expected = split_cfg["expected_target_paths"]
    if len(val_rows) != len(expected):
        raise ValueError(f"expected {len(expected)} val rows, got {len(val_rows)}")
    mismatches = [
        i for i, (row, tp) in enumerate(zip(val_rows, expected)) if row.get("target_path") != tp
    ]
    if mismatches:
        raise ValueError(
            f"val row order mismatch at {len(mismatches)} positions (first: {mismatches[0]})"
        )

    sel_rows = [val_rows[i] for i in split_cfg["select_indices"]]
    lock_rows = [val_rows[i] for i in split_cfg["lockbox_indices"]]
    obj_cfg = space_cfg["objective"]
    select_metrics = aggregate_rows(sel_rows, obj_cfg)
    lockbox_metrics = aggregate_rows(lock_rows, obj_cfg)
    all229_metrics = aggregate_rows(val_rows, obj_cfg)
    telemetry = read_epoch_telemetry(run_dir, epoch=epoch)

    ctrl_sel_auth = None
    ctrl_all_auth = None
    if control_score:
        ctrl_sel_auth = (control_score.get("select") or {}).get("by_author")
        ctrl_all_auth = (control_score.get("all229") or (control_score.get("sealed") or {}).get("all229") or {}).get("by_author")

    feasible_sel, violations_sel = check_constraints(
        select_metrics, telemetry, space_cfg["constraints"], control_by_author=ctrl_sel_auth
    )
    feasible_all, violations_all = check_constraints(
        all229_metrics, telemetry, space_cfg["constraints"], control_by_author=ctrl_all_auth
    )

    train_full = None
    if raw.get("train"):
        train_full = aggregate_rows(raw["train"], obj_cfg)

    result: dict[str, Any] = {
        "per_sample_path": str(per_sample_path),
        "val_split_sha256": split_cfg["val_pairs_sha256"],
        "telemetry": telemetry,
        "select": select_metrics,
        "feasible": feasible_sel,
        "violations": violations_sel,
        "lockbox_revealed": bool(reveal_lockbox),
    }
    if train_full is not None:
        result["train_full"] = train_full
        result["train_val_iou_gap_select"] = float(train_full["iou@0.5"] - select_metrics["iou@0.5"])
        if reveal_lockbox:
            result["train_val_iou_gap_all229"] = float(
                train_full["iou@0.5"] - all229_metrics["iou@0.5"]
            )

    if reveal_lockbox:
        result["lockbox"] = lockbox_metrics
        result["all229"] = all229_metrics
        result["feasible_all229"] = feasible_all
        result["violations_all229"] = violations_all
    else:
        # Sealed to prevent HPO controller / operator peeking during Wave 1 search.
        result["sealed"] = {
            "lockbox": lockbox_metrics,
            "all229": all229_metrics,
            "feasible_all229": feasible_all,
            "violations_all229": violations_all,
        }
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--build-split", action="store_true", help="regenerate val_split_148_81.json")
    ap.add_argument("--data", type=Path, default=ROOT / "fontdata_runb_reviewed")
    ap.add_argument("--space", type=Path, default=DEFAULT_SPACE)
    ap.add_argument("--split", type=Path, default=DEFAULT_SPLIT)
    ap.add_argument("--ckpt", type=Path, default=None)
    ap.add_argument("--per-sample-json", type=Path, default=None)
    ap.add_argument("--run-dir", type=Path, default=None)
    ap.add_argument("--epoch", type=int, default=None)
    ap.add_argument("--label", default="trial")
    ap.add_argument("--diag-out", type=Path, default=None)
    ap.add_argument("--n-train", type=int, default=0)
    ap.add_argument("--control-score", type=Path, default=None)
    ap.add_argument("--reveal-lockbox", action="store_true")
    ap.add_argument("--out", type=Path, required=False)
    args = ap.parse_args()

    if args.build_split:
        split = build_val_split(args.data)
        target = args.out or args.split
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(split, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(
            f"wrote {target}: select={split['n_select']}, lockbox={split['n_lockbox']}, "
            f"shared_targets={split['shared_target_paths']}"
        )
        return

    if bool(args.ckpt) == bool(args.per_sample_json):
        raise SystemExit("Provide exactly one of --ckpt or --per-sample-json")

    space_cfg = json.loads(args.space.read_text(encoding="utf-8"))
    split_cfg = json.loads(args.split.read_text(encoding="utf-8"))
    control_score = (
        json.loads(args.control_score.read_text(encoding="utf-8"))
        if args.control_score and args.control_score.is_file()
        else None
    )

    if args.ckpt is not None:
        diag_dir = args.diag_out or (args.out.parent / "diag" if args.out else args.ckpt.parent / "diag")
        ps_path = run_gpu_inference(args.ckpt, args.label, diag_dir, args.data, n_train=args.n_train)
    else:
        ps_path = args.per_sample_json

    score = score_per_sample(
        ps_path,
        space_cfg,
        split_cfg,
        run_dir=args.run_dir,
        epoch=args.epoch,
        control_score=control_score,
        reveal_lockbox=args.reveal_lockbox,
    )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.out.with_suffix(".tmp")
        tmp.write_text(json.dumps(score, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp.replace(args.out)

    s = score["select"]
    msg = (
        f"[{args.label}] feasible={score['feasible']} | select(148): "
        f"J_HPO={s['j_hpo']:.4f} IoU={s['iou@0.5']:.4f} Macro9={s['macro9_iou']:.4f} "
        f"bF@2={s['bF@2']:.4f} sk<8={s['skRecall_w0-8']:.4f} inkR={s['inkR']:.4f}"
    )
    if args.reveal_lockbox:
        lb, a = score["lockbox"], score["all229"]
        msg += (
            f" | lockbox(81): J={lb['j_hpo']:.4f} IoU={lb['iou@0.5']:.4f}"
            f" | all(229): J={a['j_hpo']:.4f} IoU={a['iou@0.5']:.4f} Macro9={a['macro9_iou']:.4f} bF@2={a['bF@2']:.4f}"
        )
    if score["violations"]:
        msg += f" | violations={score['violations']}"
    print(msg, flush=True)


if __name__ == "__main__":
    main()
