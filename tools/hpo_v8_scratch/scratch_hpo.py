#!/usr/bin/env python3
"""From-scratch ep14 Option-A HPO controller & trial runner (reuses tools/hpo_v8 scoring & split).

Commands:
  plan-stage0  Write S0 30ep new-schedule baseline config & manifest (for gradient scale calibration).
  plan-wave1   Sample 16 unbiased Sobol/LHS configs in [0, 1]^7 (gradient-normalized) x BF extra/missing x disc_lr.
  plan-wave2   Ingest Wave 1 (val_select 148 only), run TPE + auto boundary expansion, write Wave 2 manifest.
  plan-wave3   Select diverse feasible Top-3 from Wave 1+2 for 80ep DDP2 promotion + lockbox(81) reveal.
  run-trial    Execute one trial with ep12/ep16 dual kill-switches, 448px scoring & checkpoint cleanup.
"""

import argparse
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
V8_HPO = ROOT / "tools/hpo_v8"
DEFAULT_SPACE = HERE / "search_space_scratch.json"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(V8_HPO))

from hpo_controller import param_signature, sample_tpe
from trial_wrapper import _cleanup_checkpoints, _terminate_group, atomic_write_json


def warp_from_unit(spec: dict[str, Any], u: float) -> float:
    """Map u in [0, 1] into parameter domain; pow2 gives dense resolution near 0 while covering [low, high]."""
    u = min(1.0, max(0.0, float(u)))
    lo, hi = float(spec["low"]), float(spec["high"])
    kind = spec["type"]
    if kind == "pow2":
        val = lo + (hi - lo) * (u * u)
    elif kind == "log_uniform":
        val = math.exp(math.log(lo) + u * (math.log(hi) - math.log(lo)))
    else:
        val = lo + u * (hi - lo)
    return float(f"{val:.4g}")


def warp_to_unit(spec: dict[str, Any], value: float) -> float:
    lo, hi = float(spec["low"]), float(spec["high"])
    span = max(hi - lo, 1e-12)
    kind = spec["type"]
    if kind == "pow2":
        return math.sqrt(min(1.0, max(0.0, (float(value) - lo) / span)))
    if kind == "log_uniform":
        return (math.log(float(value)) - math.log(lo)) / max(math.log(hi) - math.log(lo), 1e-12)
    return min(1.0, max(0.0, (float(value) - lo) / span))


def materialize_cli_params(
    search_params: dict[str, Any],
    scale_factors: dict[str, float],
    space_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Convert unbiased [0, 1] alpha_i + direct params into concrete train_runb_v7 CLI weights."""
    out = dict(space_cfg["anchor_defaults"])
    alpha_map = space_cfg["alpha_to_cli_map"]
    for a_key, (cli_key, scale_key) in alpha_map.items():
        if a_key in search_params:
            if scale_key not in scale_factors or float(scale_factors[scale_key]) <= 0:
                raise ValueError(f"missing positive gradient scale factor for '{scale_key}'")
            out[cli_key] = float(f"{float(search_params[a_key]) * float(scale_factors[scale_key]):.5g}")
    for direct in ("bf_extra_k", "bf_missing_k", "disc_lr"):
        if direct in search_params:
            out[direct] = float(search_params[direct])
    return out


def sample_unbiased_lhs(
    space: dict[str, dict[str, Any]],
    n: int,
    seed: int,
    *,
    existing: set[tuple[Any, ...]] | None = None,
) -> list[dict[str, Any]]:
    """Maximin Latin Hypercube Sampling over the unbiased search space (best of 32 candidates)."""
    keys = list(space.keys())
    existing = set(existing or ())
    rng = random.Random(seed)
    cont_keys = [k for k in keys if space[k]["type"] != "choice"]

    best_u: list[dict[str, float]] = []
    best_min_dist = -1.0
    for _ in range(32):
        cols = {}
        for k in cont_keys:
            bins = list(range(n))
            rng.shuffle(bins)
            cols[k] = [(b + rng.random()) / n for b in bins]
        pts = [{k: cols[k][i] for k in cont_keys} for i in range(n)]
        min_d = float("inf")
        for i in range(n):
            for j in range(i + 1, n):
                d = sum((pts[i][k] - pts[j][k]) ** 2 for k in cont_keys)
                if d < min_d:
                    min_d = d
        if min_d > best_min_dist:
            best_min_dist = min_d
            best_u = pts

    choice_cols: dict[str, list[Any]] = {}
    for k, spec in space.items():
        if spec["type"] == "choice":
            vals = list(spec["values"])
            seq = [vals[i % len(vals)] for i in range(n)]
            rng.shuffle(seq)
            choice_cols[k] = seq

    samples: list[dict[str, Any]] = []
    for i in range(n):
        cand: dict[str, Any] = {}
        for k, spec in space.items():
            cand[k] = choice_cols[k][i] if spec["type"] == "choice" else warp_from_unit(spec, best_u[i][k])
        sig = param_signature(cand, keys)
        if sig not in existing:
            existing.add(sig)
            samples.append(cand)
    return samples


def build_scratch_train_argv(cfg: dict[str, Any], space_cfg: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Build (full_cmd, train_runb_v7_args) for a from-scratch ep14 trial (never sets --init-from)."""
    fixed = space_cfg["fixed_args"]
    data = space_cfg["data"]
    cli_p = {**space_cfg["anchor_defaults"], **cfg["cli_params"]}
    epochs = int(cfg["epochs"])
    snapshot_every = int(cfg.get("snapshot_every", epochs))

    train_args = [
        "--data-path", str(cfg.get("data_path", data["data_path"])),
        "--parent", str(cfg.get("parent", data["parent"])),
        "--teacher", str(cfg.get("teacher", data["teacher"])),
        "--output", str(cfg["model_dir"]),
        "--decoder", str(fixed["decoder"]),
        "--batch-size", str(int(cfg.get("batch_size", fixed["batch_size"]))),
        "--workers", str(int(cfg.get("workers", fixed["workers"]))),
        "--effective-batch", str(int(fixed["effective_batch"])),
        "--mode-cycle", str(fixed["mode_cycle"]),
        "--epochs", str(epochs),
        "--lr", f"{float(fixed['lr']):.8g}",
        "--warmup-epochs", f"{float(fixed['warmup_epochs']):.6g}",
        "--min-lr", f"{float(fixed['min_lr']):.8g}",
        "--weight-decay", f"{float(fixed['weight_decay']):.8g}",
        "--layer-decay", f"{float(fixed['layer_decay']):.8g}",
        "--clip-grad", f"{float(fixed['clip_grad']):.8g}",
        "--style-weight", f"{float(cli_p['style_weight']):.8g}",
        "--edge-weight", f"{float(cli_p['edge_weight']):.8g}",
        "--edge-start-epoch", str(int(fixed["edge_start_epoch"])),
        "--edge-ramp-epochs", str(int(fixed["edge_ramp_epochs"])),
        "--bf-weight", f"{float(cli_p['bf_weight']):.8g}",
        "--bf-start-epoch", str(int(fixed["bf_start_epoch"])),
        "--bf-ramp-epochs", str(int(fixed["bf_ramp_epochs"])),
        "--bf-extra-k", f"{float(cli_p['bf_extra_k']):.8g}",
        "--bf-missing-k", f"{float(cli_p['bf_missing_k']):.8g}",
        "--skeleton-weight", f"{float(cli_p['skeleton_weight']):.8g}",
        "--skeleton-tube-radius", str(int(fixed["skeleton_tube_radius"])),
        "--author-balance-power", f"{float(fixed['author_balance_power']):.8g}",
        "--content-weight", f"{float(cli_p['content_weight']):.8g}",
        "--tolerance-weight", f"{float(cli_p['tolerance_weight']):.8g}",
        "--adv-weight", f"{float(cli_p['adv_weight']):.8g}",
        "--adv-start-epoch", str(int(fixed["adv_start_epoch"])),
        "--adv-ramp-epochs", str(int(fixed["adv_ramp_epochs"])),
        "--disc-start-epoch", str(int(fixed["disc_start_epoch"])),
        "--disc-lr", f"{float(cli_p['disc_lr']):.8g}",
        "--disc-accum", str(int(cfg.get("disc_accum", fixed["disc_accum"]))),
        "--snapshot-every", str(snapshot_every),
        "--seed", str(int(cfg.get("seed", 0))),
        "--train-preview-count", str(int(cfg.get("train_preview_count", 0))),
    ]
    if not cfg.get("render_val_cards", False):
        train_args.append("--no-val-cards")
    if not cfg.get("keep_last", False):
        train_args.append("--no-save-last")

    python_bin = str(cfg.get("python", sys.executable))
    exec_mode = cfg.get("exec_mode", "ddp2")
    if exec_mode == "ddp2":
        port = int(cfg.get("master_port", 29700))
        cmd = [
            python_bin, "-m", "torch.distributed.run",
            "--nproc_per_node=2", f"--master_port={port}",
            "train_runb_v7.py", *train_args,
        ]
    elif exec_mode == "single_gpu":
        cmd = [python_bin, "train_runb_v7.py", *train_args]
    else:
        raise ValueError(f"unknown exec_mode: {exec_mode}")
    return cmd, train_args


def check_kill_switch_gate(
    epoch_report: dict[str, Any],
    gate_cfg: dict[str, Any],
    control_val_l1: float | None = None,
) -> tuple[bool, list[str]]:
    """Evaluate one early-stop catastrophe gate (ep12 or ep16)."""
    reasons: list[str] = []
    name = gate_cfg.get("name", f"ep{gate_cfg['check_epoch']}")
    val = epoch_report.get("validation", {})
    tr_loss = float(epoch_report.get("train_loss", float("nan")))
    val_l1 = float(val.get("loss", float("nan")))
    if not (math.isfinite(tr_loss) and math.isfinite(val_l1)):
        reasons.append(f"{name}:nonfinite_loss")
    if "iou_min" in gate_cfg and float(val.get("IoU", 0.0)) < float(gate_cfg["iou_min"]):
        reasons.append(f"{name}:IoU={float(val.get('IoU', 0.0)):.4f}<{gate_cfg['iou_min']}")
    if "mid_gray_max" in gate_cfg and float(val.get("mid_gray", 0.0)) > float(gate_cfg["mid_gray_max"]):
        reasons.append(f"{name}:mid_gray={float(val.get('mid_gray', 0.0)):.4f}>{gate_cfg['mid_gray_max']}")
    if "inkR_min" in gate_cfg or "inkR_max" in gate_cfg:
        ink = float(val.get("ink_ratio", 1.0))
        lo = float(gate_cfg.get("inkR_min", 0.0))
        hi = float(gate_cfg.get("inkR_max", 99.0))
        if ink < lo or ink > hi:
            reasons.append(f"{name}:inkR={ink:.4f} not in [{lo},{hi}]")
    gan = epoch_report.get("gan")
    if gan and gan.get("d_steps", 0) > 0 and ("d_loss_min" in gate_cfg or "d_loss_max" in gate_cfg):
        dl = float(gan["d_loss"])
        lo = float(gate_cfg.get("d_loss_min", 0.0))
        hi = float(gate_cfg.get("d_loss_max", 99.0))
        if dl < lo or dl > hi:
            reasons.append(f"{name}:d_loss={dl:.4f} not in [{lo},{hi}]")
    if control_val_l1 is not None and "val_l1_margin_over_anchor" in gate_cfg and math.isfinite(val_l1):
        margin = float(gate_cfg["val_l1_margin_over_anchor"])
        if val_l1 > float(control_val_l1) + margin:
            reasons.append(f"{name}:val_l1={val_l1:.4f}>anchor({control_val_l1:.4f})+{margin:.2f}")
    return len(reasons) > 0, reasons


def _write_manifest(
    work_dir: Path,
    wave_name: str,
    trial_cfgs: list[dict[str, Any]],
    space_path: Path,
    *,
    work_rel: str,
) -> Path:
    jobs = []
    for cfg in trial_cfgs:
        tid = cfg["trial_id"]
        cfg_rel = f"{work_rel}/configs/{tid}.json"
        cmd = (
            f"python tools/hpo_v8_scratch/scratch_hpo.py run-trial "
            f"--config {cfg_rel} --space {space_path.relative_to(ROOT) if space_path.is_relative_to(ROOT) else space_path}"
        )
        jobs.append(
            {
                "id": tid,
                "cmd": cmd,
                "expected_output": f"{work_rel}/results/{tid}.json",
                "gpu_count": 2 if cfg.get("exec_mode", "ddp2") == "ddp2" else 1,
            }
        )
    manifest = {
        "project": f"fontify_v8_scratch_{wave_name}",
        "wave": wave_name,
        "gpus": [0] if all(c.get("exec_mode") == "single_gpu" for c in trial_cfgs) else [0, 1],
        "max_parallel": 1,
        "oom_retry": {"delay": 120, "max_attempts": 2},
        "jobs": jobs,
    }
    mpath = work_dir / f"manifest_{wave_name}.json"
    atomic_write_json(mpath, manifest)
    return mpath


def plan_stage0(work_dir: Path, space_cfg: dict[str, Any], space_path: Path, *, work_rel: str) -> dict[str, Any]:
    w = space_cfg["waves"]["stage0"]
    tid = "s0_anchor_30ep"
    cfg = {
        "trial_id": tid,
        "wave": "stage0",
        "exec_mode": w["exec_mode"],
        "epochs": int(w["epochs"]),
        "snapshot_every": int(w["snapshot_every"]),
        "keep_last": bool(w.get("keep_last", True)),
        "keep_snapshots": bool(w.get("keep_snapshots", True)),
        "n_train_eval": int(w["n_train_eval"]),
        "reveal_lockbox": False,
        "seed": int(w["seed"]),
        "master_port": 29700,
        "search_params": {},
        "cli_params": dict(space_cfg["anchor_defaults"]),
        "model_dir": f"models/hpo_v8_scratch/{tid}",
        "train_log": f"{work_rel}/logs/{tid}.train.log",
        "result_json": f"{work_rel}/results/{tid}.json",
    }
    atomic_write_json(work_dir / "configs" / f"{tid}.json", cfg)
    mpath = _write_manifest(work_dir, "stage0", [cfg], space_path, work_rel=work_rel)
    return {"wave": "stage0", "trial_ids": [tid], "manifest": str(mpath)}


def plan_wave1(
    work_dir: Path,
    space_cfg: dict[str, Any],
    space_path: Path,
    scale_factors: dict[str, float],
    *,
    work_rel: str,
) -> dict[str, Any]:
    w = space_cfg["waves"]["wave1"]
    samples = sample_unbiased_lhs(space_cfg["search_space"], int(w["n_trials"]), int(w["seed"]))
    cfgs = []
    for idx, sp in enumerate(samples, start=1):
        tid = f"w1_lhs_{idx:02d}"
        cfg = {
            "trial_id": tid,
            "wave": "wave1",
            "exec_mode": w["exec_mode"],
            "epochs": int(w["epochs"]),
            "snapshot_every": int(w["snapshot_every"]),
            "keep_last": False,
            "n_train_eval": int(w["n_train_eval"]),
            "reveal_lockbox": False,
            "seed": int(w["seed"]) + idx,
            "master_port": 29700 + idx,
            "search_params": sp,
            "scale_factors": scale_factors,
            "cli_params": materialize_cli_params(sp, scale_factors, space_cfg),
            "control_result_json": f"{work_rel}/results/s0_anchor_30ep.json",
            "model_dir": f"models/hpo_v8_scratch/{tid}",
            "train_log": f"{work_rel}/logs/{tid}.train.log",
            "result_json": f"{work_rel}/results/{tid}.json",
        }
        atomic_write_json(work_dir / "configs" / f"{tid}.json", cfg)
        cfgs.append(cfg)
    mpath = _write_manifest(work_dir, "wave1", cfgs, space_path, work_rel=work_rel)
    return {"wave": "wave1", "trial_ids": [c["trial_id"] for c in cfgs], "manifest": str(mpath)}


def _load_results(work_dir: Path, waves: tuple[str, ...]) -> list[dict[str, Any]]:
    res_dir = work_dir / "results"
    if not res_dir.is_dir():
        return []
    out = []
    for p in sorted(res_dir.glob("*.json")):
        if p.name.endswith("_per_sample.json"):
            continue
        row = json.loads(p.read_text(encoding="utf-8"))
        if row.get("wave") in waves:
            out.append(row)
    return out


def detect_upper_boundary_hits(
    results: list[dict[str, Any]],
    space: dict[str, dict[str, Any]],
    *,
    top_k: int = 3,
    margin: float = 0.1,
) -> list[str]:
    feasible = [
        r for r in results
        if r.get("status") == "completed" and r.get("score", {}).get("feasible", False) and r.get("search_params")
    ]
    feasible.sort(key=lambda r: float(r["score"]["select"]["j_hpo"]), reverse=True)
    top = feasible[:top_k]
    hits = []
    for k, spec in space.items():
        if spec["type"] == "choice":
            continue
        if any(warp_to_unit(spec, r["search_params"][k]) >= 1.0 - margin for r in top if k in r["search_params"]):
            hits.append(k)
    return hits


def plan_wave2(
    work_dir: Path,
    space_cfg: dict[str, Any],
    space_path: Path,
    scale_factors: dict[str, float],
    *,
    work_rel: str,
) -> dict[str, Any]:
    w = space_cfg["waves"]["wave2"]
    space = {k: dict(v) for k, v in space_cfg["search_space"].items()}
    history = _load_results(work_dir, ("wave1",))
    if len(history) < 4:
        raise ValueError(f"wave2 requires >= 4 Wave 1 results, found {len(history)}")

    hits = detect_upper_boundary_hits(history, space, margin=float(w.get("boundary_margin", 0.1)))
    expand = float(w.get("expand_factor", 1.5))
    expanded_space = {k: dict(v) for k, v in space.items()}
    for k in hits:
        expanded_space[k]["high"] = float(f"{float(expanded_space[k]['high']) * expand:.4g}")

    # Convert search_params into unit space u in [0, 1] so sample_tpe operates directly in warped coords.
    unit_space = {
        k: (dict(spec) if spec["type"] == "choice" else {"type": "uniform", "low": 0.0, "high": 1.0})
        for k, spec in expanded_space.items()
    }
    unit_hist = []
    existing_u: set[tuple[Any, ...]] = set()
    keys = list(expanded_space.keys())
    for r in history:
        sp = r.get("search_params", {})
        if not sp:
            continue
        up = {
            k: (sp[k] if expanded_space[k]["type"] == "choice" else warp_to_unit(expanded_space[k], sp[k]))
            for k in keys
            if k in sp
        }
        existing_u.add(param_signature(up, keys))
        unit_hist.append({**r, "params": up})

    n_total = int(w["n_tpe"]) + int(w["n_boundary"])
    tpe_u = sample_tpe(unit_space, unit_hist, n_total, int(w["seed"]), existing=existing_u)
    cfgs = []
    for idx, up in enumerate(tpe_u, start=1):
        sp = {
            k: (up[k] if expanded_space[k]["type"] == "choice" else warp_from_unit(expanded_space[k], up[k]))
            for k in keys
        }
        tid = f"w2_tpe_{idx:02d}"
        cfg = {
            "trial_id": tid,
            "wave": "wave2",
            "exec_mode": w["exec_mode"],
            "epochs": int(w["epochs"]),
            "snapshot_every": int(w["snapshot_every"]),
            "keep_last": False,
            "n_train_eval": int(w["n_train_eval"]),
            "reveal_lockbox": False,
            "seed": int(w["seed"]) + idx,
            "master_port": 29750 + idx,
            "search_params": sp,
            "scale_factors": scale_factors,
            "expanded_bounds": hits,
            "cli_params": materialize_cli_params(sp, scale_factors, space_cfg),
            "control_result_json": f"{work_rel}/results/s0_anchor_30ep.json",
            "model_dir": f"models/hpo_v8_scratch/{tid}",
            "train_log": f"{work_rel}/logs/{tid}.train.log",
            "result_json": f"{work_rel}/results/{tid}.json",
        }
        atomic_write_json(work_dir / "configs" / f"{tid}.json", cfg)
        cfgs.append(cfg)
    mpath = _write_manifest(work_dir, "wave2", cfgs, space_path, work_rel=work_rel)
    return {
        "wave": "wave2",
        "expanded_params": hits,
        "trial_ids": [c["trial_id"] for c in cfgs],
        "manifest": str(mpath),
    }


def plan_wave3(work_dir: Path, space_cfg: dict[str, Any], space_path: Path, *, work_rel: str) -> dict[str, Any]:
    w = space_cfg["waves"]["wave3"]
    pool = [
        r for r in _load_results(work_dir, ("wave1", "wave2"))
        if r.get("status") == "completed" and r.get("score", {}).get("feasible", False)
    ]
    if not pool:
        raise ValueError("wave3 requires at least 1 feasible completed trial from wave1/wave2")
    pool.sort(key=lambda r: float(r["score"]["select"]["j_hpo"]), reverse=True)

    # Diverse Top-K: #1 overall J_HPO, #1 bF@2/IoU Pareto (if distinct), then remaining by J_HPO.
    selected: list[dict[str, Any]] = [pool[0]]
    top_k = int(w["top_k"])
    if top_k >= 2 and len(pool) >= 2:
        pareto = max(
            pool,
            key=lambda r: float(r["score"]["select"]["iou@0.5"]) + 0.5 * float(r["score"]["select"]["bF@2"]),
        )
        if pareto["trial_id"] != selected[0]["trial_id"]:
            selected.append(pareto)
    for r in pool:
        if len(selected) >= top_k:
            break
        if all(r["trial_id"] != s["trial_id"] for s in selected):
            selected.append(r)

    cfgs = []
    if w.get("include_anchor_80ep", True):
        tid = "w3_s0_anchor_80ep"
        cfgs.append(
            {
                "trial_id": tid,
                "wave": "wave3",
                "exec_mode": w["exec_mode"],
                "epochs": int(w["epochs"]),
                "snapshot_every": int(w["snapshot_every"]),
                "keep_last": False,
                "n_train_eval": int(w["n_train_eval"]),
                "reveal_lockbox": True,
                "seed": int(w["seed"]),
                "master_port": 29800,
                "search_params": {},
                "cli_params": dict(space_cfg["anchor_defaults"]),
                "model_dir": f"models/hpo_v8_scratch/{tid}",
                "train_log": f"{work_rel}/logs/{tid}.train.log",
                "result_json": f"{work_rel}/results/{tid}.json",
            }
        )

    for rank, src in enumerate(selected, start=1):
        tid = f"w3_top{rank}_{src['trial_id']}_80ep"
        cfgs.append(
            {
                "trial_id": tid,
                "wave": "wave3",
                "source_trial": src["trial_id"],
                "exec_mode": w["exec_mode"],
                "epochs": int(w["epochs"]),
                "snapshot_every": int(w["snapshot_every"]),
                "keep_last": False,
                "n_train_eval": int(w["n_train_eval"]),
                "reveal_lockbox": True,
                "seed": int(w["seed"]),
                "master_port": 29800 + rank,
                "search_params": src.get("search_params", {}),
                "cli_params": src["cli_params"],
                "model_dir": f"models/hpo_v8_scratch/{tid}",
                "train_log": f"{work_rel}/logs/{tid}.train.log",
                "result_json": f"{work_rel}/results/{tid}.json",
            }
        )
    for cfg in cfgs:
        atomic_write_json(work_dir / "configs" / f"{cfg['trial_id']}.json", cfg)
    mpath = _write_manifest(work_dir, "wave3", cfgs, space_path, work_rel=work_rel)
    return {"wave": "wave3", "trial_ids": [c["trial_id"] for c in cfgs], "manifest": str(mpath)}


def run_trial(cfg_path: Path, space_path: Path, *, dry_run: bool = False) -> dict[str, Any]:
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    space_cfg = json.loads(space_path.read_text(encoding="utf-8"))
    cmd, train_args = build_scratch_train_argv(cfg, space_cfg)

    import train_runb_v7

    train_runb_v7.parser().parse_args(train_args)
    if "--init-from" in train_args:
        raise RuntimeError("from-scratch HPO trial must not pass --init-from")

    result_path = Path(cfg["result_json"])
    if dry_run:
        plan = {
            "trial_id": cfg["trial_id"],
            "wave": cfg["wave"],
            "status": "dry_run_ok",
            "cmd": cmd,
            "search_params": cfg.get("search_params", {}),
            "cli_params": cfg["cli_params"],
            "result_json": str(result_path),
        }
        print(json.dumps(plan, indent=2, ensure_ascii=False))
        return plan

    model_dir = Path(cfg["model_dir"])
    log_path = Path(cfg["train_log"])
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(
        OMP_NUM_THREADS="4",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONUNBUFFERED="1",
        PYTHONPATH=str(ROOT),
    )
    if cfg.get("exec_mode", "ddp2") == "ddp2":
        env["CUDA_VISIBLE_DEVICES"] = "0,1"

    control_l1_by_ep: dict[int, float] = {}
    control_score = None
    if cfg.get("control_result_json"):
        ctrl_path = Path(cfg["control_result_json"])
        if not ctrl_path.is_absolute():
            ctrl_path = ROOT / ctrl_path
        if ctrl_path.is_file():
            ctrl_res = json.loads(ctrl_path.read_text(encoding="utf-8"))
            control_l1_by_ep = {int(k): float(v) for k, v in ctrl_res.get("gate_val_l1", {}).items()}
            control_score = ctrl_res.get("score")

    gates = [g for g in space_cfg.get("kill_switches", []) if int(cfg["epochs"]) > int(g["check_epoch"]) + 1]
    checked: set[int] = set()
    pruned_reasons: list[str] = []

    t0 = time.time()
    with log_path.open("w", encoding="utf-8") as lf:
        proc = subprocess.Popen(
            cmd, cwd=str(ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True
        )
        while proc.poll() is None:
            for g in gates:
                ep = int(g["check_epoch"])
                if ep in checked:
                    continue
                ep_file = model_dir / "epochs" / f"epoch-{ep:03d}.json"
                if ep_file.is_file():
                    try:
                        rep = json.loads(ep_file.read_text(encoding="utf-8"))
                        checked.add(ep)
                        kill, reasons = check_kill_switch_gate(rep, g, control_l1_by_ep.get(ep))
                        if kill:
                            pruned_reasons = reasons
                            _terminate_group(proc)
                            break
                    except json.JSONDecodeError:
                        pass
            if pruned_reasons:
                break
            time.sleep(float(space_cfg.get("kill_switch_poll_seconds", 15)))
        rc = proc.wait()
    elapsed = time.time() - t0

    if pruned_reasons:
        removed = _cleanup_checkpoints(model_dir, keep_names=set())
        out = {
            "trial_id": cfg["trial_id"],
            "wave": cfg["wave"],
            "status": "pruned_unstable",
            "prune_reasons": pruned_reasons,
            "elapsed_sec": round(elapsed, 1),
            "search_params": cfg.get("search_params", {}),
            "cli_params": cfg["cli_params"],
            "removed_checkpoints": removed,
        }
        atomic_write_json(result_path, out)
        return out

    if rc != 0:
        out = {
            "trial_id": cfg["trial_id"],
            "wave": cfg["wave"],
            "status": "failed",
            "returncode": rc,
            "elapsed_sec": round(elapsed, 1),
            "search_params": cfg.get("search_params", {}),
            "cli_params": cfg["cli_params"],
        }
        atomic_write_json(result_path, out)
        raise SystemExit(rc)

    import score_trial as st

    final_ep = int(cfg["epochs"]) - 1
    final_ckpt = model_dir / f"checkpoint-epoch-{final_ep:03d}.pth"
    best_ckpt = model_dir / "checkpoint-best-val-l1.pth"
    eval_targets = []
    if final_ckpt.is_file():
        eval_targets.append((f"ep{final_ep:03d}", final_ckpt, final_ep))
    if best_ckpt.is_file():
        import torch

        b_ep = int(torch.load(best_ckpt, map_location="cpu", weights_only=False).get("epoch", -1))
        if b_ep != final_ep or not eval_targets:
            eval_targets.append(("best_val_l1", best_ckpt, b_ep if b_ep >= 0 else None))
    if not eval_targets:
        raise FileNotFoundError(f"no evaluation checkpoint found in {model_dir}")

    split_cfg = json.loads((ROOT / space_cfg["data"]["val_split_file"]).read_text(encoding="utf-8"))
    diag_dir = result_path.parent / f"{cfg['trial_id']}_diag"
    scores = {}
    for tag, ckpt_path, ep_num in eval_targets:
        ps = st.run_gpu_inference(
            ckpt_path,
            f"{cfg['trial_id']}_{tag}",
            diag_dir,
            ROOT / cfg.get("data_path", space_cfg["data"]["data_path"]),
            n_train=int(cfg.get("n_train_eval", 0)),
        )
        scores[tag] = st.score_per_sample(
            ps,
            space_cfg,
            split_cfg,
            run_dir=model_dir,
            epoch=ep_num,
            control_score=control_score,
            reveal_lockbox=bool(cfg.get("reveal_lockbox", False)),
        )

    chosen_tag = max(scores, key=lambda t: (1 if scores[t]["feasible"] else 0, float(scores[t]["select"]["j_hpo"])))
    chosen_ckpt = dict((t, p.name) for t, p, _ in eval_targets)[chosen_tag]
    keep = {chosen_ckpt, "checkpoint-best-val-l1.pth"}
    if cfg.get("keep_last", False):
        keep.add("checkpoint-last.pth")
    if cfg.get("keep_snapshots", False):
        keep.update(p.name for p in model_dir.glob("checkpoint-epoch-*.pth"))
    removed = _cleanup_checkpoints(model_dir, keep_names=keep)

    gate_val_l1 = {}
    for g in space_cfg.get("kill_switches", []):
        ep = int(g["check_epoch"])
        f = model_dir / "epochs" / f"epoch-{ep:03d}.json"
        if f.is_file():
            gate_val_l1[str(ep)] = float(json.loads(f.read_text(encoding="utf-8"))["validation"]["loss"])

    out = {
        "trial_id": cfg["trial_id"],
        "wave": cfg["wave"],
        "status": "completed",
        "elapsed_sec": round(elapsed, 1),
        "search_params": cfg.get("search_params", {}),
        "cli_params": cfg["cli_params"],
        "chosen_checkpoint_tag": chosen_tag,
        "chosen_checkpoint": str(model_dir / chosen_ckpt),
        "gate_val_l1": gate_val_l1,
        "score": scores[chosen_tag],
        "all_checkpoint_scores": scores,
        "removed_checkpoints": removed,
    }
    atomic_write_json(result_path, out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    for name in ("plan-stage0", "plan-wave1", "plan-wave2", "plan-wave3"):
        p = sub.add_parser(name)
        p.add_argument("--work-dir", type=Path, required=True)
        p.add_argument("--work-rel", type=str, default=None)
        p.add_argument("--space", type=Path, default=DEFAULT_SPACE)
        p.add_argument("--exec-mode", choices=("ddp2", "single_gpu"), default=None)
        p.add_argument("--batch-size", type=int, default=None)
        p.add_argument("--disc-accum", type=int, default=None)
        p.add_argument("--workers", type=int, default=None)
        if name in ("plan-wave1", "plan-wave2"):
            p.add_argument("--scales", type=Path, required=True, help="grad_scales.json from grad_probe.py")

    p_run = sub.add_parser("run-trial")
    p_run.add_argument("--config", type=Path, required=True)
    p_run.add_argument("--space", type=Path, default=DEFAULT_SPACE)
    p_run.add_argument("--dry-run", action="store_true")

    args = ap.parse_args()
    if args.cmd == "run-trial":
        run_trial(args.config, args.space, dry_run=args.dry_run)
        return

    space_cfg = json.loads(args.space.read_text(encoding="utf-8"))
    wave_key = args.cmd.replace("plan-", "")
    if args.exec_mode is not None:
        space_cfg["waves"][wave_key]["exec_mode"] = args.exec_mode
    if args.batch_size is not None:
        space_cfg["fixed_args"]["batch_size"] = int(args.batch_size)
    if args.disc_accum is not None:
        space_cfg["fixed_args"]["disc_accum"] = int(args.disc_accum)
    if args.workers is not None:
        space_cfg["fixed_args"]["workers"] = int(args.workers)
    for d in ("configs", "results", "logs"):
        (args.work_dir / d).mkdir(parents=True, exist_ok=True)
    work_rel = args.work_rel or str(args.work_dir.relative_to(ROOT) if args.work_dir.is_relative_to(ROOT) else args.work_dir)

    if args.cmd == "plan-stage0":
        out = plan_stage0(args.work_dir, space_cfg, args.space, work_rel=work_rel)
    elif args.cmd == "plan-wave1":
        scales = json.loads(args.scales.read_text(encoding="utf-8"))["scale_factors"]
        out = plan_wave1(args.work_dir, space_cfg, args.space, scales, work_rel=work_rel)
    elif args.cmd == "plan-wave2":
        scales = json.loads(args.scales.read_text(encoding="utf-8"))["scale_factors"]
        out = plan_wave2(args.work_dir, space_cfg, args.space, scales, work_rel=work_rel)
    else:
        out = plan_wave3(args.work_dir, space_cfg, args.space, work_rel=work_rel)
    if any(x is not None for x in (args.batch_size, args.disc_accum, args.workers)):
        for tid in out["trial_ids"]:
            cp = args.work_dir / "configs" / f"{tid}.json"
            c = json.loads(cp.read_text(encoding="utf-8"))
            if args.batch_size is not None:
                c["batch_size"] = int(args.batch_size)
            if args.disc_accum is not None:
                c["disc_accum"] = int(args.disc_accum)
            if args.workers is not None:
                c["workers"] = int(args.workers)
            atomic_write_json(cp, c)
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
