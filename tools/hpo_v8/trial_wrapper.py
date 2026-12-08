#!/usr/bin/env python3
"""Execute a single Run B v8 HPO trial with ep4 catastrophe kill-switch, 448px scoring & cleanup."""

import argparse
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent


def build_train_argv(cfg: dict[str, Any], space_cfg: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Build (full_cmd, train_runb_v7_args) for a trial config."""
    fixed = space_cfg["fixed_args"]
    data = space_cfg["data"]
    defaults = space_cfg["defaults"]
    params = {**defaults, **cfg["params"]}

    lr = float(params["lr"])
    min_lr = lr * float(params["min_lr_ratio"])
    epochs = int(cfg["epochs"])
    warmup = float(cfg["warmup_epochs"])
    exec_mode = cfg["exec_mode"]
    snapshot_every = int(cfg.get("snapshot_every", epochs))

    train_args = [
        "--data-path", str(cfg.get("data_path", data["data_path"])),
        "--parent", str(cfg.get("parent", data["parent"])),
        "--teacher", str(cfg.get("teacher", data["teacher"])),
        "--output", str(cfg["model_dir"]),
        "--init-from", str(cfg["init_from"]),
        "--decoder", str(fixed["decoder"]),
        "--batch-size", str(int(fixed["batch_size"])),
        "--workers", str(int(fixed["workers"])),
        "--effective-batch", str(int(params["effective_batch"])),
        "--mode-cycle", str(params["mode_cycle"]),
        "--epochs", str(epochs),
        "--lr", f"{lr:.8g}",
        "--warmup-epochs", f"{warmup:.6g}",
        "--min-lr", f"{min_lr:.8g}",
        "--weight-decay", f"{float(params['weight_decay']):.8g}",
        "--layer-decay", f"{float(params['layer_decay']):.8g}",
        "--clip-grad", f"{float(fixed['clip_grad']):.8g}",
        "--style-weight", f"{float(params['style_weight']):.8g}",
        "--edge-weight", f"{float(params['edge_weight']):.8g}",
        "--bf-weight", f"{float(params['bf_weight']):.8g}",
        "--skeleton-weight", f"{float(params['skeleton_weight']):.8g}",
        "--skeleton-tube-radius", str(int(fixed["skeleton_tube_radius"])),
        "--author-balance-power", f"{float(params.get('author_balance_power', fixed['author_balance_power'])):.8g}",
        "--content-weight", f"{float(params['content_weight']):.8g}",
        "--tolerance-weight", f"{float(params['tolerance_weight']):.8g}",
        "--adv-weight", f"{float(params['adv_weight']):.8g}",
        "--adv-start-epoch", str(int(fixed["adv_start_epoch"])),
        "--adv-ramp-epochs", str(int(fixed["adv_ramp_epochs"])),
        "--disc-lr", f"{float(params['disc_lr']):.8g}",
        "--disc-accum", str(int(fixed["disc_accum"])),
        "--snapshot-every", str(snapshot_every),
        "--seed", str(int(cfg.get("seed", 0))),
    ]
    if exec_mode == "single_gpu":
        train_args += ["--train-preview-count", "0", "--no-val-cards", "--no-save-last"]
    else:
        train_args += ["--train-preview-count", str(int(cfg.get("train_preview_count", 16)))]

    python_bin = str(cfg.get("python", sys.executable))
    if exec_mode == "ddp2":
        port = int(cfg.get("master_port", 29600))
        cmd = [
            python_bin,
            "-m",
            "torch.distributed.run",
            "--nproc_per_node=2",
            f"--master_port={port}",
            "train_runb_v7.py",
            *train_args,
        ]
    elif exec_mode == "single_gpu":
        cmd = [python_bin, "train_runb_v7.py", *train_args]
    else:
        raise ValueError(f"unknown exec_mode: {exec_mode}")
    return cmd, train_args


def check_ep4_kill_switch(
    epoch_report: dict[str, Any],
    ks_cfg: dict[str, Any],
    control_ep4_l1: float | None = None,
) -> tuple[bool, list[str]]:
    """Return (should_kill, reasons) for catastrophe-only early pruning at check_epoch."""
    reasons: list[str] = []
    val = epoch_report.get("validation", {})
    tr_loss = float(epoch_report.get("train_loss", float("nan")))
    val_l1 = float(val.get("loss", float("nan")))
    if not (math.isfinite(tr_loss) and math.isfinite(val_l1)):
        reasons.append("nonfinite_loss")
    mid_g = float(val.get("mid_gray", 0.0))
    if mid_g > float(ks_cfg["mid_gray_max"]):
        reasons.append(f"ep4_mid_gray={mid_g:.4f} > {ks_cfg['mid_gray_max']}")
    ink = float(val.get("ink_ratio", 1.0))
    if ink < float(ks_cfg["inkR_min"]) or ink > float(ks_cfg["inkR_max"]):
        reasons.append(f"ep4_inkR={ink:.4f} outside [{ks_cfg['inkR_min']}, {ks_cfg['inkR_max']}]")
    gan = epoch_report.get("gan")
    if gan and gan.get("d_steps", 0) > 0 and float(gan.get("adv_weight", 0.0)) > 0.0:
        dl = float(gan["d_loss"])
        if dl < float(ks_cfg["d_loss_min"]) or dl > float(ks_cfg["d_loss_max"]):
            reasons.append(f"ep4_d_loss={dl:.4f} outside [{ks_cfg['d_loss_min']}, {ks_cfg['d_loss_max']}]")
    if control_ep4_l1 is not None and math.isfinite(val_l1):
        margin = float(ks_cfg["val_l1_margin_over_anchor"])
        if val_l1 > float(control_ep4_l1) + margin:
            reasons.append(f"ep4_val_l1={val_l1:.4f} > anchor({control_ep4_l1:.4f})+{margin:.2f}")
    return len(reasons) > 0, reasons


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _terminate_group(proc: subprocess.Popen[Any]) -> None:
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=20)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait(timeout=10)


def _cleanup_checkpoints(model_dir: Path, keep_names: set[str]) -> list[str]:
    removed: list[str] = []
    if not model_dir.is_dir():
        return removed
    for p in sorted(model_dir.glob("checkpoint-*.pth")):
        if p.name not in keep_names:
            p.unlink(missing_ok=True)
            removed.append(p.name)
    return removed


def run_trial(cfg_path: Path, space_path: Path, *, dry_run: bool = False) -> dict[str, Any]:
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    space_cfg = json.loads(space_path.read_text(encoding="utf-8"))
    cmd, train_args = build_train_argv(cfg, space_cfg)

    # Validate generated CLI flags directly against train_runb_v7.parser().
    sys.path.insert(0, str(ROOT))
    import train_runb_v7

    train_runb_v7.parser().parse_args(train_args)

    result_path = Path(cfg["result_json"])
    if dry_run:
        plan = {
            "trial_id": cfg["trial_id"],
            "wave": cfg["wave"],
            "status": "dry_run_ok",
            "cmd": cmd,
            "params": {**space_cfg["defaults"], **cfg["params"]},
            "result_json": str(result_path),
        }
        print(json.dumps(plan, indent=2, ensure_ascii=False))
        return plan

    model_dir = Path(cfg["model_dir"])
    log_path = Path(cfg["train_log"])
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "4"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONPATH"] = str(ROOT)
    if cfg.get("cuda_visible_devices") is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(cfg["cuda_visible_devices"])
    elif cfg["exec_mode"] == "ddp2":
        # queue_manager sets CUDA_VISIBLE_DEVICES to a single slot; DDP2 needs both GPUs.
        env["CUDA_VISIBLE_DEVICES"] = "0,1"

    ks_cfg = space_cfg["ep4_kill_switch"]
    check_ep = int(ks_cfg["check_epoch"])
    ks_enabled = bool(ks_cfg.get("enabled", True)) and int(cfg["epochs"]) > check_ep + 1
    control_ep4_l1 = cfg.get("control_ep4_l1")
    control_score = None
    if cfg.get("control_result_json"):
        ctrl_path = Path(cfg["control_result_json"])
        if not ctrl_path.is_absolute():
            ctrl_path = ROOT / ctrl_path
        if not ctrl_path.is_file():
            raise FileNotFoundError(f"required control_result_json missing: {ctrl_path}")
        ctrl_res = json.loads(ctrl_path.read_text(encoding="utf-8"))
        if ctrl_res.get("status") != "completed":
            raise RuntimeError(
                f"prerequisite control trial {ctrl_res.get('trial_id')} did not complete: {ctrl_res.get('status')}"
            )
        if control_ep4_l1 is None:
            control_ep4_l1 = ctrl_res.get("ep4_val_l1")
        control_score = ctrl_res.get("score")
    ep_check_file = model_dir / "epochs" / f"epoch-{check_ep:03d}.json"
    ks_checked = False
    pruned_reasons: list[str] = []

    t0 = time.time()
    with log_path.open("w", encoding="utf-8") as lf:
        proc = subprocess.Popen(
            cmd,
            cwd=str(ROOT),
            env=env,
            stdout=lf,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        while proc.poll() is None:
            if ks_enabled and not ks_checked and ep_check_file.is_file():
                try:
                    rep = json.loads(ep_check_file.read_text(encoding="utf-8"))
                    ks_checked = True
                    kill, reasons = check_ep4_kill_switch(rep, ks_cfg, control_ep4_l1)
                    if kill:
                        pruned_reasons = reasons
                        _terminate_group(proc)
                        break
                except json.JSONDecodeError:
                    pass
            time.sleep(float(ks_cfg.get("poll_seconds", 15)))
        rc = proc.wait()
    elapsed = time.time() - t0

    if pruned_reasons:
        removed = _cleanup_checkpoints(model_dir, keep_names=set())
        out = {
            "trial_id": cfg["trial_id"],
            "wave": cfg["wave"],
            "seed": int(cfg.get("seed", 0)),
            "status": "pruned_unstable",
            "prune_reasons": pruned_reasons,
            "elapsed_sec": round(elapsed, 1),
            "params": {**space_cfg["defaults"], **cfg["params"]},
            "removed_checkpoints": removed,
        }
        atomic_write_json(result_path, out)
        return out

    if rc != 0:
        out = {
            "trial_id": cfg["trial_id"],
            "wave": cfg["wave"],
            "seed": int(cfg.get("seed", 0)),
            "status": "failed",
            "returncode": rc,
            "elapsed_sec": round(elapsed, 1),
            "params": {**space_cfg["defaults"], **cfg["params"]},
        }
        atomic_write_json(result_path, out)
        raise SystemExit(rc)

    # Evaluate final annealed checkpoint (primary) + best-val-l1 if distinct epoch.
    final_ep = int(cfg["epochs"]) - 1
    final_ckpt = model_dir / f"checkpoint-epoch-{final_ep:03d}.pth"
    best_ckpt = model_dir / "checkpoint-best-val-l1.pth"
    eval_targets: list[tuple[str, Path, int | None]] = []
    if final_ckpt.is_file():
        eval_targets.append((f"ep{final_ep:03d}", final_ckpt, final_ep))
    if best_ckpt.is_file():
        import torch

        b_ep = int(torch.load(best_ckpt, map_location="cpu", weights_only=False).get("epoch", -1))
        if b_ep != final_ep or not eval_targets:
            eval_targets.append(("best_val_l1", best_ckpt, b_ep if b_ep >= 0 else None))
    if not eval_targets:
        raise FileNotFoundError(f"no evaluation checkpoint found in {model_dir}")

    sys.path.insert(0, str(HERE))
    import score_trial as st

    split_cfg = json.loads((ROOT / space_cfg["data"]["val_split_file"]).read_text(encoding="utf-8"))
    if control_score is None and cfg.get("control_score_json") and Path(cfg["control_score_json"]).is_file():
        control_score = json.loads(Path(cfg["control_score_json"]).read_text(encoding="utf-8"))
    diag_dir = result_path.parent / f"{cfg['trial_id']}_diag"
    scores: dict[str, dict[str, Any]] = {}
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

    # Prefer final annealed checkpoint when tied; pick higher feasible select J_HPO otherwise.
    def rank_key(tag: str) -> tuple[int, float]:
        sc = scores[tag]
        return (1 if sc["feasible"] else 0, float(sc["select"]["j_hpo"]))

    chosen_tag = max(scores, key=rank_key)
    chosen = scores[chosen_tag]
    chosen_ckpt_name = dict((t, p.name) for t, p, _ in eval_targets)[chosen_tag]

    # Always remove 1.2GB checkpoint-last.pth after clean completion; keep chosen model-only ckpt.
    keep = {chosen_ckpt_name}
    if cfg["exec_mode"] == "ddp2":
        keep.add("checkpoint-best-val-l1.pth")
    removed = _cleanup_checkpoints(model_dir, keep_names=keep)

    ep4_file = model_dir / "epochs" / f"epoch-{check_ep:03d}.json"
    ep4_val_l1 = (
        float(json.loads(ep4_file.read_text(encoding="utf-8"))["validation"]["loss"])
        if ep4_file.is_file()
        else None
    )

    out = {
        "trial_id": cfg["trial_id"],
        "wave": cfg["wave"],
        "seed": int(cfg.get("seed", 0)),
        "status": "completed",
        "elapsed_sec": round(elapsed, 1),
        "params": {**space_cfg["defaults"], **cfg["params"]},
        "chosen_checkpoint_tag": chosen_tag,
        "chosen_checkpoint": str(model_dir / chosen_ckpt_name),
        "ep4_val_l1": ep4_val_l1,
        "score": chosen,
        "all_checkpoint_scores": scores,
        "removed_checkpoints": removed,
    }
    atomic_write_json(result_path, out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--space", type=Path, default=HERE / "search_space.json")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    run_trial(args.config, args.space, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
