#!/usr/bin/env python3
"""Stateful HPO controller for Run B v8 (ARIS experiment-plan + dse-loop + experiment-queue).

Commands:
  init       Initialize work_dir (HPO_STATE.json, hpo_log.csv) and verify val_split_148_81.json.
  plan-wave  Ingest finished results, sample next wave (stage0/wave1a/wave1b/wave2/wave3),
             write per-trial configs + ARIS experiment-queue manifest.json (never launches GPU).
  ingest     Ingest finished trial_result.json files into HPO_STATE.json & hpo_log.csv,
             report best/Pareto/boundary hits, and optionally prune non-Top-K checkpoints.
"""

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
from pathlib import Path
import random
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
DEFAULT_SPACE = HERE / "search_space.json"

LOG_FIELDS = [
    "trial_id",
    "wave",
    "seed",
    "status",
    "feasible",
    "select_j_hpo",
    "select_iou",
    "select_macro9",
    "select_bf2",
    "select_sk_thin",
    "select_inkR",
    "all229_j_hpo",
    "all229_iou",
    "lockbox_j_hpo",
    "lockbox_iou",
    "ep4_val_l1",
    "elapsed_sec",
    "effective_batch",
    "lr",
    "min_lr_ratio",
    "layer_decay",
    "weight_decay",
    "skeleton_weight",
    "content_weight",
    "tolerance_weight",
    "adv_weight",
    "disc_lr",
    "style_weight",
    "bf_weight",
    "edge_weight",
    "mode_cycle",
    "notes",
]


def now_cst() -> str:
    return dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).strftime("%Y-%m-%d %H:%M:%S")


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def round_param(spec: dict[str, Any], value: Any) -> Any:
    if spec["type"] == "choice":
        return value
    return float(f"{float(value):.4g}")


def to_unit(spec: dict[str, Any], value: float) -> float:
    lo, hi = float(spec["low"]), float(spec["high"])
    if spec["type"] == "log_uniform":
        return (math.log(float(value)) - math.log(lo)) / max(math.log(hi) - math.log(lo), 1e-12)
    return (float(value) - lo) / max(hi - lo, 1e-12)


def from_unit(spec: dict[str, Any], u: float) -> float:
    u = min(1.0, max(0.0, float(u)))
    lo, hi = float(spec["low"]), float(spec["high"])
    if spec["type"] == "log_uniform":
        return round_param(spec, math.exp(math.log(lo) + u * (math.log(hi) - math.log(lo))))
    return round_param(spec, lo + u * (hi - lo))


def param_signature(params: dict[str, Any], keys: list[str]) -> tuple[Any, ...]:
    out = []
    for k in keys:
        v = params[k]
        out.append(round(float(v), 8) if isinstance(v, float) else v)
    return tuple(out)


def sample_lhs(
    space: dict[str, dict[str, Any]],
    n: int,
    seed: int,
    *,
    stratify_param: str | None = None,
    existing: set[tuple[Any, ...]] | None = None,
    base_params: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Deterministic Latin Hypercube Sampling with optional balanced stratification."""
    rng = random.Random(seed)
    keys = list(space.keys())
    existing = set(existing or ())
    base = dict(base_params or {})

    strata: list[Any] | None = None
    if stratify_param and stratify_param in space and space[stratify_param]["type"] == "choice":
        vals = list(space[stratify_param]["values"])
        q, rem = divmod(n, len(vals))
        counts = [q] * len(vals)
        # Prioritize middle strata (e.g. 32 and 64 in [16, 32, 64, 128]) for remainder slots.
        center_order = sorted(range(len(vals)), key=lambda i: abs(i - (len(vals) - 1) / 2.0))
        for idx in center_order[:rem]:
            counts[idx] += 1
        strata = []
        for v, c in zip(vals, counts):
            strata.extend([v] * c)
        rng.shuffle(strata)

    cols: dict[str, list[Any]] = {}
    for k, spec in space.items():
        if k == stratify_param and strata is not None:
            cols[k] = list(strata)
        elif spec["type"] == "choice":
            vals = list(spec["values"])
            seq = [vals[i % len(vals)] for i in range(n)]
            rng.shuffle(seq)
            cols[k] = seq
        else:
            bins = list(range(n))
            rng.shuffle(bins)
            cols[k] = [from_unit(spec, (b + rng.random()) / n) for b in bins]

    samples: list[dict[str, Any]] = []
    all_keys = sorted(set(base) | set(keys))
    for i in range(n):
        cand = dict(base)
        for k in keys:
            cand[k] = cols[k][i]
        sig = param_signature(cand, all_keys)
        if sig not in existing:
            existing.add(sig)
            samples.append(cand)
    return samples


def _kde_log_density(x: float, centers: list[float], bw: float) -> float:
    if not centers:
        return 0.0
    inv = -0.5 / (bw * bw)
    # Log-sum-exp over Gaussian mixture + tiny uniform prior to stay well-defined on [0, 1].
    logs = [inv * (x - c) ** 2 - math.log(bw * math.sqrt(2.0 * math.pi)) for c in centers]
    logs.append(math.log(0.05))
    m = max(logs)
    return m + math.log(sum(math.exp(v - m) for v in logs))


def sample_tpe(
    space: dict[str, dict[str, Any]],
    history: list[dict[str, Any]],
    n: int,
    seed: int,
    *,
    existing: set[tuple[Any, ...]] | None = None,
    base_params: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Adaptive TPE sampler (uses optuna if available, else self-contained Parzen estimator)."""
    existing = set(existing or ())
    base = dict(base_params or {})
    keys = list(space.keys())
    all_keys = sorted(set(base) | set(keys))

    scored: list[tuple[float, dict[str, Any]]] = []
    for h in history:
        if h.get("status") != "completed":
            scored.append((-1e6, h["params"]))
            continue
        sc = h["score"]
        val = float(sc["select"]["j_hpo"])
        if not sc.get("feasible", False):
            val -= 1.0
        scored.append((val, h["params"]))

    if len(scored) < 4:
        return sample_lhs(space, n, seed + 17, existing=existing, base_params=base)

    scored.sort(key=lambda kv: kv[0], reverse=True)
    n_good = max(2, int(math.ceil(0.25 * len(scored))))
    good = [p for _, p in scored[:n_good]]
    bad = [p for _, p in scored[n_good:]] or [p for _, p in scored[-2:]]

    rng = random.Random(seed)
    chosen: list[dict[str, Any]] = []
    for slot in range(n):
        best_cand = None
        best_acq = -float("inf")
        n_candidates = 256
        for _ in range(n_candidates):
            cand = dict(base)
            acq = 0.0
            for k, spec in space.items():
                if spec["type"] == "choice":
                    vals = list(spec["values"])
                    g_cnt = {v: 1.0 for v in vals}
                    b_cnt = {v: 1.0 for v in vals}
                    for p in good:
                        if p.get(k) in g_cnt:
                            g_cnt[p[k]] += 1.0
                    for p in bad:
                        if p.get(k) in b_cnt:
                            b_cnt[p[k]] += 1.0
                    g_tot = sum(g_cnt.values())
                    b_tot = sum(b_cnt.values())
                    weights = [g_cnt[v] / g_tot for v in vals]
                    pick = rng.choices(vals, weights=weights, k=1)[0]
                    cand[k] = pick
                    acq += math.log(g_cnt[pick] / g_tot) - math.log(b_cnt[pick] / b_tot)
                else:
                    g_u = [to_unit(spec, p[k]) for p in good if k in p]
                    b_u = [to_unit(spec, p[k]) for p in bad if k in p]
                    bw_g = max(0.08, min(0.25, 1.06 * (float(np.std(g_u)) if len(g_u) > 1 else 0.15) * (len(g_u) ** -0.2)))
                    bw_b = max(0.10, min(0.30, 1.06 * (float(np.std(b_u)) if len(b_u) > 1 else 0.25) * (len(b_u) ** -0.2)))
                    if rng.random() < 0.15 or not g_u:
                        u = rng.random()
                    else:
                        u = min(1.0, max(0.0, rng.gauss(rng.choice(g_u), bw_g)))
                    cand[k] = from_unit(spec, u)
                    u_q = to_unit(spec, cand[k])
                    acq += _kde_log_density(u_q, g_u, bw_g) - _kde_log_density(u_q, b_u, bw_b)

            sig = param_signature(cand, all_keys)
            if sig in existing:
                continue
            # Small diversity repulsion against already chosen batch members in this wave.
            if chosen:
                min_dist = min(
                    sum(
                        (0.0 if c[k] == cand[k] else 1.0)
                        if space[k]["type"] == "choice"
                        else abs(to_unit(space[k], c[k]) - to_unit(space[k], cand[k]))
                        for k in keys
                    )
                    / max(len(keys), 1)
                    for c in chosen
                )
                if min_dist < 0.08:
                    continue
                acq += 0.2 * min_dist
            if acq > best_acq:
                best_acq = acq
                best_cand = cand
        if best_cand is not None:
            existing.add(param_signature(best_cand, all_keys))
            chosen.append(best_cand)
    return chosen


def check_boundary_hits(
    space: dict[str, dict[str, Any]],
    best_params: dict[str, Any],
    margin: float = 0.05,
) -> list[dict[str, Any]]:
    """Flag continuous params whose optimum sits near the search bound (dse-loop §0.2e)."""
    hits = []
    for k, spec in space.items():
        if spec["type"] == "choice" or k not in best_params:
            continue
        u = to_unit(spec, best_params[k])
        if u <= margin:
            hits.append({"param": k, "side": "low", "value": best_params[k], "bound": spec["low"], "u": round(u, 4)})
        elif u >= 1.0 - margin:
            hits.append({"param": k, "side": "high", "value": best_params[k], "bound": spec["high"], "u": round(u, 4)})
    return hits


def pareto_frontier(records: list[dict[str, Any]]) -> list[str]:
    """Return non-dominated feasible trial IDs over (select_iou, select_bf2, select_macro9)."""
    feas = [r for r in records if r.get("status") == "completed" and r["score"].get("feasible")]
    front: list[str] = []
    for a in feas:
        sa = a["score"]["select"]
        va = (sa["iou@0.5"], sa["bF@2"], sa["macro9_iou"])
        dominated = False
        for b in feas:
            if b["trial_id"] == a["trial_id"]:
                continue
            sb = b["score"]["select"]
            vb = (sb["iou@0.5"], sb["bF@2"], sb["macro9_iou"])
            if all(y >= x for x, y in zip(va, vb)) and any(y > x for x, y in zip(va, vb)):
                dominated = True
                break
        if not dominated:
            front.append(a["trial_id"])
    return front


def ingest_results(work_dir: Path, space_cfg: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Scan results/*_result.json, update HPO_STATE.json and hpo_log.csv idempotently."""
    res_dir = work_dir / "results"
    records: list[dict[str, Any]] = []
    if res_dir.is_dir():
        for p in sorted(res_dir.glob("*_result.json")):
            records.append(json.loads(p.read_text(encoding="utf-8")))

    feas = [r for r in records if r.get("status") == "completed" and r["score"].get("feasible")]
    best = max(feas, key=lambda r: float(r["score"]["select"]["j_hpo"])) if feas else None
    front = pareto_frontier(records)

    state_path = work_dir / "HPO_STATE.json"
    prev = json.loads(state_path.read_text(encoding="utf-8")) if state_path.is_file() else {}
    state = {
        "project": space_cfg["project"],
        "created_at": prev.get("created_at", now_cst()),
        "updated_at": now_cst(),
        "total_results": len(records),
        "completed": sum(r.get("status") == "completed" for r in records),
        "feasible": len(feas),
        "pruned_unstable": sum(r.get("status") == "pruned_unstable" for r in records),
        "failed": sum(r.get("status") == "failed" for r in records),
        "best_trial_id": best["trial_id"] if best else None,
        "best_select_j_hpo": float(best["score"]["select"]["j_hpo"]) if best else None,
        "best_params": best["params"] if best else None,
        "pareto_trial_ids": front,
        "waves_planned": prev.get("waves_planned", []),
    }
    atomic_write_text(state_path, json.dumps(state, indent=2, ensure_ascii=False) + "\n")

    lines = []
    from io import StringIO

    buf = StringIO()
    writer = csv.DictWriter(buf, fieldnames=LOG_FIELDS)
    writer.writeheader()
    for r in records:
        p = {**space_cfg["defaults"], **r.get("params", {})}
        sc = r.get("score") or {}
        sel = sc.get("select") or {}
        a229 = sc.get("all229") or {}
        lb = sc.get("lockbox") or {}
        notes = "; ".join(r.get("prune_reasons") or sc.get("violations") or [])
        writer.writerow(
            {
                "trial_id": r["trial_id"],
                "wave": r.get("wave", ""),
                "seed": r.get("seed", 0),
                "status": r.get("status", ""),
                "feasible": sc.get("feasible", False) if sc else False,
                "select_j_hpo": f"{sel['j_hpo']:.5f}" if "j_hpo" in sel else "",
                "select_iou": f"{sel['iou@0.5']:.5f}" if "iou@0.5" in sel else "",
                "select_macro9": f"{sel['macro9_iou']:.5f}" if "macro9_iou" in sel else "",
                "select_bf2": f"{sel['bF@2']:.5f}" if "bF@2" in sel else "",
                "select_sk_thin": f"{sel['skRecall_w0-8']:.5f}" if "skRecall_w0-8" in sel else "",
                "select_inkR": f"{sel['inkR']:.5f}" if "inkR" in sel else "",
                "all229_j_hpo": f"{a229['j_hpo']:.5f}" if "j_hpo" in a229 else "",
                "all229_iou": f"{a229['iou@0.5']:.5f}" if "iou@0.5" in a229 else "",
                "lockbox_j_hpo": f"{lb['j_hpo']:.5f}" if "j_hpo" in lb else "",
                "lockbox_iou": f"{lb['iou@0.5']:.5f}" if "iou@0.5" in lb else "",
                "ep4_val_l1": f"{r['ep4_val_l1']:.5f}" if r.get("ep4_val_l1") is not None else "",
                "elapsed_sec": r.get("elapsed_sec", ""),
                **{k: p.get(k, "") for k in space_cfg["defaults"]},
                "notes": notes,
            }
        )
    atomic_write_text(work_dir / "hpo_log.csv", buf.getvalue())
    return state, records


def select_diverse_top_k(records: list[dict[str, Any]], top_k: int) -> list[dict[str, Any]]:
    """Pick diverse feasible finalists: best J_HPO, IoU, bF@2, Macro9, then rank top-up."""
    feas = [
        r
        for r in records
        if r.get("status") == "completed"
        and r["score"].get("feasible")
        and r.get("wave") in ("stage0", "wave1a", "wave1b")
        and not r["trial_id"].startswith("s0_smoke")
    ]
    if not feas:
        raise ValueError("no feasible Wave 1 trials available for Wave 2 promotion")
    picked: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for metric_key in ("j_hpo", "iou@0.5", "bF@2", "macro9_iou"):
        best = max(feas, key=lambda r: float(r["score"]["select"][metric_key]))
        if best["trial_id"] not in seen_ids and len(picked) < top_k:
            picked.append(best)
            seen_ids.add(best["trial_id"])
    for r in sorted(feas, key=lambda x: float(x["score"]["select"]["j_hpo"]), reverse=True):
        if len(picked) >= top_k:
            break
        if r["trial_id"] not in seen_ids:
            picked.append(r)
            seen_ids.add(r["trial_id"])
    return picked


def _build_aris_manifest(
    wave: str,
    trial_entries: list[dict[str, Any]],
    space_cfg: dict[str, Any],
    *,
    remote_cwd: str,
    python_bin: str,
    work_rel: str,
    exec_mode: str,
) -> dict[str, Any]:
    """Emit manifest.json strictly matching ARIS experiment-queue queue_manager.py schema."""
    srv = space_cfg["server"]
    jobs = []
    for entry in trial_entries:
        tid = entry["trial_id"]
        cfg_rel = f"{work_rel}/configs/{tid}.json"
        res_rel = f"{work_rel}/results/{tid}_result.json"
        jobs.append(
            {
                "id": tid,
                "cmd": f"{python_bin} tools/hpo_v8/trial_wrapper.py --config {cfg_rel} --space tools/hpo_v8/search_space.json",
                "expected_output": res_rel,
            }
        )
    return {
        "project": f"{space_cfg['project']}_{wave}",
        "cwd": remote_cwd,
        "conda": srv["conda_env"],
        "conda_hook": srv["conda_hook"],
        "gpus": [0] if exec_mode == "ddp2" else list(srv["gpus"]),
        "max_parallel": 1 if exec_mode == "ddp2" else len(srv["gpus"]),
        "gpu_free_threshold_mib": int(srv["gpu_free_threshold_mib"]),
        "oom_retry": {"delay": 120, "max_attempts": 2},
        "phases": [{"name": wave, "depends_on": [], "jobs": jobs}],
    }


def plan_wave(
    work_dir: Path,
    wave: str,
    space_cfg: dict[str, Any],
    *,
    seed: int = 20261208,
    remote_cwd: str | None = None,
    python_bin: str | None = None,
    work_rel: str | None = None,
    include_boundary: bool = True,
) -> dict[str, Any]:
    """Generate trial configs and ARIS experiment-queue manifest for a wave (does NOT launch GPU)."""
    state, records = ingest_results(work_dir, space_cfg)
    wcfg = space_cfg["waves"][wave]
    defaults = space_cfg["defaults"]
    all_param_keys = sorted(defaults.keys())
    existing_sigs = {
        param_signature({**defaults, **r.get("params", {})}, all_param_keys)
        for r in records
        if r.get("wave") == wave
    }

    # Locate Stage 0 anchor control for ep4 kill-switch & author-drop constraint.
    ctrl_rec = next((r for r in records if r.get("trial_id") == "s0_anchor_15ep" and r.get("status") == "completed"), None)
    control_ep4_l1 = ctrl_rec.get("ep4_val_l1") if ctrl_rec else None
    control_score_rel = None
    if ctrl_rec:
        ctrl_score_path = work_dir / "results" / "s0_anchor_score.json"
        atomic_write_text(ctrl_score_path, json.dumps(ctrl_rec["score"], indent=2, ensure_ascii=False) + "\n")
        control_score_rel = f"{work_rel or work_dir}/results/s0_anchor_score.json"

    trials: list[tuple[str, dict[str, Any], int, int, float]] = []
    boundary_alerts: list[dict[str, Any]] = []

    if wave == "stage0":
        if wcfg.get("include_smoke_2ep", True):
            trials.append(("s0_smoke_2ep", dict(defaults), 0, 2, 1.0))
        trials.append(("s0_anchor_15ep", dict(defaults), int(wcfg["seed"]), int(wcfg["epochs"]), float(wcfg["warmup_epochs"])))
    elif wave == "wave1a":
        sampled = sample_lhs(
            wcfg["space"],
            int(wcfg["n_trials"]),
            seed + 101,
            stratify_param=wcfg.get("stratify_param"),
            existing=existing_sigs,
            base_params=defaults,
        )
        for i, params in enumerate(sampled, start=1):
            tid = f"w1a_{i:02d}_eb{int(params['effective_batch'])}"
            trials.append((tid, params, int(wcfg["seed"]), int(wcfg["epochs"]), float(wcfg["warmup_epochs"])))
    elif wave == "wave1b":
        # Inherit Wave 1A best feasible optimizer + effective_batch (or fallback to defaults if none improved).
        w1a_feas = [
            r
            for r in records
            if r.get("wave") in ("stage0", "wave1a")
            and not r["trial_id"].startswith("s0_smoke")
            and r.get("status") == "completed"
            and r["score"].get("feasible")
        ]
        opt_base = dict(defaults)
        if w1a_feas:
            best_1a = max(w1a_feas, key=lambda r: float(r["score"]["select"]["j_hpo"]))
            opt_base.update(best_1a["params"])
            boundary_alerts.extend(check_boundary_hits(space_cfg["waves"]["wave1a"]["space"], best_1a["params"]))
        w1b_hist = [r for r in records if r.get("wave") == "wave1b"]
        if not w1b_hist:
            sampled = sample_lhs(wcfg["space"], int(wcfg["n_lhs"]), seed + 201, existing=existing_sigs, base_params=opt_base)
            prefix = "w1b_lhs"
        else:
            sampled = sample_tpe(wcfg["space"], w1b_hist, int(wcfg["n_tpe"]), seed + 202 + len(w1b_hist), existing=existing_sigs, base_params=opt_base)
            prefix = "w1b_tpe"
            feas_1b = [r for r in w1b_hist if r.get("status") == "completed" and r["score"].get("feasible")]
            if feas_1b:
                best_1b = max(feas_1b, key=lambda r: float(r["score"]["select"]["j_hpo"]))
                hits = check_boundary_hits(wcfg["space"], best_1b["params"], margin=float(wcfg.get("boundary_margin", 0.05)))
                boundary_alerts.extend(hits)
                if include_boundary and hits:
                    for h in hits[:2]:
                        spec = wcfg["space"][h["param"]]
                        cand = dict(best_1b["params"])
                        if spec["type"] == "log_uniform":
                            factor = 0.67 if h["side"] == "low" else 1.5
                            cand[h["param"]] = round_param(spec, float(h["value"]) * factor)
                        else:
                            span = float(spec["high"]) - float(spec["low"])
                            delta = -0.25 * span if h["side"] == "low" else 0.25 * span
                            cand[h["param"]] = round_param(spec, max(1e-4, float(h["value"]) + delta))
                        sig = param_signature(cand, all_param_keys)
                        if sig not in existing_sigs:
                            existing_sigs.add(sig)
                            trials.append((f"w1b_bnd_{h['param']}_{h['side']}", cand, int(wcfg["seed"]), int(wcfg["epochs"]), float(wcfg["warmup_epochs"])))
        start_idx = len(w1b_hist) + 1
        for offset, params in enumerate(sampled):
            trials.append((f"{prefix}_{start_idx + offset:02d}", params, int(wcfg["seed"]), int(wcfg["epochs"]), float(wcfg["warmup_epochs"])))
    elif wave == "wave2":
        finalists = select_diverse_top_k(records, int(wcfg["top_k"]))
        for i, rec in enumerate(finalists, start=1):
            tid = f"w2_{i:02d}_from_{rec['trial_id']}"
            trials.append((tid, dict(rec["params"]), int(wcfg["seed"]), int(wcfg["epochs"]), float(wcfg["warmup_epochs"])))
    elif wave == "wave3":
        w2_feas = [
            r
            for r in records
            if r.get("wave") == "wave2"
            and r.get("status") == "completed"
            and r["score"].get("feasible_all229", r["score"].get("feasible"))
        ]
        if not w2_feas:
            raise ValueError("no feasible Wave 2 trials available for Wave 3 confirmation")
        winner = max(w2_feas, key=lambda r: float((r["score"].get("all229") or r["score"]["select"])["j_hpo"]))
        for s in wcfg["seeds"]:
            tid = f"w3_seed{s}_{winner['trial_id']}"
            trials.append((tid, dict(winner["params"]), int(s), int(wcfg["epochs"]), float(wcfg["warmup_epochs"])))
    else:
        raise ValueError(f"unsupported wave: {wave}")

    r_cwd = remote_cwd or space_cfg["server"]["remote_cwd"]
    py_bin = python_bin or space_cfg["server"]["python"]
    w_rel = work_rel or f"codex_help/hpo_v8/{work_dir.name}"
    exec_mode = wcfg["exec_mode"]

    trial_entries: list[dict[str, Any]] = []
    for idx, (tid, params, t_seed, epochs, warmup) in enumerate(trials):
        cfg = {
            "trial_id": tid,
            "wave": wave,
            "exec_mode": exec_mode,
            "epochs": epochs,
            "warmup_epochs": warmup,
            "snapshot_every": int(wcfg.get("snapshot_every", epochs)),
            "n_train_eval": int(wcfg.get("n_train_eval", 0)),
            "reveal_lockbox": bool(wcfg.get("reveal_lockbox", False)),
            "seed": t_seed,
            "master_port": 29600 + (int(hashlib.sha256(tid.encode()).hexdigest()[:8], 16) % 200),
            "python": py_bin,
            "init_from": space_cfg["anchor"]["init_from"],
            "data_path": space_cfg["data"]["data_path"],
            "parent": space_cfg["data"]["parent"],
            "teacher": space_cfg["data"]["teacher"],
            "model_dir": f"models/hpo_v8/{work_dir.name}/{tid}",
            "train_log": f"{w_rel}/logs/{tid}_train.log",
            "result_json": f"{w_rel}/results/{tid}_result.json",
            "control_ep4_l1": control_ep4_l1 if wave != "stage0" else None,
            "control_score_json": control_score_rel if wave in ("wave1a", "wave1b") else None,
            "params": params,
        }
        if exec_mode == "ddp2":
            cfg["cuda_visible_devices"] = "0,1"
        atomic_write_text(work_dir / "configs" / f"{tid}.json", json.dumps(cfg, indent=2, ensure_ascii=False) + "\n")
        trial_entries.append(cfg)

    manifest = _build_aris_manifest(
        wave,
        trial_entries,
        space_cfg,
        remote_cwd=r_cwd,
        python_bin=py_bin,
        work_rel=w_rel,
        exec_mode=exec_mode,
    )
    manifest_path = work_dir / f"manifest_{wave}.json"
    atomic_write_text(manifest_path, json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")

    if wave not in state["waves_planned"]:
        state["waves_planned"].append(wave)
    state["last_planned_wave"] = wave
    state["boundary_alerts"] = boundary_alerts
    atomic_write_text(work_dir / "HPO_STATE.json", json.dumps(state, indent=2, ensure_ascii=False) + "\n")

    return {
        "wave": wave,
        "n_trials": len(trial_entries),
        "trial_ids": [e["trial_id"] for e in trial_entries],
        "manifest_path": str(manifest_path),
        "boundary_alerts": boundary_alerts,
    }


def prune_non_topk(work_dir: Path, records: list[dict[str, Any]], top_k: int, *, apply: bool = False) -> list[str]:
    """Identify (and if --apply, delete) checkpoints outside global Top-K feasible trials."""
    feas = [r for r in records if r.get("status") == "completed" and r["score"].get("feasible")]
    keep_ids = {
        r["trial_id"]
        for r in sorted(feas, key=lambda x: float(x["score"]["select"]["j_hpo"]), reverse=True)[:top_k]
    }
    candidates: list[str] = []
    for r in records:
        if r["trial_id"] in keep_ids or r.get("wave") in ("wave2", "wave3"):
            continue
        ckpt = r.get("chosen_checkpoint")
        if ckpt:
            p = Path(ckpt)
            if not p.is_absolute():
                p = ROOT / p
            if p.is_file():
                candidates.append(str(p))
                if apply:
                    p.unlink(missing_ok=True)
    return candidates


def plan_s0_w1a_chained(
    work_dir: Path,
    space_cfg: dict[str, Any],
    *,
    seed: int = 20261208,
    remote_cwd: str | None = None,
    python_bin: str | None = None,
    work_rel: str | None = None,
) -> dict[str, Any]:
    """Build a 2-phase ARIS manifest chaining stage0_anchor -> wave1a via depends_on."""
    r_cwd = remote_cwd or space_cfg["server"]["remote_cwd"]
    py_bin = python_bin or space_cfg["server"]["python"]
    w_rel = work_rel or f"codex_help/hpo_v8/{work_dir.name}"
    defaults = space_cfg["defaults"]
    s0_cfg = space_cfg["waves"]["stage0"]
    w1a_cfg = space_cfg["waves"]["wave1a"]

    anchor_tid = "s0_anchor_15ep"
    anchor_res_rel = f"{w_rel}/results/{anchor_tid}_result.json"
    anchor_entry = {
        "trial_id": anchor_tid,
        "wave": "stage0",
        "exec_mode": "single_gpu",
        "epochs": int(s0_cfg["epochs"]),
        "warmup_epochs": float(s0_cfg["warmup_epochs"]),
        "snapshot_every": int(s0_cfg["epochs"]),
        "n_train_eval": 0,
        "reveal_lockbox": False,
        "seed": int(s0_cfg["seed"]),
        "master_port": 29600,
        "python": py_bin,
        "init_from": space_cfg["anchor"]["init_from"],
        "data_path": space_cfg["data"]["data_path"],
        "parent": space_cfg["data"]["parent"],
        "teacher": space_cfg["data"]["teacher"],
        "model_dir": f"models/hpo_v8/{work_dir.name}/{anchor_tid}",
        "train_log": f"{w_rel}/logs/{anchor_tid}_train.log",
        "result_json": anchor_res_rel,
        "control_ep4_l1": None,
        "control_score_json": None,
        "control_result_json": None,
        "params": dict(defaults),
    }
    atomic_write_text(
        work_dir / "configs" / f"{anchor_tid}.json",
        json.dumps(anchor_entry, indent=2, ensure_ascii=False) + "\n",
    )

    sampled = sample_lhs(
        w1a_cfg["space"],
        int(w1a_cfg["n_trials"]),
        seed + 101,
        stratify_param=w1a_cfg.get("stratify_param"),
        existing=set(),
        base_params=defaults,
    )
    w1a_entries: list[dict[str, Any]] = []
    for i, params in enumerate(sampled, start=1):
        tid = f"w1a_{i:02d}_eb{int(params['effective_batch'])}"
        entry = {
            "trial_id": tid,
            "wave": "wave1a",
            "exec_mode": "single_gpu",
            "epochs": int(w1a_cfg["epochs"]),
            "warmup_epochs": float(w1a_cfg["warmup_epochs"]),
            "snapshot_every": int(w1a_cfg["epochs"]),
            "n_train_eval": 0,
            "reveal_lockbox": False,
            "seed": int(w1a_cfg["seed"]),
            "master_port": 29600 + (int(hashlib.sha256(tid.encode()).hexdigest()[:8], 16) % 200),
            "python": py_bin,
            "init_from": space_cfg["anchor"]["init_from"],
            "data_path": space_cfg["data"]["data_path"],
            "parent": space_cfg["data"]["parent"],
            "teacher": space_cfg["data"]["teacher"],
            "model_dir": f"models/hpo_v8/{work_dir.name}/{tid}",
            "train_log": f"{w_rel}/logs/{tid}_train.log",
            "result_json": f"{w_rel}/results/{tid}_result.json",
            "control_ep4_l1": None,
            "control_score_json": None,
            "control_result_json": anchor_res_rel,
            "params": params,
        }
        atomic_write_text(
            work_dir / "configs" / f"{tid}.json",
            json.dumps(entry, indent=2, ensure_ascii=False) + "\n",
        )
        w1a_entries.append(entry)

    srv = space_cfg["server"]

    def make_jobs(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [
            {
                "id": e["trial_id"],
                "cmd": f"{py_bin} tools/hpo_v8/trial_wrapper.py --config {w_rel}/configs/{e['trial_id']}.json --space tools/hpo_v8/search_space.json",
                "expected_output": e["result_json"],
            }
            for e in entries
        ]

    manifest = {
        "project": f"{space_cfg['project']}_s0_w1a",
        "cwd": r_cwd,
        "conda": srv["conda_env"],
        "conda_hook": srv["conda_hook"],
        "gpus": list(srv["gpus"]),
        "max_parallel": len(srv["gpus"]),
        "gpu_free_threshold_mib": int(srv["gpu_free_threshold_mib"]),
        "oom_retry": {"delay": 120, "max_attempts": 2},
        "phases": [
            {"name": "stage0_anchor", "depends_on": [], "jobs": make_jobs([anchor_entry])},
            {"name": "wave1a", "depends_on": ["stage0_anchor"], "jobs": make_jobs(w1a_entries)},
        ],
    }
    manifest_path = work_dir / "manifest_s0_w1a.json"
    atomic_write_text(manifest_path, json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    state, _ = ingest_results(work_dir, space_cfg)
    for w in ("stage0", "wave1a"):
        if w not in state["waves_planned"]:
            state["waves_planned"].append(w)
    state["last_planned_wave"] = "s0_w1a"
    atomic_write_text(work_dir / "HPO_STATE.json", json.dumps(state, indent=2, ensure_ascii=False) + "\n")
    return {
        "wave": "s0_w1a",
        "phases": ["stage0_anchor", "wave1a"],
        "n_trials": 1 + len(w1a_entries),
        "trial_ids": [anchor_tid] + [e["trial_id"] for e in w1a_entries],
        "manifest_path": str(manifest_path),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init")
    p_init.add_argument("--work-dir", type=Path, required=True)
    p_init.add_argument("--space", type=Path, default=DEFAULT_SPACE)

    p_plan = sub.add_parser("plan-wave")
    p_plan.add_argument("--work-dir", type=Path, required=True)
    p_plan.add_argument("--wave", choices=("stage0", "wave1a", "s0_w1a", "wave1b", "wave2", "wave3"), required=True)
    p_plan.add_argument("--space", type=Path, default=DEFAULT_SPACE)
    p_plan.add_argument("--seed", type=int, default=20261208)
    p_plan.add_argument("--remote-cwd", default=None)
    p_plan.add_argument("--python", default=None)
    p_plan.add_argument("--work-rel", default=None)

    p_ing = sub.add_parser("ingest")
    p_ing.add_argument("--work-dir", type=Path, required=True)
    p_ing.add_argument("--space", type=Path, default=DEFAULT_SPACE)
    p_ing.add_argument("--prune-non-topk", type=int, default=0)
    p_ing.add_argument("--apply", action="store_true")

    args = ap.parse_args()
    space_cfg = json.loads(args.space.read_text(encoding="utf-8"))

    if args.cmd == "init":
        for d in ("configs", "results", "logs"):
            (args.work_dir / d).mkdir(parents=True, exist_ok=True)
        split_file = ROOT / space_cfg["data"]["val_split_file"]
        if not split_file.is_file():
            raise FileNotFoundError(f"missing val split file: {split_file}")
        state, _ = ingest_results(args.work_dir, space_cfg)
        print(json.dumps(state, indent=2, ensure_ascii=False))
    elif args.cmd == "plan-wave":
        if args.wave == "s0_w1a":
            summary = plan_s0_w1a_chained(
                args.work_dir,
                space_cfg,
                seed=args.seed,
                remote_cwd=args.remote_cwd,
                python_bin=args.python,
                work_rel=args.work_rel,
            )
        else:
            summary = plan_wave(
                args.work_dir,
                args.wave,
                space_cfg,
                seed=args.seed,
                remote_cwd=args.remote_cwd,
                python_bin=args.python,
                work_rel=args.work_rel,
            )
        print(json.dumps(summary, indent=2, ensure_ascii=False))
    elif args.cmd == "ingest":
        state, records = ingest_results(args.work_dir, space_cfg)
        if args.prune_non_topk > 0:
            state["prune_candidates"] = prune_non_topk(
                args.work_dir, records, args.prune_non_topk, apply=args.apply
            )
            state["prune_applied"] = bool(args.apply)
        print(json.dumps(state, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
