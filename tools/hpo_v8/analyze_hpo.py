#!/usr/bin/env python3
"""Post-wave HPO analysis (ARIS analyze-results + dse-loop report).

Reads HPO results in --work-dir, computes parameter sensitivity (Spearman rank correlation),
Pareto frontier, Wave 2 select-vs-lockbox generalization audit, and Wave 3 multi-seed statistics.
Writes <work-dir>/HPO_REPORT.md.
"""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
DEFAULT_SPACE = HERE / "search_space.json"


def _fmt(val: Any, digits: int = 4) -> str:
    if val is None or val == "":
        return "—"
    if isinstance(val, float):
        if not math.isfinite(val):
            return "NaN"
        return f"{val:.{digits}f}"
    return str(val)


def compute_sensitivity(
    records: list[dict[str, Any]],
    space_cfg: dict[str, Any],
) -> list[dict[str, Any]]:
    """Compute Spearman correlation between numeric HPO params and select J_HPO."""
    completed = [r for r in records if r.get("status") == "completed"]
    if len(completed) < 4:
        return []
    defaults = space_cfg["defaults"]
    y = np.array(
        [
            float(r["score"]["select"]["j_hpo"]) - (0.0 if r["score"].get("feasible") else 0.5)
            for r in completed
        ],
        dtype=float,
    )
    rows = []
    for k, dv in defaults.items():
        if not isinstance(dv, (int, float)):
            continue
        x = np.array([float(r["params"].get(k, dv)) for r in completed], dtype=float)
        if np.std(x) < 1e-12:
            continue
        rho, pval = spearmanr(x, y)
        if not math.isfinite(rho):
            continue
        # Detect coarse trend direction across sorted quartiles.
        order = np.argsort(x)
        thirds = np.array_split(y[order], 3)
        means = [float(np.mean(t)) for t in thirds if len(t)]
        if len(means) == 3 and means[1] > max(means[0], means[2]) + 0.002:
            trend = "U-inv (peak in middle)"
        elif len(means) == 3 and means[1] < min(means[0], means[2]) - 0.002:
            trend = "U-shaped"
        elif rho > 0.25:
            trend = "monotonic +"
        elif rho < -0.25:
            trend = "monotonic -"
        else:
            trend = "plateau / weak"
        rows.append(
            {
                "param": k,
                "spearman_r": float(rho),
                "p_value": float(pval) if math.isfinite(pval) else 1.0,
                "trend": trend,
                "n": len(completed),
            }
        )
    rows.sort(key=lambda d: abs(d["spearman_r"]), reverse=True)
    return rows


def generate_report(work_dir: Path, space_cfg: dict[str, Any]) -> str:
    res_dir = work_dir / "results"
    records = [
        json.loads(p.read_text(encoding="utf-8"))
        for p in sorted(res_dir.glob("*_result.json"))
    ] if res_dir.is_dir() else []

    bench = space_cfg["anchor"]["target_benchmark"]
    feas = [r for r in records if r.get("status") == "completed" and r["score"].get("feasible")]
    feas_sorted = sorted(feas, key=lambda r: float(r["score"]["select"]["j_hpo"]), reverse=True)
    infeas = [r for r in records if r not in feas]

    lines = [
        "# Run B v8 Hyperparameter Optimization Report",
        "",
        f"- **Anchor (`init-from`)**: `{space_cfg['anchor']['init_from']}`",
        f"- **Target Benchmark**: `{bench['name']}` — all229 `IoU {bench['all229_iou']:.4f}` / `Macro9 {bench['all229_macro9_iou']:.4f}` / `bF@2 {bench['all229_bf2']:.4f}` / `J_HPO {bench['all229_j_hpo']:.4f}` (`select148 {bench['select148_j_hpo']:.4f}`, `lockbox81 {bench['lockbox81_j_hpo']:.4f}`)",
        f"- **Trials Summary**: total={len(records)}, feasible={len(feas)}, pruned/failed/infeasible={len(infeas)}",
        "",
        "## 1. Feasible Leaderboard (Sorted by `val_select(148)` `J_HPO`)",
        "",
        "| Rank | Trial | Wave | `B_eff` | `lr` | `ld` | `wd` | `mode` | `select J_HPO` | `IoU` | `Macro9` | `bF@2` | `sk<8` | `inkR` |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for rank, r in enumerate(feas_sorted, start=1):
        p = {**space_cfg["defaults"], **r.get("params", {})}
        s = r["score"]["select"]
        lines.append(
            f"| {rank} | `{r['trial_id']}` | {r['wave']} | {int(p['effective_batch'])} | "
            f"{p['lr']:.2e} | {p['layer_decay']:.2f} | {p['weight_decay']:.3f} | {p['mode_cycle']} | "
            f"**{s['j_hpo']:.4f}** | {s['iou@0.5']:.4f} | {s['macro9_iou']:.4f} | "
            f"{s['bF@2']:.4f} | {s['skRecall_w0-8']:.4f} | {s['inkR']:.4f} |"
        )

    if infeas:
        lines += [
            "",
            "## 2. Infeasible / Pruned / Failed Trials",
            "",
            "| Trial | Wave | Status | Reason / Violations |",
            "|---|---|---|---|",
        ]
        for r in infeas:
            reasons = r.get("prune_reasons") or (r.get("score") or {}).get("violations") or [r.get("status")]
            lines.append(f"| `{r['trial_id']}` | {r['wave']} | {r['status']} | {'; '.join(map(str, reasons))} |")

    sens = compute_sensitivity(records, space_cfg)
    if sens:
        lines += [
            "",
            "## 3. Parameter Sensitivity (Spearman Rank Correlation vs `select J_HPO`)",
            "",
            "| Parameter | Spearman `r` | `p`-value | Observed Trend | `n` |",
            "|---|---|---|---|---|",
        ]
        for row in sens:
            lines.append(
                f"| `{row['param']}` | {row['spearman_r']:+.3f} | {row['p_value']:.3f} | {row['trend']} | {row['n']} |"
            )

    # Wave 2 / Wave 3 Lockbox & Canonical 229 Audit
    revealed = [r for r in records if r.get("status") == "completed" and r["score"].get("lockbox_revealed")]
    if revealed:
        lines += [
            "",
            "## 4. Lockbox (81) & Canonical Full (229) Promotion Audit",
            "",
            "| Trial | Wave | Seed | Feasible(229) | `select(148) J` | `lockbox(81) J` | `all(229) J` | `all IoU` | `all Macro9` | `all bF@2` | `train-val gap` |",
            "|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for r in sorted(revealed, key=lambda x: float(x["score"]["all229"]["j_hpo"]), reverse=True):
            sc = r["score"]
            sel, lb, a = sc["select"], sc["lockbox"], sc["all229"]
            gap = sc.get("train_val_iou_gap_all229")
            lines.append(
                f"| `{r['trial_id']}` | {r['wave']} | {r['seed']} | {sc.get('feasible_all229')} | "
                f"{sel['j_hpo']:.4f} | {lb['j_hpo']:.4f} | **{a['j_hpo']:.4f}** | "
                f"{a['iou@0.5']:.4f} | {a['macro9_iou']:.4f} | {a['bF@2']:.4f} | {_fmt(gap)} |"
            )

    # Multi-seed aggregation (group Wave 2 + Wave 3 trials sharing identical params)
    by_cfg: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in revealed:
        key = json.dumps(r["params"], sort_keys=True)
        by_cfg[key].append(r)
    multi = [grp for grp in by_cfg.values() if len(grp) >= 2]
    if multi:
        lines += [
            "",
            "## 5. Multi-Seed Reproducibility (`all229` mean ± std)",
            "",
            "| Seeds | `J_HPO` | `IoU@0.5` | `Macro9_IoU` | `bF@2` | `skRecall<8px` | `ΔIoU vs v8-cont50` |",
            "|---|---|---|---|---|---|---|",
        ]
        for grp in multi:
            seeds = ",".join(str(r["seed"]) for r in sorted(grp, key=lambda x: x["seed"]))
            j_vals = [r["score"]["all229"]["j_hpo"] for r in grp]
            i_vals = [r["score"]["all229"]["iou@0.5"] for r in grp]
            m_vals = [r["score"]["all229"]["macro9_iou"] for r in grp]
            b_vals = [r["score"]["all229"]["bF@2"] for r in grp]
            s_vals = [r["score"]["all229"]["skRecall_w0-8"] for r in grp]
            delta = float(np.mean(i_vals)) - float(bench["all229_iou"])
            lines.append(
                f"| `{seeds}` (n={len(grp)}) | {np.mean(j_vals):.4f} ± {np.std(j_vals, ddof=1):.4f} | "
                f"{np.mean(i_vals):.4f} ± {np.std(i_vals, ddof=1):.4f} | "
                f"{np.mean(m_vals):.4f} ± {np.std(m_vals, ddof=1):.4f} | "
                f"{np.mean(b_vals):.4f} ± {np.std(b_vals, ddof=1):.4f} | "
                f"{np.mean(s_vals):.4f} ± {np.std(s_vals, ddof=1):.4f} | {delta:+.4f} |"
            )

    lines += [
        "",
        "## 6. Visual Inspection Reminder (Mandatory Before Promotion)",
        "",
        "Before promoting any Wave 2/3 winner over `v8-cont50 ep49`, run 12-glyph spotlight visual inspection (cf. `codex_help/diag-v8-cont50/spotlight_v8_cont50.py`) and verify zero halos, sawtooth, or stroke bloating on `outputs/hpo_v8_eval/`.",
        "",
    ]
    text = "\n".join(lines)
    out_path = work_dir / "HPO_REPORT.md"
    out_path.write_text(text, encoding="utf-8")
    return text


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--space", type=Path, default=DEFAULT_SPACE)
    args = ap.parse_args()
    space_cfg = json.loads(args.space.read_text(encoding="utf-8"))
    generate_report(args.work_dir, space_cfg)
    print(f"wrote {args.work_dir / 'HPO_REPORT.md'}")


if __name__ == "__main__":
    main()
