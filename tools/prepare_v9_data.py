#!/usr/bin/env python3
"""Reproducible CLI builder for Fontify v9 four-source staging dataset (A0-A4)."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.v9_data.a0_seal import run_a0_seal
from tools.v9_data.a1_cp import run_a1_cp
from tools.v9_data.a2_font import run_a2_font
from tools.v9_data.a3_bcss import run_a3_bcss
from tools.v9_data.a4_mmh import run_a4_mmh
from tools.v9_data.common import (
    git_head_commit,
    now_cst_str,
    portable_config_subset,
    read_json,
    sha256_json,
    shard_meta_path,
    write_json,
)
from util.v9_paths import ALLOWED_ROOT_ALIASES, assert_package_portable, load_roots_from_config

VALID_SOURCES = ("cp", "font", "bcss", "mmh", "all")


def _load_existing_shard_summary(out_dir: Path, shard_name: str) -> Dict[str, Any] | None:
    mp = shard_meta_path(out_dir, shard_name)
    if mp.exists():
        try:
            meta = read_json(mp)
            if meta.get("status") == "completed":
                return meta.get("summary")
        except Exception:
            return None
    return None


def _compute_build_id(
    repo_commit: str,
    cfg: Dict[str, Any],
    a0_summary: Dict[str, Any],
    source_summaries: Dict[str, Dict[str, Any] | None],
) -> str:
    """Deterministic SHA-256 build ID over raw manifests, git HEAD, config, font sources, filter lists, seed."""
    payload = {
        "schema": "fontify-v9-build-id-v1",
        "git_head": repo_commit,
        "config": portable_config_subset(cfg),
        "raw_manifests": a0_summary["manifests"],
        "sealed_eval_sha256": a0_summary["artifacts_sha256"],
        "sources_artifacts_sha256": {
            k: (v["artifacts_sha256"] if v is not None else None)
            for k, v in sorted(source_summaries.items())
        },
        "font_catalog_count": (
            source_summaries["font"]["counts"]["train_fonts_kept"]
            if source_summaries.get("font")
            else None
        ),
    }
    return sha256_json(payload)


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build Fontify v9 four-source staging dataset (A0-A4).")
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs/v9_data_local.json",
        help="Path to local JSON config with root paths and build parameters.",
    )
    parser.add_argument(
        "--source",
        choices=VALID_SOURCES,
        default="all",
        help="Which data source shard to build (cp|font|bcss|mmh|all).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "fontdata_v9/v9_0_staging",
        help="Staging output directory for the dataset package.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Number of worker processes for parallel scanning/rasterization (default: 8).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force rebuild even when matching shard fingerprints exist.",
    )
    args = parser.parse_args(argv)

    t_start = time.perf_counter()
    started_at = now_cst_str()

    cfg_path = args.config.resolve()
    cfg = read_json(cfg_path)
    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    roots = load_roots_from_config(cfg_path, pkg_root=out_dir)

    version = str(cfg.get("version", "v9_0"))
    audit_dir_cfg = cfg.get("audit_dir")
    audit_dir = (
        Path(audit_dir_cfg).resolve()
        if audit_dir_cfg
        else (REPO_ROOT / "codex_help/泛化实验/制数" / version).resolve()
    )
    audit_dir.mkdir(parents=True, exist_ok=True)

    repo_commit = git_head_commit(REPO_ROOT)
    timings: Dict[str, float] = {}

    print(f"[v9-data] start={started_at} CST | version={version} | source={args.source} | workers={args.workers}")
    print(f"[v9-data] git_head={repo_commit} | out={out_dir} | audit={audit_dir}", flush=True)

    # A0 always runs/validates first
    t0 = time.perf_counter()
    a0_summary = run_a0_seal(cfg, roots, out_dir, audit_dir, repo_commit, force=args.force)
    timings["a0_seal_sec"] = round(time.perf_counter() - t0, 3)
    print(
        f"[A0] PASS ({timings['a0_seal_sec']:.2f}s) | "
        f"CP={a0_summary['counts']['cp_train_scans']}/val={a0_summary['counts']['val_pairs']} "
        f"blocked_chars={a0_summary['counts']['val_unique_chars']} "
        f"d2_blocked={a0_summary['counts']['d2_blocked_content_chars']}",
        flush=True,
    )

    targets = ["cp", "font", "bcss", "mmh"] if args.source == "all" else [args.source]
    source_summaries: Dict[str, Dict[str, Any] | None] = {
        "cp": _load_existing_shard_summary(out_dir, "a1_cp"),
        "font": _load_existing_shard_summary(out_dir, "a2_font"),
        "bcss": _load_existing_shard_summary(out_dir, "a3_bcss"),
        "mmh": _load_existing_shard_summary(out_dir, "a4_mmh"),
    }

    if "cp" in targets:
        ts = time.perf_counter()
        source_summaries["cp"] = run_a1_cp(
            cfg, roots, out_dir, audit_dir, a0_summary, repo_commit, force=args.force
        )
        timings["a1_cp_sec"] = round(time.perf_counter() - ts, 3)
        c = source_summaries["cp"]["counts"]
        print(
            f"[A1 CP] PASS ({timings['a1_cp_sec']:.2f}s) | "
            f"total={c['target_eligible_total']} pools={c['pools']} "
            f"full_b0={c['full_b0_eligible']} full_b1={c['full_b1_eligible']}",
            flush=True,
        )

    if "font" in targets:
        ts = time.perf_counter()
        source_summaries["font"] = run_a2_font(
            cfg, roots, out_dir, audit_dir, a0_summary, repo_commit, workers=args.workers, force=args.force
        )
        timings["a2_font_sec"] = round(time.perf_counter() - ts, 3)
        c = source_summaries["font"]["counts"]
        d2 = source_summaries["font"]["d2_eval"]
        print(
            f"[A2 FONT] PASS ({timings['a2_font_sec']:.2f}s) | "
            f"raw={c['raw_total']} excl={c['excluded_total']} quar={c['quarantined_total']} "
            f"kept={c['target_eligible_total']} ({c['train_fonts_kept']}/{c['train_fonts_raw']} fonts, {c['train_unique_chars_kept']} chars) | "
            f"D2 uc={d2['unseen_content_256']['pairs']} uc_cp={d2['unseen_content_in_cp']['pairs']} us={d2['unseen_style_256']['pairs']}",
            flush=True,
        )

    if "bcss" in targets:
        ts = time.perf_counter()
        source_summaries["bcss"] = run_a3_bcss(
            cfg, roots, out_dir, audit_dir, a0_summary, repo_commit, force=args.force
        )
        timings["a3_bcss_sec"] = round(time.perf_counter() - ts, 3)
        c = source_summaries["bcss"]["counts"]
        v = source_summaries["bcss"]["verification"]
        print(
            f"[A3 BCSS] PASS ({timings['a3_bcss_sec']:.2f}s) | "
            f"raw={c['raw_total']} excl={c['excluded_total']} quar={c['quarantined_total']} "
            f"kept={c['target_eligible_total']} ({c['unique_chars']} chars) | "
            f"rel={v['record_reliability_counts']} overlays={v['manual_audit_overlays_generated']}",
            flush=True,
        )

    if "mmh" in targets:
        ts = time.perf_counter()
        source_summaries["mmh"] = run_a4_mmh(
            cfg, roots, out_dir, audit_dir, a0_summary, repo_commit, workers=args.workers, force=args.force
        )
        timings["a4_mmh_sec"] = round(time.perf_counter() - ts, 3)
        c = source_summaries["mmh"]["counts"]
        print(
            f"[A4 MMH] PASS ({timings['a4_mmh_sec']:.2f}s) | "
            f"raw={c['raw_total']} comp={c['complementary_candidates_total']} "
            f"target={c['target_eligible_total']} ({c['target_by_stratum']}) ref_only={c['ref_only_total']}",
            flush=True,
        )

    # Assemble portable dataset.json (STRICTLY ZERO machine absolute paths)
    build_id = _compute_build_id(repo_commit, cfg, a0_summary, source_summaries)
    sources_manifest: Dict[str, Any] = {}
    for src_name in ("cp", "font", "bcss", "mmh"):
        s_sum = source_summaries[src_name]
        if s_sum is None:
            sources_manifest[src_name] = {"status": "pending"}
        else:
            sources_manifest[src_name] = {
                "status": "ready",
                "counts": s_sum["counts"],
                "artifacts_sha256": s_sum["artifacts_sha256"],
            }

    dataset_manifest = {
        "schema": "fontify-v9-dataset-v1",
        "version": version,
        "status": "staging",
        "build_id": build_id,
        "git_head": repo_commit,
        "built_at_cst": now_cst_str(),
        "config": portable_config_subset(cfg),
        "root_aliases": list(ALLOWED_ROOT_ALIASES),
        "roots_example": "roots.example.json",
        "cp_profile": a0_summary["profile"],
        "raw_manifests_sha256": a0_summary["manifests"],
        "eval_artifacts_sha256": a0_summary["artifacts_sha256"],
        "eval_counts": {
            "val116": a0_summary["counts"]["val_pairs"],
            "val_modes": a0_summary["counts"]["val_modes"],
            "val_split_groups": a0_summary["counts"]["val_split_groups"],
            "val_sub_groups": a0_summary["counts"]["val_sub_groups"],
            "blocked_chars": a0_summary["counts"]["val_unique_chars"],
            "blocked_scans": a0_summary["counts"]["val_unique_scans"],
            "d2_blocked_content_chars": a0_summary["counts"]["d2_blocked_content_chars"],
            "d2_eval": source_summaries["font"]["d2_eval"] if source_summaries.get("font") else None,
        },
        "sources": sources_manifest,
    }

    dataset_json_path = out_dir / "dataset.json"
    dataset_json_sha = write_json(dataset_json_path, dataset_manifest)

    # Mandatory portability check: verify ZERO hardcoded machine absolute paths inside out_dir
    t_port = time.perf_counter()
    assert_package_portable(out_dir)
    timings["portability_check_sec"] = round(time.perf_counter() - t_port, 3)

    timings["total_sec"] = round(time.perf_counter() - t_start, 3)
    build_summary = {
        "version": version,
        "build_id": build_id,
        "git_head": repo_commit,
        "started_at_cst": started_at,
        "finished_at_cst": now_cst_str(),
        "requested_source": args.source,
        "workers": args.workers,
        "dataset_json_sha256": dataset_json_sha,
        "portability_verified_zero_abs_paths": True,
        "timings_sec": timings,
        "a0": a0_summary["counts"],
        "sources": {k: (v["counts"] if v else None) for k, v in source_summaries.items()},
    }
    write_json(audit_dir / "build_summary.json", build_summary)

    print(
        f"[v9-data] DONE ({timings['total_sec']:.2f}s) | build_id={build_id[:16]}... | "
        f"portability_check=PASS ({timings['portability_check_sec']:.2f}s)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
