#!/usr/bin/env python3
"""A5-A6 deterministic pairing index, diagnostic manifest lock, and experiment recipe builder for Fontify v9."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import itertools
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data.v7_sampler import is_mode_eligible
from data.v9_sampler import SOURCES, build_cross_author_combos
from tools.dual_view_protocol import cache_hash, hash_files
from tools.eval_v9_diag import (
    build_36_panel_manifest,
    build_d1_manifest,
    build_d3_manifest,
)
from tools.v9_data.common import (
    now_cst_str,
    read_json,
    read_jsonl,
    sha256_file,
    write_json,
)
from util.runb_data import DATA_PROFILES, fixed_counts, validation_files
from util.v9_paths import assert_package_portable, load_roots_from_config, resolve_alias_path

MILESTONE_SNAPSHOT_EPOCHS = [11, 15, 25, 29, 34, 49, 79]
FULL_STATE_EPOCHS = [29, 49]
CORE_RECIPE_ORDER = (
    "B0",
    "B1",
    "B1-balanced",
    "B2",
    "B2c",
    "F0",
    "F1",
    "F2",
    "F2-low",
    "F3",
    "R1",
    "R2",
    "M-ref",
    "M0",
    "M-BCSS",
    "M-MMH",
    "M1",
    "M1-scale",
    "M1-lr",
)


def _write_compact_json(path: Path, obj: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
    path.write_text(text, encoding="utf-8")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _verify_cp_manifests(cp_root: Path, dataset_meta: Mapping[str, Any]) -> List[Dict[str, Any]]:
    profile = DATA_PROFILES["no_leak_116"]
    train_path = cp_root / "train_json_dual_complete/train_dual.json"
    fixed_path = cp_root / "val_pairs_fixed_clean.json"
    val_files = validation_files(cp_root)
    cache_dir = cp_root / "dual_targets_complete"

    train_sha = sha256_file(train_path)
    val_sha = hash_files(val_files)
    fixed_sha = sha256_file(fixed_path)
    c_sha = cache_hash(cache_dir)

    if train_sha != profile["train_sha256"]:
        raise ValueError(f"CP train_dual.json sha256 mismatch: {train_sha} != {profile['train_sha256']}")
    if val_sha != profile["val_sha256"]:
        raise ValueError(f"CP val_json_clean_v2 sha256 mismatch: {val_sha} != {profile['val_sha256']}")
    if fixed_counts(fixed_path) != profile["fixed_counts"]:
        raise ValueError(f"CP val_pairs_fixed_clean.json counts mismatch")
    if c_sha != profile["cache_sha256"]:
        raise ValueError(f"CP dual_targets_complete cache sha256 mismatch: {c_sha} != {profile['cache_sha256']}")

    raw_m = dataset_meta.get("raw_manifests_sha256", {})
    if raw_m:
        if raw_m.get("train_dual_sha256") != train_sha:
            raise ValueError("dataset.json train_dual_sha256 disagrees with cp_root")
        if raw_m.get("val_clean_bundle_sha256") != val_sha:
            raise ValueError("dataset.json val_clean_bundle_sha256 disagrees with cp_root")
        if raw_m.get("val_pairs_fixed_sha256") != fixed_sha:
            raise ValueError("dataset.json val_pairs_fixed_sha256 disagrees with cp_root")
        if raw_m.get("dual_targets_cache_sha256") != c_sha:
            raise ValueError("dataset.json dual_targets_cache_sha256 disagrees with cp_root")

    train_rows = read_json(train_path)
    if len(train_rows) != 1040:
        raise ValueError(f"Expected 1040 CP training rows, got {len(train_rows)}")
    return train_rows


def _build_cp_mode_pools(
    train_rows: Sequence[Mapping[str, Any]],
    cp_jsonl_rows: Sequence[Mapping[str, Any]],
    *,
    build_id: str,
    seed: int,
) -> Dict[str, Any]:
    if len(cp_jsonl_rows) != len(train_rows):
        raise ValueError(f"records/cp.jsonl ({len(cp_jsonl_rows)}) != train_dual.json ({len(train_rows)})")
    raw_ids = [r["record_id"] for r in train_rows]
    jsonl_ids = [r["record_id"] for r in cp_jsonl_rows]
    if raw_ids != jsonl_ids:
        raise ValueError("records/cp.jsonl record_id ordering disagrees with train_dual.json")

    for r_raw, r_jl in zip(train_rows, cp_jsonl_rows):
        if (
            r_raw["calligrapher"] != r_jl["style_id"]
            or r_raw["character"] != r_jl["character"]
            or r_raw["pool_type"] != r_jl["pool_type"]
            or bool(r_raw["has_bf"]) != bool(r_jl["has_bf"])
            or bool(r_raw["has_jt"]) != bool(r_jl["has_jt"])
        ):
            raise ValueError(f"CP metadata drift on record_id={r_raw['record_id']}")

    bf_ids = [r["record_id"] for r in train_rows if is_mode_eligible(r, "BF", False)]
    jt_ids = [r["record_id"] for r in train_rows if is_mode_eligible(r, "JT", False)]
    full_b0_ids = [r["record_id"] for r in train_rows if is_mode_eligible(r, "FULL", False)]
    full_b1_ids = [r["record_id"] for r in train_rows if is_mode_eligible(r, "FULL", True)]
    jt_dual_ids = [r["record_id"] for r in train_rows if r["has_jt"] and r["has_bf"]]
    jt_only_ids = [r["record_id"] for r in train_rows if r["has_jt"] and not r["has_bf"]]

    if (len(bf_ids), len(jt_ids), len(full_b0_ids), len(full_b1_ids)) != (846, 764, 846, 1040):
        raise ValueError(
            f"CP mode pool count mismatch: BF={len(bf_ids)}, JT={len(jt_ids)}, "
            f"FULL_B0={len(full_b0_ids)}, FULL_B1={len(full_b1_ids)}"
        )

    # Build (calligrapher, pool_type, character) -> sorted record_ids
    ref_nested: Dict[str, Dict[str, Dict[str, List[str]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    by_author_pool: Dict[Tuple[str, str], List[Mapping[str, Any]]] = defaultdict(list)
    for r in train_rows:
        ref_nested[r["calligrapher"]][r["pool_type"]][r["character"]].append(r["record_id"])
        by_author_pool[(r["calligrapher"], r["pool_type"])].append(r)

    ref_index: Dict[str, Dict[str, Dict[str, List[str]]]] = {}
    for author in sorted(ref_nested):
        ref_index[author] = {}
        for pt in sorted(ref_nested[author]):
            ref_index[author][pt] = {
                ch: sorted(rids) for ch, rids in sorted(ref_nested[author][pt].items())
            }

    # Strict distinct-char & distinct-scan reference availability check (no silent fallback)
    min_refs = 10**9
    violations: List[str] = []
    for r in train_rows:
        pool = by_author_pool[(r["calligrapher"], r["pool_type"])]
        legal = [
            cand["record_id"]
            for cand in pool
            if cand["record_id"] != r["record_id"]
            and cand["character"] != r["character"]
            and cand.get("original_path") != r.get("original_path")
            and cand.get("original_md5") != r.get("original_md5")
        ]
        if not legal:
            violations.append(r["record_id"])
        min_refs = min(min_refs, len(legal))
    if violations:
        raise ValueError(f"CP records without legal distinct-char reference: {violations[:10]}")

    pool_counts = Counter(r["pool_type"] for r in train_rows)
    return {
        "schema": "fontify-v9-cp-mode-pools-v1",
        "dataset_build_id": build_id,
        "seed": int(seed),
        "counts": {
            "total_records": len(train_rows),
            "BF": len(bf_ids),
            "JT": len(jt_ids),
            "FULL_B0": len(full_b0_ids),
            "FULL_B1": len(full_b1_ids),
            "JT_DUAL": len(jt_dual_ids),
            "JT_ONLY": len(jt_only_ids),
            "dual": int(pool_counts["dual"]),
            "bf_only": int(pool_counts["bf_only"]),
            "jt_only": int(pool_counts["jt_only"]),
            "min_same_pool_diff_char_refs": int(min_refs),
        },
        "pools": {
            "BF": bf_ids,
            "JT": jt_ids,
            "FULL_B0": full_b0_ids,
            "FULL_B1": full_b1_ids,
            "JT_DUAL": jt_dual_ids,
            "JT_ONLY": jt_only_ids,
        },
        "by_author_pool_char": ref_index,
    }


def _count_unconstrained_cross_author(rows: Sequence[Mapping[str, Any]]) -> int:
    by_author: Dict[str, set[str]] = defaultdict(set)
    for r in rows:
        by_author[r["calligrapher"]].add(r["character"])
    total = 0
    for a, b in itertools.combinations(sorted(by_author), 2):
        total += math.comb(len(by_author[a] & by_author[b]), 2)
    return total


def _serialize_cross_author_pool(
    train_rows: Sequence[Mapping[str, Any]],
    *,
    allow_jt_only_full: bool,
    prefix: str,
    expected_same_pool: int,
    expected_unconstrained: int,
) -> Dict[str, Any]:
    eligible_rows = [
        r for r in train_rows if is_mode_eligible(r, "FULL", allow_jt_only_full=allow_jt_only_full)
    ]
    unconstrained = _count_unconstrained_cross_author(eligible_rows)
    built = build_cross_author_combos(train_rows, allow_jt_only_full=allow_jt_only_full)
    if built["unordered_count"] != expected_same_pool or unconstrained != expected_unconstrained:
        raise ValueError(
            f"Cross-author combo count mismatch for {prefix}: "
            f"same_pool={built['unordered_count']} (expected {expected_same_pool}), "
            f"unconstrained={unconstrained} (expected {expected_unconstrained})"
        )

    scans_map = built["scans"]
    combos_out: List[Dict[str, Any]] = []
    by_target_char: Dict[str, List[str]] = defaultdict(list)

    for idx, (a, b, c1, c2, pools_a, pools_b) in enumerate(built["unordered_combos"]):
        cid = f"{prefix}_{idx:04d}"
        scans_a = {}
        for pt in pools_a:
            s1 = [train_rows[i]["record_id"] for i in scans_map[(a, pt, c1)]]
            s2 = [train_rows[i]["record_id"] for i in scans_map[(a, pt, c2)]]
            if not s1 or not s2:
                raise ValueError(f"Empty scan list in {cid} for {a}/{pt}")
            scans_a[pt] = {c1: s1, c2: s2}
        scans_b = {}
        for pt in pools_b:
            s1 = [train_rows[i]["record_id"] for i in scans_map[(b, pt, c1)]]
            s2 = [train_rows[i]["record_id"] for i in scans_map[(b, pt, c2)]]
            if not s1 or not s2:
                raise ValueError(f"Empty scan list in {cid} for {b}/{pt}")
            scans_b[pt] = {c1: s1, c2: s2}

        combos_out.append(
            {
                "combo_id": cid,
                "author_a": a,
                "author_b": b,
                "char_1": c1,
                "char_2": c2,
                "pools_a": list(pools_a),
                "pools_b": list(pools_b),
                "scans_a": scans_a,
                "scans_b": scans_b,
            }
        )
        by_target_char[c1].append(cid)
        by_target_char[c2].append(cid)

    # Verify directed target char coverage matches v9_sampler exactly
    if sorted(by_target_char.keys()) != sorted(built["by_target_char"].keys()):
        raise ValueError(f"Target char key drift in {prefix}")

    return {
        "allow_jt_only_full": bool(allow_jt_only_full),
        "unordered_same_pool_count": len(combos_out),
        "unordered_unconstrained_count": unconstrained,
        "directed_pair_count": 2 * len(combos_out),
        "unique_target_chars": len(by_target_char),
        "by_target_char": {ch: sorted(cids) for ch, cids in sorted(by_target_char.items())},
        "combos": combos_out,
    }


def _build_cp_cross_author_pairs(
    train_rows: Sequence[Mapping[str, Any]],
    *,
    build_id: str,
    seed: int,
) -> Dict[str, Any]:
    b1_pool = _serialize_cross_author_pool(
        train_rows,
        allow_jt_only_full=True,
        prefix="b1",
        expected_same_pool=1015,
        expected_unconstrained=2966,
    )
    b0_pool = _serialize_cross_author_pool(
        train_rows,
        allow_jt_only_full=False,
        prefix="b0",
        expected_same_pool=740,
        expected_unconstrained=1771,
    )
    return {
        "schema": "fontify-v9-cp-cross-author-pairs-v1",
        "dataset_build_id": build_id,
        "seed": int(seed),
        "counts": {
            "b1_same_pool": b1_pool["unordered_same_pool_count"],
            "b1_unconstrained": b1_pool["unordered_unconstrained_count"],
            "b0_same_pool": b0_pool["unordered_same_pool_count"],
            "b0_unconstrained": b0_pool["unordered_unconstrained_count"],
        },
        "b1_same_pool": b1_pool,
        "b0_same_pool": b0_pool,
    }


def _build_font_to_chars(
    font_jsonl_path: Path,
    *,
    build_id: str,
    seed: int,
) -> Dict[str, Any]:
    by_font_recs: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    by_font_folder: Dict[str, str] = {}
    by_font_ref_chars: Dict[str, set[str]] = defaultdict(set)
    by_font_tgt_chars: Dict[str, set[str]] = defaultdict(set)
    all_chars: set[str] = set()
    total_rows = 0
    seen_ids: set[str] = set()

    with font_jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            total_rows += 1
            rid = r["record_id"]
            if rid in seen_ids:
                raise ValueError(f"Duplicate FONT record_id: {rid}")
            seen_ids.add(rid)
            fid = r["style_id"]
            ch = r["character"]
            if not fid or not ch:
                raise ValueError(f"Missing style_id/character in FONT record: {rid}")
            by_font_recs[fid].append((ch, rid))
            by_font_folder.setdefault(fid, r.get("provenance", {}).get("font_folder", ""))
            if r.get("ref_eligible", True):
                by_font_ref_chars[fid].add(ch)
            if r.get("target_eligible", True):
                by_font_tgt_chars[fid].add(ch)
            all_chars.add(ch)

    if len(by_font_recs) != 816:
        raise ValueError(f"Expected 816 training fonts, got {len(by_font_recs)}")
    if total_rows != 713065:
        raise ValueError(f"Expected 713065 FONT records, got {total_rows}")

    fonts_out: Dict[str, Dict[str, Any]] = {}
    bad_fonts: List[str] = []
    min_chars = 10**9
    max_chars = 0
    for fid in sorted(by_font_recs):
        pairs = sorted(by_font_recs[fid], key=lambda x: (x[0], x[1]))
        chars = [c for c, _ in pairs]
        rids = [rid for _, rid in pairs]
        uniq_chars = set(chars)
        if len(uniq_chars) < 2:
            bad_fonts.append(fid)
        for ch in by_font_tgt_chars[fid]:
            if len(by_font_ref_chars[fid] - {ch}) < 1:
                bad_fonts.append(fid)
                break
        min_chars = min(min_chars, len(uniq_chars))
        max_chars = max(max_chars, len(uniq_chars))
        fonts_out[fid] = {
            "font_folder": by_font_folder[fid],
            "num_chars": len(uniq_chars),
            "num_records": len(rids),
            "record_ids": rids,
        }

    if bad_fonts:
        raise ValueError(f"Fonts with <2 distinct characters or missing ref: {bad_fonts[:10]}")

    return {
        "schema": "fontify-v9-font-to-chars-v1",
        "dataset_build_id": build_id,
        "seed": int(seed),
        "counts": {
            "total_fonts": len(fonts_out),
            "total_records": total_rows,
            "unique_chars": len(all_chars),
            "min_chars_per_font": int(min_chars),
            "max_chars_per_font": int(max_chars),
        },
        "fonts": fonts_out,
    }


def _build_bcss_mask_units(
    bcss_rows: Sequence[Mapping[str, Any]],
    roots: Mapping[str, Path],
    *,
    build_id: str,
    seed: int,
) -> Dict[str, Any]:
    if len(bcss_rows) != 936:
        raise ValueError(f"Expected 936 BCSS records, got {len(bcss_rows)}")

    records_out: Dict[str, Dict[str, Any]] = {}
    stroke_only = 0
    region_only = 0
    mixed = 0
    total_stroke_units = 0
    total_region_units = 0

    for r in sorted(bcss_rows, key=lambda x: x["record_id"]):
        rid = r["record_id"]
        if r.get("style_id") is not None or r.get("ref_eligible") is not False:
            raise ValueError(f"BCSS record violates empty-ref contract: {rid}")
        mref = r["mask_ref"]
        npz_spec = mref["npz_path"]
        npz_path = resolve_alias_path(npz_spec, roots)
        if not npz_path.is_file():
            raise FileNotFoundError(f"Missing BCSS mask npz for {rid}: {npz_path}")

        with np.load(npz_path, allow_pickle=False) as data:
            instances = data["instances"]
            is_stroke = [bool(x) for x in data["instance_is_stroke"].tolist()]
            if instances.shape[0] != len(is_stroke) or instances.shape[0] != int(mref["num_instances"]):
                raise ValueError(f"BCSS npz instance count mismatch for {rid}")
            for u_idx in range(instances.shape[0]):
                if not (instances[u_idx] > 0).any():
                    raise ValueError(f"Empty BCSS mask unit {u_idx} in {rid}")

        stroke_ids = [i for i, f in enumerate(is_stroke) if f]
        region_ids = [i for i, f in enumerate(is_stroke) if not f]
        if stroke_ids != list(mref["stroke_instance_ids"]) or region_ids != list(mref["region_instance_ids"]):
            raise ValueError(f"BCSS mask_ref IDs disagree with npz flags for {rid}")

        allowed = list(r["allowed_tasks"])
        if "STROKE" in allowed and not stroke_ids:
            raise ValueError(f"BCSS record allows STROKE with 0 stroke units: {rid}")
        if "REGION" in allowed and not region_ids:
            raise ValueError(f"BCSS record allows REGION with 0 region units: {rid}")
        if not allowed:
            raise ValueError(f"BCSS record has no allowed tasks: {rid}")

        if stroke_ids and region_ids:
            mixed += 1
        elif stroke_ids:
            stroke_only += 1
        else:
            region_only += 1
        total_stroke_units += len(stroke_ids)
        total_region_units += len(region_ids)

        records_out[rid] = {
            "character": r["character"],
            "allowed_tasks": allowed,
            "mask_npz": npz_spec,
            "num_instances": int(mref["num_instances"]),
            "stroke_unit_ids": stroke_ids,
            "region_unit_ids": region_ids,
            "stroke_local_indices": list(range(len(stroke_ids))),
            "region_local_indices": list(range(len(region_ids))),
            "units": list(mref["instances"]),
        }

    return {
        "schema": "fontify-v9-bcss-mask-units-v1",
        "dataset_build_id": build_id,
        "seed": int(seed),
        "counts": {
            "total_records": len(records_out),
            "stroke_only_records": stroke_only,
            "mixed_records": mixed,
            "region_only_records": region_only,
            "total_stroke_units": total_stroke_units,
            "total_region_units": total_region_units,
        },
        "records": records_out,
    }


def _build_mmh_stroke_units(
    mmh_rows: Sequence[Mapping[str, Any]],
    roots: Mapping[str, Path],
    *,
    build_id: str,
    seed: int,
) -> Dict[str, Any]:
    if len(mmh_rows) != 2055:
        raise ValueError(f"Expected 2055 MMH records, got {len(mmh_rows)}")

    targets_out: Dict[str, Dict[str, Any]] = {}
    ref_pool: List[str] = []
    ref_only_ids: List[str] = []
    target_by_stratum: Counter[str] = Counter()

    for r in sorted(mmh_rows, key=lambda x: x["record_id"]):
        rid = r["record_id"]
        mref = r["mask_ref"]
        npz_spec = mref["npz_path"]
        npz_path = resolve_alias_path(npz_spec, roots)
        if not npz_path.is_file():
            raise FileNotFoundError(f"Missing MMH stroke mask npz for {rid}: {npz_path}")

        stroke_count = int(mref["stroke_count"])
        maskable_ids = list(mref["maskable_stroke_ids"])
        areas = list(mref["stroke_areas_448"])
        if len(areas) != stroke_count or any(int(a) <= 0 for a in areas):
            raise ValueError(f"Invalid MMH stroke areas for {rid}")

        if r.get("ref_eligible"):
            ref_pool.append(rid)
        if r.get("target_eligible"):
            if stroke_count < 2 or len(maskable_ids) != stroke_count or r.get("allowed_tasks") != ["STROKE"]:
                raise ValueError(f"Invalid MMH target_eligible record: {rid}")
            stratum = str(r.get("provenance", {}).get("stratum", ""))
            target_by_stratum[stratum] += 1
            targets_out[rid] = {
                "character": r["character"],
                "unicode": r.get("unicode", ""),
                "stratum": stratum,
                "stroke_count": stroke_count,
                "maskable_stroke_ids": maskable_ids,
                "stroke_areas_448": areas,
                "mask_npz": npz_spec,
            }
        else:
            if stroke_count != 1 or r.get("allowed_tasks") != [] or not r.get("ref_eligible"):
                raise ValueError(f"Invalid MMH ref_only record: {rid}")
            ref_only_ids.append(rid)

    if len(targets_out) != 2048 or len(ref_pool) != 2055 or len(ref_only_ids) != 7:
        raise ValueError(
            f"MMH pool count mismatch: targets={len(targets_out)}, ref_pool={len(ref_pool)}, "
            f"ref_only={len(ref_only_ids)}"
        )

    return {
        "schema": "fontify-v9-mmh-stroke-units-v1",
        "dataset_build_id": build_id,
        "seed": int(seed),
        "counts": {
            "total_records": len(mmh_rows),
            "target_eligible": len(targets_out),
            "ref_pool": len(ref_pool),
            "ref_only": len(ref_only_ids),
            "target_by_stratum": dict(sorted(target_by_stratum.items())),
        },
        "targets": targets_out,
        "ref_pool": ref_pool,
        "ref_only_ids": ref_only_ids,
    }


def _make_recipe(
    recipe_id: str,
    *,
    group: str,
    description: str,
    compare_against: str,
    dataset_version: str,
    build_id: str,
    allow_jt_only_full: bool = True,
    full_author_quota_from_b0: bool = False,
    pair_mode: str = "standard",
    b2_group_fraction: float = 0.0,
    author_balance_power: float = 0.0,
    source_ratios: Sequence[float] = (1.0, 0.0, 0.0, 0.0),
    font_patch_fraction: float = 0.5,
    freeze_mode: str = "none",
    late_blocks_lr_mult: float = 1.0,
    stage2_start_epoch: int = -1,
    stage2_source_ratios: Sequence[float] | None = None,
    stage2_bf_scale_mult: float | None = None,
    stage2_lr_mult: float = 1.0,
    stage2_keep_augment: bool = True,
    fork_from_recipe: str | None = None,
    fork_from_state_epoch: int | None = None,
    notes: str = "",
) -> Dict[str, Any]:
    ratios_list = [round(float(x), 6) for x in source_ratios]
    ratios_dict = {s: v for s, v in zip(SOURCES, ratios_list)}
    s2_list = (
        [round(float(x), 6) for x in stage2_source_ratios]
        if stage2_source_ratios is not None
        else None
    )
    s2_dict = {s: v for s, v in zip(SOURCES, s2_list)} if s2_list is not None else None
    uses_external = any(v > 0.0 for v in ratios_list[1:]) or (
        s2_list is not None and any(v > 0.0 for v in s2_list[1:])
    )

    cli_args: List[str] = [
        "--data-profile", "no_leak_116",
        "--data-path", "fontdata_runb_reviewed_no_leak",
        "--parent", "models/vit_base_font/checkpoint-14.pth",
        "--teacher", "stroke_extraction/weights_v3_ep30",
        "--decoder", "progressive",
        "--drop-path", "0.1",
        "--ema-decay", "0.0",
        "--sampler-mode", "v2",
        "--mode-cycle", "full40",
        "--no-self-pair",
        "--batch-size", "2",
        "--effective-batch", "64",
        "--epoch-target-draws", "1040",
        "--epochs", "80",
        "--lr", "0.001",
        "--min-lr", "0.00001",
        "--warmup-epochs", "8",
        "--weight-decay", "0.1",
        "--layer-decay", "0.8",
        "--clip-grad", "3.0",
        "--style-weight", "14.73",
        "--edge-weight", "0.50",
        "--bf-weight", "0.32",
        "--bf-extra-k", "1.0",
        "--bf-missing-k", "4.0",
        "--skeleton-weight", "0.3",
        "--skeleton-tube-radius", "1",
        "--content-weight", "0.6",
        "--tolerance-weight", "0.8",
        "--adv-weight", "0.10",
        "--adv-start-epoch", "40",
        "--adv-ramp-epochs", "5",
        "--disc-lr", "0.0002",
        "--disc-accum", "4",
        "--val-metric", "gen_score",
        "--seed", "0",
        "--snapshot-epochs", ",".join(str(e) for e in MILESTONE_SNAPSHOT_EPOCHS),
        "--save-state-epochs", ",".join(str(e) for e in FULL_STATE_EPOCHS),
    ]
    if allow_jt_only_full:
        cli_args.append("--allow-jt-only-full")
    if full_author_quota_from_b0:
        cli_args.append("--full-author-quota-from-b0")
    if author_balance_power > 0.0:
        cli_args.extend(["--author-balance-power", str(author_balance_power)])
    if pair_mode != "standard":
        cli_args.extend(["--pair-mode", pair_mode, "--b2-group-fraction", str(b2_group_fraction)])
    if uses_external:
        cli_args.extend([
            "--v9-dataset", f"fontdata_v9/{dataset_version}",
            "--v9-roots", "<v9_roots_json>",
            "--source-ratios", ",".join(f"{v:.2f}" for v in ratios_list),
            "--font-patch-fraction", str(font_patch_fraction),
        ])
    else:
        cli_args.extend(["--source-ratios", "1.00,0.00,0.00,0.00"])
    if freeze_mode != "none":
        cli_args.extend(["--freeze-mode", freeze_mode])
    if late_blocks_lr_mult != 1.0:
        cli_args.extend(["--late-blocks-lr-mult", str(late_blocks_lr_mult)])
    if stage2_start_epoch >= 0:
        cli_args.extend(["--stage2-start-epoch", str(stage2_start_epoch)])
        if s2_list is not None:
            cli_args.extend(["--stage2-source-ratios", ",".join(f"{v:.2f}" for v in s2_list)])
        if stage2_bf_scale_mult is not None:
            cli_args.extend(["--stage2-bf-scale-mult", str(stage2_bf_scale_mult)])
        if stage2_lr_mult != 1.0:
            cli_args.extend(["--stage2-lr-mult", str(stage2_lr_mult)])
        cli_args.append("--stage2-keep-augment" if stage2_keep_augment else "--no-stage2-keep-augment")
    if fork_from_recipe is not None and fork_from_state_epoch is not None:
        cli_args.extend([
            "--resume-from",
            f"models/{fork_from_recipe}/seed0/checkpoint-state-epoch-{fork_from_state_epoch:03d}.pth",
        ])

    sampling_cfg: Dict[str, Any] = {
        "sampler_mode": "v2",
        "mode_cycle": "full40",
        "cp_mode_ratios": {"BF": 0.4, "JT": 0.2, "FULL": 0.4},
        "no_self_pair": True,
        "allow_jt_only_full": bool(allow_jt_only_full),
        "cp_full_pool_size": 1040 if allow_jt_only_full else 846,
        "pair_mode": pair_mode,
        "b2_group_fraction": float(b2_group_fraction),
        "author_balance_power": float(author_balance_power),
        "source_ratios": ratios_dict,
        "source_ratios_list": ratios_list,
        "font_patch_fraction": float(font_patch_fraction),
        "batch_size": 2,
        "effective_batch": 64,
        "epoch_target_draws": 1040,
        "expected_cumulative_updates": {"ep29": 488, "ep49": 813, "ep79": 1300},
    }
    if full_author_quota_from_b0:
        sampling_cfg["full_author_quota_from_b0"] = True

    return {
        "schema": "fontify-v9-recipe-v1",
        "recipe_id": recipe_id,
        "group": group,
        "description": description,
        "compare_against": compare_against,
        "dataset_version": dataset_version,
        "dataset_build_id": build_id,
        "data_profile": "no_leak_116",
        "seed": 0,
        "formal_multiseed": [0, 1, 2],
        "model": {
            "arch": "vit_base_patch16_input896x448_win_dec64_8glb_sl1",
            "dual_view": False,
            "decoder": "progressive",
            "drop_path": 0.1,
            "ema_decay": 0.0,
            "init_parent": "models/vit_base_font/checkpoint-14.pth",
            "frozen_teacher": "stroke_extraction/weights_v3_ep30",
        },
        "sampling": sampling_cfg,
        "freeze": {
            "freeze_mode": freeze_mode,
            "late_blocks_lr_mult": float(late_blocks_lr_mult),
        },
        "stage2": {
            "enabled": stage2_start_epoch >= 0,
            "stage2_start_epoch": int(stage2_start_epoch),
            "stage2_source_ratios": s2_dict,
            "stage2_source_ratios_list": s2_list,
            "stage2_bf_scale_mult": stage2_bf_scale_mult,
            "stage2_lr_mult": float(stage2_lr_mult),
            "stage2_keep_augment": bool(stage2_keep_augment),
            "fork_from_recipe": fork_from_recipe,
            "fork_from_state_epoch": fork_from_state_epoch,
        },
        "optimization": {
            "optimizer": "AdamW",
            "betas": [0.9, 0.999],
            "epochs": 80,
            "lr": 0.001,
            "min_lr": 0.00001,
            "warmup_epochs": 8,
            "weight_decay": 0.1,
            "layer_decay": 0.8,
            "clip_grad": 3.0,
            "augment_bf": True,
            "augment_all_modes": False,
            "bf_color_jitter": False,
            "bf_aug_scale_mult": 1.0,
        },
        "losses": {
            "boundary": "RUNB_V8.rst (8 existing terms only; adding new losses prohibited)",
            "rgb_weight": 1.0,
            "smooth_l1_beta": 0.01,
            "style_weight": 14.73,
            "edge_weight": 0.50,
            "bf_weight": 0.32,
            "bf_extra_k": 1.0,
            "bf_missing_k": 4.0,
            "skeleton_weight": 0.30,
            "skeleton_tube_radius": 1,
            "content_weight": 0.60,
            "tolerance_weight": 0.80,
            "adv_weight": 0.10,
            "adv_start_epoch": 40,
            "adv_ramp_epochs": 5,
            "disc_lr": 0.0002,
            "disc_accum": 4,
            "disabled_experimental_terms": {
                "terminal_weight": 0.0,
                "hard_gamma": 0.0,
                "spread_weight": 0.0,
                "dice_weight": 0.0,
            },
        },
        "checkpoints": {
            "snapshot_epochs": list(MILESTONE_SNAPSHOT_EPOCHS),
            "snapshot_epochs_1based": [e + 1 for e in MILESTONE_SNAPSHOT_EPOCHS],
            "save_state_epochs": list(FULL_STATE_EPOCHS),
            "save_state_epochs_1based": [e + 1 for e in FULL_STATE_EPOCHS],
        },
        "notes": notes,
        "cli_args": cli_args,
    }


def _build_all_recipes(*, dataset_version: str, build_id: str) -> Dict[str, Dict[str, Any]]:
    common = dict(dataset_version=dataset_version, build_id=build_id)
    recipes: Dict[str, Dict[str, Any]] = {
        "B0": _make_recipe(
            "B0",
            group="B",
            description="New strict no-self-pair baseline; CP FULL limited to 846 has_bf records.",
            compare_against="ep14 / historical G0",
            allow_jt_only_full=False,
            pair_mode="standard",
            b2_group_fraction=0.0,
            source_ratios=(1.0, 0.0, 0.0, 0.0),
            **common,
        ),
        "B1": _make_recipe(
            "B1",
            group="B",
            description="Expand CP FULL pool from 846 to all 1,040 records (+194 jt_only, +99 chars) with exact win_bf_active.",
            compare_against="B0",
            allow_jt_only_full=True,
            pair_mode="standard",
            b2_group_fraction=0.0,
            source_ratios=(1.0, 0.0, 0.0, 0.0),
            **common,
        ),
        "B1-balanced": _make_recipe(
            "B1-balanced",
            group="B",
            description="Author-balanced B1 control isolating Yanzq share increase (158/194 new scans) from expanded character coverage.",
            compare_against="B1",
            allow_jt_only_full=True,
            full_author_quota_from_b0=True,
            pair_mode="standard",
            b2_group_fraction=0.0,
            author_balance_power=0.0,
            source_ratios=(1.0, 0.0, 0.0, 0.0),
            notes="Optional follow-up when B1 vs B0 differences concentrate on Yanzq; fixes CP FULL author proportions to B0 (N_has_bf/846, Yanzq=105/846) while uniformly traversing all B1 intra-author characters (including new jt_only) and keeping BF/JT identical to B0/B1.",
            **common,
        ),
        "B2": _make_recipe(
            "B2",
            group="B",
            description="B1 + 25% of CP FULL draws grouped as same-character cross-author pairs in the same effective update (1,015 combos).",
            compare_against="B1",
            allow_jt_only_full=True,
            pair_mode="b2",
            b2_group_fraction=0.25,
            source_ratios=(1.0, 0.0, 0.0, 0.0),
            **common,
        ),
        "B2c": _make_recipe(
            "B2c",
            group="B",
            description="Decoupled control for B2: identical per-epoch (target, ref, seed) multiset scattered across distinct update windows (reunion=0).",
            compare_against="B2",
            allow_jt_only_full=True,
            pair_mode="b2c",
            b2_group_fraction=0.25,
            source_ratios=(1.0, 0.0, 0.0, 0.0),
            notes="Mandatory attribution control whenever B2 outperforms B1.",
            **common,
        ),
        "F0": _make_recipe(
            "F0",
            group="F",
            description="Full fine-tuning with layer decay 0.8 on selected CP plan S (0% external replay).",
            compare_against="S (selected CP plan from B group)",
            allow_jt_only_full=True,
            pair_mode="standard",
            freeze_mode="none",
            source_ratios=(1.0, 0.0, 0.0, 0.0),
            notes="Inherits winning CP pairing plan S from B0/B1/B2; can reuse B-group run if config/seed/commit match identically.",
            **common,
        ),
        "F1": _make_recipe(
            "F1",
            group="F",
            description="Freeze Patch Embedding + encoder blocks 0..5 (first 6 layers); train blocks 6..11 + progressive decoder.",
            compare_against="F0",
            allow_jt_only_full=True,
            pair_mode="standard",
            freeze_mode="f1",
            source_ratios=(1.0, 0.0, 0.0, 0.0),
            notes="Apply on winning CP plan S; pos/segment/mask tokens and final norm stay trainable as in F0.",
            **common,
        ),
        "F2": _make_recipe(
            "F2",
            group="F",
            description="Freeze Patch Embedding + encoder blocks 0..7 (first 8 layers); train blocks 8..11 + progressive decoder.",
            compare_against="F1",
            allow_jt_only_full=True,
            pair_mode="standard",
            freeze_mode="f2",
            source_ratios=(1.0, 0.0, 0.0, 0.0),
            notes="Apply on winning CP plan S; separates freeze depth (6 vs 8 layers) from F1.",
            **common,
        ),
        "F2-low": _make_recipe(
            "F2-low",
            group="F",
            description="F2 freeze + 0.1x effective LR multiplier on remaining blocks 8..11 (layers 9-12).",
            compare_against="F2",
            allow_jt_only_full=True,
            pair_mode="standard",
            freeze_mode="f2",
            late_blocks_lr_mult=0.1,
            source_ratios=(1.0, 0.0, 0.0, 0.0),
            notes="Single-variable LR control against F2; never conflate freeze depth with late-layer LR reduction.",
            **common,
        ),
        "F3": _make_recipe(
            "F3",
            group="F",
            description="Freeze entire ViT-B encoder (including tokens & norm); train progressive decoder head only.",
            compare_against="F0",
            allow_jt_only_full=True,
            pair_mode="standard",
            freeze_mode="f3",
            source_ratios=(1.0, 0.0, 0.0, 0.0),
            notes="Diagnostic run verifying whether calligraphy adaptation requires encoder backbone updates.",
            **common,
        ),
        "R1": _make_recipe(
            "R1",
            group="R",
            description="F0 full fine-tuning + 25% general multi-font replay (CP 75% / FONT 25%, FONT FULL:PATCH=50:50).",
            compare_against="F0",
            allow_jt_only_full=True,
            pair_mode="standard",
            freeze_mode="none",
            source_ratios=(0.75, 0.25, 0.0, 0.0),
            font_patch_fraction=0.5,
            notes="Every 64-sample update contains 48 CP + 16 FONT draws; compare at both equal updates and equal CP exposure.",
            **common,
        ),
        "R2": _make_recipe(
            "R2",
            group="R",
            description="Best partial freeze F* (default f2 placeholder) + 25% general multi-font replay (CP 75% / FONT 25%).",
            compare_against="R1 / F*",
            allow_jt_only_full=True,
            pair_mode="standard",
            freeze_mode="f2",
            source_ratios=(0.75, 0.25, 0.0, 0.0),
            font_patch_fraction=0.5,
            notes="Substitute winning F* from F1/F2; cancel R2 if partial freezing shows no independent benefit.",
            **common,
        ),
        "M-ref": _make_recipe(
            "M-ref",
            group="M",
            description="Two-source reference control: CP 50% / FONT 50% throughout 80 epochs.",
            compare_against="R1 / M0",
            allow_jt_only_full=True,
            pair_mode="standard",
            source_ratios=(0.50, 0.50, 0.0, 0.0),
            font_patch_fraction=0.5,
            notes="Fixes CP share at 50% to isolate replacing 15% FONT with 5% BCSS + 10% MMH in M0.",
            **common,
        ),
        "M0": _make_recipe(
            "M0",
            group="M",
            description="Constant four-source mix throughout 80 epochs: CP 50% / FONT 35% / BCSS 5% / MMH 10%.",
            compare_against="M-ref",
            allow_jt_only_full=True,
            pair_mode="standard",
            source_ratios=(0.50, 0.35, 0.05, 0.10),
            font_patch_fraction=0.5,
            notes="Saves resumable full state at ep29 and ep49; M1/M1-scale/M1-lr fork cleanly from M0's ep49 state.",
            **common,
        ),
        "M-BCSS": _make_recipe(
            "M-BCSS",
            group="M",
            description="Leave-one-source-out ablation of M0 removing BCSS (5% returned to FONT): CP 50% / FONT 40% / BCSS 0% / MMH 10%.",
            compare_against="M0",
            allow_jt_only_full=True,
            pair_mode="standard",
            source_ratios=(0.50, 0.40, 0.0, 0.10),
            font_patch_fraction=0.5,
            **common,
        ),
        "M-MMH": _make_recipe(
            "M-MMH",
            group="M",
            description="Leave-one-source-out ablation of M0 removing MMH (10% returned to FONT): CP 50% / FONT 45% / BCSS 5% / MMH 0%.",
            compare_against="M0",
            allow_jt_only_full=True,
            pair_mode="standard",
            source_ratios=(0.50, 0.45, 0.05, 0.0),
            font_patch_fraction=0.5,
            **common,
        ),
        "M1": _make_recipe(
            "M1",
            group="M",
            description="Two-stage four-source schedule: ep00-49 identical to M0 (50/35/5/10), ep50-79 calligraphy polish (85/10/5/0, MMH hard stop).",
            compare_against="M0",
            allow_jt_only_full=True,
            pair_mode="standard",
            source_ratios=(0.50, 0.35, 0.05, 0.10),
            font_patch_fraction=0.5,
            stage2_start_epoch=50,
            stage2_source_ratios=(0.85, 0.10, 0.05, 0.0),
            stage2_bf_scale_mult=1.0,
            stage2_lr_mult=1.0,
            stage2_keep_augment=True,
            fork_from_recipe="M0",
            fork_from_state_epoch=49,
            notes="Forks from M0 ep49 full state into independent output dir; preserves 80-epoch cosine schedule and BF augmentation.",
            **common,
        ),
        "M1-scale": _make_recipe(
            "M1-scale",
            group="M",
            description="M1 + stage-2 BF random scale amplitude halved (0.5x, translation unchanged).",
            compare_against="M1",
            allow_jt_only_full=True,
            pair_mode="standard",
            source_ratios=(0.50, 0.35, 0.05, 0.10),
            font_patch_fraction=0.5,
            stage2_start_epoch=50,
            stage2_source_ratios=(0.85, 0.10, 0.05, 0.0),
            stage2_bf_scale_mult=0.5,
            stage2_lr_mult=1.0,
            stage2_keep_augment=True,
            fork_from_recipe="M0",
            fork_from_state_epoch=49,
            notes="Isolates whether halving BF scale jitter in ep50-79 preserves stroke tips and spread.",
            **common,
        ),
        "M1-lr": _make_recipe(
            "M1-lr",
            group="M",
            description="M1 + stage-2 generator LR multiplied by 0.5 (preserving min_lr floor and optimizer state).",
            compare_against="M1",
            allow_jt_only_full=True,
            pair_mode="standard",
            source_ratios=(0.50, 0.35, 0.05, 0.10),
            font_patch_fraction=0.5,
            stage2_start_epoch=50,
            stage2_source_ratios=(0.85, 0.10, 0.05, 0.0),
            stage2_bf_scale_mult=1.0,
            stage2_lr_mult=0.5,
            stage2_keep_augment=True,
            fork_from_recipe="M0",
            fork_from_state_epoch=49,
            notes="Isolates whether halving generator LR in ep50-79 preserves unseen-glyph structure.",
            **common,
        ),
    }
    assert tuple(recipes.keys()) == CORE_RECIPE_ORDER
    return recipes


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build A5 pairing indices, lock D1/D3/36-panel eval manifests, and emit v9 experiment recipes."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        required=True,
        help="Path to v9 staging dataset package directory (e.g. fontdata_v9/v9_0_staging).",
    )
    parser.add_argument(
        "--roots",
        type=Path,
        required=True,
        help="Path to roots JSON config (e.g. configs/v9_data_local.json).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=20261212,
        help="Deterministic build seed (default: 20261212).",
    )
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    pkg_dir = args.dataset.resolve()
    roots = load_roots_from_config(args.roots.resolve(), pkg_root=pkg_dir)
    cp_root = roots["cp_root"]

    dataset_json_path = pkg_dir / "dataset.json"
    if not dataset_json_path.is_file():
        raise FileNotFoundError(f"dataset.json not found in {pkg_dir}")
    dataset_meta = read_json(dataset_json_path)
    build_id = str(dataset_meta["build_id"])
    version = str(dataset_meta.get("version", "v9_0"))

    print(
        f"[build_v9_pairs] start={now_cst_str()} CST | version={version} | "
        f"build_id={build_id[:16]}... | seed={args.seed}",
        flush=True,
    )

    # 1) Verify CP manifests & load records
    train_rows = _verify_cp_manifests(cp_root, dataset_meta)
    cp_jsonl_rows = read_jsonl(pkg_dir / "records/cp.jsonl")
    bcss_rows = read_jsonl(pkg_dir / "records/bcss.jsonl")
    mmh_rows = read_jsonl(pkg_dir / "records/mmh.jsonl")

    index_dir = pkg_dir / "index"
    eval_dir = pkg_dir / "eval"
    recipes_dir = pkg_dir / "recipes"
    index_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)
    recipes_dir.mkdir(parents=True, exist_ok=True)

    index_sha: Dict[str, str] = {}

    # 2) Build index/*.json
    t_idx = time.perf_counter()
    cp_pools = _build_cp_mode_pools(train_rows, cp_jsonl_rows, build_id=build_id, seed=args.seed)
    index_sha["index/cp_mode_pools.json"] = write_json(index_dir / "cp_mode_pools.json", cp_pools)
    print(
        f"[A5 index] cp_mode_pools.json: BF={cp_pools['counts']['BF']} "
        f"JT={cp_pools['counts']['JT']} FULL_B0={cp_pools['counts']['FULL_B0']} "
        f"FULL_B1={cp_pools['counts']['FULL_B1']}",
        flush=True,
    )

    cp_cross = _build_cp_cross_author_pairs(train_rows, build_id=build_id, seed=args.seed)
    index_sha["index/cp_cross_author_pairs.json"] = write_json(
        index_dir / "cp_cross_author_pairs.json", cp_cross
    )
    print(
        f"[A5 index] cp_cross_author_pairs.json: "
        f"B1={cp_cross['counts']['b1_same_pool']}/{cp_cross['counts']['b1_unconstrained']} "
        f"B0={cp_cross['counts']['b0_same_pool']}/{cp_cross['counts']['b0_unconstrained']}",
        flush=True,
    )

    font_idx = _build_font_to_chars(pkg_dir / "records/font.jsonl", build_id=build_id, seed=args.seed)
    index_sha["index/font_to_chars.json"] = _write_compact_json(
        index_dir / "font_to_chars.json", font_idx
    )
    print(
        f"[A5 index] font_to_chars.json: fonts={font_idx['counts']['total_fonts']} "
        f"records={font_idx['counts']['total_records']} "
        f"min_chars={font_idx['counts']['min_chars_per_font']}",
        flush=True,
    )

    bcss_idx = _build_bcss_mask_units(bcss_rows, roots, build_id=build_id, seed=args.seed)
    index_sha["index/bcss_mask_units.json"] = write_json(index_dir / "bcss_mask_units.json", bcss_idx)
    print(
        f"[A5 index] bcss_mask_units.json: records={bcss_idx['counts']['total_records']} "
        f"stroke_units={bcss_idx['counts']['total_stroke_units']} "
        f"region_units={bcss_idx['counts']['total_region_units']}",
        flush=True,
    )

    mmh_idx = _build_mmh_stroke_units(mmh_rows, roots, build_id=build_id, seed=args.seed)
    index_sha["index/mmh_stroke_units.json"] = write_json(index_dir / "mmh_stroke_units.json", mmh_idx)
    print(
        f"[A5 index] mmh_stroke_units.json: targets={mmh_idx['counts']['target_eligible']} "
        f"ref_pool={mmh_idx['counts']['ref_pool']} ref_only={mmh_idx['counts']['ref_only']} "
        f"({time.perf_counter() - t_idx:.2f}s)",
        flush=True,
    )

    # 3) Lock eval/{d1,d3,eval_36_panel}_manifest.json via tools/eval_v9_diag.py
    t_eval = time.perf_counter()
    d1_manifest = build_d1_manifest(cp_root, verify_hashes=True)
    d1_manifest["dataset_build_id"] = build_id
    d1_manifest["path_root_alias"] = "cp_root"
    d1_sha = write_json(eval_dir / "d1_manifest.json", d1_manifest)

    d3_manifest = build_d3_manifest(cp_root, verify_hashes=True)
    d3_manifest["dataset_build_id"] = build_id
    d3_manifest["path_root_alias"] = "cp_root"
    d3_sha = write_json(eval_dir / "d3_manifest.json", d3_manifest)

    panel36_manifest = build_36_panel_manifest(cp_root, verify_hashes=True)
    panel36_manifest["dataset_build_id"] = build_id
    panel36_manifest["path_root_alias"] = "cp_root"
    panel36_sha = write_json(eval_dir / "eval_36_panel_manifest.json", panel36_manifest)
    print(
        f"[A5 eval] locked D1({d1_manifest['counts']['n_chars']}c/{d1_manifest['counts']['n_author_pairs']}p/"
        f"{d1_manifest['counts']['n_swaps']}s/{d1_manifest['counts']['n_main_generations']}g), "
        f"D3({d3_manifest['counts']['total']}={d3_manifest['counts']['bf_seen_47']}+{d3_manifest['counts']['jt_only_new_8']}), "
        f"Panel36({panel36_manifest['counts']['n_route_e']}+{panel36_manifest['counts']['n_complexity']}) "
        f"({time.perf_counter() - t_eval:.2f}s)",
        flush=True,
    )

    # 4) Emit all 19 core experiment recipes
    recipes = _build_all_recipes(dataset_version=version, build_id=build_id)
    recipe_sha: Dict[str, str] = {}
    for rid, rec_obj in recipes.items():
        rel = f"recipes/{rid}.json"
        recipe_sha[rel] = write_json(recipes_dir / f"{rid}.json", rec_obj)
    recipes_index = {
        "schema": "fontify-v9-recipes-index-v1",
        "dataset_version": version,
        "dataset_build_id": build_id,
        "seed": 0,
        "snapshot_epochs": list(MILESTONE_SNAPSHOT_EPOCHS),
        "save_state_epochs": list(FULL_STATE_EPOCHS),
        "count": len(recipes),
        "recipe_ids": list(CORE_RECIPE_ORDER),
        "recipes_sha256": recipe_sha,
    }
    recipe_sha["recipes/index.json"] = write_json(recipes_dir / "index.json", recipes_index)
    print(f"[A6 recipes] generated {len(recipes)} recipes + recipes/index.json", flush=True)

    # 5) Update dataset.json metadata with A5-A6 artifacts & verify portability
    dataset_meta.setdefault("eval_artifacts_sha256", {}).update(
        {
            "eval/d1_manifest.json": d1_sha,
            "eval/d3_manifest.json": d3_sha,
            "eval/eval_36_panel_manifest.json": panel36_sha,
        }
    )
    dataset_meta["index_artifacts_sha256"] = index_sha
    dataset_meta["recipes_artifacts_sha256"] = recipe_sha
    dataset_meta["eval_counts"]["d1_eval"] = d1_manifest["counts"]
    dataset_meta["eval_counts"]["d3_eval"] = d3_manifest["counts"]
    dataset_meta["eval_counts"]["panel_36"] = panel36_manifest["counts"]
    dataset_meta["a5_a6_meta"] = {
        "built_at_cst": now_cst_str(),
        "seed": int(args.seed),
        "cp_cross_author_counts": cp_cross["counts"],
        "font_index_counts": font_idx["counts"],
        "bcss_unit_counts": bcss_idx["counts"],
        "mmh_unit_counts": mmh_idx["counts"],
        "recipe_count": len(recipes),
        "recipe_ids": list(CORE_RECIPE_ORDER),
    }
    write_json(dataset_json_path, dataset_meta)

    assert_package_portable(pkg_dir)
    print(
        f"[build_v9_pairs] PASS ({time.perf_counter() - t0:.2f}s) | portability=ZERO_ABS_PATHS",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
