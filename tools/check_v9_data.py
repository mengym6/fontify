#!/usr/bin/env python3
"""A7 full 8-item release gatekeeper & visual inspection generator for Fontify v9 dataset packages."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import sys
import tempfile
import time
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data.dual_dataset import MEAN, STD
from data.v7_dataset import V7TrainDataset, _affine_mask_2d
from data.v7_sampler import epoch_draw_count, is_mode_eligible
from data.v9_dataset import (
    V9Dataset,
    load_rgb_white_bg_pad_bicubic,
    resolve_v9_path,
)
from data.v9_sampler import SOURCES, V9Draw, V9MultiSourceSampler, build_cross_author_combos
from stroke_extraction import V3_TEACHER_SHA256, weight_files
from stroke_extraction.regions import FrozenStrokeRegions
from tools.dual_view_protocol import cache_hash, hash_files
from tools.v9_data.a3_bcss import CHANNEL_COLORS_RGB, DISCARDED_IDS as BCSS_DISCARDED_IDS
from tools.v9_data.common import now_cst_str, read_json, read_jsonl, sha256_file, write_json
from util.dual_targets import load_cached_targets, pool_weights
from util.masking_generator import MaskingGenerator
from util.runb_data import DATA_PROFILES, fixed_counts, validation_files
from util.v9_paths import assert_package_portable, load_roots_from_config

FULL40_CYCLE = ("BF", "FULL", "JT", "BF", "FULL", "BF", "FULL", "JT", "BF", "FULL")
MILESTONE_SNAPSHOT_EPOCHS = [11, 15, 25, 29, 34, 49, 79]
FULL_STATE_EPOCHS = [29, 49]
CORE_RECIPES = (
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
SIM_RECIPES = ("B0", "B1", "B2", "B2c", "R1", "M0", "M1")

STROKE_PALETTE = [
    (220, 50, 47),
    (38, 139, 210),
    (42, 161, 152),
    (203, 75, 22),
    (108, 113, 196),
    (133, 153, 0),
    (211, 54, 130),
    (181, 137, 0),
    (0, 150, 136),
    (121, 85, 72),
    (63, 81, 181),
    (233, 30, 99),
]


def _load_font(size: int = 16) -> ImageFont.ImageFont:
    candidates = [
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/STHeiti Medium.ttc",
        "/System/Library/Fonts/Hiragino Sans GB.ttc",
        "/Library/Fonts/Arial Unicode.ttf",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    ]
    for p in candidates:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def _denorm_u8(tensor_chw: torch.Tensor) -> np.ndarray:
    arr = tensor_chw.detach().cpu().float().numpy()
    mean = np.asarray(MEAN, dtype=np.float32)[:, None, None]
    std = np.asarray(STD, dtype=np.float32)[:, None, None]
    rgb = arr * std + mean
    return np.clip(np.rint(rgb * 255.0), 0, 255).astype(np.uint8).transpose(1, 2, 0)


def _denorm_float01(tensor_chw: torch.Tensor) -> np.ndarray:
    arr = tensor_chw.detach().cpu().float().numpy()
    mean = np.asarray(MEAN, dtype=np.float32)[:, None, None]
    std = np.asarray(STD, dtype=np.float32)[:, None, None]
    return (arr * std + mean).transpose(1, 2, 0)


def _sha256_array(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def _upsample_patch_mask(mask_2d: np.ndarray, patch_size: int = 16) -> np.ndarray:
    return np.repeat(np.repeat(mask_2d.astype(bool), patch_size, axis=0), patch_size, axis=1)


def _rgb_gray_u8(rgb_u8: np.ndarray) -> np.ndarray:
    return np.clip(
        np.rint(0.299 * rgb_u8[..., 0] + 0.587 * rgb_u8[..., 1] + 0.114 * rgb_u8[..., 2]),
        0,
        255,
    ).astype(np.uint8)


def _render_patch_mask_panel(gt_rgb: np.ndarray, lower_mask_2d: np.ndarray, patch_size: int = 16) -> np.ndarray:
    """Visualize 28x28 patch mask overlaid in crimson on faint lower GT with subtle 16px grid."""
    h, w, _ = gt_rgb.shape
    mask_px = _upsample_patch_mask(lower_mask_2d, patch_size)
    base = (0.35 * gt_rgb.astype(np.float32) + 0.65 * 255.0)
    out = base.copy()
    red = np.array([225.0, 52.0, 52.0], dtype=np.float32)
    out[mask_px] = 0.45 * gt_rgb[mask_px].astype(np.float32) + 0.55 * red
    # Subtle 16px patch grid lines
    for g in range(patch_size, h, patch_size):
        out[g, :, :] = 0.85 * out[g, :, :] + 0.15 * 120.0
        out[:, g, :] = 0.85 * out[:, g, :] + 0.15 * 120.0
    return np.clip(out, 0, 255).astype(np.uint8)


def _render_visible_canvas(gt_rgb: np.ndarray, lower_mask_2d: np.ndarray, patch_size: int = 16) -> np.ndarray:
    """Render exact lower target pixels visible to the model (masked patches filled with neutral gray)."""
    mask_px = _upsample_patch_mask(lower_mask_2d, patch_size)
    out = gt_rgb.copy()
    out[mask_px] = np.array([202, 206, 214], dtype=np.uint8)
    # Subtle grid on masked patches so full-mask canvas is clearly distinguished from blank white
    h, w, _ = gt_rgb.shape
    for g in range(patch_size, h, patch_size):
        row_m = mask_px[g, :]
        col_m = mask_px[:, g]
        out[g, row_m] = np.array([182, 188, 198], dtype=np.uint8)
        out[col_m, g] = np.array([182, 188, 198], dtype=np.uint8)
    return out


def _render_annotation_overlay(
    item: Mapping[str, Any],
    draw: V9Draw,
    v9_ds: V9Dataset,
    cp_root: Path,
    roots: Mapping[str, Path],
    *,
    cp_affine: Tuple[List[int], float] | None = None,
) -> np.ndarray:
    """Render informative source-specific annotation overlay on the 448x448 lower GT."""
    gt_rgb = _denorm_u8(item["target"][:, 448:, :])
    lower_mask_2d = item["mask"][28:, :].cpu().numpy().astype(bool)
    mask_px = _upsample_patch_mask(lower_mask_2d, 16)
    out = gt_rgb.astype(np.float32).copy()

    if draw.source == "cp":
        rec = v9_ds.cp_dataset.pairs[int(draw.index)]
        mode = draw.mode
        if mode == "BF" or (mode == "FULL" and rec.get("has_bf")):
            sem_rel = rec.get("bf_semantic_mask_path") or rec.get("semantic_mask_path")
            if sem_rel and (cp_root / sem_rel).is_file():
                sem = np.load(cp_root / sem_rel)
                if sem.ndim == 2:
                    uniq = [int(v) for v in np.unique(sem) if v > 0]
                    layers = [(sem == val).astype(np.uint8) for val in uniq]
                else:
                    layers = [(sem[k] > 0).astype(np.uint8) for k in range(sem.shape[0])]
                for ci, lay in enumerate(layers):
                    if lay.shape != (448, 448):
                        lay = np.asarray(
                            Image.fromarray(lay * 255, mode="L").resize((448, 448), Image.Resampling.NEAREST)
                        ) > 0
                    else:
                        lay = lay > 0
                    if cp_affine is not None:
                        tr, sc = cp_affine
                        lay = _affine_mask_2d(lay.astype(np.uint8) * 255, tr, sc) > 0
                    if not lay.any():
                        continue
                    col = np.array(STROKE_PALETTE[ci % len(STROKE_PALETTE)], dtype=np.float32)
                    out[lay] = 0.42 * out[lay] + 0.58 * col
                return np.clip(out, 0, 255).astype(np.uint8)
        if mode == "JT" or (mode == "FULL" and rec.get("has_jt")):
            cache_dir = cp_root / "dual_targets_complete"
            try:
                cached = load_cached_targets(
                    cache_dir,
                    rec,
                    verify=False,
                    index=v9_ds.cp_dataset._cache_index,
                    metadata=v9_ds.cp_dataset._cache_metadata,
                )
                regions = cached["regions"].astype(bool)
                for ci in range(regions.shape[0]):
                    m = regions[ci]
                    if not m.any():
                        continue
                    col = np.array(STROKE_PALETTE[ci % len(STROKE_PALETTE)], dtype=np.float32)
                    out[m] = 0.45 * out[m] + 0.55 * col
                return np.clip(out, 0, 255).astype(np.uint8)
            except Exception:
                pass
        # Fallback: highlight foreground ink
        ink = _rgb_gray_u8(gt_rgb) < 128
        out[ink] = 0.35 * out[ink] + 0.65 * np.array([38.0, 139.0, 210.0], dtype=np.float32)
        return np.clip(out, 0, 255).astype(np.uint8)

    if draw.source == "font":
        ink = _rgb_gray_u8(gt_rgb) < 128
        out[ink & ~mask_px] = 0.35 * out[ink & ~mask_px] + 0.65 * np.array([38.0, 139.0, 210.0])
        out[ink & mask_px] = 0.35 * out[ink & mask_px] + 0.65 * np.array([220.0, 50.0, 47.0])
        return np.clip(out, 0, 255).astype(np.uint8)

    if draw.source == "bcss":
        rec = v9_ds.bcss_records[int(draw.index)]
        npz_path = resolve_v9_path(rec["mask_ref"], roots, default_alias="pkg_root")
        with np.load(npz_path, allow_pickle=False) as data:
            channels = data["channels"]
            for ch_idx in range(min(6, channels.shape[0])):
                m = channels[ch_idx] > 0
                if not m.any():
                    continue
                col = np.array(CHANNEL_COLORS_RGB[ch_idx + 1], dtype=np.float32)
                out[m] = 0.42 * out[m] + 0.58 * col
        return np.clip(out, 0, 255).astype(np.uint8)

    if draw.source == "mmh":
        rec = v9_ds.mmh_records[int(draw.index)]
        npz_path = resolve_v9_path(rec["mask_ref"], roots, default_alias="pkg_root")
        with np.load(npz_path, allow_pickle=False) as data:
            strokes = data["strokes"]
            for si in range(strokes.shape[0]):
                m = strokes[si] > 0
                if not m.any():
                    continue
                col = np.array(STROKE_PALETTE[si % len(STROKE_PALETTE)], dtype=np.float32)
                out[m] = 0.38 * out[m] + 0.62 * col
        return np.clip(out, 0, 255).astype(np.uint8)

    return gt_rgb


def _save_7col_sheet(
    path: Path,
    title: str,
    rows: Sequence[Tuple[str, Sequence[np.ndarray]]],
    *,
    cell: int = 216,
    label_w: int = 230,
) -> None:
    col_titles = [
        "上排源字",
        "上排真迹",
        "下排源字",
        "标注叠图",
        "补丁遮盖",
        "模型实际可见画布",
        "下排GT",
    ]
    pad = 8
    step = cell + pad
    banner_h = 44
    header_h = 32
    width = label_w + len(col_titles) * step + pad
    height = banner_h + header_h + len(rows) * step + pad
    canvas = Image.new("RGB", (width, height), (248, 249, 251))
    draw = ImageDraw.Draw(canvas)
    f_title = _load_font(20)
    f_head = _load_font(16)
    f_lbl = _load_font(13)

    draw.rectangle([0, 0, width, banner_h], fill=(30, 41, 59))
    draw.text((14, 10), title, fill=(255, 255, 255), font=f_title)

    draw.rectangle([0, banner_h, width, banner_h + header_h], fill=(226, 232, 240))
    draw.text((12, banner_h + 6), "样本与模式信息", fill=(15, 23, 42), font=f_head)
    for c_idx, ct in enumerate(col_titles):
        x = label_w + c_idx * step
        draw.text((x + 6, banner_h + 6), ct, fill=(15, 23, 42), font=f_head)

    for r_idx, (label_text, imgs) in enumerate(rows):
        y = banner_h + header_h + r_idx * step + 4
        bg_row = (255, 255, 255) if r_idx % 2 == 0 else (241, 245, 249)
        draw.rectangle([0, y - 4, width, y + cell + 4], fill=bg_row)
        draw.multiline_text((10, y + 10), label_text, fill=(15, 23, 42), font=f_lbl, spacing=4)
        for c_idx, arr in enumerate(imgs):
            x = label_w + c_idx * step
            im = Image.fromarray(arr, mode="RGB")
            if im.size != (cell, cell):
                im = im.resize((cell, cell), Image.Resampling.BICUBIC)
            canvas.paste(im, (x, y))
            draw.rectangle([x, y, x + cell - 1, y + cell - 1], outline=(148, 163, 184), width=1)

    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


# ---------------------------------------------------------------------------
# Check 1: Count closure & CP fingerprints
# ---------------------------------------------------------------------------

def check_1_count_closure(
    pkg_dir: Path,
    roots: Mapping[str, Path],
    audit_dir: Path,
    dataset_meta: Mapping[str, Any],
    train_rows: Sequence[Mapping[str, Any]],
    cp_rows: Sequence[Mapping[str, Any]],
    bcss_rows: Sequence[Mapping[str, Any]],
    mmh_rows: Sequence[Mapping[str, Any]],
    font_stats: Mapping[str, Any],
) -> Dict[str, Any]:
    violations: List[str] = []
    details: Dict[str, Any] = {}

    # 1a) Portability check (zero hardcoded machine abs paths)
    try:
        assert_package_portable(pkg_dir)
        details["portability_zero_abs_paths"] = True
    except Exception as exc:
        details["portability_zero_abs_paths"] = False
        violations.append(f"portability: {exc}")

    # 1b) CP raw manifest fingerprints vs util/runb_data.py
    cp_root = roots["cp_root"]
    profile = DATA_PROFILES["no_leak_116"]
    train_sha = sha256_file(cp_root / "train_json_dual_complete/train_dual.json")
    val_sha = hash_files(validation_files(cp_root))
    fixed_path = cp_root / "val_pairs_fixed_clean.json"
    fixed_sha = sha256_file(fixed_path)
    c_sha = cache_hash(cp_root / "dual_targets_complete")
    fc = fixed_counts(fixed_path)
    details["cp_fingerprints"] = {
        "train_sha256": train_sha,
        "val_sha256": val_sha,
        "fixed_sha256": fixed_sha,
        "cache_sha256": c_sha,
        "fixed_counts": list(fc),
    }
    if train_sha != profile["train_sha256"]:
        violations.append(f"cp:train_sha256 drift ({train_sha})")
    if val_sha != profile["val_sha256"]:
        violations.append(f"cp:val_sha256 drift ({val_sha})")
    if fc != profile["fixed_counts"]:
        violations.append(f"cp:fixed_counts drift ({fc})")
    if c_sha != profile["cache_sha256"]:
        violations.append(f"cp:cache_sha256 drift ({c_sha})")

    raw_m = dataset_meta.get("raw_manifests_sha256", {})
    for k, expected in (
        ("train_dual_sha256", train_sha),
        ("val_clean_bundle_sha256", val_sha),
        ("val_pairs_fixed_sha256", fixed_sha),
        ("dual_targets_cache_sha256", c_sha),
    ):
        if raw_m.get(k) != expected:
            violations.append(f"dataset.json:raw_manifests_sha256.{k} mismatch")

    # 1c) build_summary.json cross-check (if present)
    bs_path = audit_dir / "build_summary.json"
    if bs_path.is_file():
        bs = read_json(bs_path)
        details["build_summary_checked"] = True
        if bs.get("build_id") != dataset_meta.get("build_id"):
            violations.append("build_summary.json:build_id mismatch")
        for sname in SOURCES:
            if bs.get("sources", {}).get(sname) != dataset_meta.get("sources", {}).get(sname, {}).get("counts"):
                violations.append(f"build_summary.json:sources.{sname} counts mismatch")
    else:
        details["build_summary_checked"] = False

    # 1d) Verify records/*.jsonl SHA-256 & counts
    for sname in SOURCES:
        rel = f"records/{sname}.jsonl"
        expected_sha = dataset_meta.get("sources", {}).get(sname, {}).get("artifacts_sha256", {}).get(rel)
        actual_sha = sha256_file(pkg_dir / rel)
        if expected_sha and actual_sha != expected_sha:
            violations.append(f"{rel}:sha256 drift ({actual_sha} != {expected_sha})")

    # CP counts
    cp_pools = Counter(r["pool_type"] for r in cp_rows)
    if len(cp_rows) != 1040 or cp_pools != Counter({"dual": 570, "bf_only": 276, "jt_only": 194}):
        violations.append(f"cp.jsonl counts drift: len={len(cp_rows)}, pools={dict(cp_pools)}")
    if [r["record_id"] for r in cp_rows] != [r["record_id"] for r in train_rows]:
        violations.append("cp.jsonl record_id order disagrees with train_dual.json")

    # FONT counts
    f_counts = dataset_meta["sources"]["font"]["counts"]
    if font_stats["total_rows"] != 713065 or font_stats["unique_fonts"] != 816 or font_stats["unique_chars"] != 945:
        violations.append(f"font.jsonl counts drift: {font_stats}")
    if f_counts["raw_total"] != f_counts["excluded_total"] + f_counts["quarantined_total"] + f_counts["target_eligible_total"]:
        violations.append("font arithmetic closure mismatch")

    # BCSS counts + discarded 5 IDs absent
    b_counts = dataset_meta["sources"]["bcss"]["counts"]
    if len(bcss_rows) != 936 or len({r["character"] for r in bcss_rows}) != 24:
        violations.append(f"bcss.jsonl counts drift: len={len(bcss_rows)}")
    if b_counts["raw_total"] != b_counts["excluded_total"] + b_counts["quarantined_total"] + b_counts["target_eligible_total"]:
        violations.append("bcss arithmetic closure mismatch")
    bcss_ids_present = {r.get("provenance", {}).get("bcss_id", r["record_id"].split(":")[-1]) for r in bcss_rows}
    leaked_discarded = sorted(set(BCSS_DISCARDED_IDS) & bcss_ids_present)
    if leaked_discarded:
        violations.append(f"bcss discarded IDs re-entered: {leaked_discarded}")

    # MMH counts
    m_counts = dataset_meta["sources"]["mmh"]["counts"]
    mmh_targets = [r for r in mmh_rows if r.get("target_eligible")]
    mmh_ref_only = [r for r in mmh_rows if not r.get("target_eligible") and r.get("ref_eligible")]
    mmh_strata = Counter(r.get("provenance", {}).get("stratum") for r in mmh_targets)
    if (
        len(mmh_rows) != 2055
        or len(mmh_targets) != 2048
        or len(mmh_ref_only) != 7
        or dict(mmh_strata) != {"1-5": 192, "6-10": 640, "11-15": 768, "16+": 448}
    ):
        violations.append(f"mmh.jsonl counts drift: total={len(mmh_rows)}, tgt={len(mmh_targets)}, strata={dict(mmh_strata)}")
    if m_counts["raw_total"] != m_counts["excluded_total"] + m_counts["complementary_candidates_total"]:
        violations.append("mmh raw arithmetic closure mismatch")
    if (
        m_counts["complementary_candidates_total"]
        != m_counts["target_eligible_total"] + m_counts["ref_only_total"] + m_counts["unselected_complementary_total"]
    ):
        violations.append("mmh complementary arithmetic closure mismatch")

    # 1e) index/*.json verification
    expected_indices = (
        "index/cp_mode_pools.json",
        "index/cp_cross_author_pairs.json",
        "index/font_to_chars.json",
        "index/bcss_mask_units.json",
        "index/mmh_stroke_units.json",
    )
    recorded_idx_sha = dataset_meta.get("index_artifacts_sha256", {})
    for rel in expected_indices:
        fp = pkg_dir / rel
        if not fp.is_file():
            violations.append(f"missing index file: {rel}")
            continue
        if rel in recorded_idx_sha and sha256_file(fp) != recorded_idx_sha[rel]:
            violations.append(f"{rel}:sha256 drift")

    if (pkg_dir / "index/cp_mode_pools.json").is_file():
        cp_pool_idx = read_json(pkg_dir / "index/cp_mode_pools.json")
        c = cp_pool_idx["counts"]
        if (c["BF"], c["JT"], c["FULL_B0"], c["FULL_B1"]) != (846, 764, 846, 1040):
            violations.append(f"cp_mode_pools.json counts drift: {c}")

    if (pkg_dir / "index/cp_cross_author_pairs.json").is_file():
        cp_cross = read_json(pkg_dir / "index/cp_cross_author_pairs.json")
        live_b1 = build_cross_author_combos(train_rows, allow_jt_only_full=True)["unordered_count"]
        live_b0 = build_cross_author_combos(train_rows, allow_jt_only_full=False)["unordered_count"]
        if (
            cp_cross["counts"]["b1_same_pool"] != 1015
            or cp_cross["counts"]["b0_same_pool"] != 740
            or live_b1 != 1015
            or live_b0 != 740
        ):
            violations.append(f"cp_cross_author_pairs.json counts drift: {cp_cross['counts']}, live={live_b1}/{live_b0}")

    if (pkg_dir / "index/font_to_chars.json").is_file():
        f_idx = read_json(pkg_dir / "index/font_to_chars.json")
        if (
            f_idx["counts"]["total_fonts"] != 816
            or f_idx["counts"]["total_records"] != 713065
            or f_idx["counts"]["min_chars_per_font"] < 2
        ):
            violations.append(f"font_to_chars.json counts drift: {f_idx['counts']}")

    if (pkg_dir / "index/bcss_mask_units.json").is_file():
        b_idx = read_json(pkg_dir / "index/bcss_mask_units.json")
        if b_idx["counts"]["total_records"] != 936:
            violations.append(f"bcss_mask_units.json counts drift: {b_idx['counts']}")

    if (pkg_dir / "index/mmh_stroke_units.json").is_file():
        m_idx = read_json(pkg_dir / "index/mmh_stroke_units.json")
        if (
            m_idx["counts"]["target_eligible"] != 2048
            or m_idx["counts"]["ref_pool"] != 2055
            or m_idx["counts"]["ref_only"] != 7
        ):
            violations.append(f"mmh_stroke_units.json counts drift: {m_idx['counts']}")

    # 1f) eval/* verification
    d1_m = read_json(pkg_dir / "eval/d1_manifest.json")
    d3_m = read_json(pkg_dir / "eval/d3_manifest.json")
    p36_m = read_json(pkg_dir / "eval/eval_36_panel_manifest.json")
    val116 = read_jsonl(pkg_dir / "eval/val116.jsonl")
    if d1_m["counts"] != {"n_chars": 8, "n_author_pairs": 10, "n_swaps": 111, "n_main_generations": 222}:
        violations.append(f"d1_manifest.json counts drift: {d1_m['counts']}")
    if d3_m["counts"] != {"total": 55, "bf_seen_47": 47, "jt_only_new_8": 8}:
        violations.append(f"d3_manifest.json counts drift: {d3_m['counts']}")
    if (p36_m["counts"]["n_route_e"], p36_m["counts"]["n_complexity"], p36_m["counts"]["n_total"]) != (18, 18, 36):
        violations.append(f"eval_36_panel_manifest.json counts drift: {p36_m['counts']}")
    if len(val116) != 116:
        violations.append(f"val116.jsonl count drift: {len(val116)}")

    # 1g) recipes/* verification
    build_id = dataset_meta["build_id"]
    for rid in CORE_RECIPES:
        rp = pkg_dir / "recipes" / f"{rid}.json"
        if not rp.is_file():
            violations.append(f"missing recipe: recipes/{rid}.json")
            continue
        robj = read_json(rp)
        if robj.get("dataset_build_id") != build_id:
            violations.append(f"recipe:{rid} dataset_build_id mismatch")
        if robj.get("checkpoints", {}).get("snapshot_epochs") != MILESTONE_SNAPSHOT_EPOCHS:
            violations.append(f"recipe:{rid} snapshot_epochs mismatch")
        if robj.get("checkpoints", {}).get("save_state_epochs") != FULL_STATE_EPOCHS:
            violations.append(f"recipe:{rid} save_state_epochs mismatch")
        if robj.get("seed") != 0:
            violations.append(f"recipe:{rid} seed != 0")

    details["counts_verified"] = {
        "cp": len(cp_rows),
        "font": font_stats["total_rows"],
        "font_styles": font_stats["unique_fonts"],
        "bcss": len(bcss_rows),
        "mmh_total": len(mmh_rows),
        "mmh_targets": len(mmh_targets),
        "mmh_ref_only": len(mmh_ref_only),
        "recipes": len(CORE_RECIPES),
    }
    return {"passed": len(violations) == 0, "violations": violations, "details": details}


# ---------------------------------------------------------------------------
# Check 2: Data isolation
# ---------------------------------------------------------------------------

def check_2_data_isolation(
    pkg_dir: Path,
    roots: Mapping[str, Path],
    train_rows: Sequence[Mapping[str, Any]],
    cp_rows: Sequence[Mapping[str, Any]],
    bcss_rows: Sequence[Mapping[str, Any]],
    mmh_rows: Sequence[Mapping[str, Any]],
    font_stats: Mapping[str, Any],
) -> Dict[str, Any]:
    violations: List[str] = []
    cp_root = roots["cp_root"]

    val116 = read_jsonl(pkg_dir / "eval/val116.jsonl")
    blocked_chars = set((pkg_dir / "eval/blocked_chars.txt").read_text(encoding="utf-8").splitlines())
    blocked_scans = set((pkg_dir / "eval/blocked_scans.txt").read_text(encoding="utf-8").splitlines())
    d2_blocked_chars = set(
        (pkg_dir / "eval/d2_blocked_content_chars.txt").read_text(encoding="utf-8").splitlines()
    )

    if len(blocked_chars) != 107 or len(blocked_scans) != 116 or len(d2_blocked_chars) != 28:
        violations.append(
            f"blocked list size mismatch: chars={len(blocked_chars)}, scans={len(blocked_scans)}, d2={len(d2_blocked_chars)}"
        )

    # 2a) CP train vs val116 original scan SHA-256 (recomputed directly from disk)
    cp_train_raw_hashes = {sha256_file(cp_root / r["original_path"]): r["record_id"] for r in train_rows}
    cp_val_raw_hashes: Dict[str, str] = {}
    for v in val116:
        rel = v["target_original_path"].split(":", 1)[1]
        cp_val_raw_hashes[sha256_file(cp_root / rel)] = f"val116:{v['index']}"
    scan_overlap = set(cp_train_raw_hashes) & set(cp_val_raw_hashes)
    if scan_overlap:
        for h in sorted(scan_overlap)[:10]:
            violations.append(f"CP scan leak: {cp_train_raw_hashes[h]} == {cp_val_raw_hashes[h]}")
    if set(cp_val_raw_hashes) != blocked_scans:
        violations.append("eval/blocked_scans.txt disagrees with live val116 original scan SHA-256")

    # 2b) CP train vs val116 (author, char)
    train_ac = {(r["calligrapher"], r["character"]): r["record_id"] for r in train_rows}
    val_ac = {(v["calligrapher"], v["character"]) for v in val116}
    ac_overlap = set(train_ac) & val_ac
    if ac_overlap:
        for k in sorted(ac_overlap)[:10]:
            violations.append(f"CP (author,char) leak: {k} ({train_ac[k]})")

    # 2c) External sources (target + ref) vs 107 blocked validation chars
    font_val_overlap = sorted(font_stats["chars_set"] & blocked_chars)
    if font_val_overlap:
        violations.append(f"FONT overlaps val107 chars: {font_val_overlap[:10]}")

    bcss_val_overlap = [r["record_id"] for r in bcss_rows if r["character"] in blocked_chars]
    if bcss_val_overlap:
        violations.append(f"BCSS overlaps val107 chars: {bcss_val_overlap[:10]}")

    mmh_val_overlap = [r["record_id"] for r in mmh_rows if r["character"] in blocked_chars]
    if mmh_val_overlap:
        violations.append(f"MMH overlaps val107 chars: {mmh_val_overlap[:10]}")

    # 2d) D2 target images entering FONT training replay == 0
    d2_target_paths: set[str] = set()
    d2_unseen_style_folders: set[str] = set()
    d2_counts: Dict[str, int] = {}
    for fname in ("d2_unseen_content_256.jsonl", "d2_unseen_content_in_cp.jsonl", "d2_unseen_style_256.jsonl"):
        rows_d2 = read_jsonl(pkg_dir / "eval" / fname)
        d2_counts[fname] = len(rows_d2)
        for r in rows_d2:
            d2_target_paths.add(r["target_path"])
            if fname == "d2_unseen_style_256.jsonl":
                d2_unseen_style_folders.add(r["font_folder"])

    d2_path_overlap = sorted(font_stats["target_paths_set"] & d2_target_paths)
    if d2_path_overlap:
        violations.append(f"D2 target_path leaked into FONT train: {d2_path_overlap[:10]}")
    if font_stats["non_train_split_ids"]:
        violations.append(f"Non-train split path in FONT train: {font_stats['non_train_split_ids'][:10]}")
    us_folder_overlap = sorted(font_stats["font_folders_set"] & d2_unseen_style_folders)
    if us_folder_overlap:
        violations.append(f"D2 unseen_style font folder leaked into FONT train: {us_folder_overlap[:10]}")

    # 2e) MMH (all 2055 target + ref) vs D2 28 blocked content chars == 0 (plus complementary check)
    mmh_d2_overlap = [r["record_id"] for r in mmh_rows if r["character"] in d2_blocked_chars]
    if mmh_d2_overlap:
        violations.append(f"MMH overlaps D2 28 blocked content chars: {mmh_d2_overlap[:10]}")

    cp_chars = {r["character"] for r in cp_rows}
    bcss_chars = {r["character"] for r in bcss_rows}
    mmh_chars = {r["character"] for r in mmh_rows}
    mmh_comp_leaks = {
        "vs_cp": len(mmh_chars & cp_chars),
        "vs_font": len(mmh_chars & font_stats["chars_set"]),
        "vs_bcss": len(mmh_chars & bcss_chars),
    }
    if any(v > 0 for v in mmh_comp_leaks.values()):
        violations.append(f"MMH complementary pool overlaps other train pools: {mmh_comp_leaks}")

    return {
        "passed": len(violations) == 0,
        "violations": violations,
        "details": {
            "cp_train_vs_val116_scan_overlap": len(scan_overlap),
            "cp_train_vs_val116_author_char_overlap": len(ac_overlap),
            "font_vs_val107_overlap": len(font_val_overlap),
            "bcss_vs_val107_overlap": len(bcss_val_overlap),
            "mmh_vs_val107_overlap": len(mmh_val_overlap),
            "d2_targets_in_font_train": len(d2_path_overlap),
            "d2_unseen_style_folders_in_font_train": len(us_folder_overlap),
            "mmh_vs_d2_28_overlap": len(mmh_d2_overlap),
            "mmh_complementary_overlaps": mmh_comp_leaks,
            "d2_manifest_counts": d2_counts,
        },
    }


# ---------------------------------------------------------------------------
# Check 3: Full readability (100% file existence + decodes + ref eligibility)
# ---------------------------------------------------------------------------

def check_3_full_readability(
    pkg_dir: Path,
    roots: Mapping[str, Path],
    cp_rows: Sequence[Mapping[str, Any]],
    bcss_rows: Sequence[Mapping[str, Any]],
    mmh_rows: Sequence[Mapping[str, Any]],
    font_stats: Mapping[str, Any],
) -> Dict[str, Any]:
    violations: List[str] = []
    cp_root = roots["cp_root"]
    src_root = roots["src_root"]
    font_root = roots["font_root"]

    # 3a) Global unique record_id check across all 4 sources
    all_ids: List[str] = []
    all_ids.extend(r["record_id"] for r in cp_rows)
    all_ids.extend(r["record_id"] for r in bcss_rows)
    all_ids.extend(r["record_id"] for r in mmh_rows)
    non_font_set = set(all_ids)
    if len(non_font_set) != len(all_ids):
        violations.append("Duplicate record_id across cp/bcss/mmh")
    cross_dup = non_font_set & font_stats["record_ids_set"]
    if cross_dup:
        violations.append(f"Cross-source duplicate record_ids: {sorted(cross_dup)[:10]}")
    if font_stats["duplicate_ids"]:
        violations.append(f"Duplicate FONT record_ids: {font_stats['duplicate_ids'][:10]}")

    # 3b) CP (all 1,040): full file existence + target 448x448 decode + mask existence
    cp_missing = []
    cp_bad_img = []
    for r in cp_rows:
        rid = r["record_id"]
        src_p = resolve_v9_path(r["src_path"], roots)
        tgt_p = resolve_v9_path(r["target_path"], roots)
        orig_p = resolve_v9_path(r["provenance"]["original_path"], roots)
        if not src_p.is_file() or not tgt_p.is_file() or not orig_p.is_file():
            cp_missing.append(rid)
            continue
        with Image.open(tgt_p) as im:
            if im.size != (448, 448):
                cp_bad_img.append(f"{rid}:size={im.size}")
        mref = r["mask_ref"]
        if r["has_bf"]:
            bf_p = resolve_v9_path(mref["bf_semantic_mask_path"], roots)
            if not bf_p.is_file():
                cp_missing.append(f"{rid}:bf_mask")
        if r["has_jt"]:
            jt_p = resolve_v9_path(mref["jt_cache_path"], roots)
            if not jt_p.is_file():
                cp_missing.append(f"{rid}:jt_cache")
        if not r.get("allowed_tasks"):
            violations.append(f"CP record has no allowed_tasks: {rid}")
    if cp_missing:
        violations.append(f"CP missing files ({len(cp_missing)}): {cp_missing[:10]}")
    if cp_bad_img:
        violations.append(f"CP bad target images ({len(cp_bad_img)}): {cp_bad_img[:10]}")

    # 3c) BCSS (all 936): full image + npz verification + empty-ref metadata
    bcss_missing = []
    bcss_bad = []
    for r in bcss_rows:
        rid = r["record_id"]
        if r.get("style_id") is not None or r.get("ref_eligible") is not False or not r.get("target_eligible"):
            bcss_bad.append(f"{rid}:ref_contract")
        if not r.get("allowed_tasks"):
            bcss_bad.append(f"{rid}:no_tasks")
        src_p = resolve_v9_path(r["src_path"], roots)
        tgt_p = resolve_v9_path(r["target_path"], roots)
        npz_p = resolve_v9_path(r["mask_ref"]["npz_path"], roots)
        if not src_p.is_file() or not tgt_p.is_file() or not npz_p.is_file():
            bcss_missing.append(rid)
            continue
        with Image.open(tgt_p) as im:
            arr = np.asarray(im.convert("L"))
            if im.size != (448, 448) or not (arr < 128).any():
                bcss_bad.append(f"{rid}:img")
        with np.load(npz_p, allow_pickle=False) as d:
            inst = d["instances"]
            flags = [bool(x) for x in d["instance_is_stroke"].tolist()]
            if inst.shape[1:] != (448, 448) or inst.shape[0] == 0:
                bcss_bad.append(f"{rid}:npz_shape")
            if "STROKE" in r["allowed_tasks"] and not any(flags):
                bcss_bad.append(f"{rid}:no_stroke_unit")
            if "REGION" in r["allowed_tasks"] and all(flags):
                bcss_bad.append(f"{rid}:no_region_unit")
    if bcss_missing:
        violations.append(f"BCSS missing files ({len(bcss_missing)}): {bcss_missing[:10]}")
    if bcss_bad:
        violations.append(f"BCSS invalid records ({len(bcss_bad)}): {bcss_bad[:10]}")

    # 3d) MMH (all 2,055): full image + npz stroke verification
    mmh_missing = []
    mmh_bad = []
    for r in mmh_rows:
        rid = r["record_id"]
        src_p = resolve_v9_path(r["src_path"], roots)
        tgt_p = resolve_v9_path(r["target_path"], roots)
        npz_p = resolve_v9_path(r["mask_ref"]["npz_path"], roots)
        if not src_p.is_file() or not tgt_p.is_file() or not npz_p.is_file():
            mmh_missing.append(rid)
            continue
        with Image.open(tgt_p) as im:
            arr = np.asarray(im.convert("L"))
            if im.size != (448, 448) or not (arr < 128).any():
                mmh_bad.append(f"{rid}:img")
        with np.load(npz_p, allow_pickle=False) as d:
            st = d["strokes"]
            sc = int(r["mask_ref"]["stroke_count"])
            if st.shape != (sc, 448, 448):
                mmh_bad.append(f"{rid}:npz_shape={st.shape}")
            elif any(not (st[k] > 0).any() for k in range(sc)):
                mmh_bad.append(f"{rid}:empty_stroke")
        if r["target_eligible"]:
            if sc < 2 or r["allowed_tasks"] != ["STROKE"]:
                mmh_bad.append(f"{rid}:target_contract")
        else:
            if sc != 1 or r["allowed_tasks"] != [] or not r["ref_eligible"]:
                mmh_bad.append(f"{rid}:ref_only_contract")
    if mmh_missing:
        violations.append(f"MMH missing files ({len(mmh_missing)}): {mmh_missing[:10]}")
    if mmh_bad:
        violations.append(f"MMH invalid records ({len(mmh_bad)}): {mmh_bad[:10]}")

    # 3e) FONT (ALL 713,065 files existence via fast directory scandir + 2 decodes per all 816 fonts)
    src_files_present = {e.name for e in os.scandir(src_root) if e.is_file()}
    font_dir_files: Dict[str, set[str]] = {}
    train_chinese_dir = font_root / "train/chinese"
    for entry in os.scandir(train_chinese_dir):
        if entry.is_dir():
            font_dir_files[entry.name] = {f.name for f in os.scandir(entry.path) if f.is_file()}

    font_missing_target = font_stats["missing_target_ids"]
    font_missing_src = font_stats["missing_src_ids"]
    # Verify existence computed during streaming against scandir sets
    if font_stats["bad_meta_ids"]:
        violations.append(f"FONT bad metadata ({len(font_stats['bad_meta_ids'])}): {font_stats['bad_meta_ids'][:10]}")
    if font_stats["single_char_fonts"]:
        violations.append(f"FONT styles with <2 chars: {font_stats['single_char_fonts'][:10]}")

    # Cross-check all 713,065 paths against scandir index
    missing_t = 0
    missing_s = 0
    missing_t_samples: List[str] = []
    missing_s_samples: List[str] = []
    for folder, fname, rid in font_stats["path_triples"]:
        if fname not in font_dir_files.get(folder, ()):
            missing_t += 1
            if len(missing_t_samples) < 10:
                missing_t_samples.append(rid)
        if fname not in src_files_present:
            missing_s += 1
            if len(missing_s_samples) < 10:
                missing_s_samples.append(rid)
    if missing_t > 0:
        violations.append(f"FONT missing target PNGs ({missing_t}): {missing_t_samples}")
    if missing_s > 0:
        violations.append(f"FONT missing src PNGs ({missing_s}): {missing_s_samples}")

    # Real PIL decode check across ALL 816 fonts (2 glyphs per font = 1,632 real decodes)
    font_decode_ok = 0
    font_decode_bad: List[str] = []
    for rid, target_spec in font_stats["decode_samples"]:
        p = resolve_v9_path(target_spec, roots, default_alias="font_root")
        try:
            im = load_rgb_white_bg_pad_bicubic(p, 448)
            gray = np.asarray(im.convert("L"))
            if im.size != (448, 448) or not (gray < 128).any():
                font_decode_bad.append(f"{rid}:empty_or_size")
            else:
                font_decode_ok += 1
        except Exception as exc:
            font_decode_bad.append(f"{rid}:{exc}")
    if font_decode_bad:
        violations.append(f"FONT decode failures ({len(font_decode_bad)}): {font_decode_bad[:10]}")

    # 3f) D2 eval manifests file existence
    d2_missing: List[str] = []
    d2_checked = 0
    for fname in ("d2_unseen_content_256.jsonl", "d2_unseen_content_in_cp.jsonl", "d2_unseen_style_256.jsonl"):
        for r in read_jsonl(pkg_dir / "eval" / fname):
            d2_checked += 1
            for key in ("ref_path", "target_path", "ref_src_path", "target_src_path"):
                p = resolve_v9_path(r[key], roots)
                if not p.is_file():
                    d2_missing.append(f"{r['pair_id']}:{key}")
    if d2_missing:
        violations.append(f"D2 eval missing files ({len(d2_missing)}): {d2_missing[:10]}")

    return {
        "passed": len(violations) == 0,
        "violations": violations,
        "details": {
            "global_unique_record_ids": len(non_font_set) + len(font_stats["record_ids_set"]),
            "duplicate_record_ids": len(font_stats["duplicate_ids"]) + len(cross_dup),
            "cp_verified_full": len(cp_rows),
            "bcss_verified_full": len(bcss_rows),
            "mmh_verified_full": len(mmh_rows),
            "font_files_existence_checked": len(font_stats["path_triples"]),
            "font_missing_targets": missing_t,
            "font_missing_srcs": missing_s,
            "font_pil_decoded_all_816_fonts": font_decode_ok,
            "d2_eval_pairs_verified": d2_checked,
            "d2_missing_files": len(d2_missing),
        },
    }


# ---------------------------------------------------------------------------
# Check 4: Geometry & masking correctness via real V9Dataset
# ---------------------------------------------------------------------------

def _pick_font_pair(v9_ds: V9Dataset, font_to_indices: Mapping[str, List[int]], fid: str, offset: int = 0) -> Tuple[int, int]:
    idxs = font_to_indices[fid]
    n = len(idxs)
    tgt_i = idxs[offset % n]
    tgt_ch = v9_ds.font_records[tgt_i]["character"]
    ref_start = (offset * 37 + 17) % n
    ref_i = idxs[ref_start]
    if v9_ds.font_records[ref_i]["character"] == tgt_ch:
        ref_i = next(j for j in idxs if v9_ds.font_records[j]["character"] != tgt_ch)
    return tgt_i, ref_i


def check_4_geometry_and_masking(
    v9_ds: V9Dataset,
    font_to_indices: Mapping[str, List[int]],
    *,
    font_sparse_indices: Sequence[int] = (),
    seed: int = 20261212,
) -> Dict[str, Any]:
    violations: List[str] = []
    mode_summaries: Dict[str, Dict[str, Any]] = {}
    rng = random.Random(seed)

    cp_pairs = v9_ds.cp_dataset.pairs
    cp_bf_idxs = [i for i, r in enumerate(cp_pairs) if r["has_bf"]]
    cp_jt_idxs = [i for i, r in enumerate(cp_pairs) if r["has_jt"]]
    cp_jt_only_idxs = [i for i, r in enumerate(cp_pairs) if not r["has_bf"]]
    font_fids = sorted(font_to_indices.keys())
    bcss_stroke_idxs = [i for i, r in enumerate(v9_ds.bcss_records) if "STROKE" in r["allowed_tasks"]]
    bcss_region_idxs = [i for i, r in enumerate(v9_ds.bcss_records) if "REGION" in r["allowed_tasks"]]
    mmh_target_idxs = [i for i, r in enumerate(v9_ds.mmh_records) if r.get("target_eligible")]

    def _sample_spread(seq: Sequence[int], n: int) -> List[int]:
        if len(seq) <= n:
            return list(seq)
        step = len(seq) / n
        return [seq[int(k * step)] for k in range(n)]

    # Build test draws for all 8 (source, mode) paths
    test_sets: List[Tuple[str, List[V9Draw]]] = []

    test_sets.append(
        (
            "CP:BF",
            [
                V9Draw("cp", idx, "BF", seed + 100 + k, task="BF", mask_kind="bf_stage")
                for k, idx in enumerate(_sample_spread(cp_bf_idxs, 32))
            ],
        )
    )
    test_sets.append(
        (
            "CP:JT",
            [
                V9Draw("cp", idx, "JT", seed + 200 + k, task="JT", mask_kind="jt_comp")
                for k, idx in enumerate(_sample_spread(cp_jt_idxs, 32))
            ],
        )
    )
    cp_full_sel = _sample_spread(cp_bf_idxs, 16) + _sample_spread(cp_jt_only_idxs, 16)
    test_sets.append(
        (
            "CP:FULL",
            [
                V9Draw("cp", idx, "FULL", seed + 300 + k, task="FULL", mask_kind="full")
                for k, idx in enumerate(cp_full_sel)
            ],
        )
    )
    font_sel_fids = _sample_spread(list(range(len(font_fids))), 32)
    font_full_draws, font_patch_draws = [], []
    for k, fi in enumerate(font_sel_fids):
        fid = font_fids[fi]
        ti, ri = _pick_font_pair(v9_ds, font_to_indices, fid, offset=k)
        font_full_draws.append(
            V9Draw("font", ti, "FULL", seed + 400 + k, ref_index=ri, ref_id=v9_ds.font_records[ri]["record_id"], task="FULL", mask_kind="full")
        )
        ti2, ri2 = _pick_font_pair(v9_ds, font_to_indices, fid, offset=k + 7)
        font_patch_draws.append(
            V9Draw("font", ti2, "PATCH", seed + 500 + k, ref_index=ri2, ref_id=v9_ds.font_records[ri2]["record_id"], task="PATCH", mask_kind="patch")
        )
    test_sets.append(("FONT:FULL", font_full_draws))
    test_sets.append(("FONT:PATCH", font_patch_draws))

    # Include edge-case BCSS records explicitly (000091, size mismatch, low cov, border suspect)
    bcss_edge_idxs = [
        i
        for i, r in enumerate(v9_ds.bcss_records)
        if r["record_id"] in ("bcss:000091", "bcss:08", "bcss:002588", "bcss:000660")
        or "size_mismatch_resized" in r.get("quality_flags", [])
        or "low_ink_coverage_lt90" in r.get("quality_flags", [])
    ]
    bcss_s_sel = list(dict.fromkeys([i for i in bcss_edge_idxs if i in set(bcss_stroke_idxs)] + _sample_spread(bcss_stroke_idxs, 32)))[:48]
    bcss_r_sel = list(dict.fromkeys([i for i in bcss_edge_idxs if i in set(bcss_region_idxs)] + _sample_spread(bcss_region_idxs, 32)))[:48]
    test_sets.append(
        (
            "BCSS:STROKE",
            [
                V9Draw("bcss", idx, "STROKE", seed + 600 + k, task="STROKE", mask_kind="stroke")
                for k, idx in enumerate(bcss_s_sel)
            ],
        )
    )
    test_sets.append(
        (
            "BCSS:REGION",
            [
                V9Draw("bcss", idx, "REGION", seed + 700 + k, task="REGION", mask_kind="region")
                for k, idx in enumerate(bcss_r_sel)
            ],
        )
    )

    mmh_sel = _sample_spread(mmh_target_idxs, 48)
    mmh_draws = []
    for k, idx in enumerate(mmh_sel):
        ref_i = mmh_target_idxs[(k * 17 + 1) % len(mmh_target_idxs)]
        if v9_ds.mmh_records[ref_i]["character"] == v9_ds.mmh_records[idx]["character"]:
            ref_i = mmh_target_idxs[(k * 17 + 2) % len(mmh_target_idxs)]
        mmh_draws.append(
            V9Draw("mmh", idx, "STROKE", seed + 800 + k, ref_index=ref_i, ref_id=v9_ds.mmh_records[ref_i]["record_id"], task="STROKE", mask_kind="stroke")
        )
    test_sets.append(("MMH:STROKE", mmh_draws))

    for label, draws in test_sets:
        patch_ratios: List[float] = []
        hidden_ratios: List[float] = []
        bcss_upper_white_ok = True
        full_exact_784_ok = True
        local_vis_hid_ok = True
        n_checked = 0

        for d in draws:
            item = v9_ds[d]
            rid = item["sample_key"]
            n_checked += 1

            # Common shape, dtype, finite, normalization bounds
            if tuple(item["image"].shape) != (3, 896, 448) or tuple(item["target"].shape) != (3, 896, 448):
                violations.append(f"{label}:{rid} wrong tensor shape")
                continue
            if tuple(item["mask"].shape) != (56, 28) or item["mask"].dtype != torch.bool:
                violations.append(f"{label}:{rid} wrong mask shape/dtype")
                continue
            if not torch.isfinite(item["image"]).all() or not torch.isfinite(item["target"]).all():
                violations.append(f"{label}:{rid} non-finite tensor")
                continue

            img_f = _denorm_float01(item["image"])
            tgt_f = _denorm_float01(item["target"])
            if img_f.min() < -1e-3 or img_f.max() > 1.0 + 1e-3 or tgt_f.min() < -1e-3 or tgt_f.max() > 1.0 + 1e-3:
                violations.append(f"{label}:{rid} denormalized range out of [0,1]")

            upper_mask = item["mask"][:28, :].cpu().numpy().astype(bool)
            lower_mask = item["mask"][28:, :].cpu().numpy().astype(bool)
            lower_gt_u8 = _denorm_u8(item["target"][:, 448:, :])
            lower_gray = _rgb_gray_u8(lower_gt_u8)
            lower_ink = lower_gray < 128
            total_ink = int(lower_ink.sum())
            if total_ink <= 0 or float(np.median(lower_gray)) < 128.0:
                violations.append(f"{label}:{rid} invalid ink polarity/empty lower GT")
                continue

            mask_px = _upsample_patch_mask(lower_mask, 16)
            hid_ink = int((lower_ink & mask_px).sum())
            vis_ink = int((lower_ink & ~mask_px).sum())
            patch_ratios.append(float(lower_mask.mean()))
            hidden_ratios.append(hid_ink / max(total_ink, 1))

            if d.task == "FULL":
                if upper_mask.any() or int(lower_mask.sum()) != 784:
                    full_exact_784_ok = False
                    violations.append(
                        f"{label}:{rid} FULL mask invalid (upper={int(upper_mask.sum())}, lower={int(lower_mask.sum())})"
                    )
            elif d.task in ("PATCH", "STROKE", "REGION"):
                if upper_mask.any():
                    local_vis_hid_ok = False
                    violations.append(f"{label}:{rid} upper mask non-empty ({int(upper_mask.sum())})")
                if not (0 < int(lower_mask.sum()) < 784):
                    local_vis_hid_ok = False
                    violations.append(f"{label}:{rid} lower mask trivial ({int(lower_mask.sum())}/784)")
                if hid_ink <= 0 or vis_ink <= 0:
                    local_vis_hid_ok = False
                    violations.append(f"{label}:{rid} missing hidden({hid_ink}) or visible({vis_ink}) ink")
            elif d.task == "JT":
                if upper_mask.any() or not (0 < int(lower_mask.sum()) < 784) or hid_ink <= 0:
                    local_vis_hid_ok = False
                    violations.append(f"{label}:{rid} invalid CP JT mask")

            if d.source == "bcss":
                up_src_u8 = _denorm_u8(item["image"][:, :448, :])
                up_tgt_u8 = _denorm_u8(item["target"][:, :448, :])
                if int(up_src_u8.min()) != 255 or int(up_tgt_u8.min()) != 255 or upper_mask.any():
                    bcss_upper_white_ok = False
                    violations.append(
                        f"{label}:{rid} BCSS upper not pure white 255 or upper mask non-False "
                        f"(src_min={int(up_src_u8.min())}, tgt_min={int(up_tgt_u8.min())}, up_mask={int(upper_mask.sum())})"
                    )
                if item["reference_id"] != "" or item["has_bf"] or item["has_jt"] or not item["is_replay"]:
                    violations.append(f"{label}:{rid} BCSS label routing violation")
            elif d.source in ("font", "mmh"):
                if item["has_bf"] or item["has_jt"] or not item["is_replay"]:
                    violations.append(f"{label}:{rid} external label routing violation")
                if not item["reference_id"] or item["reference_id"] == rid:
                    violations.append(f"{label}:{rid} invalid external reference_id={item['reference_id']}")

        mode_summaries[label] = {
            "n_checked": n_checked,
            "masked_patch_ratio_min_med_max": [
                round(min(patch_ratios), 4),
                round(float(np.median(patch_ratios)), 4),
                round(max(patch_ratios), 4),
            ]
            if patch_ratios
            else None,
            "hidden_ink_ratio_min_med_max": [
                round(min(hidden_ratios), 4),
                round(float(np.median(hidden_ratios)), 4),
                round(max(hidden_ratios), 4),
            ]
            if hidden_ratios
            else None,
            "full_exact_784_ok": full_exact_784_ok,
            "local_vis_and_hid_ink_ok": local_vis_hid_ok,
            "bcss_upper_pure_white_255_ok": bcss_upper_white_ok if label.startswith("BCSS") else None,
        }

    # Full-corpus A5 local mask projection sweep:
    #   - ALL BCSS records (936) across all allowed_tasks (STROKE/REGION)
    #   - ALL target-eligible MMH records (2,048)
    #   - ALL sparse_ink_lt_1pct FONT records (179 in v9_0)
    bcss_fb_counts: Counter[str] = Counter()
    bcss_fb_ids: List[str] = []
    bcss_draws_checked = 0
    bcss_failed = 0
    for idx, rec in enumerate(v9_ds.bcss_records):
        rid = rec["record_id"]
        tasks = [str(t).upper() for t in rec.get("allowed_tasks", ("REGION",)) if str(t).upper() in ("STROKE", "REGION")]
        if not tasks:
            tasks = ["REGION"]
        for ti, task in enumerate(tasks):
            bcss_draws_checked += 1
            try:
                item = v9_ds[
                    V9Draw(
                        "bcss",
                        idx,
                        task,
                        seed + 100000 + idx * 4 + ti,
                        task=task,
                        mask_kind=task.lower(),
                    )
                ]
            except Exception as exc:
                bcss_failed += 1
                violations.append(f"FULL_SWEEP BCSS:{task}:{rid} exception: {exc}")
                continue
            upper_mask = item["mask"][:28, :].cpu().numpy().astype(bool)
            lower_mask = item["mask"][28:, :].cpu().numpy().astype(bool)
            lower_gray = _rgb_gray_u8(_denorm_u8(item["target"][:, 448:, :]))
            lower_ink = lower_gray < 128
            mask_px = _upsample_patch_mask(lower_mask, 16)
            hid_ink = int((lower_ink & mask_px).sum())
            vis_ink = int((lower_ink & ~mask_px).sum())
            fb = str(item.get("mask_fallback", "none"))
            bcss_fb_counts[fb] += 1
            if fb != "none" and len(bcss_fb_ids) < 50:
                bcss_fb_ids.append(f"{rid}:{task}:{fb}")
            if upper_mask.any() or not (0 < int(lower_mask.sum()) < 784) or hid_ink <= 0 or vis_ink <= 0:
                bcss_failed += 1
                violations.append(
                    f"FULL_SWEEP BCSS:{task}:{rid} invalid mask "
                    f"(upper={int(upper_mask.sum())}, lower={int(lower_mask.sum())}, hid={hid_ink}, vis={vis_ink})"
                )

    mmh_fb_counts: Counter[str] = Counter()
    mmh_fb_ids: List[str] = []
    mmh_failed = 0
    n_mmh_t = len(mmh_target_idxs)
    for k, idx in enumerate(mmh_target_idxs):
        rid = v9_ds.mmh_records[idx]["record_id"]
        ref_i = mmh_target_idxs[(k + 1) % n_mmh_t]
        if v9_ds.mmh_records[ref_i]["character"] == v9_ds.mmh_records[idx]["character"]:
            ref_i = mmh_target_idxs[(k + 2) % n_mmh_t]
        try:
            item = v9_ds[
                V9Draw(
                    "mmh",
                    idx,
                    "STROKE",
                    seed + 200000 + k,
                    ref_index=ref_i,
                    ref_id=v9_ds.mmh_records[ref_i]["record_id"],
                    task="STROKE",
                    mask_kind="stroke",
                )
            ]
        except Exception as exc:
            mmh_failed += 1
            violations.append(f"FULL_SWEEP MMH:STROKE:{rid} exception: {exc}")
            continue
        upper_mask = item["mask"][:28, :].cpu().numpy().astype(bool)
        lower_mask = item["mask"][28:, :].cpu().numpy().astype(bool)
        lower_gray = _rgb_gray_u8(_denorm_u8(item["target"][:, 448:, :]))
        lower_ink = lower_gray < 128
        mask_px = _upsample_patch_mask(lower_mask, 16)
        hid_ink = int((lower_ink & mask_px).sum())
        vis_ink = int((lower_ink & ~mask_px).sum())
        fb = str(item.get("mask_fallback", "none"))
        mmh_fb_counts[fb] += 1
        if fb != "none" and len(mmh_fb_ids) < 50:
            mmh_fb_ids.append(f"{rid}:{fb}")
        if upper_mask.any() or not (0 < int(lower_mask.sum()) < 784) or hid_ink <= 0 or vis_ink <= 0:
            mmh_failed += 1
            violations.append(
                f"FULL_SWEEP MMH:STROKE:{rid} invalid mask "
                f"(upper={int(upper_mask.sum())}, lower={int(lower_mask.sum())}, hid={hid_ink}, vis={vis_ink})"
            )

    font_fb_counts: Counter[str] = Counter()
    font_fb_ids: List[str] = []
    font_failed = 0
    for k, idx in enumerate(font_sparse_indices):
        rec = v9_ds.font_records[idx]
        rid = rec["record_id"]
        fid = rec["style_id"]
        tgt_ch = rec["character"]
        cands = font_to_indices.get(fid, ())
        ref_i = next((j for j in cands if j != idx and v9_ds.font_records[j]["character"] != tgt_ch), None)
        if ref_i is None:
            font_failed += 1
            violations.append(f"FULL_SWEEP FONT:PATCH:{rid} missing distinct-char same-style ref")
            continue
        try:
            item = v9_ds[
                V9Draw(
                    "font",
                    idx,
                    "PATCH",
                    seed + 300000 + k,
                    ref_index=ref_i,
                    ref_id=v9_ds.font_records[ref_i]["record_id"],
                    task="PATCH",
                    mask_kind="patch",
                )
            ]
        except Exception as exc:
            font_failed += 1
            violations.append(f"FULL_SWEEP FONT:PATCH:{rid} exception: {exc}")
            continue
        upper_mask = item["mask"][:28, :].cpu().numpy().astype(bool)
        lower_mask = item["mask"][28:, :].cpu().numpy().astype(bool)
        lower_gray = _rgb_gray_u8(_denorm_u8(item["target"][:, 448:, :]))
        ink_128 = lower_gray < 128
        ink_245 = lower_gray < 245
        ink_patches_128 = int(ink_128.reshape(28, 16, 28, 16).any(axis=(1, 3)).sum())
        mask_px = _upsample_patch_mask(lower_mask, 16)
        hid_128 = int((ink_128 & mask_px).sum())
        vis_128 = int((ink_128 & ~mask_px).sum())
        hid_245 = int((ink_245 & mask_px).sum())
        vis_245 = int((ink_245 & ~mask_px).sum())
        fb = str(item.get("mask_fallback", "none"))
        font_fb_counts[fb] += 1
        if fb != "none" and len(font_fb_ids) < 50:
            font_fb_ids.append(f"{rid}:{fb}")
        ink_ok = (
            (hid_128 > 0 and vis_128 > 0)
            if ink_patches_128 >= 2
            else (hid_245 > 0 and vis_245 > 0 and (int(ink_128.sum()) == 0 or hid_128 > 0))
        )
        if upper_mask.any() or not (0 < int(lower_mask.sum()) < 784) or not ink_ok:
            font_failed += 1
            violations.append(
                f"FULL_SWEEP FONT:PATCH:{rid} invalid mask "
                f"(upper={int(upper_mask.sum())}, lower={int(lower_mask.sum())}, "
                f"ink128_patches={ink_patches_128}, hid128={hid_128}, vis128={vis_128}, "
                f"hid245={hid_245}, vis245={vis_245}, fb={fb})"
            )

    mode_summaries["full_projection_sweep"] = {
        "bcss": {
            "records_checked": len(v9_ds.bcss_records),
            "task_draws_checked": bcss_draws_checked,
            "failed": bcss_failed,
            "fallback_counts": dict(sorted(bcss_fb_counts.items())),
            "fallback_triggered": sum(c for k_fb, c in bcss_fb_counts.items() if k_fb != "none"),
            "fallback_record_ids": bcss_fb_ids,
        },
        "mmh": {
            "records_checked": len(mmh_target_idxs),
            "failed": mmh_failed,
            "fallback_counts": dict(sorted(mmh_fb_counts.items())),
            "fallback_triggered": sum(c for k_fb, c in mmh_fb_counts.items() if k_fb != "none"),
            "fallback_record_ids": mmh_fb_ids,
        },
        "font_sparse_ink_lt_1pct": {
            "records_checked": len(font_sparse_indices),
            "failed": font_failed,
            "fallback_counts": dict(sorted(font_fb_counts.items())),
            "fallback_triggered": sum(c for k_fb, c in font_fb_counts.items() if k_fb != "none"),
            "fallback_record_ids": font_fb_ids,
        },
        "total_failed": bcss_failed + mmh_failed + font_failed,
    }

    return {"passed": len(violations) == 0, "violations": violations, "details": mode_summaries}


# ---------------------------------------------------------------------------
# Check 5: Visual inspection cards & user-facing 4-source overview preview
# ---------------------------------------------------------------------------

def _build_card_row(
    v9_ds: V9Dataset,
    draw: V9Draw,
    cp_root: Path,
    roots: Mapping[str, Path],
    extra_tag: str = "",
) -> Tuple[str, List[np.ndarray]]:
    captured_affines: List[Tuple[List[int], float]] = []
    if draw.source == "cp" and draw.mode == "BF" and getattr(v9_ds.cp_dataset, "augment_bf", False):
        orig_sample_affine = v9_ds.cp_dataset._sample_affine

        def _spy_affine(*, scale_mult=1.0):
            res = orig_sample_affine(scale_mult=scale_mult)
            captured_affines.append(res)
            return res

        v9_ds.cp_dataset._sample_affine = _spy_affine
        try:
            item = v9_ds[draw]
        finally:
            v9_ds.cp_dataset._sample_affine = orig_sample_affine
    else:
        item = v9_ds[draw]

    cp_affine = captured_affines[-1] if captured_affines else None
    up_src = _denorm_u8(item["image"][:, :448, :])
    up_gt = _denorm_u8(item["target"][:, :448, :])
    lo_src = _denorm_u8(item["image"][:, 448:, :])
    lo_gt = _denorm_u8(item["target"][:, 448:, :])
    lower_mask_2d = item["mask"][28:, :].cpu().numpy().astype(bool)
    upper_mask_2d = item["mask"][:28, :].cpu().numpy().astype(bool)

    overlay = _render_annotation_overlay(item, draw, v9_ds, cp_root, roots, cp_affine=cp_affine)
    pmask_vis = _render_patch_mask_panel(lo_gt, lower_mask_2d, 16)
    vis_canvas = _render_visible_canvas(lo_gt, lower_mask_2d, 16)

    lower_ink = _rgb_gray_u8(lo_gt) < 128
    mask_px = _upsample_patch_mask(lower_mask_2d, 16)
    tot_ink = max(int(lower_ink.sum()), 1)
    hid_pct = 100.0 * int((lower_ink & mask_px).sum()) / tot_ink
    patch_pct = 100.0 * float(lower_mask_2d.mean())
    up_pct = 100.0 * float(upper_mask_2d.mean())

    rid = item["sample_key"]
    if draw.source == "cp":
        rec = v9_ds.cp_dataset.pairs[int(draw.index)]
        ch = rec["character"]
        au = rec["calligrapher"]
        pt = rec["pool_type"]
        ref_rec = next((r for r in v9_ds.cp_dataset.pairs if r["record_id"] == item["reference_id"]), None)
        ref_ch = ref_rec["character"] if ref_rec else "?"
        lbl = (
            f"CP·{draw.task} ({pt})\n"
            f"{au}「{ch}」 ref:「{ref_ch}」\n"
            f"ID: {rid[:22]}\n"
            f"下遮:{patch_pct:.1f}% 墨遮:{hid_pct:.1f}%\n"
            f"上遮:{up_pct:.1f}% {extra_tag}"
        )
    elif draw.source == "font":
        rec = v9_ds.font_records[int(draw.index)]
        ref_rec = v9_ds.font_records[int(draw.ref_index)]
        folder = rec.get("provenance", {}).get("font_folder", rec["style_id"])[:18]
        lbl = (
            f"FONT·{draw.task}\n"
            f"「{rec['character']}」 ref:「{ref_rec['character']}」\n"
            f"Font: {folder}\n"
            f"下遮:{patch_pct:.1f}% 墨遮:{hid_pct:.1f}%\n"
            f"原尺寸:{rec.get('provenance', {}).get('orig_size')} {extra_tag}"
        )
    elif draw.source == "bcss":
        rec = v9_ds.bcss_records[int(draw.index)]
        flags = ",".join(rec.get("quality_flags", []))[:22]
        lbl = (
            f"BCSS·{draw.task} (空参考白255)\n"
            f"ID:{rec['record_id']}「{rec['character']}」\n"
            f"下遮:{patch_pct:.1f}% 墨遮:{hid_pct:.1f}%\n"
            f"上遮:{up_pct:.1f}% 笔/区:{len(rec['mask_ref']['stroke_instance_ids'])}/{len(rec['mask_ref']['region_instance_ids'])}\n"
            f"{extra_tag or flags}"
        )
    else:
        rec = v9_ds.mmh_records[int(draw.index)]
        ref_rec = v9_ds.mmh_records[int(draw.ref_index)]
        sc = rec["mask_ref"]["stroke_count"]
        st = rec["provenance"]["stratum"]
        lbl = (
            f"MMH·STROKE ({st}画/{sc}笔)\n"
            f"「{rec['character']}」 ref:「{ref_rec['character']}」\n"
            f"ID: {rid}\n"
            f"下遮:{patch_pct:.1f}% 墨遮:{hid_pct:.1f}%\n"
            f"上遮:{up_pct:.1f}% {extra_tag}"
        )

    return lbl.strip(), [up_src, up_gt, lo_src, overlay, pmask_vis, vis_canvas, lo_gt]


def check_5_visual_inspection_cards(
    v9_ds: V9Dataset,
    font_to_indices: Mapping[str, List[int]],
    cp_root: Path,
    roots: Mapping[str, Path],
    audit_dir: Path,
    preview_path: Path,
    *,
    seed: int = 20261212,
) -> Dict[str, Any]:
    insp_dir = audit_dir / "a7_inspection"
    insp_dir.mkdir(parents=True, exist_ok=True)
    generated: Dict[str, str] = {}

    cp_pairs = v9_ds.cp_dataset.pairs
    # Pick 8 diverse CP records by author for BF, JT, FULL
    def _diverse_cp(predicate, n: int = 8) -> List[int]:
        by_au: Dict[str, List[int]] = defaultdict(list)
        for i, r in enumerate(cp_pairs):
            if predicate(r):
                by_au[r["calligrapher"]].append(i)
        out: List[int] = []
        authors = sorted(by_au)
        round_k = 0
        while len(out) < n and any(round_k < len(by_au[a]) for a in authors):
            for a in authors:
                if round_k < len(by_au[a]) and len(out) < n:
                    out.append(by_au[a][round_k])
            round_k += 1
        return out

    cp_bf_8 = [V9Draw("cp", i, "BF", seed + 1000 + k, task="BF", mask_kind="bf_stage") for k, i in enumerate(_diverse_cp(lambda r: r["has_bf"], 8))]
    cp_jt_8 = [V9Draw("cp", i, "JT", seed + 1100 + k, task="JT", mask_kind="jt_comp") for k, i in enumerate(_diverse_cp(lambda r: r["has_jt"], 8))]
    cp_full_hasbf = _diverse_cp(lambda r: r["has_bf"], 4)
    cp_full_jtonly = _diverse_cp(lambda r: not r["has_bf"], 4)
    cp_full_8 = [
        V9Draw("cp", i, "FULL", seed + 1200 + k, task="FULL", mask_kind="full")
        for k, i in enumerate(cp_full_hasbf + cp_full_jtonly)
    ]

    # FONT 8 diverse fonts for FULL and PATCH
    font_fids = sorted(font_to_indices.keys())
    font_pick = [font_fids[int(k * len(font_fids) / 8)] for k in range(8)]
    font_full_8, font_patch_8 = [], []
    for k, fid in enumerate(font_pick):
        ti, ri = _pick_font_pair(v9_ds, font_to_indices, fid, offset=k * 13)
        font_full_8.append(V9Draw("font", ti, "FULL", seed + 1300 + k, ref_index=ri, ref_id=v9_ds.font_records[ri]["record_id"], task="FULL", mask_kind="full"))
        ti2, ri2 = _pick_font_pair(v9_ds, font_to_indices, fid, offset=k * 13 + 5)
        font_patch_8.append(V9Draw("font", ti2, "PATCH", seed + 1400 + k, ref_index=ri2, ref_id=v9_ds.font_records[ri2]["record_id"], task="PATCH", mask_kind="patch"))

    # BCSS STROKE (8 incl. 000091) and BCSS REGION (8 incl. region-only)
    bcss_id_to_idx = {r["record_id"]: i for i, r in enumerate(v9_ds.bcss_records)}
    bcss_stroke_pool = [i for i, r in enumerate(v9_ds.bcss_records) if "STROKE" in r["allowed_tasks"]]
    bcss_region_pool = [i for i, r in enumerate(v9_ds.bcss_records) if "REGION" in r["allowed_tasks"]]
    bcss_region_only = [i for i, r in enumerate(v9_ds.bcss_records) if r["allowed_tasks"] == ["REGION"]]

    bcss_s_idxs = [bcss_id_to_idx["bcss:000091"]]
    for k in range(1, 8):
        cand = bcss_stroke_pool[int(k * len(bcss_stroke_pool) / 8)]
        if cand not in bcss_s_idxs:
            bcss_s_idxs.append(cand)
    bcss_stroke_8 = [V9Draw("bcss", i, "STROKE", seed + 1500 + k, task="STROKE", mask_kind="stroke") for k, i in enumerate(bcss_s_idxs[:8])]

    bcss_r_idxs = list(bcss_region_only)
    for k in range(8):
        cand = bcss_region_pool[int(k * len(bcss_region_pool) / 8)]
        if cand not in bcss_r_idxs:
            bcss_r_idxs.append(cand)
    bcss_region_8 = [V9Draw("bcss", i, "REGION", seed + 1600 + k, task="REGION", mask_kind="region") for k, i in enumerate(bcss_r_idxs[:8])]

    # MMH STROKE (8 = 2 per stratum)
    mmh_by_stratum: Dict[str, List[int]] = defaultdict(list)
    mmh_targets = [i for i, r in enumerate(v9_ds.mmh_records) if r.get("target_eligible")]
    for i in mmh_targets:
        mmh_by_stratum[v9_ds.mmh_records[i]["provenance"]["stratum"]].append(i)
    mmh_8_idxs: List[int] = []
    for st_name in ("1-5", "6-10", "11-15", "16+"):
        lst = mmh_by_stratum[st_name]
        mmh_8_idxs.extend([lst[0], lst[len(lst) // 2]])
    mmh_stroke_8 = []
    for k, idx in enumerate(mmh_8_idxs):
        ref_i = mmh_targets[(k * 97 + 13) % len(mmh_targets)]
        if v9_ds.mmh_records[ref_i]["character"] == v9_ds.mmh_records[idx]["character"]:
            ref_i = mmh_targets[(k * 97 + 14) % len(mmh_targets)]
        mmh_stroke_8.append(V9Draw("mmh", idx, "STROKE", seed + 1700 + k, ref_index=ref_i, ref_id=v9_ds.mmh_records[ref_i]["record_id"], task="STROKE", mask_kind="stroke"))

    # Special Sheet 1: BCSS edge cases (000091, low cov, size mismatch, border suspect, multi-stroke)
    bcss_low_cov = [i for i, r in enumerate(v9_ds.bcss_records) if "low_ink_coverage_lt90" in r.get("quality_flags", [])]
    bcss_size_mm = [i for i, r in enumerate(v9_ds.bcss_records) if "size_mismatch_resized" in r.get("quality_flags", [])]
    bcss_border = [i for i, r in enumerate(v9_ds.bcss_records) if "border_frame_suspect" in r.get("quality_flags", [])]
    edge_bcss_specs: List[Tuple[int, str, str]] = [
        (bcss_id_to_idx["bcss:000091"], "STROKE", "[A3必检:000091下]"),
        (bcss_id_to_idx["bcss:08"], v9_ds.bcss_records[bcss_id_to_idx["bcss:08"]]["allowed_tasks"][0], "[错尺寸对齐:08]"),
        (bcss_size_mm[1] if len(bcss_size_mm) > 1 else bcss_size_mm[0], v9_ds.bcss_records[bcss_size_mm[1] if len(bcss_size_mm) > 1 else bcss_size_mm[0]]["allowed_tasks"][0], "[错尺寸对齐]"),
        (bcss_id_to_idx["bcss:002588"], v9_ds.bcss_records[bcss_id_to_idx["bcss:002588"]]["allowed_tasks"][0], "[边缘疑似边框:002588]"),
        (bcss_border[0] if bcss_border[0] != bcss_id_to_idx["bcss:002588"] else bcss_border[1], v9_ds.bcss_records[bcss_border[0]]["allowed_tasks"][0], "[边缘疑似边框]"),
        (bcss_low_cov[0], v9_ds.bcss_records[bcss_low_cov[0]]["allowed_tasks"][0], "[低覆盖<90%]"),
        (bcss_low_cov[1] if len(bcss_low_cov) > 1 else bcss_low_cov[0], v9_ds.bcss_records[bcss_low_cov[1] if len(bcss_low_cov) > 1 else bcss_low_cov[0]]["allowed_tasks"][0], "[低覆盖<90%]"),
        (bcss_id_to_idx["bcss:000660"], v9_ds.bcss_records[bcss_id_to_idx["bcss:000660"]]["allowed_tasks"][0], "[多笔同类:000660]"),
    ]

    # Special Sheet 2: MMH sparse (2-stroke) + complex (20+ strokes / worst union diff)
    mmh_sparse = sorted([i for i in mmh_targets if v9_ds.mmh_records[i]["mask_ref"]["stroke_count"] == 2])[:4]
    mmh_complex = sorted(
        mmh_targets,
        key=lambda i: (-v9_ds.mmh_records[i]["mask_ref"]["stroke_count"], -v9_ds.mmh_records[i]["provenance"]["union_diff_px"]),
    )[:4]

    # Special Sheet 3: B2 same-character cross-author pairs (4 pairs = 8 rows)
    b2_sampler = V9MultiSourceSampler(
        cp_pairs,
        pool_weights(cp_pairs),
        seed=seed,
        mode_cycle=FULL40_CYCLE,
        microbatch_size=2,
        update_size=64,
        allow_jt_only_full=True,
        pair_mode="b2",
        b2_group_fraction=0.25,
        source_ratios=(1.0, 0.0, 0.0, 0.0),
    )
    b2_sampler.begin(0, 1024)
    b2_groups: Dict[str, List[V9Draw]] = defaultdict(list)
    for d in b2_sampler.plan:
        if d.group_id is not None:
            b2_groups[d.group_id].append(d)
    b2_4_pairs = [b2_groups[g] for g in sorted(b2_groups)[:4] if len(b2_groups[g]) == 2]

    # Save all 11 detailed inspection sheets
    sheet_jobs: List[Tuple[str, str, List[Tuple[V9Draw, str]]]] = [
        ("01_cp_bf_8.png", "A7 人工抽检 · CP·BF 阶段遮盖（8例）", [(d, "") for d in cp_bf_8]),
        ("02_cp_jt_8.png", "A7 人工抽检 · CP·JT 构件遮盖（8例）", [(d, "") for d in cp_jt_8]),
        ("03_cp_full_8.png", "A7 人工抽检 · CP·FULL 下排全遮（4 has_bf + 4 jt_only）", [(d, "[has_bf]" if k < 4 else "[jt_only]") for k, d in enumerate(cp_full_8)]),
        ("04_font_full_8.png", "A7 人工抽检 · FONT·FULL 跨字体整字生成（8例）", [(d, "") for d in font_full_8]),
        ("05_font_patch_8.png", "A7 人工抽检 · FONT·PATCH 局部补丁遮盖（8例）", [(d, "") for d in font_patch_8]),
        ("06_bcss_stroke_8.png", "A7 人工抽检 · BCSS·STROKE 空参考整笔补全（8例，含000091下）", [(d, "[000091必检]" if k == 0 else "") for k, d in enumerate(bcss_stroke_8)]),
        ("07_bcss_region_8.png", "A7 人工抽检 · BCSS·REGION 空参考单类区域补全（8例）", [(d, "[仅REGION]" if k == 0 else "") for k, d in enumerate(bcss_region_8)]),
        ("08_mmh_stroke_8.png", "A7 人工抽检 · MMH·STROKE 矢量楷体整笔补全（4笔画层×2）", [(d, "") for d in mmh_stroke_8]),
        (
            "09_bcss_edge_cases.png",
            "A7 人工抽检 · BCSS 异常与边界样例（000091/错尺寸/边缘边框/低覆盖/多笔同类）",
            [
                (V9Draw("bcss", idx, task, seed + 1800 + k, task=task, mask_kind=task.lower()), tag)
                for k, (idx, task, tag) in enumerate(edge_bcss_specs)
            ],
        ),
        (
            "10_mmh_sparse_complex.png",
            "A7 人工抽检 · MMH 稀疏字（2笔）与复杂字（高笔画）",
            [
                (
                    V9Draw(
                        "mmh",
                        idx,
                        "STROKE",
                        seed + 1900 + k,
                        ref_index=mmh_targets[(k * 53 + 7) % len(mmh_targets)],
                        ref_id=v9_ds.mmh_records[mmh_targets[(k * 53 + 7) % len(mmh_targets)]]["record_id"],
                        task="STROKE",
                        mask_kind="stroke",
                    ),
                    "[稀疏2笔]" if k < 4 else "[复杂高笔画]",
                )
                for k, idx in enumerate(mmh_sparse + mmh_complex)
            ],
        ),
        (
            "11_b2_cross_author_pairs.png",
            "A7 人工抽检 · B2 同字跨书家成组配对（4组=8行，组内源字像素逐像素一致）",
            [
                (d, f"[组{gi + 1}-{'A' if mi == 0 else 'B'}]")
                for gi, pair in enumerate(b2_4_pairs)
                for mi, d in enumerate(pair)
            ],
        ),
    ]

    for fname, title, spec_list in sheet_jobs:
        rows = [_build_card_row(v9_ds, d, cp_root, roots, extra_tag=tag) for d, tag in spec_list]
        out_p = insp_dir / fname
        _save_7col_sheet(out_p, title, rows, cell=216, label_w=236)
        generated[fname] = str(out_p.resolve())

    # Generate concise user-facing 4-source overview preview (16 rows covering all sources/modes + B2 pair)
    overview_specs: List[Tuple[V9Draw, str]] = [
        (cp_bf_8[0], "[CP·BF]"),
        (cp_bf_8[1], "[CP·BF]"),
        (cp_jt_8[0], "[CP·JT]"),
        (cp_jt_8[1], "[CP·JT]"),
        (cp_full_8[0], "[CP·FULL has_bf]"),
        (cp_full_8[4], "[CP·FULL jt_only]"),
        (b2_4_pairs[0][0], "[B2跨书家组1-A]"),
        (b2_4_pairs[0][1], "[B2跨书家组1-B]"),
        (font_full_8[0], "[FONT·FULL]"),
        (font_patch_8[0], "[FONT·PATCH]"),
        (font_patch_8[2], "[FONT·PATCH]"),
        (bcss_stroke_8[0], "[BCSS·STROKE 000091]"),
        (bcss_stroke_8[2], "[BCSS·STROKE]"),
        (bcss_region_8[0], "[BCSS·REGION]"),
        (mmh_stroke_8[0], "[MMH·STROKE 稀疏]"),
        (mmh_stroke_8[6], "[MMH·STROKE 复杂]"),
    ]
    ov_rows = [_build_card_row(v9_ds, d, cp_root, roots, extra_tag=tag) for d, tag in overview_specs]
    _save_7col_sheet(
        preview_path,
        "Fontify v9_0 四源训练样本与遮盖总览（CP 1,040｜FONT 713,065｜BCSS 936｜MMH 2,048+7）",
        ov_rows,
        cell=216,
        label_w=236,
    )

    return {
        "passed": True,
        "violations": [],
        "details": {
            "overview_preview": str(preview_path.resolve()),
            "inspection_dir": str(insp_dir.resolve()),
            "sheets_count": len(generated),
            "sheets": generated,
        },
    }


# ---------------------------------------------------------------------------
# Check 6: Training integration (real CPU batches) + 10-update & 80-epoch full sim
# ---------------------------------------------------------------------------

def _simulate_80_epochs_recipe(
    recipe_name: str,
    cp_rows: Sequence[Mapping[str, Any]],
    cp_weights: Sequence[float],
    font_rows: Sequence[Mapping[str, Any]],
    bcss_rows: Sequence[Mapping[str, Any]],
    mmh_rows: Sequence[Mapping[str, Any]],
    *,
    seed: int = 0,
    allow_jt_only_full: bool = True,
    pair_mode: str = "standard",
    b2_group_fraction: float = 0.0,
    source_ratios: Sequence[float] = (1.0, 0.0, 0.0, 0.0),
    stage2_start_epoch: int = -1,
    stage2_source_ratios: Sequence[float] | None = None,
) -> Dict[str, Any]:
    uses_font = source_ratios[1] > 0 or (stage2_source_ratios is not None and stage2_source_ratios[1] > 0)
    uses_bcss = source_ratios[2] > 0 or (stage2_source_ratios is not None and stage2_source_ratios[2] > 0)
    uses_mmh = source_ratios[3] > 0 or (stage2_source_ratios is not None and stage2_source_ratios[3] > 0)

    sampler = V9MultiSourceSampler(
        cp_rows,
        cp_weights,
        font_records=font_rows if uses_font else None,
        bcss_records=bcss_rows if uses_bcss else None,
        mmh_records=mmh_rows if uses_mmh else None,
        seed=seed,
        mode_cycle=FULL40_CYCLE,
        microbatch_size=2,
        update_size=64,
        allow_jt_only_full=allow_jt_only_full,
        pair_mode=pair_mode,
        b2_group_fraction=b2_group_fraction,
        source_ratios=source_ratios,
        font_patch_fraction=0.5,
        stage2_start_epoch=stage2_start_epoch,
        stage2_source_ratios=stage2_source_ratios,
        no_self_pair=True,
    )

    updates_at = {}
    cum_updates = 0
    st1_src = Counter()
    st2_src = Counter()
    st1_task = Counter()
    st2_task = Counter()
    b2_n_groups = 0
    b2_reunited = 0
    b2_grouped_draws = 0
    cp_full_draws = 0
    jt_only_in_full = 0
    ddp_ok = True
    weight_invariant_ok = True
    bf_active_exact_ok = True
    epoch_plans_for_cmp: Dict[int, List[V9Draw]] = {}
    ep49_state = None

    for ep in range(80):
        sz = epoch_draw_count(ep, 1040, 64)
        sampler.begin(ep, sz)
        n_win = sz // 64
        cum_updates += n_win
        if ep in (29, 49, 79):
            updates_at[f"ep{ep}"] = cum_updates

        # Verify 2-GPU DDP sharding parity on sample epochs (including stage switch ep49/50/51)
        if ep in (0, 1, 29, 49, 50, 51, 79):
            sh0 = sampler.shard(rank=0, world=2)
            sh1 = sampler.shard(rank=1, world=2)
            if len(sh0) != len(sh1) or len(sh0) + len(sh1) != len(sampler.plan):
                ddp_ok = False
            # Reconstruct global order from 2-rank round-robin microbatches (mb=2)
            rebuilt = []
            for j in range(0, len(sh0), 2):
                rebuilt.extend(sh0[j : j + 2])
                rebuilt.extend(sh1[j : j + 2])
            if rebuilt != sampler.plan:
                ddp_ok = False
            # Verify homogeneous microbatches
            for j in range(0, len(sampler.plan), 2):
                a, b = sampler.plan[j], sampler.plan[j + 1]
                if a.source != b.source or (a.source == "cp" and a.mode != b.mode) or (a.source == "font" and a.task != b.task):
                    ddp_ok = False

        # Verify per-window weight sum == 1.0 and exact win_bf_active_count
        for w0 in range(0, sz, 64):
            win = sampler.plan[w0 : w0 + 64]
            w_sum = math.fsum(d.source_weight / d.win_source_mode_count for d in win)
            if not math.isclose(w_sum, 1.0, rel_tol=1e-7, abs_tol=1e-7):
                weight_invariant_ok = False
            actual_bf = sum(
                1 for d in win if d.source == "cp" and d.mode in ("JT", "FULL") and cp_rows[d.index]["has_bf"]
            )
            if any(d.win_bf_active_count != actual_bf for d in win):
                bf_active_exact_ok = False

        for d in sampler.plan:
            if ep < 50:
                st1_src[d.source] += 1
                st1_task[f"{d.source}:{d.task}"] += 1
            else:
                st2_src[d.source] += 1
                st2_task[f"{d.source}:{d.task}"] += 1
            if d.source == "cp" and d.mode == "FULL":
                cp_full_draws += 1
                if not cp_rows[d.index]["has_bf"]:
                    jt_only_in_full += 1
                if d.group_id is not None:
                    b2_grouped_draws += 1

        if ep in (0, 1, 2, 49, 50, 51):
            epoch_plans_for_cmp[ep] = list(sampler.plan)

        sampler.advance(sz)
        reun = sampler.last_epoch_reunion_stats
        b2_n_groups += int(reun.get("n_groups", 0))
        b2_reunited += int(reun.get("reunited_groups", 0))
        if ep == 49:
            ep49_state = sampler.state_dict()

    total_draws = sum(sampler.source_counts.values())
    st1_tot = max(sum(st1_src.values()), 1)
    st2_tot = max(sum(st2_src.values()), 1)

    cp_unique = sum(1 for c in sampler.cp_counts if c > 0)
    font_unique = sum(1 for c in sampler.font_counts if c > 0) if uses_font else 0
    bcss_unique = sum(1 for c in sampler.bcss_counts if c > 0) if uses_bcss else 0
    mmh_unique = sum(1 for c in sampler.mmh_counts if c > 0) if uses_mmh else 0

    def _rep_rate(uses: int, uniq: int) -> float:
        return round((uses - uniq) / uses, 6) if uses > 0 else 0.0

    return {
        "recipe": recipe_name,
        "updates": updates_at,
        "total_draws": total_draws,
        "ddp_2gpu_parity": ddp_ok,
        "window_weight_sum_1_ok": weight_invariant_ok,
        "win_bf_active_exact_ok": bf_active_exact_ok,
        "jt_only_in_cp_full_draws": jt_only_in_full,
        "source_counts_total": {s: int(sampler.source_counts[s]) for s in SOURCES},
        "source_shares_total": {s: round(sampler.source_counts[s] / total_draws, 6) for s in SOURCES},
        "stage1_ep00_49_counts": {s: int(st1_src[s]) for s in SOURCES},
        "stage1_ep00_49_shares": {s: round(st1_src[s] / st1_tot, 6) for s in SOURCES},
        "stage2_ep50_79_counts": {s: int(st2_src[s]) for s in SOURCES},
        "stage2_ep50_79_shares": {s: round(st2_src[s] / st2_tot, 6) for s in SOURCES},
        "stage1_task_counts": dict(sorted(st1_task.items())),
        "stage2_task_counts": dict(sorted(st2_task.items())),
        "coverage_and_repeat": {
            "cp": {
                "uses": int(sampler.source_counts["cp"]),
                "unique_records": cp_unique,
                "repeat_rate": _rep_rate(int(sampler.source_counts["cp"]), cp_unique),
                "min_max_count": [min(sampler.cp_counts), max(sampler.cp_counts)],
            },
            "font": {
                "uses": int(sampler.source_counts["font"]),
                "unique_records": font_unique,
                "repeat_rate": _rep_rate(int(sampler.source_counts["font"]), font_unique),
            },
            "bcss": {
                "uses": int(sampler.source_counts["bcss"]),
                "unique_records": bcss_unique,
                "repeat_rate": _rep_rate(int(sampler.source_counts["bcss"]), bcss_unique),
            },
            "mmh": {
                "uses": int(sampler.source_counts["mmh"]),
                "unique_records": mmh_unique,
                "repeat_rate": _rep_rate(int(sampler.source_counts["mmh"]), mmh_unique),
            },
        },
        "b2_stats": {
            "pair_mode": pair_mode,
            "n_groups": b2_n_groups,
            "reunited_groups": b2_reunited,
            "reunion_rate": round(b2_reunited / b2_n_groups, 6) if b2_n_groups > 0 else 0.0,
            "grouped_draws": b2_grouped_draws,
            "cp_full_draws": cp_full_draws,
            "grouped_fraction_of_cp_full": round(b2_grouped_draws / cp_full_draws, 6) if cp_full_draws > 0 else 0.0,
        },
        "_ep49_state": ep49_state,
        "_epoch_plans": epoch_plans_for_cmp,
    }


def check_6_training_and_80ep_sim(
    v9_ds: V9Dataset,
    cp_rows: Sequence[Mapping[str, Any]],
    font_to_indices: Mapping[str, List[int]],
    audit_dir: Path,
    *,
    seed: int = 0,
) -> Dict[str, Any]:
    violations: List[str] = []
    cp_weights = pool_weights(cp_rows)

    # 6A) Real CPU collated DataLoader batches (B=2) for every (source, mode)
    font_fids = sorted(font_to_indices.keys())
    ti_f0, ri_f0 = _pick_font_pair(v9_ds, font_to_indices, font_fids[0], 0)
    ti_f1, ri_f1 = _pick_font_pair(v9_ds, font_to_indices, font_fids[1], 0)
    bcss_s = [i for i, r in enumerate(v9_ds.bcss_records) if "STROKE" in r["allowed_tasks"]][:2]
    bcss_r = [i for i, r in enumerate(v9_ds.bcss_records) if "REGION" in r["allowed_tasks"]][:2]
    mmh_t = [i for i, r in enumerate(v9_ds.mmh_records) if r.get("target_eligible")][:4]
    cp_bf = [i for i, r in enumerate(cp_rows) if r["has_bf"]][:2]
    cp_jt = [i for i, r in enumerate(cp_rows) if r["has_jt"]][:2]
    cp_full = [cp_bf[0], next(i for i, r in enumerate(cp_rows) if not r["has_bf"])]

    batch_specs: Dict[str, List[V9Draw]] = {
        "CP:BF": [V9Draw("cp", i, "BF", 10 + k, 24, 18, task="BF", mask_kind="bf_stage") for k, i in enumerate(cp_bf)],
        "CP:JT": [V9Draw("cp", i, "JT", 20 + k, 12, 18, task="JT", mask_kind="jt_comp") for k, i in enumerate(cp_jt)],
        "CP:FULL": [V9Draw("cp", i, "FULL", 30 + k, 24, 18, task="FULL", mask_kind="full") for k, i in enumerate(cp_full)],
        "FONT:FULL": [
            V9Draw("font", ti_f0, "FULL", 40, 10, 18, ri_f0, v9_ds.font_records[ri_f0]["record_id"], task="FULL", mask_kind="full"),
            V9Draw("font", ti_f1, "FULL", 41, 10, 18, ri_f1, v9_ds.font_records[ri_f1]["record_id"], task="FULL", mask_kind="full"),
        ],
        "FONT:PATCH": [
            V9Draw("font", ti_f0, "PATCH", 50, 10, 18, ri_f0, v9_ds.font_records[ri_f0]["record_id"], task="PATCH", mask_kind="patch"),
            V9Draw("font", ti_f1, "PATCH", 51, 10, 18, ri_f1, v9_ds.font_records[ri_f1]["record_id"], task="PATCH", mask_kind="patch"),
        ],
        "BCSS:STROKE": [V9Draw("bcss", i, "STROKE", 60 + k, 4, 18, task="STROKE", mask_kind="stroke") for k, i in enumerate(bcss_s)],
        "BCSS:REGION": [V9Draw("bcss", i, "REGION", 70 + k, 4, 18, task="REGION", mask_kind="region") for k, i in enumerate(bcss_r)],
        "MMH:STROKE": [
            V9Draw("mmh", mmh_t[0], "STROKE", 80, 6, 18, mmh_t[2], v9_ds.mmh_records[mmh_t[2]]["record_id"], task="STROKE", mask_kind="stroke"),
            V9Draw("mmh", mmh_t[1], "STROKE", 81, 6, 18, mmh_t[3], v9_ds.mmh_records[mmh_t[3]]["record_id"], task="STROKE", mask_kind="stroke"),
        ],
    }

    cpu_batches_summary: Dict[str, Any] = {}
    for label, draws in batch_specs.items():
        loader = DataLoader(v9_ds, sampler=draws, batch_size=2, num_workers=0, drop_last=False)
        batch = next(iter(loader))
        src_name, task_name = label.split(":")
        src_l = src_name.lower()
        ok = (
            tuple(batch["image"].shape) == (2, 3, 896, 448)
            and tuple(batch["target"].shape) == (2, 3, 896, 448)
            and tuple(batch["valid"].shape) == (2, 3, 896, 448)
            and tuple(batch["mask"].shape) == (2, 56, 28)
            and batch["mask"].dtype == torch.bool
            and torch.isfinite(batch["image"]).all().item()
            and torch.isfinite(batch["target"]).all().item()
            and list(batch["source"]) == [src_l, src_l]
            and list(batch["task"]) == [task_name, task_name]
        )
        if src_l in ("font", "bcss", "mmh"):
            ok = ok and all(bool(x) for x in batch["is_replay"].tolist()) and not any(bool(x) for x in batch["has_bf"].tolist()) and not any(bool(x) for x in batch["has_jt"].tolist())
        if src_l == "bcss":
            up_src_min = min(int(_denorm_u8(batch["image"][b, :, :448, :]).min()) for b in range(2))
            up_tgt_min = min(int(_denorm_u8(batch["target"][b, :, :448, :]).min()) for b in range(2))
            ok = ok and up_src_min == 255 and up_tgt_min == 255 and not batch["mask"][:, :28, :].any().item()
        if not ok:
            violations.append(f"CPU batch check failed for {label}")
        cpu_batches_summary[label] = {
            "passed": bool(ok),
            "image_shape": list(batch["image"].shape),
            "mask_shape": list(batch["mask"].shape),
            "image_min_max": [round(float(batch["image"].min()), 4), round(float(batch["image"].max()), 4)],
            "is_replay": [bool(x) for x in batch["is_replay"].tolist()],
            "has_bf": [bool(x) for x in batch["has_bf"].tolist()],
            "has_jt": [bool(x) for x in batch["has_jt"].tolist()],
        }

    # 6B) 10-update pure sampling statistics (640 draws) for Stage 1 (50/35/5/10) & Stage 2 (85/10/5/0)
    s10_st1 = V9MultiSourceSampler(
        cp_rows, cp_weights,
        font_records=v9_ds.font_records, bcss_records=v9_ds.bcss_records, mmh_records=v9_ds.mmh_records,
        seed=seed, mode_cycle=FULL40_CYCLE, microbatch_size=2, update_size=64,
        allow_jt_only_full=True, pair_mode="b2", b2_group_fraction=0.25,
        source_ratios=(0.50, 0.35, 0.05, 0.10), font_patch_fraction=0.5,
    )
    s10_st1.begin(0, 640)
    st1_10_src = Counter(d.source for d in s10_st1.plan)
    st1_10_task = Counter(f"{d.source}:{d.task}" for d in s10_st1.plan)
    st1_10_b2_grouped = sum(1 for d in s10_st1.plan if d.group_id is not None)
    if dict(st1_10_src) != {"cp": 320, "font": 224, "bcss": 32, "mmh": 64}:
        violations.append(f"10-update Stage-1 source quota mismatch: {dict(st1_10_src)}")
    if (st1_10_task["cp:BF"], st1_10_task["cp:JT"], st1_10_task["cp:FULL"]) != (128, 64, 128):
        violations.append(f"10-update Stage-1 CP mode quota mismatch: {dict(st1_10_task)}")
    if (st1_10_task["font:FULL"], st1_10_task["font:PATCH"]) != (112, 112):
        violations.append(f"10-update Stage-1 FONT task quota mismatch: {dict(st1_10_task)}")
    if st1_10_b2_grouped != 32:
        violations.append(f"10-update Stage-1 B2 grouped count expected 32, got {st1_10_b2_grouped}")

    s10_st2 = V9MultiSourceSampler(
        cp_rows, cp_weights,
        font_records=v9_ds.font_records, bcss_records=v9_ds.bcss_records, mmh_records=v9_ds.mmh_records,
        seed=seed, mode_cycle=FULL40_CYCLE, microbatch_size=2, update_size=64,
        allow_jt_only_full=True, pair_mode="standard",
        source_ratios=(0.85, 0.10, 0.05, 0.0), font_patch_fraction=0.5,
    )
    s10_st2.begin(0, 640)
    st2_10_src = Counter(d.source for d in s10_st2.plan)
    if dict(st2_10_src) != {"cp": 544, "font": 64, "bcss": 32}:
        violations.append(f"10-update Stage-2 source quota mismatch: {dict(st2_10_src)}")

    ten_update_stats = {
        "stage1_640_sources": dict(st1_10_src),
        "stage1_640_tasks": dict(sorted(st1_10_task.items())),
        "stage1_640_b2_grouped": st1_10_b2_grouped,
        "stage2_640_sources": dict(st2_10_src),
    }

    # 6C) Complete 80-epoch simulation for B0, B1, B2, B2c, R1, M0, M1
    sim_configs = [
        ("B0", dict(allow_jt_only_full=False, pair_mode="standard", b2_group_fraction=0.0, source_ratios=(1.0, 0.0, 0.0, 0.0))),
        ("B1", dict(allow_jt_only_full=True, pair_mode="standard", b2_group_fraction=0.0, source_ratios=(1.0, 0.0, 0.0, 0.0))),
        ("B2", dict(allow_jt_only_full=True, pair_mode="b2", b2_group_fraction=0.25, source_ratios=(1.0, 0.0, 0.0, 0.0))),
        ("B2c", dict(allow_jt_only_full=True, pair_mode="b2c", b2_group_fraction=0.25, source_ratios=(1.0, 0.0, 0.0, 0.0))),
        ("R1", dict(allow_jt_only_full=True, pair_mode="standard", b2_group_fraction=0.0, source_ratios=(0.75, 0.25, 0.0, 0.0))),
        ("M0", dict(allow_jt_only_full=True, pair_mode="standard", b2_group_fraction=0.0, source_ratios=(0.50, 0.35, 0.05, 0.10))),
        (
            "M1",
            dict(
                allow_jt_only_full=True,
                pair_mode="standard",
                b2_group_fraction=0.0,
                source_ratios=(0.50, 0.35, 0.05, 0.10),
                stage2_start_epoch=50,
                stage2_source_ratios=(0.85, 0.10, 0.05, 0.0),
            ),
        ),
    ]

    raw_sims: Dict[str, Dict[str, Any]] = {}
    for rname, kw in sim_configs:
        res = _simulate_80_epochs_recipe(
            rname,
            cp_rows,
            cp_weights,
            v9_ds.font_records,
            v9_ds.bcss_records,
            v9_ds.mmh_records,
            seed=seed,
            **kw,
        )
        raw_sims[rname] = res
        if res["updates"] != {"ep29": 488, "ep49": 813, "ep79": 1300}:
            violations.append(f"80ep:{rname} update milestones mismatch: {res['updates']}")
        if not res["ddp_2gpu_parity"]:
            violations.append(f"80ep:{rname} 2-GPU DDP shard mismatch")
        if not res["window_weight_sum_1_ok"]:
            violations.append(f"80ep:{rname} window weight sum != 1.0")
        if not res["win_bf_active_exact_ok"]:
            violations.append(f"80ep:{rname} win_bf_active_count mismatch")

    # Recipe-specific strict assertions
    if raw_sims["B0"]["jt_only_in_cp_full_draws"] != 0:
        violations.append(f"B0 leaked jt_only into FULL: {raw_sims['B0']['jt_only_in_cp_full_draws']}")
    if raw_sims["B1"]["jt_only_in_cp_full_draws"] <= 0:
        violations.append("B1 never drew jt_only in FULL")
    if raw_sims["B2"]["b2_stats"]["reunion_rate"] != 1.0:
        violations.append(f"B2 reunion_rate != 1.0: {raw_sims['B2']['b2_stats']['reunion_rate']}")
    if raw_sims["B2c"]["b2_stats"]["reunion_rate"] != 0.0:
        violations.append(f"B2c reunion_rate != 0.0: {raw_sims['B2c']['b2_stats']['reunion_rate']}")

    # B2 vs B2c per-epoch multiset equality on checked epochs
    key_fn = lambda d: (d.source, d.index, d.ref_index, d.ref_id, d.mode, d.task, d.seed, d.group_id)
    b2_b2c_multiset_ok = True
    for ep in (0, 1, 2, 49, 50, 51):
        if Counter(key_fn(d) for d in raw_sims["B2"]["_epoch_plans"][ep]) != Counter(
            key_fn(d) for d in raw_sims["B2c"]["_epoch_plans"][ep]
        ):
            b2_b2c_multiset_ok = False
            violations.append(f"B2 vs B2c multiset mismatch at ep{ep}")

    # M1 stage2 hard stop MMH=0 & ep00-49 identical to M0
    if raw_sims["M1"]["stage2_ep50_79_counts"]["mmh"] != 0:
        violations.append(f"M1 stage2 MMH != 0: {raw_sims['M1']['stage2_ep50_79_counts']['mmh']}")
    if raw_sims["M0"]["_epoch_plans"][49] != raw_sims["M1"]["_epoch_plans"][49]:
        violations.append("M0 and M1 diverged before ep50")

    # ep49 checkpoint resume & M0->M1 fork exact parity check
    s_m0_resumed = V9MultiSourceSampler(
        cp_rows, cp_weights,
        font_records=v9_ds.font_records, bcss_records=v9_ds.bcss_records, mmh_records=v9_ds.mmh_records,
        seed=seed, mode_cycle=FULL40_CYCLE, microbatch_size=2, update_size=64,
        allow_jt_only_full=True, pair_mode="standard", b2_group_fraction=0.0,
        source_ratios=(0.50, 0.35, 0.05, 0.10), font_patch_fraction=0.5,
    )
    s_m0_resumed.load_state_dict(raw_sims["M0"]["_ep49_state"], allow_stage2_fork=False)
    m0_resume_ok = True
    for ep in (50, 51):
        sz = epoch_draw_count(ep, 1040, 64)
        s_m0_resumed.begin(ep, sz)
        if s_m0_resumed.plan != raw_sims["M0"]["_epoch_plans"][ep]:
            m0_resume_ok = False
            violations.append(f"M0 ep49 resume mismatch at ep{ep}")
        s_m0_resumed.advance(sz)

    s_m1_forked = V9MultiSourceSampler(
        cp_rows, cp_weights,
        font_records=v9_ds.font_records, bcss_records=v9_ds.bcss_records, mmh_records=v9_ds.mmh_records,
        seed=seed, mode_cycle=FULL40_CYCLE, microbatch_size=2, update_size=64,
        allow_jt_only_full=True, pair_mode="standard", b2_group_fraction=0.0,
        source_ratios=(0.50, 0.35, 0.05, 0.10), font_patch_fraction=0.5,
        stage2_start_epoch=50, stage2_source_ratios=(0.85, 0.10, 0.05, 0.0),
    )
    s_m1_forked.load_state_dict(raw_sims["M0"]["_ep49_state"], allow_stage2_fork=True)
    m1_fork_ok = True
    for ep in (50, 51):
        sz = epoch_draw_count(ep, 1040, 64)
        s_m1_forked.begin(ep, sz)
        if s_m1_forked.plan != raw_sims["M1"]["_epoch_plans"][ep]:
            m1_fork_ok = False
            violations.append(f"M1 ep49 fork-from-M0 mismatch at ep{ep}")
        s_m1_forked.advance(sz)

    # Strip internal fields before serializing
    clean_sims = {
        k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")}
        for k, v in raw_sims.items()
    }
    sim_report = {
        "schema": "fontify-v9-a7-80ep-sim-v1",
        "generated_at_cst": now_cst_str(),
        "seed": seed,
        "ten_update_stats": ten_update_stats,
        "cross_checks": {
            "b2_vs_b2c_multiset_exact": b2_b2c_multiset_ok,
            "m0_ep49_resume_ep50_51_exact": m0_resume_ok,
            "m1_ep49_fork_from_m0_ep50_51_exact": m1_fork_ok,
            "m1_stage2_mmh_draws": raw_sims["M1"]["stage2_ep50_79_counts"]["mmh"],
        },
        "recipes": clean_sims,
    }
    sim_path = audit_dir / "a7_80ep_simulation.json"
    write_json(sim_path, sim_report)

    return {
        "passed": len(violations) == 0,
        "violations": violations,
        "details": {
            "cpu_batches": cpu_batches_summary,
            "ten_update_stats": ten_update_stats,
            "cross_checks": sim_report["cross_checks"],
            "simulation_json": str(sim_path.resolve()),
            "recipes_summary": {
                k: {
                    "updates": v["updates"],
                    "source_shares_total": v["source_shares_total"],
                    "stage1_shares": v["stage1_ep00_49_shares"],
                    "stage2_shares": v["stage2_ep50_79_shares"],
                    "cp_repeat_rate": v["coverage_and_repeat"]["cp"]["repeat_rate"],
                    "b2_reunion_rate": v["b2_stats"]["reunion_rate"],
                    "ddp_2gpu_parity": v["ddp_2gpu_parity"],
                }
                for k, v in clean_sims.items()
            },
        },
    }


# ---------------------------------------------------------------------------
# Check 7: Cross-root migration byte-for-byte parity
# ---------------------------------------------------------------------------

def check_7_cross_root_migration(
    pkg_dir: Path,
    roots: Mapping[str, Path],
    v9_ds_orig: V9Dataset,
    cp_rows: Sequence[Mapping[str, Any]],
    *,
    seed: int = 20261212,
) -> Dict[str, Any]:
    violations: List[str] = []
    cp_weights = pool_weights(cp_rows)

    def _run_first_window(v9_ds: V9Dataset) -> List[Dict[str, Any]]:
        sampler = V9MultiSourceSampler(
            v9_ds.cp_dataset.pairs,
            cp_weights,
            font_records=v9_ds.font_records,
            bcss_records=v9_ds.bcss_records,
            mmh_records=v9_ds.mmh_records,
            seed=seed,
            mode_cycle=FULL40_CYCLE,
            microbatch_size=2,
            update_size=64,
            allow_jt_only_full=True,
            pair_mode="b2",
            b2_group_fraction=0.25,
            source_ratios=(0.50, 0.35, 0.05, 0.10),
            font_patch_fraction=0.5,
            no_self_pair=True,
        )
        sampler.begin(0, 64)
        fingerprints: List[Dict[str, Any]] = []
        for d in sampler.plan:
            item = v9_ds[d]
            fingerprints.append(
                {
                    "draw_id": d.draw_id,
                    "source": d.source,
                    "task": d.task,
                    "target_id": item["sample_key"],
                    "draw_ref_id": d.ref_id,
                    "ref_id": item["reference_id"],
                    "mask_sha256": _sha256_array(item["mask"].cpu().numpy()),
                    "image_sha256": _sha256_array(item["image"].cpu().numpy().astype(np.float32)),
                    "target_sha256": _sha256_array(item["target"].cpu().numpy().astype(np.float32)),
                }
            )
        return fingerprints

    fp_orig = _run_first_window(v9_ds_orig)

    tmp_dir_path: Path | None = None
    with tempfile.TemporaryDirectory(prefix="v9_a7_migration_") as tmp:
        tmp_dir_path = Path(tmp)
        alt_roots: Dict[str, Path] = {}
        for alias, target_p in roots.items():
            link_p = tmp_dir_path / f"relocated_{alias}"
            os.symlink(str(Path(target_p).resolve()), str(link_p))
            alt_roots[alias] = link_p

        alt_pkg = alt_roots["pkg_root"]
        alt_cp_root = alt_roots["cp_root"]
        mask_gen = MaskingGenerator((56, 28), 784, max_num_patches=392)
        alt_cp_ds = V7TrainDataset(
            alt_cp_root,
            [alt_cp_root / "train_json_dual_complete/train_dual.json"],
            alt_cp_root / "dual_targets_complete",
            mask_gen,
            no_self_pair=True,
            allow_jt_only_full=True,
            verify_sources=False,
        )
        # Share already-loaded font/bcss/mmh record lists with identical manifest contents
        # while verifying path resolution through alt_roots!
        alt_v9_ds = V9Dataset(
            alt_cp_ds,
            pkg_dir=alt_pkg,
            roots=alt_roots,
            font_records=v9_ds_orig.font_records,
            bcss_records=v9_ds_orig.bcss_records,
            mmh_records=v9_ds_orig.mmh_records,
        )
        # Also verify dataset.json loads cleanly via relocated pkg_root
        if alt_v9_ds.dataset_meta.get("build_id") != v9_ds_orig.dataset_meta.get("build_id"):
            violations.append("Relocated pkg_root dataset.json build_id mismatch")

        fp_mig = _run_first_window(alt_v9_ds)

    cleaned_up = tmp_dir_path is not None and not tmp_dir_path.exists()
    if not cleaned_up:
        violations.append(f"Temporary symlink directory not cleaned up: {tmp_dir_path}")

    matched = 0
    for idx, (a, b) in enumerate(zip(fp_orig, fp_mig)):
        if a == b:
            matched += 1
        else:
            diffs = [k for k in a if a[k] != b[k]]
            violations.append(f"Migration parity mismatch at draw #{idx} ({a['draw_id']}): {diffs}")

    src_breakdown = dict(Counter(f"{x['source']}:{x['task']}" for x in fp_orig))
    return {
        "passed": len(violations) == 0,
        "violations": violations,
        "details": {
            "draws_compared": len(fp_orig),
            "byte_exact_matches": matched,
            "sources_tasks_covered": src_breakdown,
            "temp_symlink_cleaned_up": cleaned_up,
            "first_draw_sample": fp_orig[0] if fp_orig else None,
        },
    }


# ---------------------------------------------------------------------------
# Check 8: Forward hidden-region substitution zero-leak + frozen teacher zero-grad
# ---------------------------------------------------------------------------

def _run_frozen_teacher_zero_grad_check(
    v9_ds: V9Dataset,
    cp_root: Path,
    teacher_dir: Path,
    device: torch.device,
) -> Dict[str, Any]:
    violations: List[str] = []
    if not teacher_dir.is_dir():
        return {
            "status": "FAILED",
            "passed": False,
            "violations": [f"Teacher directory missing: {teacher_dir}"],
        }

    t_sha = hash_files(weight_files(teacher_dir))
    if t_sha != V3_TEACHER_SHA256:
        violations.append(f"Teacher SHA-256 mismatch: {t_sha} != {V3_TEACHER_SHA256}")

    teacher = FrozenStrokeRegions(teacher_dir, cp_root, capture_matched=True, bf_only=True)
    teacher._ensure_pipeline(device)

    if hasattr(teacher.pipeline, "model"):
        nets = (*teacher.pipeline.model.base.models, teacher.pipeline.model.branch)
    else:
        nets = tuple(teacher.pipeline.models)

    params = [p for n in nets for p in n.parameters()]
    if any(n.training for n in nets):
        violations.append("One or more frozen teacher networks are in training mode")
    if any(p.requires_grad for p in params):
        violations.append("One or more frozen teacher parameters have requires_grad=True")

    # Run a real CP FULL (has_bf=True) sample through teacher + backprop dummy loss on pred
    bf_idx = next(i for i, r in enumerate(v9_ds.cp_dataset.pairs) if r["has_bf"])
    loader = DataLoader(
        v9_ds,
        sampler=[V9Draw("cp", bf_idx, "FULL", 20261212, 1, 1, task="FULL", mask_kind="full")],
        batch_size=1,
        num_workers=0,
    )
    batch = next(iter(loader))
    target = batch["target"].to(device)
    pred = (target.detach().clone() * 0.95).requires_grad_(True)
    labels = {
        "has_bf": batch["has_bf"],
        "stroke_reference": batch["stroke_reference"],
    }
    domains = teacher(pred, target, labels)
    # Generator gets gradient on the extracted BF domain, teacher parameters must stay untouched (grad is None)
    dummy_loss = (pred[:, :, 448:, :] * domains.bf.float()).mean()
    dummy_loss.backward()

    if pred.grad is None or not torch.isfinite(pred.grad).all():
        violations.append("Dummy generator backward did not produce finite pred.grad")
    grad_non_none = sum(1 for p in params if p.grad is not None)
    if grad_non_none > 0:
        violations.append(f"{grad_non_none} frozen teacher parameters accumulated non-None gradients")
    if any(p.requires_grad for p in params):
        violations.append("Frozen teacher requires_grad mutated after forward/backward")

    return {
        "status": "PASS" if not violations else "FAIL",
        "passed": len(violations) == 0,
        "violations": violations,
        "teacher_sha256": t_sha,
        "teacher_nets": len(nets),
        "teacher_param_tensors": len(params),
        "any_requires_grad": any(p.requires_grad for p in params),
        "any_grad_non_none": grad_non_none > 0,
        "any_net_training": any(n.training for n in nets),
        "bf_domain_px": int(domains.bf.sum().item()),
    }


def check_8_forward_and_teacher(
    v9_ds: V9Dataset,
    cp_root: Path,
    font_to_indices: Mapping[str, List[int]],
    *,
    check_forward_model: bool,
    ckpt_path: Path | None,
    teacher_dir: Path,
    device: torch.device,
) -> Dict[str, Any]:
    # 8A) Frozen teacher zero-grad check (works on CPU without timm!)
    teacher_res = _run_frozen_teacher_zero_grad_check(v9_ds, cp_root, teacher_dir, device)

    # 8B) Generator forward hidden-region substitution zero-leak test
    has_timm = importlib.util.find_spec("timm") is not None
    if not check_forward_model:
        if not has_timm:
            return {
                "status": "deferred_to_gpu_env_missing_timm",
                "passed": None if teacher_res["passed"] else False,
                "mandatory_local_ok": bool(teacher_res["passed"]),
                "violations": list(teacher_res["violations"]),
                "details": {
                    "teacher_zero_grad_check": teacher_res,
                    "generator_forward_zero_leak": {
                        "status": "deferred_to_gpu_env_missing_timm",
                        "passed": None,
                        "reason": (
                            "Module 'timm' is not installed in local CPU environment; cannot import models_train.py. "
                            "Re-run on 36196 GPU server with --check-forward-model --ckpt <ckpt> --teacher <teacher_dir>."
                        ),
                    },
                },
            }
        return {
            "status": "not_requested_pass_flag_to_run",
            "passed": None if teacher_res["passed"] else False,
            "mandatory_local_ok": bool(teacher_res["passed"]),
            "violations": list(teacher_res["violations"]),
            "details": {
                "teacher_zero_grad_check": teacher_res,
                "generator_forward_zero_leak": {
                    "status": "not_requested",
                    "passed": None,
                    "reason": "Pass --check-forward-model --ckpt <path> to execute forward hidden-region leak test.",
                },
            },
        }

    if not has_timm:
        violations = list(teacher_res["violations"]) + [
            "--check-forward-model was explicitly requested, but required module 'timm' is not installed in this environment (fail-closed)."
        ]
        return {
            "status": "FAIL_MISSING_TIMM",
            "passed": False,
            "mandatory_local_ok": False,
            "violations": violations,
            "details": {
                "teacher_zero_grad_check": teacher_res,
                "generator_forward_zero_leak": {
                    "status": "FAIL_MISSING_TIMM",
                    "passed": False,
                    "reason": (
                        "--check-forward-model was explicitly requested, but 'timm' is missing; "
                        "refusing to silently pass (fail-closed)."
                    ),
                },
            },
        }

    violations = list(teacher_res["violations"])
    if ckpt_path is None or not ckpt_path.is_file():
        violations.append(f"--check-forward-model requires an existing --ckpt file (got {ckpt_path})")
        return {
            "status": "FAIL",
            "passed": False,
            "mandatory_local_ok": False,
            "violations": violations,
            "details": {"teacher_zero_grad_check": teacher_res},
        }

    from tools.eval_v9_diag import load_model_for_diag

    model, model_meta = load_model_for_diag(ckpt_path, device)
    model.eval()

    mean_t = torch.tensor(MEAN, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    std_t = torch.tensor(STD, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    white_norm = (1.0 - mean_t) / std_t

    # Build 1 real sample per (source, mode) across all 8 paths
    cp_bf_i = next(i for i, r in enumerate(v9_ds.cp_dataset.pairs) if r["has_bf"])
    cp_jt_i = next(i for i, r in enumerate(v9_ds.cp_dataset.pairs) if r["has_jt"])
    f0 = sorted(font_to_indices.keys())[0]
    ti_f, ri_f = _pick_font_pair(v9_ds, font_to_indices, f0, 0)
    bcss_s_i = next(i for i, r in enumerate(v9_ds.bcss_records) if "STROKE" in r["allowed_tasks"])
    bcss_r_i = next(i for i, r in enumerate(v9_ds.bcss_records) if "REGION" in r["allowed_tasks"])
    mmh_t = [i for i, r in enumerate(v9_ds.mmh_records) if r.get("target_eligible")][:2]

    probe_draws = [
        ("CP:BF", V9Draw("cp", cp_bf_i, "BF", 101, task="BF", mask_kind="bf_stage")),
        ("CP:JT", V9Draw("cp", cp_jt_i, "JT", 102, task="JT", mask_kind="jt_comp")),
        ("CP:FULL", V9Draw("cp", cp_bf_i, "FULL", 103, task="FULL", mask_kind="full")),
        ("FONT:FULL", V9Draw("font", ti_f, "FULL", 104, ref_index=ri_f, ref_id=v9_ds.font_records[ri_f]["record_id"], task="FULL", mask_kind="full")),
        ("FONT:PATCH", V9Draw("font", ti_f, "PATCH", 105, ref_index=ri_f, ref_id=v9_ds.font_records[ri_f]["record_id"], task="PATCH", mask_kind="patch")),
        ("BCSS:STROKE", V9Draw("bcss", bcss_s_i, "STROKE", 106, task="STROKE", mask_kind="stroke")),
        ("BCSS:REGION", V9Draw("bcss", bcss_r_i, "REGION", 107, task="REGION", mask_kind="region")),
        ("MMH:STROKE", V9Draw("mmh", mmh_t[0], "STROKE", 108, ref_index=mmh_t[1], ref_id=v9_ds.mmh_records[mmh_t[1]]["record_id"], task="STROKE", mask_kind="stroke")),
    ]

    gen_results: Dict[str, Any] = {}
    tol = 1e-5
    with torch.no_grad():
        for label, d in probe_draws:
            item = v9_ds[d]
            img = item["image"].unsqueeze(0).to(device)
            tgt = item["target"].unsqueeze(0).to(device)
            mask = item["mask"].unsqueeze(0).to(device)  # [1, 56, 28]
            mask_flat = mask.flatten(1)
            pix_mask = (
                mask.repeat_interleave(16, dim=1)
                .repeat_interleave(16, dim=2)
                .unsqueeze(1)
                .expand_as(tgt)
            )
            tgt_white = torch.where(pix_mask, white_norm.expand_as(tgt), tgt)
            gen_rng = torch.Generator(device=device).manual_seed(20261212)
            noise = torch.randn(tgt.shape, generator=gen_rng, device=device, dtype=tgt.dtype)
            tgt_noise = torch.where(pix_mask, noise, tgt)

            pred_orig = model.forward_decoder(model.forward_encoder(img, tgt, mask_flat))
            pred_white = model.forward_decoder(model.forward_encoder(img, tgt_white, mask_flat))
            pred_noise = model.forward_decoder(model.forward_encoder(img, tgt_noise, mask_flat))

            diff_white = float((pred_orig - pred_white).abs().max().item())
            diff_noise = float((pred_orig - pred_noise).abs().max().item())
            ok = diff_white < tol and diff_noise < tol

            entry: Dict[str, Any] = {
                "record_id": item["sample_key"],
                "max_abs_diff_white": diff_white,
                "max_abs_diff_noise": diff_noise,
            }
            if d.task == "FULL":
                pf_orig = model.predict_full(img, tgt)[:, :, 448:, :]
                pf_white = model.predict_full(img, tgt_white)[:, :, 448:, :]
                pf_noise = model.predict_full(img, tgt_noise)[:, :, 448:, :]
                pf_dw = float((pf_orig - pf_white).abs().max().item())
                pf_dn = float((pf_orig - pf_noise).abs().max().item())
                entry["predict_full_lower_diff_white"] = pf_dw
                entry["predict_full_lower_diff_noise"] = pf_dn
                ok = ok and pf_dw < tol and pf_dn < tol

            entry["passed"] = ok
            gen_results[label] = entry
            if not ok:
                violations.append(f"Forward hidden-region leak in {label} ({item['sample_key']}): {entry}")

    all_ok = len(violations) == 0
    return {
        "status": "PASS" if all_ok else "FAIL",
        "passed": all_ok,
        "mandatory_local_ok": all_ok,
        "violations": violations,
        "details": {
            "model_meta": model_meta,
            "tolerance": tol,
            "teacher_zero_grad_check": teacher_res,
            "generator_forward_zero_leak": {
                "status": "PASS" if all(v["passed"] for v in gen_results.values()) else "FAIL",
                "passed": all(v["passed"] for v in gen_results.values()),
                "per_mode": gen_results,
            },
        },
    }


# ---------------------------------------------------------------------------
# Fast streaming reader for records/font.jsonl
# ---------------------------------------------------------------------------

def _scan_font_jsonl_once(font_jsonl_path: Path) -> Tuple[List[Dict[str, Any]], Dict[str, Any], Dict[str, List[int]]]:
    """Read 713k records/font.jsonl once, collecting both slim records and full audit indices."""
    font_rows: List[Dict[str, Any]] = []
    record_ids_set: set[str] = set()
    duplicate_ids: List[str] = []
    chars_set: set[str] = set()
    target_paths_set: set[str] = set()
    font_folders_set: set[str] = set()
    non_train_split_ids: List[str] = []
    bad_meta_ids: List[str] = []
    path_triples: List[Tuple[str, str, str]] = []
    font_to_indices: Dict[str, List[int]] = defaultdict(list)
    font_to_chars: Dict[str, set[str]] = defaultdict(set)
    decode_samples: List[Tuple[str, str]] = []
    decode_per_font: Counter[str] = Counter()
    sparse_indices: List[int] = []

    with font_jsonl_path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            rid = r["record_id"]
            if rid in record_ids_set:
                duplicate_ids.append(rid)
            else:
                record_ids_set.add(rid)
            ch = r["character"]
            fid = r["style_id"]
            tpath = r["target_path"]
            folder = r.get("provenance", {}).get("font_folder", "")
            chars_set.add(ch)
            target_paths_set.add(tpath)
            if folder:
                font_folders_set.add(folder)
            if not tpath.startswith("font_root:train/chinese/"):
                non_train_split_ids.append(rid)
            if (
                r.get("has_bf") is not False
                or r.get("has_jt") is not False
                or r.get("is_replay") is not True
                or r.get("allowed_tasks") != ["FULL", "PATCH"]
                or not r.get("target_eligible")
                or not r.get("ref_eligible")
            ):
                bad_meta_ids.append(rid)

            rel_tail = tpath.split(":", 1)[1] if ":" in tpath else tpath
            parts = rel_tail.split("/")
            path_triples.append((parts[-2] if len(parts) >= 2 else folder, parts[-1], rid))
            font_to_indices[fid].append(idx)
            font_to_chars[fid].add(ch)
            if decode_per_font[fid] < 2:
                decode_per_font[fid] += 1
                decode_samples.append((rid, tpath))
            if "sparse_ink_lt_1pct" in (r.get("quality_flags") or ()):
                sparse_indices.append(idx)

            # Keep only fields needed by V9Dataset & V9MultiSourceSampler to stay lean in RAM
            font_rows.append(
                {
                    "record_id": rid,
                    "source": "font",
                    "character": ch,
                    "style_id": fid,
                    "src_path": r["src_path"],
                    "target_path": tpath,
                    "allowed_tasks": r["allowed_tasks"],
                    "ref_eligible": r["ref_eligible"],
                    "target_eligible": r["target_eligible"],
                    "provenance": {
                        "font_folder": folder,
                        "orig_size": r.get("provenance", {}).get("orig_size"),
                    },
                }
            )

    single_char_fonts = [fid for fid, cs in font_to_chars.items() if len(cs) < 2]
    stats = {
        "total_rows": len(font_rows),
        "unique_fonts": len(font_to_indices),
        "unique_chars": len(chars_set),
        "record_ids_set": record_ids_set,
        "duplicate_ids": duplicate_ids,
        "chars_set": chars_set,
        "target_paths_set": target_paths_set,
        "font_folders_set": font_folders_set,
        "non_train_split_ids": non_train_split_ids,
        "bad_meta_ids": bad_meta_ids,
        "single_char_fonts": single_char_fonts,
        "path_triples": path_triples,
        "decode_samples": decode_samples,
        "sparse_indices": sparse_indices,
        "missing_target_ids": [],
        "missing_src_ids": [],
    }
    return font_rows, stats, font_to_indices


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="Path to v9 dataset package dir.")
    parser.add_argument("--roots", type=Path, required=True, help="Path to roots JSON config.")
    parser.add_argument("--out-audit", type=Path, required=True, help="Audit output directory.")
    parser.add_argument("--out-preview", type=Path, required=True, help="User-facing 4-source preview PNG path.")
    parser.add_argument("--check-forward-model", action="store_true", help="Run generator forward hidden-region zero-leak check.")
    parser.add_argument("--ckpt", type=Path, default=None, help="Generator checkpoint for --check-forward-model.")
    parser.add_argument(
        "--teacher",
        type=Path,
        default=REPO_ROOT / "stroke_extraction/weights_v3_ep30",
        help="Frozen StrokeExtraction v3 ep30 directory.",
    )
    parser.add_argument("--device", default="cpu", help="Device for check 8 (cpu or cuda).")
    parser.add_argument("--seed", type=int, default=20261212, help="Deterministic seed.")
    args = parser.parse_args(argv)

    t_start = time.perf_counter()
    started_at = now_cst_str()
    pkg_dir = args.dataset.resolve()
    roots = load_roots_from_config(args.roots.resolve(), pkg_root=pkg_dir)
    cp_root = roots["cp_root"]
    audit_dir = args.out_audit.resolve()
    audit_dir.mkdir(parents=True, exist_ok=True)
    preview_path = args.out_preview.resolve()

    print(f"[check_v9_data] start={started_at} CST | dataset={pkg_dir}", flush=True)
    dataset_meta = read_json(pkg_dir / "dataset.json")
    train_rows = read_json(cp_root / "train_json_dual_complete/train_dual.json")
    cp_rows = read_jsonl(pkg_dir / "records/cp.jsonl")
    bcss_rows = read_jsonl(pkg_dir / "records/bcss.jsonl")
    mmh_rows = read_jsonl(pkg_dir / "records/mmh.jsonl")

    t_f = time.perf_counter()
    font_rows, font_stats, font_to_indices = _scan_font_jsonl_once(pkg_dir / "records/font.jsonl")
    print(f"[load] streamed font.jsonl ({len(font_rows):,} rows) in {time.perf_counter() - t_f:.2f}s", flush=True)

    # Construct real V7TrainDataset + V9Dataset
    mask_gen = MaskingGenerator((56, 28), 784, max_num_patches=392)
    cp_ds = V7TrainDataset(
        cp_root,
        [cp_root / "train_json_dual_complete/train_dual.json"],
        cp_root / "dual_targets_complete",
        mask_gen,
        no_self_pair=True,
        allow_jt_only_full=True,
        verify_sources=False,
    )
    v9_ds = V9Dataset(
        cp_ds,
        pkg_dir=pkg_dir,
        roots=roots,
        font_records=font_rows,
        bcss_records=bcss_rows,
        mmh_records=mmh_rows,
    )

    checks: Dict[str, Any] = {}
    timings: Dict[str, float] = {}

    for name, fn in (
        (
            "1_count_closure",
            lambda: check_1_count_closure(
                pkg_dir, roots, audit_dir, dataset_meta, train_rows, cp_rows, bcss_rows, mmh_rows, font_stats
            ),
        ),
        (
            "2_data_isolation",
            lambda: check_2_data_isolation(pkg_dir, roots, train_rows, cp_rows, bcss_rows, mmh_rows, font_stats),
        ),
        (
            "3_full_readability",
            lambda: check_3_full_readability(pkg_dir, roots, cp_rows, bcss_rows, mmh_rows, font_stats),
        ),
        (
            "4_geometry_and_masking",
            lambda: check_4_geometry_and_masking(
                v9_ds,
                font_to_indices,
                font_sparse_indices=font_stats["sparse_indices"],
                seed=args.seed,
            ),
        ),
        (
            "5_visual_inspection_cards",
            lambda: check_5_visual_inspection_cards(
                v9_ds, font_to_indices, cp_root, roots, audit_dir, preview_path, seed=args.seed
            ),
        ),
        (
            "6_training_and_80ep_sim",
            lambda: check_6_training_and_80ep_sim(v9_ds, train_rows, font_to_indices, audit_dir, seed=0),
        ),
        (
            "7_cross_root_migration",
            lambda: check_7_cross_root_migration(pkg_dir, roots, v9_ds, train_rows, seed=args.seed),
        ),
        (
            "8_forward_zero_leak_and_teacher",
            lambda: check_8_forward_and_teacher(
                v9_ds,
                cp_root,
                font_to_indices,
                check_forward_model=args.check_forward_model,
                ckpt_path=args.ckpt,
                teacher_dir=args.teacher,
                device=torch.device(args.device),
            ),
        ),
    ):
        ts = time.perf_counter()
        res = fn()
        dt = round(time.perf_counter() - ts, 3)
        timings[name] = dt
        checks[name] = res
        status_str = res.get("status") or ("PASS" if res["passed"] else "FAIL")
        print(f"[A7 {name}] {status_str} ({dt:.2f}s) | violations={len(res['violations'])}", flush=True)
        for v in res["violations"][:10]:
            print(f"    VIOLATION: {v}", flush=True)

    checks_1_to_7_pass = all(checks[k]["passed"] for k in list(checks)[:7])
    c8 = checks["8_forward_zero_leak_and_teacher"]
    c8_local_ok = bool(c8.get("mandatory_local_ok", False))
    all_passed = checks_1_to_7_pass and c8_local_ok

    timings["total_sec"] = round(time.perf_counter() - t_start, 3)
    report = {
        "schema": "fontify-v9-a7-audit-report-v1",
        "started_at_cst": started_at,
        "finished_at_cst": now_cst_str(),
        "dataset_version": dataset_meta.get("version"),
        "dataset_build_id": dataset_meta.get("build_id"),
        "dataset_dir": str(pkg_dir),
        "a7_local_check": "PASS" if all_passed else "FAIL",
        "forward_zero_leak_check": (
            "PASS"
            if c8.get("status") == "PASS"
            else ("PENDING_36196" if c8.get("status") == "deferred_to_gpu_env_missing_timm" else c8.get("status"))
        ),
        "timings_sec": timings,
        "checks": checks,
    }
    report_path = audit_dir / "a7_report.json"
    write_json(report_path, report)
    print(
        f"[check_v9_data] DONE ({timings['total_sec']:.2f}s) | "
        f"a7_local_check={report['a7_local_check']} | "
        f"forward_zero_leak_check={report['forward_zero_leak_check']} | "
        f"report={report_path}",
        flush=True,
    )
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
