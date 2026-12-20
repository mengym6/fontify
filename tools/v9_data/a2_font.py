"""A2: Full-scan raw multi-font library, deduplicate/quarantine tofu/template/repacks, and lock D2 eval."""

from __future__ import annotations

import hashlib
import json
import os
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Set, Tuple

import numpy as np
from PIL import Image

from util.v9_paths import encode_alias_path

from .common import (
    can_reuse_shard,
    composite_white_gray,
    portable_config_subset,
    save_shard_meta,
    sha256_bytes,
    sha256_file,
    sha256_json,
    sha256_text,
    stable_font_id,
    unicode_codepoint,
    unicode_hex,
    write_json,
)

# Deterministic thresholds calibrated on empirical probe of the 818+29 fonts
TEMPLATE_MIN_SHARED = 10
TEMPLATE_IOU_THR = 0.78
TEMPLATE_MAE_THR = 0.095
TEMPLATE_EXACT_THR = 0.50

US_REPACK_MIN_SHARED = 10
US_REPACK_EXACT_THR = 0.08
US_REPACK_EXACT_MAE_THR = 0.030
US_REPACK_IOU_THR = 0.90
US_REPACK_IOU_MAE_THR = 0.025

TRAIN_DUP_MIN_SHARED = 20
TRAIN_DUP_EXACT_THR = 0.80


def _bbox_norm_u8(arr: np.ndarray, fg_thr: int = 128, out: int = 32) -> np.ndarray | None:
    mask = arr < fg_thr
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    crop = Image.fromarray(arr[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1], mode="L")
    return np.asarray(crop.resize((out, out), Image.Resampling.BICUBIC), dtype=np.uint8)


def _pair_bbox_metrics(a: np.ndarray, b: np.ndarray, fg_thr: int = 128) -> Tuple[float, float]:
    m1 = a < fg_thr
    m2 = b < fg_thr
    union = int(np.count_nonzero(m1 | m2))
    iou = float(np.count_nonzero(m1 & m2) / max(union, 1))
    mae = float(np.abs(a.astype(np.float32) - b.astype(np.float32)).mean() / 255.0)
    return iou, mae


def _scan_src_chunk(args: Tuple[str, List[str], int, Set[str]]) -> Dict[str, Any]:
    src_root_str, filenames, fg_thr, norm_chars = args
    src_root = Path(src_root_str)
    valid: Dict[str, Dict[str, Any]] = {}
    rejected: Counter[str] = Counter()
    res_hist: Counter[str] = Counter()
    alpha_cnt = 0
    border_cnt = 0
    norms: Dict[str, bytes] = {}

    for fname in filenames:
        if not fname.endswith(".png") or len(fname[:-4]) != 1:
            rejected["invalid_filename"] += 1
            continue
        ch = fname[:-4]
        p = src_root / fname
        try:
            raw_bytes = p.read_bytes()
            raw_sha = sha256_bytes(raw_bytes)
            with Image.open(p) as im:
                w, h = im.size
                gray, has_alpha = composite_white_gray(im)
            arr = np.asarray(gray, dtype=np.uint8)
        except Exception:
            rejected["corrupt_image"] += 1
            continue

        res_hist[f"{w}x{h}"] += 1
        if has_alpha:
            alpha_cnt += 1
        ink = arr < fg_thr
        ink_px = int(np.count_nonzero(ink))
        total_px = int(w * h)
        if ink_px == 0 or ink_px == total_px:
            rejected["blank_white_or_black"] += 1
            continue
        border_touch = bool(ink[0, :].any() or ink[-1, :].any() or ink[:, 0].any() or ink[:, -1].any())
        if border_touch:
            border_cnt += 1
        pix_sha = sha256_bytes(arr.tobytes())
        valid[ch] = {
            "size": [w, h],
            "raw_sha256": raw_sha,
            "pix_sha256": pix_sha,
            "ink_px": ink_px,
            "border_touch": border_touch,
            "has_alpha": has_alpha,
        }
        if ch in norm_chars:
            bn = _bbox_norm_u8(arr, fg_thr=fg_thr, out=32)
            if bn is not None:
                norms[ch] = bn.tobytes()

    return {
        "valid": valid,
        "rejected": dict(rejected),
        "res_hist": dict(res_hist),
        "alpha_cnt": alpha_cnt,
        "border_cnt": border_cnt,
        "norms": norms,
    }


def _scan_font_folder_worker(
    args: Tuple[str, str, str, Set[str], Set[str], Set[str], int]
) -> Dict[str, Any]:
    """Scan every file in one font directory and return stats, valid entries, tofu rejections, and anchor norms."""
    split, folder_name, folder_path_str, blocked_chars, valid_src_chars, anchor_chars, fg_thr = args
    folder = Path(folder_path_str)
    font_id = stable_font_id(folder_name)

    first_reject: Counter[str] = Counter()
    extra_flags: Counter[str] = Counter()
    res_hist: Counter[str] = Counter()
    raw_file_count = 0
    alpha_cnt = 0
    border_cnt = 0

    candidates: List[Dict[str, Any]] = []
    pix_to_chars: Dict[str, List[str]] = defaultdict(list)
    blank_chars: List[str] = []

    entries = sorted(os.scandir(folder), key=lambda e: e.name)
    for e in entries:
        if e.name.startswith("."):
            continue
        if not e.is_file():
            continue
        raw_file_count += 1
        if not e.name.endswith(".png") or len(e.name[:-4]) != 1:
            first_reject["invalid_filename"] += 1
            continue
        ch = e.name[:-4]
        if ch in blocked_chars:
            first_reject["blocked_val107_char"] += 1
            continue
        if ch not in valid_src_chars:
            first_reject["missing_source_glyph"] += 1
            continue

        p = Path(e.path)
        try:
            raw_bytes = p.read_bytes()
            raw_sha = sha256_bytes(raw_bytes)
            with Image.open(p) as im:
                w, h = im.size
                gray, has_alpha = composite_white_gray(im)
            arr = np.asarray(gray, dtype=np.uint8)
        except Exception:
            first_reject["corrupt_image"] += 1
            continue

        res_hist[f"{w}x{h}"] += 1
        if has_alpha:
            alpha_cnt += 1
        ink = arr < fg_thr
        ink_px = int(np.count_nonzero(ink))
        total_px = int(w * h)
        if ink_px == 0 or ink_px == total_px:
            first_reject["blank_white_or_black"] += 1
            blank_chars.append(ch)
            continue

        border_touch = bool(ink[0, :].any() or ink[-1, :].any() or ink[:, 0].any() or ink[:, -1].any())
        if border_touch:
            border_cnt += 1
        ink_ratio = ink_px / max(total_px, 1)

        flags: List[str] = []
        if has_alpha:
            flags.append("has_alpha")
            extra_flags["has_alpha"] += 1
        if w != h:
            flags.append("non_square")
            extra_flags["non_square"] += 1
        if (w, h) != (64, 64):
            flags.append("non_64px")
            extra_flags["non_64px"] += 1
        if border_touch:
            flags.append("border_touch")
            extra_flags["border_touch"] += 1
        if ink_ratio < 0.01:
            flags.append("sparse_ink_lt_1pct")
            extra_flags["sparse_ink_lt_1pct"] += 1
        elif ink_ratio > 0.70:
            flags.append("dense_ink_gt_70pct")
            extra_flags["dense_ink_gt_70pct"] += 1

        pix_sha = sha256_bytes(arr.tobytes())
        pix_to_chars[pix_sha].append(ch)
        candidates.append(
            {
                "ch": ch,
                "w": w,
                "h": h,
                "raw_sha": raw_sha,
                "pix_sha": pix_sha,
                "ink_px": ink_px,
                "ink_ratio": round(ink_ratio, 5),
                "has_alpha": has_alpha,
                "flags": flags,
            }
        )

    # Isolate intra-font duplicate pixel hashes (tofu / missing-glyph boxes)
    tofu_hashes = {h for h, chars in pix_to_chars.items() if len(chars) >= 2}
    tofu_groups_detail = [
        {"pix_sha256": h, "chars": sorted(pix_to_chars[h])} for h in sorted(tofu_hashes)
    ]
    valid_items: List[Dict[str, Any]] = []
    tofu_rejected_chars: List[str] = []
    for item in candidates:
        if item["pix_sha"] in tofu_hashes:
            first_reject["intra_font_duplicate_pixel_tofu"] += 1
            tofu_rejected_chars.append(item["ch"])
        else:
            valid_items.append(item)

    # Compute 32x32 bbox-normalized signatures on anchor chars (or fallback first 64 valid chars for sparse fonts)
    anchor_norms: Dict[str, bytes] = {}
    if split in ("train", "test_unknown_style") and valid_items:
        anchor_hits = [it["ch"] for it in valid_items if it["ch"] in anchor_chars]
        sig_chars = anchor_hits if len(anchor_hits) >= 24 else [it["ch"] for it in valid_items[:64]]
        for ch in sig_chars:
            try:
                with Image.open(folder / f"{ch}.png") as im:
                    gray, _ = composite_white_gray(im)
                arr = np.asarray(gray, dtype=np.uint8)
                bn = _bbox_norm_u8(arr, fg_thr=fg_thr, out=32)
                if bn is not None:
                    anchor_norms[ch] = bn.tobytes()
            except Exception:
                pass

    return {
        "split": split,
        "folder_name": folder_name,
        "font_id": font_id,
        "raw_file_count": raw_file_count,
        "first_reject": dict(first_reject),
        "extra_flags": dict(extra_flags),
        "res_hist": dict(res_hist),
        "alpha_cnt": alpha_cnt,
        "border_cnt": border_cnt,
        "tofu_group_count": len(tofu_hashes),
        "tofu_char_count": len(tofu_rejected_chars),
        "tofu_groups_detail": tofu_groups_detail,
        "blank_chars": sorted(blank_chars),
        "valid_items": valid_items,
        "anchor_norms": anchor_norms,
    }


def _det_sort_key(seed: int, *parts: str) -> str:
    return sha256_text(f"{seed}:" + ":".join(parts))


def _make_font_transform(w: int, h: int, target_size: int = 448) -> Dict[str, Any]:
    side = max(w, h)
    pl = (side - w) // 2
    pt = (side - h) // 2
    return {
        "op": "white_composite_pad_square_resize",
        "orig_size": [w, h],
        "square_side": side,
        "pad_ltrb": [pl, pt, side - w - pl, side - h - pt],
        "target_size": [target_size, target_size],
        "resample": "bicubic",
        "fill": 255,
        "tight_crop": False,
        "sharpen": False,
    }


def _verify_font_pair_on_shared(
    folder_a: Path,
    folder_b: Path,
    shared_chars: Sequence[str],
    fg_thr: int = 128,
    max_chars: int = 64,
) -> Tuple[float, float, int]:
    """Verify exact bbox-normalized IoU and MAE between two font directories on up to `max_chars` shared glyphs."""
    chosen = list(shared_chars[:max_chars])
    ious: List[float] = []
    maes: List[float] = []
    for ch in chosen:
        try:
            with Image.open(folder_a / f"{ch}.png") as ima:
                ga, _ = composite_white_gray(ima)
            with Image.open(folder_b / f"{ch}.png") as imb:
                gb, _ = composite_white_gray(imb)
            ba = _bbox_norm_u8(np.asarray(ga, dtype=np.uint8), fg_thr=fg_thr, out=32)
            bb = _bbox_norm_u8(np.asarray(gb, dtype=np.uint8), fg_thr=fg_thr, out=32)
            if ba is not None and bb is not None:
                iou, mae = _pair_bbox_metrics(ba, bb, fg_thr=fg_thr)
                ious.append(iou)
                maes.append(mae)
        except Exception:
            continue
    if not ious:
        return 0.0, 1.0, 0
    return float(np.mean(ious)), float(np.mean(maes)), len(ious)


def run_a2_font(
    cfg: Mapping[str, Any],
    roots: Mapping[str, Path],
    out_dir: Path,
    audit_dir: Path,
    a0_summary: Mapping[str, Any],
    repo_commit: str,
    workers: int = 8,
    force: bool = False,
) -> Dict[str, Any]:
    """Full-scan A2 raw fonts, build records/font.jsonl, and lock D2 eval suites."""
    font_root = roots["font_root"]
    src_root = roots["src_root"]
    seed = int(cfg.get("seed", 20261212))
    image_size = int(cfg.get("image_size", 448))
    fg_thr = int(cfg.get("foreground_threshold", 128))
    d2_n = int(cfg.get("d2_pair_count", 256))
    d2_in_cp_n = int(cfg.get("d2_in_cp_pair_count", 64))

    blocked_chars: Set[str] = set(a0_summary["blocked_chars"])
    cp_train_chars: Set[str] = set(a0_summary["cp_train_chars"])

    # Compute fast structural fingerprint of font directories and src_root
    split_dirs: Dict[str, List[Path]] = {}
    dir_sig: Dict[str, List[Tuple[str, int]]] = {}
    for sp in ("train", "test_unknown_content", "test_unknown_style"):
        sp_root = font_root / sp / "chinese"
        folders = sorted((p for p in sp_root.iterdir() if p.is_dir()), key=lambda x: x.name)
        split_dirs[sp] = folders
        dir_sig[sp] = [
            (f.name, sum(1 for e in os.scandir(f) if not e.name.startswith(".") and e.is_file()))
            for f in folders
        ]

    src_filenames = sorted(e.name for e in os.scandir(src_root) if not e.name.startswith(".") and e.is_file())
    a2_fp = sha256_json(
        {
            "stage": "a2_font_v2",
            "repo_commit": repo_commit,
            "cfg": portable_config_subset(cfg),
            "template_thresholds": [TEMPLATE_MIN_SHARED, TEMPLATE_IOU_THR, TEMPLATE_MAE_THR, TEMPLATE_EXACT_THR],
            "blocked_chars_sha256": a0_summary["artifacts_sha256"]["eval/blocked_chars.txt"],
            "src_file_count": len(src_filenames),
            "src_names_sha256": sha256_text("\n".join(src_filenames)),
            "dir_sig": dir_sig,
        }
    )

    records_path = out_dir / "records/font.jsonl"
    catalog_path = out_dir / "records/font_catalog.json"
    d2_uc_path = out_dir / "eval/d2_unseen_content_256.jsonl"
    d2_uc_cp_path = out_dir / "eval/d2_unseen_content_in_cp.jsonl"
    d2_us_path = out_dir / "eval/d2_unseen_style_256.jsonl"
    a2_audit_path = audit_dir / "a2_font_audit.json"

    cached = can_reuse_shard(
        out_dir,
        "a2_font",
        a2_fp,
        [records_path, catalog_path, d2_uc_path, d2_uc_cp_path, d2_us_path, a2_audit_path],
        force=force,
    )
    if cached is not None:
        return cached["summary"]

    # Pick deterministic 64 anchor chars common across train fonts and not in blocked_chars
    char_freq: Counter[str] = Counter()
    for folder in split_dirs["train"][:40]:
        char_freq.update(
            e.name[:-4]
            for e in os.scandir(folder)
            if e.name.endswith(".png") and len(e.name[:-4]) == 1 and e.name[:-4] not in blocked_chars
        )
    src_name_set = {n[:-4] for n in src_filenames if n.endswith(".png") and len(n[:-4]) == 1}
    anchor_candidates = [c for c, cnt in char_freq.items() if cnt >= 30 and c in src_name_set]
    anchor_candidates.sort(key=lambda c: _det_sort_key(seed, "anchor", unicode_hex(c)))
    anchor_chars: Set[str] = set(anchor_candidates[:64])

    # Also compute src bbox norms for all chars that appear in train/us (at most ~1000 chars)
    font_all_chars: Set[str] = set(anchor_chars)
    for folder in split_dirs["train"][:10] + split_dirs["test_unknown_style"]:
        for e in os.scandir(folder):
            if e.name.endswith(".png") and len(e.name[:-4]) == 1:
                font_all_chars.add(e.name[:-4])

    # 1. Full parallel scan of SourceHanSansSC-Regular source glyphs
    chunk_size = max(1, (len(src_filenames) + workers * 4 - 1) // (workers * 4))
    src_chunks = [
        (str(src_root), src_filenames[i : i + chunk_size], fg_thr, font_all_chars)
        for i in range(0, len(src_filenames), chunk_size)
    ]
    valid_src: Dict[str, Dict[str, Any]] = {}
    src_rejected: Counter[str] = Counter()
    src_res_hist: Counter[str] = Counter()
    src_alpha_cnt = 0
    src_border_cnt = 0
    src_norms: Dict[str, np.ndarray] = {}

    with ProcessPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(_scan_src_chunk, src_chunks):
            valid_src.update(res["valid"])
            src_rejected.update(res["rejected"])
            src_res_hist.update(res["res_hist"])
            src_alpha_cnt += res["alpha_cnt"]
            src_border_cnt += res["border_cnt"]
            for ch, raw_buf in res["norms"].items():
                src_norms[ch] = np.frombuffer(raw_buf, dtype=np.uint8).reshape(32, 32)

    valid_src_chars = set(valid_src.keys())

    # 2. Full parallel scan of all 818 + 473 + 29 font directories
    tasks = []
    for sp in ("train", "test_unknown_content", "test_unknown_style"):
        for folder in split_dirs[sp]:
            tasks.append((sp, folder.name, str(folder), blocked_chars, valid_src_chars, anchor_chars, fg_thr))

    scan_by_split: Dict[str, Dict[str, Dict[str, Any]]] = {
        "train": {},
        "test_unknown_content": {},
        "test_unknown_style": {},
    }

    with ProcessPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(_scan_font_folder_worker, t) for t in tasks]
        for fut in as_completed(futures):
            res = fut.result()
            # Convert norm bytes back to ndarray for fast vectorized comparisons
            norms_arr = {
                ch: np.frombuffer(buf, dtype=np.uint8).reshape(32, 32)
                for ch, buf in res["anchor_norms"].items()
            }
            res["anchor_norms"] = norms_arr
            scan_by_split[res["split"]][res["folder_name"]] = res

    # 3. Cross-font signature checks
    # 3a. Template (SourceHanSansSC-Regular) similarity check on train & test_unknown_style
    template_scores: List[Dict[str, Any]] = []
    template_quarantined_train: Dict[str, Dict[str, Any]] = {}
    us_template_scores: List[Dict[str, Any]] = []

    for sp in ("train", "test_unknown_style"):
        for fname, info in sorted(scan_by_split[sp].items()):
            norms = info["anchor_norms"]
            shared = sorted(c for c in norms if c in src_norms)
            if not shared:
                continue
            ious = []
            maes = []
            for ch in shared:
                iou, mae = _pair_bbox_metrics(norms[ch], src_norms[ch], fg_thr=fg_thr)
                ious.append(iou)
                maes.append(mae)
            miou = float(np.mean(ious))
            mmae = float(np.mean(maes))
            exact = sum(
                1 for it in info["valid_items"] if it["pix_sha"] == valid_src[it["ch"]]["pix_sha256"]
            )
            exact_ratio = exact / max(len(info["valid_items"]), 1)
            entry = {
                "split": sp,
                "font_id": info["font_id"],
                "folder_name": fname,
                "valid_chars": len(info["valid_items"]),
                "compared_chars": len(shared),
                "mean_bbox_iou": round(miou, 4),
                "mean_bbox_mae": round(mmae, 4),
                "exact_pixel_ratio": round(exact_ratio, 4),
            }
            if sp == "train":
                template_scores.append(entry)
                is_template = (
                    (len(shared) >= TEMPLATE_MIN_SHARED and miou >= TEMPLATE_IOU_THR and mmae <= TEMPLATE_MAE_THR)
                    or exact_ratio >= TEMPLATE_EXACT_THR
                )
                if is_template:
                    template_quarantined_train[fname] = entry
            else:
                us_template_scores.append(entry)

    template_scores.sort(key=lambda x: (-x["mean_bbox_iou"], x["mean_bbox_mae"], x["folder_name"]))
    us_template_scores.sort(key=lambda x: (-x["mean_bbox_iou"], x["mean_bbox_mae"], x["folder_name"]))

    # 3b. Cross-split test_unknown_style vs train duplicate / repack conflict detection
    train_pix_maps: Dict[str, Dict[str, str]] = {
        fname: {it["ch"]: it["pix_sha"] for it in info["valid_items"]}
        for fname, info in scan_by_split["train"].items()
    }
    us_pix_maps: Dict[str, Dict[str, str]] = {
        fname: {it["ch"]: it["pix_sha"] for it in info["valid_items"]}
        for fname, info in scan_by_split["test_unknown_style"].items()
    }

    us_train_near_duplicates: List[Dict[str, Any]] = []
    us_repack_quarantined_train: Dict[str, Dict[str, Any]] = {}

    for us_name, us_info in sorted(scan_by_split["test_unknown_style"].items()):
        us_pmap = us_pix_maps[us_name]
        us_norms = us_info["anchor_norms"]
        us_folder_path = font_root / "test_unknown_style/chinese" / us_name
        for tr_name, tr_info in sorted(scan_by_split["train"].items()):
            tr_pmap = train_pix_maps[tr_name]
            shared_all = sorted(us_pmap.keys() & tr_pmap.keys())
            if len(shared_all) < US_REPACK_MIN_SHARED:
                continue
            exact_cnt = sum(1 for c in shared_all if us_pmap[c] == tr_pmap[c])
            exact_ratio = exact_cnt / len(shared_all)

            tr_norms = tr_info["anchor_norms"]
            shared_n = sorted(us_norms.keys() & tr_norms.keys())
            anchor_iou = 0.0
            anchor_mae = 1.0
            if len(shared_n) >= 5:
                ious_l, maes_l = zip(*(_pair_bbox_metrics(us_norms[c], tr_norms[c], fg_thr) for c in shared_n))
                anchor_iou = float(np.mean(ious_l))
                anchor_mae = float(np.mean(maes_l))

            if exact_cnt >= 3 or anchor_iou >= 0.85:
                # Re-verify on up to 64 deterministic shared glyphs directly from disk
                sample_shared = sorted(
                    shared_all, key=lambda c: _det_sort_key(seed, "us_cmp", unicode_hex(c))
                )
                v_iou, v_mae, v_n = _verify_font_pair_on_shared(
                    us_folder_path,
                    font_root / "train/chinese" / tr_name,
                    sample_shared,
                    fg_thr=fg_thr,
                    max_chars=64,
                )
                is_conflict = v_n >= US_REPACK_MIN_SHARED and (
                    (exact_ratio >= US_REPACK_EXACT_THR and v_mae <= US_REPACK_EXACT_MAE_THR)
                    or (v_iou >= US_REPACK_IOU_THR and v_mae <= US_REPACK_IOU_MAE_THR)
                )
                rec = {
                    "us_font_id": us_info["font_id"],
                    "us_folder": us_name,
                    "train_font_id": tr_info["font_id"],
                    "train_folder": tr_name,
                    "shared_chars": len(shared_all),
                    "exact_pixel_matches": exact_cnt,
                    "exact_pixel_ratio": round(exact_ratio, 4),
                    "verified_chars": v_n,
                    "verified_bbox_iou": round(v_iou, 4),
                    "verified_bbox_mae": round(v_mae, 4),
                    "quarantined_train_conflict": is_conflict,
                }
                us_train_near_duplicates.append(rec)
                if is_conflict:
                    prev = us_repack_quarantined_train.get(tr_name)
                    if prev is None or rec["verified_bbox_iou"] > prev["verified_bbox_iou"]:
                        us_repack_quarantined_train[tr_name] = rec

    us_train_near_duplicates.sort(key=lambda x: (-x["verified_bbox_iou"], x["verified_bbox_mae"]))

    # 3c. Intra-train exact-duplicate font detection via inverted index on (char, pix_sha)
    inv_index: Dict[Tuple[str, str], List[str]] = defaultdict(list)
    for tr_name, pmap in train_pix_maps.items():
        for ch, ph in pmap.items():
            inv_index[(ch, ph)].append(tr_name)

    pair_exact_counts: Counter[Tuple[str, str]] = Counter()
    for fonts_sharing in inv_index.values():
        if len(fonts_sharing) < 2 or len(fonts_sharing) > 50:
            continue
        fs = sorted(fonts_sharing)
        for i in range(len(fs)):
            for j in range(i + 1, len(fs)):
                pair_exact_counts[(fs[i], fs[j])] += 1

    train_dup_pairs: List[Dict[str, Any]] = []
    train_dup_quarantined: Dict[str, Dict[str, Any]] = {}
    for (f1, f2), exact_cnt in sorted(pair_exact_counts.items()):
        shared = len(train_pix_maps[f1].keys() & train_pix_maps[f2].keys())
        if shared < TRAIN_DUP_MIN_SHARED:
            continue
        ratio = exact_cnt / shared
        if ratio >= 0.50:
            rec = {
                "font_keep": f1,
                "font_dup": f2,
                "shared_chars": shared,
                "exact_matches": exact_cnt,
                "exact_ratio": round(ratio, 4),
                "quarantined": ratio >= TRAIN_DUP_EXACT_THR,
            }
            train_dup_pairs.append(rec)
            if ratio >= TRAIN_DUP_EXACT_THR and f2 not in train_dup_quarantined:
                train_dup_quarantined[f2] = rec

    # 4. Finalize per-split font eligibility and write records/font.jsonl
    split_summaries: Dict[str, Dict[str, Any]] = {}
    train_valid_fonts: Dict[str, Dict[str, Any]] = {}
    train_valid_char_set: Set[str] = set()
    catalog_entries: List[Dict[str, Any]] = []

    records_path.parent.mkdir(parents=True, exist_ok=True)
    font_jsonl_hasher = hashlib.sha256()
    font_jsonl_count = 0

    with records_path.open("w", encoding="utf-8", newline="\n") as jf:
        for sp in ("train", "test_unknown_content", "test_unknown_style"):
            raw_files_total = 0
            first_reject_total: Counter[str] = Counter()
            extra_flags_total: Counter[str] = Counter()
            res_hist_total: Counter[str] = Counter()
            alpha_total = 0
            border_total = 0
            tofu_groups_total = 0
            fonts_total = len(scan_by_split[sp])
            fonts_kept = 0
            fonts_quarantined: Counter[str] = Counter()
            fonts_excluded: Counter[str] = Counter()
            images_quarantined: Counter[str] = Counter()
            kept_images_total = 0
            kept_chars: Set[str] = set()

            for fname, info in sorted(scan_by_split[sp].items()):
                raw_files_total += info["raw_file_count"]
                first_reject_total.update(info["first_reject"])
                extra_flags_total.update(info["extra_flags"])
                res_hist_total.update(info["res_hist"])
                alpha_total += info["alpha_cnt"]
                border_total += info["border_cnt"]
                tofu_groups_total += info["tofu_group_count"]

                valid_items = info["valid_items"]
                font_status = "kept"
                quarantine_reason = None

                if sp == "train":
                    if fname in template_quarantined_train:
                        font_status = "quarantined"
                        quarantine_reason = "template_font_quarantined"
                    elif fname in us_repack_quarantined_train:
                        font_status = "quarantined"
                        quarantine_reason = "d2_us_repack_conflict"
                    elif fname in train_dup_quarantined:
                        font_status = "quarantined"
                        quarantine_reason = "train_exact_duplicate_font_quarantined"
                    elif len(valid_items) < 2:
                        font_status = "excluded"
                        quarantine_reason = "insufficient_valid_chars_lt2"
                elif sp == "test_unknown_style":
                    if len(valid_items) < 2:
                        font_status = "excluded"
                        quarantine_reason = "insufficient_valid_chars_lt2"
                elif sp == "test_unknown_content":
                    if len(valid_items) < 1:
                        font_status = "excluded"
                        quarantine_reason = "no_valid_chars"

                if font_status == "quarantined":
                    fonts_quarantined[quarantine_reason] += 1
                    images_quarantined[quarantine_reason] += len(valid_items)
                elif font_status == "excluded":
                    fonts_excluded[quarantine_reason] += 1
                    first_reject_total[quarantine_reason] += len(valid_items)
                else:
                    fonts_kept += 1
                    kept_images_total += len(valid_items)
                    for it in valid_items:
                        kept_chars.add(it["ch"])

                    if sp == "train":
                        train_valid_fonts[fname] = info
                        for it in valid_items:
                            ch = it["ch"]
                            train_valid_char_set.add(ch)
                            uhex = unicode_hex(ch)
                            rec = {
                                "record_id": f"font:{info['font_id']}:{uhex}",
                                "source": "font",
                                "split": "train",
                                "character": ch,
                                "unicode": unicode_codepoint(ch),
                                "style_id": info["font_id"],
                                "src_path": encode_alias_path("src_root", f"{ch}.png"),
                                "target_path": encode_alias_path(
                                    "font_root", f"train/chinese/{fname}/{ch}.png"
                                ),
                                "raw_sha256": it["raw_sha"],
                                "target_sha256": it["pix_sha"],
                                "has_bf": False,
                                "has_jt": False,
                                "is_replay": True,
                                "pool_type": None,
                                "mask_ref": None,
                                "transform": _make_font_transform(it["w"], it["h"], image_size),
                                "allowed_tasks": ["FULL", "PATCH"],
                                "ref_eligible": True,
                                "target_eligible": True,
                                "quality_flags": it["flags"],
                                "provenance": {
                                    "font_folder": fname,
                                    "orig_size": [it["w"], it["h"]],
                                    "ink_pixels": it["ink_px"],
                                    "ink_ratio": it["ink_ratio"],
                                    "has_alpha": it["has_alpha"],
                                },
                            }
                            line = json.dumps(rec, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
                            jf.write(line)
                            font_jsonl_hasher.update(line.encode("utf-8"))
                            font_jsonl_count += 1

                catalog_entries.append(
                    {
                        "split": sp,
                        "font_id": info["font_id"],
                        "folder_name": fname,
                        "rel_dir": encode_alias_path("font_root", f"{sp}/chinese/{fname}"),
                        "status": font_status,
                        "quarantine_reason": quarantine_reason,
                        "raw_files": info["raw_file_count"],
                        "valid_chars": len(valid_items),
                        "tofu_groups": info["tofu_group_count"],
                        "tofu_chars": info["tofu_char_count"],
                    }
                )

            assert raw_files_total == (
                sum(first_reject_total.values()) + sum(images_quarantined.values()) + kept_images_total
            ), f"A2 count closure failed for split {sp}"
            split_summaries[sp] = {
                "directories_total": fonts_total,
                "directories_kept": fonts_kept,
                "directories_quarantined": dict(fonts_quarantined),
                "directories_excluded": dict(fonts_excluded),
                "raw_files_total": raw_files_total,
                "first_reject_counts": dict(first_reject_total),
                "quarantined_image_counts": dict(images_quarantined),
                "kept_images_total": kept_images_total,
                "kept_unique_chars": len(kept_chars),
                "kept_chars_minus_cp": len(kept_chars - cp_train_chars),
                "extra_quality_flags": dict(extra_flags_total),
                "resolution_histogram": dict(sorted(res_hist_total.items(), key=lambda x: -x[1])[:20]),
                "alpha_images_total": alpha_total,
                "border_touch_images_total": border_total,
                "tofu_groups_total": tofu_groups_total,
            }

    font_jsonl_sha = font_jsonl_hasher.hexdigest()
    assert font_jsonl_count == split_summaries["train"]["kept_images_total"]
    catalog_sha = write_json(
        catalog_path,
        {
            "schema": "fontify-v9-font-catalog-v1",
            "total_entries": len(catalog_entries),
            "entries": catalog_entries,
        },
    )

    # 5. Lock D2 Evaluation Suites (seed=20261212, balanced font round-robin, no duplicate target image)
    # 5a. D2 unseen content (26 main chars + separate 孔/玉 in_cp subset)
    d2_in_cp_chars = {"孔", "玉"}
    uc_main_pools: Dict[str, List[Dict[str, Any]]] = {}
    uc_incp_pools: Dict[str, List[Dict[str, Any]]] = {}
    uc_ref_pools: Dict[str, List[Dict[str, Any]]] = {}

    for fname, uc_info in sorted(scan_by_split["test_unknown_content"].items()):
        # Require font to have valid non-quarantined train reference pool
        tr_info = train_valid_fonts.get(fname)
        if tr_info is None or len(tr_info["valid_items"]) < 1:
            continue
        uc_items_main = [it for it in uc_info["valid_items"] if it["ch"] not in d2_in_cp_chars]
        uc_items_incp = [it for it in uc_info["valid_items"] if it["ch"] in d2_in_cp_chars]
        if uc_items_main:
            uc_items_main.sort(key=lambda it: _det_sort_key(seed, "d2_uc_tgt", fname, unicode_hex(it["ch"])))
            uc_main_pools[fname] = uc_items_main
        if uc_items_incp:
            uc_items_incp.sort(key=lambda it: _det_sort_key(seed, "d2_uc_incp_tgt", fname, unicode_hex(it["ch"])))
            uc_incp_pools[fname] = uc_items_incp
        refs = list(tr_info["valid_items"])
        refs.sort(key=lambda it: _det_sort_key(seed, "d2_uc_ref", fname, unicode_hex(it["ch"])))
        uc_ref_pools[fname] = refs

    def _draw_uc_pairs(
        pools: Dict[str, List[Dict[str, Any]]],
        target_count: int,
        tag: str,
        split_label: str,
    ) -> List[Dict[str, Any]]:
        font_order = sorted(pools.keys(), key=lambda fn: _det_sort_key(seed, tag, "font", fn))
        cursors = {fn: 0 for fn in font_order}
        ref_cursors = {fn: 0 for fn in font_order}
        drawn: List[Dict[str, Any]] = []
        used_target_paths: Set[str] = set()
        made_progress = True
        while len(drawn) < target_count and made_progress:
            made_progress = False
            for fn in font_order:
                if len(drawn) >= target_count:
                    break
                lst = pools[fn]
                c_idx = cursors[fn]
                if c_idx >= len(lst):
                    continue
                tgt = lst[c_idx]
                cursors[fn] = c_idx + 1
                t_rel = f"test_unknown_content/chinese/{fn}/{tgt['ch']}.png"
                if t_rel in used_target_paths:
                    continue
                refs = uc_ref_pools[fn]
                # Pick a different-char reference from train split of same font
                ref = None
                for offset in range(len(refs)):
                    cand = refs[(ref_cursors[fn] + offset) % len(refs)]
                    if cand["ch"] != tgt["ch"]:
                        ref = cand
                        ref_cursors[fn] = (ref_cursors[fn] + offset + 1) % len(refs)
                        break
                if ref is None:
                    continue
                used_target_paths.add(t_rel)
                fid = scan_by_split["test_unknown_content"][fn]["font_id"]
                drawn.append(
                    {
                        "pair_id": f"{tag}:{len(drawn):04d}",
                        "split": split_label,
                        "font_id": fid,
                        "font_folder": fn,
                        "target_character": tgt["ch"],
                        "target_unicode": unicode_codepoint(tgt["ch"]),
                        "target_path": encode_alias_path("font_root", t_rel),
                        "target_src_path": encode_alias_path("src_root", f"{tgt['ch']}.png"),
                        "target_raw_sha256": tgt["raw_sha"],
                        "target_pixel_sha256": tgt["pix_sha"],
                        "target_transform": _make_font_transform(tgt["w"], tgt["h"], image_size),
                        "ref_character": ref["ch"],
                        "ref_unicode": unicode_codepoint(ref["ch"]),
                        "ref_path": encode_alias_path(
                            "font_root", f"train/chinese/{fn}/{ref['ch']}.png"
                        ),
                        "ref_src_path": encode_alias_path("src_root", f"{ref['ch']}.png"),
                        "ref_raw_sha256": ref["raw_sha"],
                        "ref_pixel_sha256": ref["pix_sha"],
                        "ref_transform": _make_font_transform(ref["w"], ref["h"], image_size),
                    }
                )
                made_progress = True
        return drawn

    d2_uc_pairs = _draw_uc_pairs(uc_main_pools, d2_n, "d2_uc256", "d2_unseen_content_main26")
    assert len(d2_uc_pairs) == d2_n, f"Expected {d2_n} D2 unseen_content pairs, got {len(d2_uc_pairs)}"

    # For 孔/玉, ensure balanced count per char (d2_in_cp_n // 2 each)
    d2_uc_incp_pairs: List[Dict[str, Any]] = []
    for ch_special in ("孔", "玉"):
        sub_pools = {
            fn: [it for it in items if it["ch"] == ch_special]
            for fn, items in uc_incp_pools.items()
            if any(it["ch"] == ch_special for it in items)
        }
        part = _draw_uc_pairs(
            sub_pools,
            d2_in_cp_n // 2,
            f"d2_uc_incp_{unicode_hex(ch_special)}",
            "d2_unseen_content_in_cp",
        )
        d2_uc_incp_pairs.extend(part)
    # Re-index pair_id cleanly
    for idx_i, rec in enumerate(d2_uc_incp_pairs):
        rec["pair_id"] = f"d2_uc_incp:{idx_i:04d}"

    # 5b. D2 unseen style (256 pairs from held-out test_unknown_style fonts; prefer targets seen in train font chars)
    us_pools: Dict[str, List[Dict[str, Any]]] = {}
    for fname, us_info in sorted(scan_by_split["test_unknown_style"].items()):
        if len(us_info["valid_items"]) < 2:
            continue
        items = list(us_info["valid_items"])
        # Prioritize target chars that appeared in train font library, then deterministic hash
        items.sort(
            key=lambda it: (
                0 if it["ch"] in train_valid_char_set else 1,
                _det_sort_key(seed, "d2_us_tgt", fname, unicode_hex(it["ch"])),
            )
        )
        us_pools[fname] = items

    us_font_order = sorted(us_pools.keys(), key=lambda fn: _det_sort_key(seed, "d2_us256", "font", fn))
    us_cursors = {fn: 0 for fn in us_font_order}
    us_ref_lists = {
        fn: sorted(
            us_pools[fn],
            key=lambda it: _det_sort_key(seed, "d2_us_ref", fn, unicode_hex(it["ch"])),
        )
        for fn in us_font_order
    }
    us_ref_cursors = {fn: 0 for fn in us_font_order}

    d2_us_pairs: List[Dict[str, Any]] = []
    used_us_targets: Set[str] = set()
    made_progress = True
    while len(d2_us_pairs) < d2_n and made_progress:
        made_progress = False
        for fn in us_font_order:
            if len(d2_us_pairs) >= d2_n:
                break
            lst = us_pools[fn]
            c_idx = us_cursors[fn]
            if c_idx >= len(lst):
                continue
            tgt = lst[c_idx]
            us_cursors[fn] = c_idx + 1
            t_rel = f"test_unknown_style/chinese/{fn}/{tgt['ch']}.png"
            if t_rel in used_us_targets:
                continue
            refs = us_ref_lists[fn]
            ref = None
            for offset in range(len(refs)):
                cand = refs[(us_ref_cursors[fn] + offset) % len(refs)]
                if cand["ch"] != tgt["ch"]:
                    ref = cand
                    us_ref_cursors[fn] = (us_ref_cursors[fn] + offset + 1) % len(refs)
                    break
            if ref is None:
                continue
            used_us_targets.add(t_rel)
            fid = scan_by_split["test_unknown_style"][fn]["font_id"]
            d2_us_pairs.append(
                {
                    "pair_id": f"d2_us256:{len(d2_us_pairs):04d}",
                    "split": "d2_unseen_style",
                    "font_id": fid,
                    "font_folder": fn,
                    "target_in_train_font_chars": tgt["ch"] in train_valid_char_set,
                    "target_character": tgt["ch"],
                    "target_unicode": unicode_codepoint(tgt["ch"]),
                    "target_path": encode_alias_path("font_root", t_rel),
                    "target_src_path": encode_alias_path("src_root", f"{tgt['ch']}.png"),
                    "target_raw_sha256": tgt["raw_sha"],
                    "target_pixel_sha256": tgt["pix_sha"],
                    "target_transform": _make_font_transform(tgt["w"], tgt["h"], image_size),
                    "ref_character": ref["ch"],
                    "ref_unicode": unicode_codepoint(ref["ch"]),
                    "ref_path": encode_alias_path(
                        "font_root", f"test_unknown_style/chinese/{fn}/{ref['ch']}.png"
                    ),
                    "ref_src_path": encode_alias_path("src_root", f"{ref['ch']}.png"),
                    "ref_raw_sha256": ref["raw_sha"],
                    "ref_pixel_sha256": ref["pix_sha"],
                    "ref_transform": _make_font_transform(ref["w"], ref["h"], image_size),
                }
            )
            made_progress = True

    assert len(d2_us_pairs) == d2_n, f"Expected {d2_n} D2 unseen_style pairs, got {len(d2_us_pairs)}"

    def _write_compact_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> str:
        path.parent.mkdir(parents=True, exist_ok=True)
        h = hashlib.sha256()
        with path.open("w", encoding="utf-8", newline="\n") as f:
            for r in rows:
                line = json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n"
                f.write(line)
                h.update(line.encode("utf-8"))
        return h.hexdigest()

    d2_uc_sha = _write_compact_jsonl(d2_uc_path, d2_uc_pairs)
    d2_uc_cp_sha = _write_compact_jsonl(d2_uc_cp_path, d2_uc_incp_pairs)
    d2_us_sha = _write_compact_jsonl(d2_us_path, d2_us_pairs)

    # Verify zero overlap of D2 targets with train records & zero val_107 chars
    assert all(r["target_character"] not in blocked_chars and r["ref_character"] not in blocked_chars for r in d2_uc_pairs)
    assert all(r["target_character"] not in blocked_chars and r["ref_character"] not in blocked_chars for r in d2_uc_incp_pairs)
    assert all(r["target_character"] not in blocked_chars and r["ref_character"] not in blocked_chars for r in d2_us_pairs)
    assert len({r["target_path"] for r in d2_uc_pairs}) == len(d2_uc_pairs)
    assert len({r["target_path"] for r in d2_us_pairs}) == len(d2_us_pairs)
    assert all(r["font_folder"] not in us_repack_quarantined_train for r in d2_uc_pairs)

    # Collect detailed anomaly samples (blank / tofu) across all splits for audit transparency
    anomaly_details: Dict[str, List[Dict[str, Any]]] = {"blank_white_or_black": [], "intra_font_duplicate_pixel_tofu": []}
    for sp in ("train", "test_unknown_content", "test_unknown_style"):
        for fname, info in sorted(scan_by_split[sp].items()):
            if info["blank_chars"]:
                anomaly_details["blank_white_or_black"].append(
                    {"split": sp, "font_id": info["font_id"], "folder_name": fname, "chars": info["blank_chars"]}
                )
            if info["tofu_groups_detail"]:
                anomaly_details["intra_font_duplicate_pixel_tofu"].append(
                    {"split": sp, "font_id": info["font_id"], "folder_name": fname, "groups": info["tofu_groups_detail"]}
                )

    summary = {
        "source": "font",
        "src_root_audit": {
            "raw_files": len(src_filenames),
            "valid_glyphs": len(valid_src),
            "rejected": dict(src_rejected),
            "resolution_histogram": dict(sorted(src_res_hist.items(), key=lambda x: -x[1])),
            "alpha_images": src_alpha_cnt,
            "border_touch_images": src_border_cnt,
        },
        "splits": split_summaries,
        "image_anomalies_detail": anomaly_details,
        "counts": {
            "raw_total": split_summaries["train"]["raw_files_total"],
            "excluded_total": sum(split_summaries["train"]["first_reject_counts"].values()),
            "quarantined_total": sum(split_summaries["train"]["quarantined_image_counts"].values()),
            "ref_only_total": 0,
            "target_eligible_total": font_jsonl_count,
            "train_fonts_raw": split_summaries["train"]["directories_total"],
            "train_fonts_kept": split_summaries["train"]["directories_kept"],
            "train_unique_chars_kept": split_summaries["train"]["kept_unique_chars"],
            "train_chars_minus_cp": split_summaries["train"]["kept_chars_minus_cp"],
        },
        "cross_font_checks": {
            "template_quarantined_train_fonts": list(template_quarantined_train.values()),
            "template_similarity_top15_train": template_scores[:15],
            "template_similarity_top5_us": us_template_scores[:5],
            "us_repack_quarantined_train_fonts": list(us_repack_quarantined_train.values()),
            "us_train_near_duplicates": us_train_near_duplicates,
            "train_internal_duplicate_pairs": train_dup_pairs,
        },
        "d2_eval": {
            "unseen_content_256": {
                "pairs": len(d2_uc_pairs),
                "unique_fonts": len({r["font_id"] for r in d2_uc_pairs}),
                "unique_target_chars": len({r["target_character"] for r in d2_uc_pairs}),
                "target_chars_distribution": dict(sorted(Counter(r["target_character"] for r in d2_uc_pairs).items())),
            },
            "unseen_content_in_cp": {
                "pairs": len(d2_uc_incp_pairs),
                "available_candidates": sum(len(v) for v in uc_incp_pools.values()),
                "unique_fonts": len({r["font_id"] for r in d2_uc_incp_pairs}),
                "target_chars_distribution": dict(sorted(Counter(r["target_character"] for r in d2_uc_incp_pairs).items())),
            },
            "unseen_style_256": {
                "pairs": len(d2_us_pairs),
                "unique_fonts": len({r["font_id"] for r in d2_us_pairs}),
                "unique_target_chars": len({r["target_character"] for r in d2_us_pairs}),
                "targets_in_train_font_chars": sum(bool(r["target_in_train_font_chars"]) for r in d2_us_pairs),
                "per_font_pair_counts": dict(sorted(Counter(r["font_folder"] for r in d2_us_pairs).items())),
            },
        },
        "artifacts_sha256": {
            "records/font.jsonl": font_jsonl_sha,
            "records/font_catalog.json": catalog_sha,
            "eval/d2_unseen_content_256.jsonl": d2_uc_sha,
            "eval/d2_unseen_content_in_cp.jsonl": d2_uc_cp_sha,
            "eval/d2_unseen_style_256.jsonl": d2_us_sha,
        },
    }

    write_json(a2_audit_path, summary)
    save_shard_meta(
        out_dir,
        "a2_font",
        a2_fp,
        summary,
        [records_path, catalog_path, d2_uc_path, d2_uc_cp_path, d2_us_path],
    )
    return summary
