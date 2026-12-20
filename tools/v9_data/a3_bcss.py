"""A3: Process BCSS real-brush 6-channel stroke dataset, audit anomalies, and build 448 assets."""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Set, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

from util.v9_paths import encode_alias_path

from .common import (
    apply_shared_pad_resize_mask,
    can_reuse_shard,
    composite_white_gray,
    pad_square_and_resize_gray,
    portable_config_subset,
    read_json,
    save_shard_meta,
    sha256_file,
    sha256_json,
    unicode_codepoint,
    write_json,
    write_jsonl,
)

DISCARDED_IDS = ("004319", "004320", "004321", "004327", "008693")
CHANNEL_NAMES = {
    1: "dian",   # 点
    2: "heng",   # 横
    3: "shu",    # 竖
    4: "pie",    # 撇
    5: "na",     # 捺
    6: "zhegou", # 折/钩
}
CHANNEL_COLORS_RGB = {
    1: (230, 57, 70),    # red - 点
    2: (29, 122, 214),   # blue - 横
    3: (42, 157, 143),   # teal - 竖
    4: (233, 168, 37),   # amber - 撇
    5: (155, 93, 229),   # purple - 捺
    6: (244, 114, 182),  # pink - 折/钩
}
MIN_CC_AREA_PX = 25
MIN_CC_AREA_FRAC = 0.015


def _load_preview_font(size: int = 16) -> ImageFont.ImageFont:
    candidates = [
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/STHeiti Medium.ttc",
        "/System/Library/Fonts/Hiragino Sans GB.ttc",
        "/Library/Fonts/Arial Unicode.ttf",
    ]
    for p in candidates:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def _max_1d_run(bool_vec: np.ndarray) -> int:
    if not bool_vec.any():
        return 0
    padded = np.concatenate(([False], bool_vec, [False]))
    diffs = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(diffs == 1)
    ends = np.flatnonzero(diffs == -1)
    return int((ends - starts).max()) if len(starts) else 0


def _detect_border_metrics(ink: np.ndarray, uncovered: np.ndarray) -> Dict[str, Any]:
    h, w = ink.shape
    border_touch = bool(ink[0, :].any() or ink[-1, :].any() or ink[:, 0].any() or ink[:, -1].any())
    strip = np.zeros_like(ink)
    strip[:4, :] = True
    strip[-4:, :] = True
    strip[:, :4] = True
    strip[:, -4:] = True
    uncov_strip_px = int((uncovered & strip).sum())
    edge_runs = {
        "top": _max_1d_run(uncovered[:4, :].any(axis=0)),
        "bottom": _max_1d_run(uncovered[-4:, :].any(axis=0)),
        "left": _max_1d_run(uncovered[:, :4].any(axis=1)),
        "right": _max_1d_run(uncovered[:, -4:].any(axis=1)),
    }
    max_uncov_edge_run = max(edge_runs.values())
    border_frame_suspect = bool(max_uncov_edge_run >= 40 or uncov_strip_px >= 200)
    return {
        "border_touch": border_touch,
        "uncovered_border_strip_px": uncov_strip_px,
        "max_uncovered_edge_run": max_uncov_edge_run,
        "edge_runs": edge_runs,
        "border_frame_suspect": border_frame_suspect,
    }


def _render_channel_overlay(gray_img: np.ndarray, ch_masks: np.ndarray) -> np.ndarray:
    """Render 6-channel color overlay on grayscale image."""
    base = np.stack([gray_img, gray_img, gray_img], axis=-1).astype(np.float32)
    out = base.copy()
    for ch_idx in range(6):
        m = ch_masks[ch_idx] > 0
        if not m.any():
            continue
        col = np.array(CHANNEL_COLORS_RGB[ch_idx + 1], dtype=np.float32)
        out[m] = 0.45 * out[m] + 0.55 * col
    return np.clip(out, 0, 255).astype(np.uint8)


def _save_audit_overlay(
    out_path: Path,
    sample_id: str,
    ch: str,
    gray_448: np.ndarray,
    ch_masks_448: np.ndarray,
    ink_cov: float,
    mask_prec: float,
    flags: Sequence[str],
    font: ImageFont.ImageFont,
) -> None:
    """Save 3-panel manual audit overlay: Original | 6-Ch Overlay | Diff (Red=Uncovered Ink, Blue=Over-mask)."""
    h, w = gray_448.shape
    tile = 256
    p1 = Image.fromarray(gray_448, mode="L").convert("RGB").resize((tile, tile), Image.Resampling.BICUBIC)
    ov = _render_channel_overlay(gray_448, ch_masks_448)
    p2 = Image.fromarray(ov, mode="RGB").resize((tile, tile), Image.Resampling.BICUBIC)

    ink = gray_448 < 128
    union = ch_masks_448.any(axis=0)
    diff_vis = np.stack([gray_448, gray_448, gray_448], axis=-1)
    # Uncovered ink in bright red; mask outside ink in blue; matched in dark green tint
    matched = ink & union
    uncov = ink & (~union)
    over = union & (~ink)
    diff_vis[matched] = (40, 140, 70)
    diff_vis[uncov] = (235, 30, 30)
    diff_vis[over] = (30, 110, 235)
    p3 = Image.fromarray(diff_vis, mode="RGB").resize((tile, tile), Image.Resampling.NEAREST)

    header_h = 42
    canvas = Image.new("RGB", (tile * 3 + 16, tile + header_h + 8), (248, 248, 248))
    draw = ImageDraw.Draw(canvas)
    title = f"ID={sample_id} char={ch} | ink_cov={ink_cov:.3f} mask_prec={mask_prec:.3f} | flags={','.join(flags)}"
    draw.text((8, 10), title, fill=(20, 20, 20), font=font)
    canvas.paste(p1, (4, header_h))
    canvas.paste(p2, (tile + 8, header_h))
    canvas.paste(p3, (tile * 2 + 12, header_h))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def _select_preview_patch_mask(
    inst_mask: np.ndarray,
    ink_448: np.ndarray,
    patch_size: int = 16,
    cov_thr: float = 0.1,
) -> Tuple[np.ndarray, np.ndarray, int, float, float]:
    """Simulate A5 local mask projection (try 0/4/8px dilation, pick closest to ~20.5% patch budget)."""
    grid = inst_mask.shape[0] // patch_size
    best = None
    for rad in (0, 4, 8):
        if rad == 0:
            dil = inst_mask.astype(np.uint8)
        else:
            k = 2 * rad + 1
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
            dil = cv2.dilate(inst_mask.astype(np.uint8), kernel, iterations=1)
        cov = dil.reshape(grid, patch_size, grid, patch_size).mean(axis=(1, 3))
        pmask = cov > cov_thr
        pix_mask = np.repeat(np.repeat(pmask, patch_size, axis=0), patch_size, axis=1)
        hidden_ink = int((ink_448 & pix_mask).sum())
        rem_ink = int((ink_448 & (~pix_mask)).sum())
        if hidden_ink == 0 or rem_ink == 0:
            continue
        patch_frac = float(pmask.mean())
        score = abs(patch_frac - 0.205)
        if best is None or score < best[0]:
            best = (score, dil > 0, pmask, rad, hidden_ink / max(int(ink_448.sum()), 1), patch_frac)
    if best is None:
        cov = inst_mask.reshape(grid, patch_size, grid, patch_size).mean(axis=(1, 3))
        pmask = cov > 0.0
        pix_mask = np.repeat(np.repeat(pmask, patch_size, axis=0), patch_size, axis=1)
        hidden_ink = int((ink_448 & pix_mask).sum())
        return inst_mask > 0, pmask, 0, hidden_ink / max(int(ink_448.sum()), 1), float(pmask.mean())
    _, dil_b, pmask, rad, hid_ratio, patch_frac = best
    return dil_b, pmask, rad, hid_ratio, patch_frac


def _build_bcss_preview_panel(
    out_path: Path,
    rows_spec: List[Tuple[str, Dict[str, Any], np.ndarray, np.ndarray, np.ndarray, List[Dict[str, Any]]]],
    patch_size: int = 16,
) -> None:
    """Build 4x6 acceptance preview figure matching Section 3 A3 specification."""
    font = _load_preview_font(15)
    small_font = _load_preview_font(13)
    tile = 224
    left_w = 180
    top_h = 36
    pad = 6
    cols = ["Original (448)", "6-Ch Overlay", "Selected Mask", "Patch Mask (16px)", "Model Visible", "Lower GT (448)"]
    W = left_w + len(cols) * (tile + pad) + pad
    H = top_h + len(rows_spec) * (tile + pad) + pad
    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    for c_idx, title in enumerate(cols):
        x = left_w + c_idx * (tile + pad) + 4
        draw.text((x, 8), title, fill=(10, 10, 10), font=font)

    for r_idx, (label, rec, gray_448, ch_masks_448, inst_masks_448, inst_meta) in enumerate(rows_spec):
        y = top_h + r_idx * (tile + pad)
        draw.text((8, y + 10), label, fill=(20, 20, 20), font=font)
        info_lines = [
            f"ID: {rec['provenance']['bcss_id']}",
            f"Char: {rec['character']} ({rec['unicode']})",
            f"Rel: {rec['reliability']}",
            f"Cov: {rec['provenance']['ink_coverage']:.3f}",
            f"Prec: {rec['provenance']['mask_precision']:.3f}",
            f"Orig: {rec['transform']['orig_size'][0]}x{rec['transform']['orig_size'][1]}",
        ]
        for li, line in enumerate(info_lines):
            draw.text((8, y + 36 + li * 20), line, fill=(60, 60, 60), font=small_font)

        ink_448 = gray_448 < 128
        # Pick representative instance: for Multi-Stroke row pick an instance from a multi-stroke channel;
        # for Border/LowCov row prefer a region instance if present to illustrate both stroke & region modes.
        sel_idx = 0
        if "Multi-Stroke" in label:
            csv_cnts = rec["provenance"]["csv_stroke_counts"]
            for ii, im in enumerate(inst_meta):
                if im["reliability"] == "stroke" and csv_cnts[im["channel"] - 1] >= 3:
                    sel_idx = ii
                    break
        elif "Border" in label:
            for ii, im in enumerate(inst_meta):
                if im["reliability"] == "region":
                    sel_idx = ii
                    break
        elif "Size Mismatch" in label:
            for ii, im in enumerate(inst_meta):
                if im["channel"] >= 2 and im["reliability"] == "stroke":
                    sel_idx = ii
                    break
        else:
            for ii, im in enumerate(inst_meta):
                if im["channel"] == 2 and im["reliability"] == "stroke":
                    sel_idx = ii
                    break
        sel_mask = inst_masks_448[sel_idx] > 0
        sel_meta = inst_meta[sel_idx]
        dil_mask, pmask, rad, hid_ratio, patch_frac = _select_preview_patch_mask(
            sel_mask, ink_448, patch_size=patch_size
        )

        # Col 1: Original 448
        t1 = Image.fromarray(gray_448, mode="L").convert("RGB")
        # Col 2: 6-Ch Overlay
        t2 = Image.fromarray(_render_channel_overlay(gray_448, ch_masks_448), mode="RGB")
        # Col 3: Selected Region (red=raw instance, orange=dilated margin)
        sel_vis = np.stack([gray_448, gray_448, gray_448], axis=-1).astype(np.float32)
        dil_only = dil_mask & (~sel_mask)
        sel_vis[dil_only] = 0.4 * sel_vis[dil_only] + 0.6 * np.array([255, 165, 0], dtype=np.float32)
        sel_vis[sel_mask] = 0.35 * sel_vis[sel_mask] + 0.65 * np.array([220, 38, 38], dtype=np.float32)
        t3 = Image.fromarray(np.clip(sel_vis, 0, 255).astype(np.uint8), mode="RGB")
        # Col 4: Patch Mask overlay
        pix_mask = np.repeat(np.repeat(pmask, patch_size, axis=0), patch_size, axis=1)
        pm_vis = np.stack([gray_448, gray_448, gray_448], axis=-1).astype(np.float32)
        pm_vis[pix_mask] = 0.45 * pm_vis[pix_mask] + 0.55 * np.array([239, 68, 68], dtype=np.float32)
        # Draw subtle 16px grid
        for g in range(0, 448, patch_size):
            pm_vis[g, :, :] = 0.85 * pm_vis[g, :, :] + 0.15 * 120
            pm_vis[:, g, :] = 0.85 * pm_vis[:, g, :] + 0.15 * 120
        t4 = Image.fromarray(np.clip(pm_vis, 0, 255).astype(np.uint8), mode="RGB")
        # Col 5: Model actual visible canvas (hidden patches grayed/masked out)
        vis_canvas = np.stack([gray_448, gray_448, gray_448], axis=-1)
        vis_canvas[pix_mask] = (210, 210, 210)
        t5 = Image.fromarray(vis_canvas, mode="RGB")
        # Col 6: Lower GT 448
        t6 = Image.fromarray(gray_448, mode="L").convert("RGB")

        tiles = [t1, t2, t3, t4, t5, t6]
        for c_idx, im_t in enumerate(tiles):
            x = left_w + c_idx * (tile + pad)
            resized = im_t.resize((tile, tile), Image.Resampling.BICUBIC)
            canvas.paste(resized, (x, y))
            draw.rectangle([x, y, x + tile - 1, y + tile - 1], outline=(180, 180, 180), width=1)
        # Annotate selected channel and mask stats on Col 3 & 4
        x3 = left_w + 2 * (tile + pad)
        draw.text(
            (x3 + 4, y + tile - 18),
            f"ch{sel_meta['channel']}({sel_meta['reliability']}) r={rad}",
            fill=(180, 20, 20),
            font=small_font,
        )
        x4 = left_w + 3 * (tile + pad)
        draw.text(
            (x4 + 4, y + tile - 18),
            f"hidInk={hid_ratio:.1%} p={patch_frac:.1%}",
            fill=(180, 20, 20),
            font=small_font,
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def run_a3_bcss(
    cfg: Mapping[str, Any],
    roots: Mapping[str, Path],
    out_dir: Path,
    audit_dir: Path,
    a0_summary: Mapping[str, Any],
    repo_commit: str,
    force: bool = False,
) -> Dict[str, Any]:
    """Process BCSS dataset, verify 6-channel masks & 8-CC instances, emit assets/bcss & records/bcss.jsonl."""
    bcss_root = roots["bcss_root"]
    src_root = roots["src_root"]
    image_size = int(cfg.get("image_size", 448))
    patch_size = int(cfg.get("patch_size", 16))
    fg_thr = int(cfg.get("foreground_threshold", 128))
    mask_thr = int(cfg.get("mask_threshold", 128))

    csv_path = bcss_root / "train_val_info.csv"
    manifest_audit_path = bcss_root / "manifest_audit.json"

    a3_fp = sha256_json(
        {
            "stage": "a3_bcss_v2",
            "repo_commit": repo_commit,
            "cfg": portable_config_subset(cfg),
            "csv_sha256": sha256_file(csv_path),
            "manifest_audit_sha256": sha256_file(manifest_audit_path),
            "blocked_chars_sha256": a0_summary["artifacts_sha256"]["eval/blocked_chars.txt"],
        }
    )

    records_path = out_dir / "records/bcss.jsonl"
    preview_path = audit_dir / "bcss_preview.png"
    bcss_audit_dir = audit_dir / "bcss_audit"
    a3_audit_path = audit_dir / "a3_bcss_audit.json"

    cached = can_reuse_shard(
        out_dir,
        "a3_bcss",
        a3_fp,
        [records_path, preview_path, a3_audit_path],
        force=force,
    )
    if cached is not None:
        return cached["summary"]

    manifest_audit = read_json(manifest_audit_path)
    v1_char_map: Dict[str, Dict[str, Any]] = manifest_audit["v1_char_map"]
    blocked_chars: Set[str] = set(a0_summary["blocked_chars"])

    # Read CSV strictly as strings (preserve leading zeros & hyphenated IDs)
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        csv_rows = list(csv.reader(f))

    assert len(csv_rows) == 1077, f"Expected 1077 BCSS CSV rows, got {len(csv_rows)}"
    all_ids = [r[0] for r in csv_rows]
    assert len(all_ids) == len(set(all_ids)), "Duplicate string IDs in BCSS train_val_info.csv!"

    # Assert 5 previously discarded samples have not leaked back
    id_set = set(all_ids)
    for bad_id in DISCARDED_IDS:
        assert bad_id not in id_set, f"Discarded BCSS ID leaked back into CSV: {bad_id}"
        assert not (bcss_root / f"images/{bad_id}.png").exists(), f"Discarded image exists: {bad_id}"
        assert not (bcss_root / f"masks/{bad_id}").exists(), f"Discarded mask dir exists: {bad_id}"

    assets_img_dir = out_dir / "assets/bcss/images"
    assets_mask_dir = out_dir / "assets/bcss/masks"
    assets_img_dir.mkdir(parents=True, exist_ok=True)
    assets_mask_dir.mkdir(parents=True, exist_ok=True)
    bcss_audit_dir.mkdir(parents=True, exist_ok=True)

    first_reject: Counter[str] = Counter()
    quarantined_reasons: Counter[str] = Counter()
    extra_flags_cnt: Counter[str] = Counter()
    reliability_record_cnt: Counter[str] = Counter()
    channel_reliability_cnt: Counter[str] = Counter()
    instance_reliability_cnt: Counter[str] = Counter()
    kept_chars: Counter[str] = Counter()

    records: List[Dict[str, Any]] = []
    audit_overlay_rows: List[Dict[str, Any]] = []
    quarantined_rows: List[Dict[str, Any]] = []

    preview_font = _load_preview_font(15)
    preview_cache: Dict[str, Tuple[Dict[str, Any], np.ndarray, np.ndarray, np.ndarray, List[Dict[str, Any]]]] = {}
    candidate_mismatch_id: str | None = None
    candidate_multi_stroke_id: str | None = None
    candidate_border_or_low_id: str | None = None
    worst_cov_score = 2.0

    # Sort deterministically by string ID while preserving original CSV row index in provenance
    indexed_rows = sorted(enumerate(csv_rows), key=lambda x: x[1][0])

    for csv_row_idx, row in indexed_rows:
        if len(row) != 8:
            raise ValueError(f"Malformed BCSS CSV row {csv_row_idx}: {row}")
        sample_id = row[0]
        v1 = row[1]
        csv_counts = [int(x) for x in row[2:8]]

        if v1 == "0":
            first_reject["single_stroke_slice_v1_0"] += 1
            continue
        if v1 not in v1_char_map:
            raise ValueError(f"Unknown BCSS v1={v1} for ID={sample_id}")
        ch = v1_char_map[v1]["char"]
        if ch in blocked_chars:
            first_reject["blocked_val107_char"] += 1
            continue
        src_file = src_root / f"{ch}.png"
        if not src_file.exists():
            first_reject["missing_source_glyph"] += 1
            continue

        img_path = bcss_root / f"images/{sample_id}.png"
        if not img_path.exists():
            first_reject["missing_image_file"] += 1
            continue

        raw_img_sha = sha256_file(img_path)
        with Image.open(img_path) as im:
            orig_w, orig_h = im.size
            gray_orig_pil, has_alpha = composite_white_gray(im)
        gray_orig = np.asarray(gray_orig_pil, dtype=np.uint8)
        ink_orig = gray_orig < fg_thr
        ink_orig_px = int(ink_orig.sum())
        if ink_orig_px == 0 or ink_orig_px == orig_w * orig_h:
            quarantined_reasons["blank_white_or_black"] += 1
            quarantined_rows.append({"bcss_id": sample_id, "char": ch, "reason": "blank_white_or_black"})
            continue

        # Transform target image: white composite -> centered pad to square -> bicubic 448
        gray_448_pil, transform = pad_square_and_resize_gray(
            gray_orig_pil, target_size=image_size, fill=255, resample=Image.Resampling.BICUBIC
        )
        gray_448 = np.asarray(gray_448_pil, dtype=np.uint8)
        ink_448 = gray_448 < fg_thr
        ink_448_px = int(ink_448.sum())
        if ink_448_px == 0:
            quarantined_reasons["empty_448_ink"] += 1
            quarantined_rows.append({"bcss_id": sample_id, "char": ch, "reason": "empty_448_ink"})
            continue

        # Load all 6 channel masks, align size via NEAREST if mismatched, threshold >= 128
        size_mismatch = False
        has_low_gray_mask = False
        mask_orig_sizes: List[List[int]] = []
        ch_masks_orig = np.zeros((6, orig_h, orig_w), dtype=bool)
        ch_masks_448 = np.zeros((6, image_size, image_size), dtype=np.uint8)
        mask_raw_shas: Dict[str, str] = {}

        for j in range(1, 7):
            mp = bcss_root / f"masks/{sample_id}/{j}.png"
            mask_raw_shas[str(j)] = sha256_file(mp)
            with Image.open(mp) as mim:
                mw, mh = mim.size
                mask_orig_sizes.append([mw, mh])
                m_gray = mim.convert("L")
            if (mw, mh) != (orig_w, orig_h):
                size_mismatch = True
                m_gray = m_gray.resize((orig_w, orig_h), Image.Resampling.NEAREST)
            m_arr = np.asarray(m_gray, dtype=np.uint8)
            if bool(((m_arr > 0) & (m_arr < mask_thr)).any()):
                has_low_gray_mask = True
            mb = m_arr >= mask_thr
            assert bool(mb.any()) == (csv_counts[j - 1] > 0), (
                f"BCSS mask presence disagrees with CSV count for {sample_id} ch={j}: csv={csv_counts[j-1]}"
            )
            ch_masks_orig[j - 1] = mb
            ch_masks_448[j - 1] = apply_shared_pad_resize_mask(mb, transform).astype(np.uint8)

        # Coverage & precision metrics on aligned original resolution
        union_orig = ch_masks_orig.any(axis=0)
        inter_px = int((ink_orig & union_orig).sum())
        union_mask_px = int(union_orig.sum())
        ink_cov = float(inter_px / max(ink_orig_px, 1))
        mask_prec = float(inter_px / max(union_mask_px, 1))
        uncovered_orig = ink_orig & (~union_orig)
        border_info = _detect_border_metrics(ink_orig, uncovered_orig)

        # Verify 000091 acceptance spec explicitly
        if sample_id == "000091":
            assert ch == "下", f"000091 must be '下', got {ch}"
            assert [bool(ch_masks_448[k].any()) for k in range(6)] == [True, True, True, False, False, False], (
                "000091 channel non-empty pattern must be [T,T,T,F,F,F]"
            )

        # Per-channel 8-connected components splitting vs CSV stroke count
        instances_448: List[np.ndarray] = []
        inst_channels: List[int] = []
        inst_is_stroke: List[bool] = []
        inst_meta: List[Dict[str, Any]] = []
        channel_audit: List[Dict[str, Any]] = []

        for j in range(1, 7):
            expected_n = csv_counts[j - 1]
            if expected_n == 0:
                continue
            mb_orig = ch_masks_orig[j - 1]
            labeled, n_cc = ndimage.label(mb_orig, structure=np.ones((3, 3), dtype=int))
            cc_areas = [int((labeled == k).sum()) for k in range(1, n_cc + 1)]
            total_ch_area = max(sum(cc_areas), 1)
            min_cc_area = min(cc_areas) if cc_areas else 0
            min_cc_frac = min_cc_area / total_ch_area

            # Reliable stroke split requires exact 8-CC count AND no tiny speck pretending to be a stroke
            cc_exact = (
                n_cc == expected_n
                and min_cc_area >= MIN_CC_AREA_PX
                and min_cc_frac >= MIN_CC_AREA_FRAC
            )

            split_ok = False
            if cc_exact:
                # Project each CC to 448 and verify non-empty ink & remaining visible ink
                cand_masks: List[Tuple[np.ndarray, int, int]] = []
                all_valid = True
                for k in range(1, n_cc + 1):
                    cc_448 = apply_shared_pad_resize_mask(labeled == k, transform)
                    area_448 = int(cc_448.sum())
                    ink_overlap = int((cc_448 & ink_448).sum())
                    rem_ink = ink_448_px - ink_overlap
                    if area_448 == 0 or ink_overlap == 0 or rem_ink <= 0:
                        all_valid = False
                        break
                    cand_masks.append((cc_448, area_448, ink_overlap))
                if all_valid and len(cand_masks) == expected_n:
                    split_ok = True
                    # Sort CCs deterministically by (centroid_y, centroid_x)
                    def _cc_sort_key(item: Tuple[np.ndarray, int, int]) -> Tuple[float, float]:
                        ys, xs = np.nonzero(item[0])
                        return (float(ys.mean()), float(xs.mean()))
                    cand_masks.sort(key=_cc_sort_key)
                    for cc_m, area_448, ink_ov in cand_masks:
                        mid = len(instances_448)
                        instances_448.append(cc_m.astype(np.uint8))
                        inst_channels.append(j)
                        inst_is_stroke.append(True)
                        inst_meta.append(
                            {
                                "mask_id": mid,
                                "channel": j,
                                "channel_name": CHANNEL_NAMES[j],
                                "reliability": "stroke",
                                "area_448_px": area_448,
                                "ink_overlap_448_px": ink_ov,
                            }
                        )
                        instance_reliability_cnt["stroke"] += 1
                    channel_reliability_cnt["stroke"] += 1
                    channel_audit.append(
                        {
                            "channel": j,
                            "expected_count": expected_n,
                            "cc_count": int(n_cc),
                            "reliability": "stroke",
                            "min_cc_area_orig": min_cc_area,
                        }
                    )

            if not split_ok:
                # Fallback to single-channel region mask without forced splitting
                reg_448 = ch_masks_448[j - 1] > 0
                area_448 = int(reg_448.sum())
                ink_ov = int((reg_448 & ink_448).sum())
                rem_ink = ink_448_px - ink_ov
                if area_448 > 0 and ink_ov > 0 and rem_ink > 0:
                    mid = len(instances_448)
                    instances_448.append(reg_448.astype(np.uint8))
                    inst_channels.append(j)
                    inst_is_stroke.append(False)
                    reason_detail = (
                        "merged_or_touching"
                        if n_cc < expected_n
                        else ("fragmented_or_speck" if n_cc > expected_n else "tiny_speck_or_degenerate_cc")
                    )
                    inst_meta.append(
                        {
                            "mask_id": mid,
                            "channel": j,
                            "channel_name": CHANNEL_NAMES[j],
                            "reliability": "region",
                            "fallback_reason": reason_detail,
                            "area_448_px": area_448,
                            "ink_overlap_448_px": ink_ov,
                        }
                    )
                    instance_reliability_cnt["region"] += 1
                    channel_reliability_cnt["region"] += 1
                    channel_audit.append(
                        {
                            "channel": j,
                            "expected_count": expected_n,
                            "cc_count": int(n_cc),
                            "reliability": "region",
                            "fallback_reason": reason_detail,
                            "min_cc_area_orig": min_cc_area,
                        }
                    )
                else:
                    channel_reliability_cnt["dropped_unusable"] += 1
                    channel_audit.append(
                        {
                            "channel": j,
                            "expected_count": expected_n,
                            "cc_count": int(n_cc),
                            "reliability": "unusable",
                        }
                    )

        if not instances_448:
            quarantined_reasons["no_usable_mask_instances"] += 1
            quarantined_rows.append({"bcss_id": sample_id, "char": ch, "reason": "no_usable_mask_instances"})
            continue

        # Quality flags (do not auto-delete low-coverage or border samples; route to manual audit overlays)
        flags: List[str] = []
        if size_mismatch:
            flags.append("size_mismatch_resized")
        if has_low_gray_mask:
            flags.append("low_gray_mask_pixels")
        if ink_cov < 0.90:
            flags.append("low_ink_coverage_lt90")
        if mask_prec < 0.90:
            flags.append("low_mask_precision_lt90")
        if border_info["border_touch"]:
            flags.append("border_touch")
        if border_info["border_frame_suspect"]:
            flags.append("border_frame_suspect")
        if has_alpha:
            flags.append("has_alpha")
        for fl in flags:
            extra_flags_cnt[fl] += 1

        n_stroke_inst = sum(1 for x in inst_is_stroke if x)
        n_region_inst = sum(1 for x in inst_is_stroke if not x)
        if n_stroke_inst > 0 and n_region_inst == 0:
            rec_reliability = "stroke"
            allowed_tasks = ["STROKE"]
        elif n_stroke_inst > 0 and n_region_inst > 0:
            rec_reliability = "mixed"
            allowed_tasks = ["STROKE", "REGION"]
        else:
            rec_reliability = "region"
            allowed_tasks = ["REGION"]
        reliability_record_cnt[rec_reliability] += 1

        # Save 448 PNG image and compressed .npz mask asset
        out_img_path = assets_img_dir / f"{sample_id}.png"
        gray_448_pil.save(out_img_path, format="PNG")
        out_img_sha = sha256_file(out_img_path)

        out_mask_path = assets_mask_dir / f"{sample_id}.npz"
        inst_stack = np.stack(instances_448, axis=0)
        np.savez_compressed(
            out_mask_path,
            channels=ch_masks_448,
            instances=inst_stack,
            instance_channel=np.asarray(inst_channels, dtype=np.int16),
            instance_is_stroke=np.asarray(inst_is_stroke, dtype=bool),
        )
        out_mask_sha = sha256_file(out_mask_path)

        transform_full = dict(transform)
        transform_full["mask_size_aligned_nearest"] = size_mismatch
        transform_full["mask_orig_sizes"] = mask_orig_sizes
        transform_full["mask_threshold"] = mask_thr
        transform_full["mask_version"] = "bcss-6ch-8cc-v1"

        rec = {
            "record_id": f"bcss:{sample_id}",
            "source": "bcss",
            "split": "train",
            "character": ch,
            "unicode": unicode_codepoint(ch),
            "style_id": None,
            "src_path": encode_alias_path("src_root", f"{ch}.png"),
            "target_path": encode_alias_path("pkg_root", f"assets/bcss/images/{sample_id}.png"),
            "raw_sha256": raw_img_sha,
            "target_sha256": out_img_sha,
            "has_bf": False,
            "has_jt": False,
            "is_replay": True,
            "pool_type": None,
            "reliability": rec_reliability,
            "mask_ref": {
                "npz_path": encode_alias_path("pkg_root", f"assets/bcss/masks/{sample_id}.npz"),
                "npz_sha256": out_mask_sha,
                "num_channels": 6,
                "num_instances": len(inst_meta),
                "stroke_instance_ids": [m["mask_id"] for m in inst_meta if m["reliability"] == "stroke"],
                "region_instance_ids": [m["mask_id"] for m in inst_meta if m["reliability"] == "region"],
                "instances": inst_meta,
            },
            "transform": transform_full,
            "allowed_tasks": allowed_tasks,
            "ref_eligible": False,
            "target_eligible": True,
            "quality_flags": flags,
            "provenance": {
                "bcss_id": sample_id,
                "csv_row_index": csv_row_idx,
                "v1": v1,
                "csv_stroke_counts": csv_counts,
                "orig_image_path": encode_alias_path("bcss_root", f"images/{sample_id}.png"),
                "orig_mask_dir": encode_alias_path("bcss_root", f"masks/{sample_id}"),
                "orig_mask_sha256": mask_raw_shas,
                "ink_coverage": round(ink_cov, 5),
                "mask_precision": round(mask_prec, 5),
                "border_info": border_info,
                "channel_audit": channel_audit,
            },
        }
        records.append(rec)
        kept_chars[ch] += 1

        # Generate manual audit overlay if coverage < 0.90 OR border frame suspected
        needs_audit_overlay = (ink_cov < 0.90) or (mask_prec < 0.90) or border_info["border_frame_suspect"]
        if needs_audit_overlay:
            ov_name = f"{sample_id}_{unicode_codepoint(ch)}.png"
            _save_audit_overlay(
                bcss_audit_dir / ov_name,
                sample_id,
                ch,
                gray_448,
                ch_masks_448,
                ink_cov,
                mask_prec,
                flags,
                preview_font,
            )
            audit_overlay_rows.append(
                {
                    "bcss_id": sample_id,
                    "character": ch,
                    "unicode": unicode_codepoint(ch),
                    "ink_coverage": round(ink_cov, 5),
                    "mask_precision": round(mask_prec, 5),
                    "border_frame_suspect": border_info["border_frame_suspect"],
                    "max_uncovered_edge_run": border_info["max_uncovered_edge_run"],
                    "uncovered_border_strip_px": border_info["uncovered_border_strip_px"],
                    "size_mismatch": size_mismatch,
                    "reliability": rec_reliability,
                    "flags": flags,
                    "overlay_file": ov_name,
                }
            )

        # Track representative examples for A3 acceptance preview panel (4 distinct characters)
        if sample_id == "000091":
            preview_cache[sample_id] = (rec, gray_448, ch_masks_448, inst_stack, inst_meta)
        if size_mismatch and candidate_mismatch_id is None and sample_id != "000091":
            candidate_mismatch_id = sample_id
            preview_cache[sample_id] = (rec, gray_448, ch_masks_448, inst_stack, inst_meta)
        mismatch_char = preview_cache[candidate_mismatch_id][0]["character"] if candidate_mismatch_id else None
        if (
            max(csv_counts) >= 3
            and any(m["reliability"] == "stroke" and csv_counts[m["channel"] - 1] >= 3 for m in inst_meta)
            and candidate_multi_stroke_id is None
            and ch not in ("下", mismatch_char)
        ):
            candidate_multi_stroke_id = sample_id
            preview_cache[sample_id] = (rec, gray_448, ch_masks_448, inst_stack, inst_meta)
        multi_char = preview_cache[candidate_multi_stroke_id][0]["character"] if candidate_multi_stroke_id else None
        if (border_info["border_frame_suspect"] and ink_cov < 0.90) and ch not in ("下", mismatch_char, multi_char):
            # Prefer a distinct-character sample with both border frame anomaly and low coverage
            score = ink_cov - (0.20 if n_region_inst > 0 else 0.0)
            if score < worst_cov_score:
                worst_cov_score = score
                candidate_border_or_low_id = sample_id
                preview_cache[sample_id] = (rec, gray_448, ch_masks_448, inst_stack, inst_meta)

    assert first_reject["single_stroke_slice_v1_0"] == 114
    assert first_reject["blocked_val107_char"] == 27
    assert len(records) + len(quarantined_rows) == 936
    assert 1077 == sum(first_reject.values()) + len(quarantined_rows) + len(records)
    assert len(kept_chars) == 24, f"Expected 24 BCSS chars, got {len(kept_chars)}"

    # Write records/bcss.jsonl stably sorted by record_id
    records.sort(key=lambda r: r["record_id"])
    n_written, bcss_jsonl_sha = write_jsonl(records_path, records)
    assert n_written == len(records)

    # Write bcss_audit index JSON and CSV
    audit_overlay_rows.sort(key=lambda r: (min(r["ink_coverage"], r["mask_precision"]), r["bcss_id"]))
    write_json(bcss_audit_dir / "bcss_audit_index.json", audit_overlay_rows)
    with (bcss_audit_dir / "bcss_audit_summary.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "bcss_id",
                "character",
                "unicode",
                "ink_coverage",
                "mask_precision",
                "border_frame_suspect",
                "max_uncovered_edge_run",
                "uncovered_border_strip_px",
                "size_mismatch",
                "reliability",
                "flags",
                "overlay_file",
            ],
        )
        writer.writeheader()
        for r in audit_overlay_rows:
            row_copy = dict(r)
            row_copy["flags"] = ";".join(r["flags"])
            writer.writerow(row_copy)

    # Build 4x6 acceptance preview panel
    assert "000091" in preview_cache
    assert candidate_mismatch_id is not None
    assert candidate_multi_stroke_id is not None
    assert candidate_border_or_low_id is not None
    preview_rows = [
        ("1. 000091 Ref Case", *preview_cache["000091"]),
        ("2. Size Mismatch", *preview_cache[candidate_mismatch_id]),
        ("3. Multi-Stroke Ch", *preview_cache[candidate_multi_stroke_id]),
        ("4. Border/LowCov", *preview_cache[candidate_border_or_low_id]),
    ]
    _build_bcss_preview_panel(preview_path, preview_rows, patch_size=patch_size)

    summary = {
        "source": "bcss",
        "counts": {
            "raw_total": 1077,
            "excluded_total": sum(first_reject.values()),
            "first_reject_counts": dict(first_reject),
            "quarantined_total": len(quarantined_rows),
            "quarantined_reasons": dict(quarantined_reasons),
            "ref_only_total": 0,
            "target_eligible_total": len(records),
            "unique_chars": len(kept_chars),
            "chars_distribution": dict(sorted(kept_chars.items())),
        },
        "verification": {
            "discarded_5_absent_verified": True,
            "size_mismatch_aligned_count": extra_flags_cnt["size_mismatch_resized"],
            "low_gray_mask_count": extra_flags_cnt["low_gray_mask_pixels"],
            "low_ink_coverage_lt90_count": extra_flags_cnt["low_ink_coverage_lt90"],
            "low_mask_precision_lt90_count": extra_flags_cnt["low_mask_precision_lt90"],
            "border_touch_count": extra_flags_cnt["border_touch"],
            "border_frame_suspect_count": extra_flags_cnt["border_frame_suspect"],
            "manual_audit_overlays_generated": len(audit_overlay_rows),
            "record_reliability_counts": dict(reliability_record_cnt),
            "channel_reliability_counts": dict(channel_reliability_cnt),
            "instance_reliability_counts": dict(instance_reliability_cnt),
            "preview_sample_ids": {
                "case_000091": "000091",
                "case_size_mismatch": candidate_mismatch_id,
                "case_multi_stroke": candidate_multi_stroke_id,
                "case_border_or_low_cov": candidate_border_or_low_id,
            },
        },
        "quarantined_records": quarantined_rows,
        "artifacts_sha256": {
            "records/bcss.jsonl": bcss_jsonl_sha,
        },
    }

    write_json(a3_audit_path, summary)
    save_shard_meta(out_dir, "a3_bcss", a3_fp, summary, [records_path])
    return summary
