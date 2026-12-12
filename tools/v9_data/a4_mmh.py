"""A4: Build MakeMeAHanzi (MMH) complementary glyph pool via deterministic pure-Python SVG rasterization."""

from __future__ import annotations

import json
import os
import re
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Set, Tuple

import numpy as np
from matplotlib.backends.backend_agg import RendererAgg
from matplotlib.path import Path as MplPath
from matplotlib.transforms import Affine2D
from PIL import Image, ImageDraw, ImageFont

from util.v9_paths import encode_alias_path

from .common import (
    can_reuse_shard,
    portable_config_subset,
    read_json,
    save_shard_meta,
    sha256_file,
    sha256_json,
    sha256_text,
    unicode_codepoint,
    unicode_hex,
    write_json,
    write_jsonl,
)

IDCS = set("⿰⿱⿲⿳⿴⿵⿶⿷⿸⿹⿺⿻")
TOKEN_RE = re.compile(r"[MLQCZ]|[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")
SANITY_TEST_CHARS = ["上", "下", "永", "龍", "龜", "鬱"]

STROKE_PALETTE = [
    (220, 38, 38),
    (37, 99, 235),
    (5, 150, 105),
    (217, 119, 6),
    (124, 58, 237),
    (219, 39, 119),
    (8, 145, 178),
    (101, 163, 13),
    (234, 88, 12),
    (79, 70, 229),
]


def _load_font(size: int = 15) -> ImageFont.ImageFont:
    for p in (
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/STHeiti Medium.ttc",
        "/System/Library/Fonts/Hiragino Sans GB.ttc",
        "/Library/Fonts/Arial Unicode.ttf",
    ):
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def parse_mmh_svg_path(d: str, scale: float = 1.75) -> Tuple[MplPath, Tuple[float, float, float, float]]:
    """Parse MakeMeAHanzi SVG path (M/L/Q/C/Z) into a Matplotlib Path in RendererAgg coordinates.

    MakeMeAHanzi native viewBox is 1024x1024 with transform `scale(1, -1) translate(0, -900)`,
    so top-down 1024 coordinates are `x' = x, y' = 900 - y`.
    RendererAgg uses bottom-left origin in pixel space, so `y_agg = (1024 - y') * scale = (124 + y) * scale`.
    Returns `(mpl_path, (min_x_td, min_y_td, max_x_td, max_y_td))` in 1024 top-down coordinates.
    """
    tokens = TOKEN_RE.findall(d)
    if not tokens:
        raise ValueError("Empty SVG path string")
    i = 0
    cmd: str | None = None
    cur = (0.0, 0.0)
    start = (0.0, 0.0)
    verts: List[Tuple[float, float]] = []
    codes: List[int] = []

    min_x, min_y = 1e9, 1e9
    max_x, max_y = -1e9, -1e9

    def track(x: float, y: float) -> Tuple[float, float]:
        nonlocal min_x, min_y, max_x, max_y
        y_td = 900.0 - y
        if x < min_x:
            min_x = x
        if x > max_x:
            max_x = x
        if y_td < min_y:
            min_y = y_td
        if y_td > max_y:
            max_y = y_td
        return (x * scale, (124.0 + y) * scale)

    while i < len(tokens):
        t = tokens[i]
        if t in "MLQCZ":
            cmd = t
            i += 1
            if cmd == "Z":
                verts.append(track(*start))
                codes.append(MplPath.CLOSEPOLY)
                cur = start
                continue
        if cmd == "M":
            x, y = float(tokens[i]), float(tokens[i + 1])
            i += 2
            cur = (x, y)
            start = cur
            verts.append(track(x, y))
            codes.append(MplPath.MOVETO)
            cmd = "L"
        elif cmd == "L":
            x, y = float(tokens[i]), float(tokens[i + 1])
            i += 2
            cur = (x, y)
            verts.append(track(x, y))
            codes.append(MplPath.LINETO)
        elif cmd == "Q":
            cx, cy, x, y = float(tokens[i]), float(tokens[i + 1]), float(tokens[i + 2]), float(tokens[i + 3])
            i += 4
            verts.extend([track(cx, cy), track(x, y)])
            codes.extend([MplPath.CURVE3, MplPath.CURVE3])
            cur = (x, y)
        elif cmd == "C":
            c1x, c1y, c2x, c2y, x, y = (
                float(tokens[i]),
                float(tokens[i + 1]),
                float(tokens[i + 2]),
                float(tokens[i + 3]),
                float(tokens[i + 4]),
                float(tokens[i + 5]),
            )
            i += 6
            verts.extend([track(c1x, c1y), track(c2x, c2y), track(x, y)])
            codes.extend([MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4])
            cur = (x, y)
        else:
            raise ValueError(f"Unsupported SVG command {cmd!r} in path: {d[:60]}")

    if not verts:
        raise ValueError("Parsed SVG path contains zero vertices")
    return MplPath(verts, codes), (min_x, min_y, max_x, max_y)


# Per-worker cached RendererAgg to avoid repeated allocation
_WORKER_RENDERER: Tuple[int, RendererAgg, Any, Affine2D] | None = None


def _get_renderer(hi_size: int) -> Tuple[RendererAgg, Any, Affine2D]:
    global _WORKER_RENDERER
    if _WORKER_RENDERER is None or _WORKER_RENDERER[0] != hi_size:
        renderer = RendererAgg(hi_size, hi_size, dpi=100)
        gc = renderer.new_gc()
        gc.set_foreground((0.0, 0.0, 0.0, 1.0))
        gc.set_linewidth(0.0)
        gc.set_antialiased(True)
        ident = Affine2D()
        _WORKER_RENDERER = (hi_size, renderer, gc, ident)
    return _WORKER_RENDERER[1], _WORKER_RENDERER[2], _WORKER_RENDERER[3]


def rasterize_mmh_glyph(
    strokes: Sequence[str],
    medians: Sequence[Sequence[Sequence[float]]],
    target_size: int = 448,
    supersample: int = 4,
    fg_thr: int = 128,
) -> Dict[str, Any]:
    """Rasterize full glyph (antialiased 448 white-bg black-ink) and ordered per-stroke binary masks."""
    if not strokes or len(strokes) != len(medians):
        raise ValueError(f"Stroke/median count mismatch: {len(strokes)} vs {len(medians)}")
    hi_size = target_size * supersample
    scale = hi_size / 1024.0
    renderer, gc, ident = _get_renderer(hi_size)

    full_hi = np.zeros((hi_size, hi_size), dtype=np.uint8)
    stroke_masks: List[np.ndarray] = []
    stroke_areas: List[int] = []
    empty_strokes: List[int] = []
    out_of_bounds_strokes: List[int] = []
    med_hits = 0
    med_total = 0
    per_stroke_med_ok = True

    overall_bounds = [1e9, 1e9, -1e9, -1e9]

    for s_idx, (st, med) in enumerate(zip(strokes, medians)):
        mpath, (bx0, by0, bx1, by1) = parse_mmh_svg_path(st, scale=scale)
        overall_bounds[0] = min(overall_bounds[0], bx0)
        overall_bounds[1] = min(overall_bounds[1], by0)
        overall_bounds[2] = max(overall_bounds[2], bx1)
        overall_bounds[3] = max(overall_bounds[3], by1)
        if bx0 < -1.0 or by0 < -1.0 or bx1 > 1025.0 or by1 > 1025.0:
            out_of_bounds_strokes.append(s_idx)

        renderer.clear()
        renderer.draw_path(gc, mpath, ident, rgbFace=(0.0, 0.0, 0.0, 1.0))
        alpha_hi = np.asarray(renderer.buffer_rgba(), dtype=np.uint8)[:, :, 3]
        np.maximum(full_hi, alpha_hi, out=full_hi)

        # Exact supersample box average downsample
        s_ds = alpha_hi.reshape(target_size, supersample, target_size, supersample).mean(axis=(1, 3))
        m_bin = s_ds >= (255.0 - fg_thr + 1.0) if fg_thr != 128 else (s_ds >= 128.0)
        area = int(m_bin.sum())
        stroke_areas.append(area)
        if area == 0:
            empty_strokes.append(s_idx)
        stroke_masks.append(m_bin.astype(np.uint8))

        # Check medians alignment in 448 space (within 4px radius to tolerate brush tip endpoints)
        stroke_hit = 0
        for pt in med:
            mx, my = float(pt[0]), float(pt[1])
            px = int(np.clip(round(mx * target_size / 1024.0), 0, target_size - 1))
            py = int(np.clip(round((900.0 - my) * target_size / 1024.0), 0, target_size - 1))
            med_total += 1
            y0, y1 = max(0, py - 4), min(target_size, py + 5)
            x0, x1 = max(0, px - 4), min(target_size, px + 5)
            if m_bin[y0:y1, x0:x1].any():
                med_hits += 1
                stroke_hit += 1
        if med and stroke_hit == 0:
            per_stroke_med_ok = False

    full_ds = full_hi.reshape(target_size, supersample, target_size, supersample).mean(axis=(1, 3))
    full_gray = np.clip(np.rint(255.0 - full_ds), 0, 255).astype(np.uint8)
    full_bin = full_gray < fg_thr
    full_ink_px = int(full_bin.sum())
    border_clipped = bool(
        full_hi[0, :].any() or full_hi[-1, :].any() or full_hi[:, 0].any() or full_hi[:, -1].any()
    )

    stroke_stack = np.stack(stroke_masks, axis=0)
    union_bin = stroke_stack.any(axis=0)
    union_diff_px = int((full_bin != union_bin).sum())
    union_diff_ratio = float(union_diff_px / max(full_ink_px, 1))

    # Check which strokes leave visible remaining ink when masked
    maskable_stroke_ids: List[int] = []
    for s_idx in range(len(strokes)):
        m = stroke_stack[s_idx] > 0
        hid = int((full_bin & m).sum())
        rem = int((full_bin & (~m)).sum())
        if hid > 0 and rem > 0:
            maskable_stroke_ids.append(s_idx)

    return {
        "full_gray": full_gray,
        "stroke_stack": stroke_stack,
        "stroke_areas": stroke_areas,
        "empty_strokes": empty_strokes,
        "out_of_bounds_strokes": out_of_bounds_strokes,
        "border_clipped": border_clipped,
        "full_ink_px": full_ink_px,
        "union_ink_px": int(union_bin.sum()),
        "union_diff_px": union_diff_px,
        "union_diff_ratio": union_diff_ratio,
        "med_hits": med_hits,
        "med_total": med_total,
        "med_hit_rate": float(med_hits / max(med_total, 1)),
        "per_stroke_med_ok": per_stroke_med_ok,
        "maskable_stroke_ids": maskable_stroke_ids,
        "bounds_1024": [round(v, 2) for v in overall_bounds],
    }


def _render_and_save_worker(args: Tuple[Dict[str, Any], str, str, int, int]) -> Dict[str, Any]:
    """Worker to rasterize one selected MMH character, validate geometry, and write PNG + NPZ."""
    item, img_dir_str, mask_dir_str, target_size, fg_thr = args
    ch = item["character"]
    uhex = unicode_hex(ch)
    strokes = item["strokes"]
    medians = item["medians"]

    try:
        res = rasterize_mmh_glyph(strokes, medians, target_size=target_size, supersample=4, fg_thr=fg_thr)
    except Exception as exc:
        return {"ok": False, "character": ch, "error": str(exc)}

    if res["empty_strokes"] or res["full_ink_px"] == 0 or res["out_of_bounds_strokes"] or res["border_clipped"]:
        return {
            "ok": False,
            "character": ch,
            "error": (
                f"geometry_check_failed: empty={res['empty_strokes']} "
                f"oob={res['out_of_bounds_strokes']} clipped={res['border_clipped']}"
            ),
        }
    if not res["per_stroke_med_ok"] or res["med_hit_rate"] < 0.85:
        return {
            "ok": False,
            "character": ch,
            "error": f"medians_alignment_failed: rate={res['med_hit_rate']:.4f}",
        }

    img_path = Path(img_dir_str) / f"{uhex}.png"
    mask_path = Path(mask_dir_str) / f"{uhex}.npz"
    Image.fromarray(res["full_gray"], mode="L").save(img_path, format="PNG")
    np.savez_compressed(mask_path, strokes=res["stroke_stack"])

    return {
        "ok": True,
        "character": ch,
        "uhex": uhex,
        "target_sha256": sha256_file(img_path),
        "npz_sha256": sha256_file(mask_path),
        "stroke_count": len(strokes),
        "stroke_areas": res["stroke_areas"],
        "full_ink_px": res["full_ink_px"],
        "union_ink_px": res["union_ink_px"],
        "union_diff_px": res["union_diff_px"],
        "union_diff_ratio": round(res["union_diff_ratio"], 6),
        "med_hits": res["med_hits"],
        "med_total": res["med_total"],
        "med_hit_rate": round(res["med_hit_rate"], 5),
        "maskable_stroke_ids": res["maskable_stroke_ids"],
        "bounds_1024": res["bounds_1024"],
    }


def _run_render_sanity_tests(
    gmap: Mapping[str, Mapping[str, Any]],
    src_root: Path,
    sanity_img_path: Path,
    target_size: int = 448,
    fg_thr: int = 128,
) -> Dict[str, Any]:
    """Run orientation/baseline/no-mirror/no-clip sanity checks on 上/下/永 and complex glyphs, emit panel."""
    font = _load_font(15)
    small_font = _load_font(13)
    tile = 224
    left_w = 170
    top_h = 36
    pad = 6
    cols = ["SourceHanSans (448)", "MMH Rendered (448)", "Ordered Strokes + Medians", "Union vs Full Diff"]
    W = left_w + len(cols) * (tile + pad) + pad
    H = top_h + len(SANITY_TEST_CHARS) * (tile + pad) + pad
    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    for c_idx, title in enumerate(cols):
        draw.text((left_w + c_idx * (tile + pad) + 4, 8), title, fill=(10, 10, 10), font=font)

    results: Dict[str, Any] = {}

    for r_idx, ch in enumerate(SANITY_TEST_CHARS):
        assert ch in gmap, f"Sanity char missing from MMH graphics.txt: {ch}"
        rec = gmap[ch]
        res = rasterize_mmh_glyph(rec["strokes"], rec["medians"], target_size=target_size, supersample=4, fg_thr=fg_thr)
        assert not res["empty_strokes"], f"Sanity char {ch} has empty strokes"
        assert not res["out_of_bounds_strokes"], f"Sanity char {ch} out of 1024 bounds"
        assert not res["border_clipped"], f"Sanity char {ch} clipped at 1792 canvas border"
        assert res["per_stroke_med_ok"] and res["med_hit_rate"] >= 0.95, (
            f"Sanity char {ch} median alignment failed: {res['med_hit_rate']}"
        )
        assert res["union_diff_ratio"] < 0.01, f"Sanity char {ch} high union diff: {res['union_diff_ratio']}"

        # Explicit orientation / no-mirror / baseline assertions on 上, 下, 永
        st_stack = res["stroke_stack"]
        if ch == "上":
            # Stroke 0 = vertical, Stroke 1 = short right horiz (x > center), Stroke 2 = long bottom horiz (y > vertical centroid)
            y0, x0 = np.nonzero(st_stack[0] > 0)
            y1, x1 = np.nonzero(st_stack[1] > 0)
            y2, x2 = np.nonzero(st_stack[2] > 0)
            assert float(y2.mean()) > float(y0.mean()) + 80.0, "上 bottom horiz must be well below vertical centroid (upright check)"
            assert float(x1.mean()) > float(x0.mean()) + 20.0, "上 short horiz must extend right of vertical (no-mirror check)"
        elif ch == "下":
            # Stroke 0 = top horiz, Stroke 1 = vertical (y > top horiz), Stroke 2 = right dot (x > vertical)
            y0, x0 = np.nonzero(st_stack[0] > 0)
            y1, x1 = np.nonzero(st_stack[1] > 0)
            y2, x2 = np.nonzero(st_stack[2] > 0)
            assert float(y0.mean()) + 80.0 < float(y1.mean()), "下 top horiz must be well above vertical centroid (upright check)"
            assert float(x2.mean()) > float(x1.mean()) + 20.0, "下 dot must be right of vertical (no-mirror check)"
        elif ch == "永":
            # Stroke 0 = top dot (upper half), last stroke = right-down na (lower-right quadrant)
            y0, x0 = np.nonzero(st_stack[0] > 0)
            yl, xl = np.nonzero(st_stack[-1] > 0)
            assert float(y0.mean()) < 150.0, "永 top dot must lie in upper region"
            assert float(yl.mean()) > 220.0 and float(xl.mean()) > 220.0, "永 final na must lie in lower-right (upright+no-mirror)"

        results[ch] = {
            "strokes": len(rec["strokes"]),
            "full_ink_px": res["full_ink_px"],
            "union_diff_px": res["union_diff_px"],
            "union_diff_ratio": round(res["union_diff_ratio"], 6),
            "med_hit_rate": round(res["med_hit_rate"], 5),
            "bounds_1024": res["bounds_1024"],
        }

        # Draw row onto sanity panel
        y = top_h + r_idx * (tile + pad)
        draw.text((8, y + 10), f"{ch} ({unicode_codepoint(ch)})", fill=(20, 20, 20), font=font)
        meta_lines = [
            f"Strokes: {len(rec['strokes'])}",
            f"Ink: {res['full_ink_px']} px",
            f"Diff: {res['union_diff_px']} px",
            f"({res['union_diff_ratio']:.3%})",
            f"Med: {res['med_hits']}/{res['med_total']}",
        ]
        for li, line in enumerate(meta_lines):
            draw.text((8, y + 38 + li * 22), line, fill=(60, 60, 60), font=small_font)

        # Col 1: SourceHanSans
        src_p = src_root / f"{ch}.png"
        if src_p.exists():
            t1 = Image.open(src_p).convert("RGB")
        else:
            t1 = Image.new("RGB", (448, 448), (245, 245, 245))
        # Col 2: MMH rendered 448
        t2 = Image.fromarray(res["full_gray"], mode="L").convert("RGB")
        # Col 3: Per-stroke colored + medians green dots
        col_arr = np.full((target_size, target_size, 3), 255, dtype=np.float32)
        for s_i in range(len(rec["strokes"])):
            m = st_stack[s_i] > 0
            c_rgb = np.array(STROKE_PALETTE[s_i % len(STROKE_PALETTE)], dtype=np.float32)
            col_arr[m] = 0.25 * col_arr[m] + 0.75 * c_rgb
        t3 = Image.fromarray(np.clip(col_arr, 0, 255).astype(np.uint8), mode="RGB")
        d3 = ImageDraw.Draw(t3)
        for med in rec["medians"]:
            pts = [(mx * target_size / 1024.0, (900.0 - my) * target_size / 1024.0) for mx, my in med]
            if len(pts) >= 2:
                d3.line(pts, fill=(0, 180, 0), width=2)
            for px, py in pts:
                d3.ellipse([px - 2, py - 2, px + 2, py + 2], fill=(0, 140, 0))
        # Col 4: Diff highlight
        full_bin = res["full_gray"] < fg_thr
        union_bin = st_stack.any(axis=0)
        diff_arr = np.full((target_size, target_size, 3), 255, dtype=np.uint8)
        diff_arr[full_bin & union_bin] = (180, 200, 180)
        diff_arr[full_bin & (~union_bin)] = (235, 20, 20)   # in full only
        diff_arr[(~full_bin) & union_bin] = (20, 80, 235)   # in union only
        t4 = Image.fromarray(diff_arr, mode="RGB")

        for c_idx, im_t in enumerate([t1, t2, t3, t4]):
            x = left_w + c_idx * (tile + pad)
            canvas.paste(im_t.resize((tile, tile), Image.Resampling.BICUBIC), (x, y))
            draw.rectangle([x, y, x + tile - 1, y + tile - 1], outline=(180, 180, 180), width=1)

    sanity_img_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(sanity_img_path)
    return results


def _stratum_index(n_strokes: int) -> int:
    if n_strokes <= 5:
        return 0
    if n_strokes <= 10:
        return 1
    if n_strokes <= 15:
        return 2
    return 3


STRATUM_NAMES = ("1-5", "6-10", "11-15", "16+")


def _extract_components(dict_rec: Mapping[str, Any]) -> Tuple[str, str, Set[str]]:
    dec = (dict_rec.get("decomposition") or "").strip()
    rad = (dict_rec.get("radical") or "").strip()
    if not dec or dec == "？":
        idc = "UNKNOWN_DECOMP"
    elif dec[0] in IDCS:
        idc = dec[0]
    else:
        idc = "ATOMIC"
    rad_norm = rad if (rad and rad != "？") else "UNKNOWN_RADICAL"
    comps: Set[str] = {ch for ch in dec if ch not in IDCS and ch != "？"}
    if rad and rad != "？":
        comps.add(rad)
    return idc, rad_norm, comps


def _round_robin_order_stratum(
    candidates: Sequence[Dict[str, Any]],
    seed: int,
) -> List[Dict[str, Any]]:
    """Order stratum candidates via 2-level round-robin (IDC -> radical), prioritizing CP-novel components."""
    by_idc_rad: Dict[str, Dict[str, List[Dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for item in candidates:
        by_idc_rad[item["idc"]][item["radical"]].append(item)

    # Sort items inside each (idc, radical) bucket: CP-novel component first, then SHA256(seed + unicode_hex)
    for idc, rad_map in by_idc_rad.items():
        for rad, lst in rad_map.items():
            lst.sort(key=lambda x: (0 if x["has_cp_novel_component"] else 1, x["sort_key"]))

    # Order IDCs deterministically (known IDCs sorted by deterministic hash, UNKNOWN_DECOMP explicitly included)
    idc_order = sorted(by_idc_rad.keys(), key=lambda k: sha256_text(f"{seed}:idc:{k}"))
    rad_orders = {
        idc: sorted(by_idc_rad[idc].keys(), key=lambda r: sha256_text(f"{seed}:rad:{idc}:{r}"))
        for idc in idc_order
    }
    rad_rr_cursor = {idc: 0 for idc in idc_order}
    bucket_cursor = {
        (idc, rad): 0 for idc in idc_order for rad in rad_orders[idc]
    }

    ordered: List[Dict[str, Any]] = []
    while len(ordered) < len(candidates):
        progressed = False
        for idc in idc_order:
            rads = rad_orders[idc]
            n_r = len(rads)
            # Advance to next non-empty radical bucket under this IDC
            picked = None
            for offset in range(n_r):
                r_idx = (rad_rr_cursor[idc] + offset) % n_r
                rad = rads[r_idx]
                lst = by_idc_rad[idc][rad]
                b_idx = bucket_cursor[(idc, rad)]
                if b_idx < len(lst):
                    picked = lst[b_idx]
                    bucket_cursor[(idc, rad)] = b_idx + 1
                    rad_rr_cursor[idc] = (r_idx + 1) % n_r
                    break
            if picked is not None:
                ordered.append(picked)
                progressed = True
        if not progressed:
            break
    assert len(ordered) == len(candidates)
    return ordered


def run_a4_mmh(
    cfg: Mapping[str, Any],
    roots: Mapping[str, Path],
    out_dir: Path,
    audit_dir: Path,
    a0_summary: Mapping[str, Any],
    repo_commit: str,
    workers: int = 8,
    force: bool = False,
) -> Dict[str, Any]:
    """Build MMH complementary glyph pool, run sanity tests, rasterize 448 assets, emit records/mmh.jsonl."""
    mmh_root = roots["mmh_root"]
    src_root = roots["src_root"]
    font_root = roots["font_root"]
    bcss_root = roots["bcss_root"]

    seed = int(cfg.get("seed", 20261212))
    image_size = int(cfg.get("image_size", 448))
    fg_thr = int(cfg.get("foreground_threshold", 128))
    quotas = [int(q) for q in cfg.get("mmh_quotas", [192, 640, 768, 448])]
    assert len(quotas) == 4 and sum(quotas) == 2048, f"Expected 4 strata summing to 2048, got {quotas}"

    graphics_path = mmh_root / "graphics.txt"
    dict_path = mmh_root / "dictionary.txt"
    bcss_manifest_path = bcss_root / "manifest_audit.json"

    a4_fp = sha256_json(
        {
            "stage": "a4_mmh_v1",
            "repo_commit": repo_commit,
            "cfg": portable_config_subset(cfg),
            "graphics_sha256": sha256_file(graphics_path),
            "dictionary_sha256": sha256_file(dict_path),
            "bcss_manifest_sha256": sha256_file(bcss_manifest_path),
            "blocked_chars_sha256": a0_summary["artifacts_sha256"]["eval/blocked_chars.txt"],
            "d2_blocked_sha256": a0_summary["artifacts_sha256"]["eval/d2_blocked_content_chars.txt"],
        }
    )

    records_path = out_dir / "records/mmh.jsonl"
    sanity_img_path = audit_dir / "mmh_render_sanity.png"
    candidates_audit_path = audit_dir / "mmh_candidates_audit.jsonl"
    a4_audit_path = audit_dir / "a4_mmh_audit.json"

    cached = can_reuse_shard(
        out_dir,
        "a4_mmh",
        a4_fp,
        [records_path, sanity_img_path, candidates_audit_path, a4_audit_path],
        force=force,
    )
    if cached is not None:
        return cached["summary"]

    # 1. Load graphics.txt and dictionary.txt and verify integrity
    gmap: Dict[str, Dict[str, Any]] = {}
    total_paths = 0
    with graphics_path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            ch = r["character"]
            if ch in gmap:
                raise ValueError(f"Duplicate character in MMH graphics.txt line {line_no}: {ch}")
            if not r.get("strokes") or len(r["strokes"]) != len(r.get("medians", [])):
                raise ValueError(f"Malformed MMH graphics entry for {ch}")
            gmap[ch] = r
            total_paths += len(r["strokes"])

    dmap: Dict[str, Dict[str, Any]] = {}
    with dict_path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            ch = r["character"]
            if ch in dmap:
                raise ValueError(f"Duplicate character in MMH dictionary.txt line {line_no}: {ch}")
            dmap[ch] = r

    assert len(gmap) == 9574, f"Expected 9574 MMH graphics chars, got {len(gmap)}"
    assert total_paths == 112617, f"Expected 112617 MMH paths, got {total_paths}"
    assert set(gmap.keys()) == set(dmap.keys()), "MMH graphics.txt and dictionary.txt character sets differ"

    # 2. Run mandatory orientation/baseline/no-mirror/no-clip sanity test BEFORE batch generation
    sanity_results = _run_render_sanity_tests(
        gmap, src_root, sanity_img_path, target_size=image_size, fg_thr=fg_thr
    )

    # 3. Verify exact closure: 9,574 -> 9,531 -> 9,429 -> 8,857 -> 8,162 -> 8,131
    src_chars = {e.name[:-4] for e in os.scandir(src_root) if e.name.endswith(".png") and len(e.name[:-4]) == 1}
    blocked_chars: Set[str] = set(a0_summary["blocked_chars"])
    cp_train_chars: Set[str] = set(a0_summary["cp_train_chars"])
    d2_content_chars: Set[str] = set(a0_summary["d2_blocked_content_chars"])

    # Raw FONT train usable chars (matches Appendix B exactly for 8,162 / 8,131 closure)
    font_train_raw_chars: Set[str] = set()
    for d in (font_root / "train/chinese").iterdir():
        if d.is_dir():
            font_train_raw_chars.update(
                e.name[:-4] for e in os.scandir(d) if e.name.endswith(".png") and len(e.name[:-4]) == 1
            )
    font_train_usable = (font_train_raw_chars & src_chars) - blocked_chars

    bcss_manifest = read_json(bcss_manifest_path)
    bcss_usable_chars = {v["char"] for v in bcss_manifest["v1_char_map"].values()} - blocked_chars

    # Build CP known components set from dictionary.txt
    cp_components: Set[str] = set()
    for c in cp_train_chars:
        if c in dmap:
            _, _, comps = _extract_components(dmap[c])
            cp_components.update(comps)

    first_exclude: Counter[str] = Counter()
    complementary_by_stratum: List[List[Dict[str, Any]]] = [[] for _ in range(4)]
    audit_meta_by_char: Dict[str, Dict[str, Any]] = {}

    for ch in sorted(gmap.keys(), key=ord):
        grec = gmap[ch]
        drec = dmap[ch]
        n_st = len(grec["strokes"])
        strat = _stratum_index(n_st)
        idc, rad, comps = _extract_components(drec)
        novel_comps = sorted(comps - cp_components)
        has_novel = bool(novel_comps)
        uhex = unicode_hex(ch)
        skey = sha256_text(f"{seed}{uhex}")

        overlap_tags: List[str] = []
        if ch not in src_chars:
            overlap_tags.append("missing_source_glyph")
        if ch in blocked_chars:
            overlap_tags.append("blocked_val107_char")
        if ch in cp_train_chars:
            overlap_tags.append("overlap_cp_train_char")
        if ch in font_train_usable:
            overlap_tags.append("overlap_font_train_char")
        if ch in bcss_usable_chars:
            overlap_tags.append("overlap_bcss_char")
        if ch in d2_content_chars:
            overlap_tags.append("overlap_d2_content_char")

        first_reason: str | None = None
        if ch not in src_chars:
            first_reason = "missing_source_glyph"
        elif ch in blocked_chars:
            first_reason = "blocked_val107_char"
        elif ch in cp_train_chars:
            first_reason = "overlap_cp_train_char"
        elif ch in font_train_usable:
            first_reason = "overlap_font_train_char"
        elif ch in bcss_usable_chars:
            first_reason = "overlap_bcss_char"
        elif ch in d2_content_chars:
            first_reason = "overlap_d2_content_char"

        entry = {
            "character": ch,
            "unicode": unicode_codepoint(ch),
            "uhex": uhex,
            "stroke_count": n_st,
            "stratum": STRATUM_NAMES[strat],
            "stratum_idx": strat,
            "idc": idc,
            "radical": rad,
            "decomposition": drec.get("decomposition", ""),
            "has_cp_novel_component": has_novel,
            "novel_cp_components": novel_comps,
            "sort_key": skey,
            "first_exclude_reason": first_reason,
            "extra_overlap_tags": overlap_tags,
            "status": "excluded" if first_reason is not None else "complementary_pool",
        }
        audit_meta_by_char[ch] = entry

        if first_reason is not None:
            first_exclude[first_reason] += 1
        else:
            complementary_by_stratum[strat].append(
                {
                    **entry,
                    "strokes": grec["strokes"],
                    "medians": grec["medians"],
                }
            )

    # Assert exact Appendix B closure numbers!
    n_src_matched = 9574 - first_exclude["missing_source_glyph"]
    n_after_val = n_src_matched - first_exclude["blocked_val107_char"]
    n_after_cp = n_after_val - first_exclude["overlap_cp_train_char"]
    n_after_font = n_after_cp - first_exclude["overlap_font_train_char"]
    n_complementary = sum(len(s) for s in complementary_by_stratum)
    stratum_cand_counts = [len(s) for s in complementary_by_stratum]

    assert n_src_matched == 9531, f"Expected 9531 src-matched MMH chars, got {n_src_matched}"
    assert n_after_val == 9429, f"Expected 9429 non-val MMH chars, got {n_after_val}"
    assert n_after_cp == 8857, f"Expected 8857 after CP, got {n_after_cp}"
    assert n_after_font == 8162, f"Expected 8162 after FONT, got {n_after_font}"
    assert n_complementary == 8131, f"Expected 8131 complementary MMH chars, got {n_complementary}"
    assert stratum_cand_counts == [294, 2693, 3417, 1727], f"Unexpected strata counts: {stratum_cand_counts}"

    # 4. Deterministic 2-level round-robin ordering per stratum and parallel rasterization
    ordered_by_stratum = [
        _round_robin_order_stratum(complementary_by_stratum[i], seed) for i in range(4)
    ]

    assets_img_dir = out_dir / "assets/mmh/images"
    assets_mask_dir = out_dir / "assets/mmh/masks"
    assets_img_dir.mkdir(parents=True, exist_ok=True)
    assets_mask_dir.mkdir(parents=True, exist_ok=True)

    selected_records: List[Dict[str, Any]] = []
    render_failures: List[Dict[str, Any]] = []
    selected_target_by_stratum = [0, 0, 0, 0]
    selected_ref_only_by_stratum = [0, 0, 0, 0]

    with ProcessPoolExecutor(max_workers=workers) as ex:
        for s_idx in range(4):
            quota = quotas[s_idx]
            queue = ordered_by_stratum[s_idx]
            cursor = 0
            while selected_target_by_stratum[s_idx] < quota and cursor < len(queue):
                needed = quota - selected_target_by_stratum[s_idx]
                # Fetch exact needed count plus tiny slack for any single-stroke chars in this slice
                slack = 10 if s_idx == 0 and cursor == 0 else 0
                batch_end = min(len(queue), cursor + needed + slack)
                batch_items = queue[cursor:batch_end]
                cursor = batch_end

                worker_args = [
                    (it, str(assets_img_dir), str(assets_mask_dir), image_size, fg_thr)
                    for it in batch_items
                ]
                results = list(ex.map(_render_and_save_worker, worker_args))

                for it, r in zip(batch_items, results):
                    ch = it["character"]
                    uhex = it["uhex"]
                    if selected_target_by_stratum[s_idx] >= quota:
                        # Clean up any over-rendered slack assets so assets/mmh strictly matches records/mmh.jsonl
                        p_img = assets_img_dir / f"{uhex}.png"
                        p_msk = assets_mask_dir / f"{uhex}.npz"
                        if p_img.exists():
                            p_img.unlink()
                        if p_msk.exists():
                            p_msk.unlink()
                        continue

                    if not r["ok"]:
                        render_failures.append({"character": ch, "stratum": STRATUM_NAMES[s_idx], "error": r["error"]})
                        audit_meta_by_char[ch]["status"] = "render_failed"
                        audit_meta_by_char[ch]["first_exclude_reason"] = "render_failed"
                        continue

                    is_single_or_unmaskable = (r["stroke_count"] <= 1) or (len(r["maskable_stroke_ids"]) == 0)
                    raw_vec_sha = sha256_json(
                        {
                            "character": ch,
                            "strokes": it["strokes"],
                            "medians": it["medians"],
                        }
                    )
                    qflags: List[str] = []
                    if it["idc"] == "UNKNOWN_DECOMP":
                        qflags.append("unknown_decomposition")
                    if it["radical"] == "UNKNOWN_RADICAL":
                        qflags.append("unknown_radical")
                    if r["union_diff_px"] > 50:
                        qflags.append("high_union_diff_review")

                    if is_single_or_unmaskable:
                        qflags.append("single_stroke_ref_only")
                        target_eligible = False
                        allowed_tasks: List[str] = []
                        selected_ref_only_by_stratum[s_idx] += 1
                        audit_meta_by_char[ch]["status"] = "selected_ref_only"
                    else:
                        target_eligible = True
                        allowed_tasks = ["STROKE"]
                        selected_target_by_stratum[s_idx] += 1
                        audit_meta_by_char[ch]["status"] = "selected_target"

                    selected_records.append(
                        {
                            "record_id": f"mmh:{uhex}",
                            "source": "mmh",
                            "split": "train",
                            "character": ch,
                            "unicode": unicode_codepoint(ch),
                            "style_id": "mmh_arphic_kaiti",
                            "src_path": encode_alias_path("src_root", f"{ch}.png"),
                            "target_path": encode_alias_path("pkg_root", f"assets/mmh/images/{uhex}.png"),
                            "raw_sha256": raw_vec_sha,
                            "target_sha256": r["target_sha256"],
                            "has_bf": False,
                            "has_jt": False,
                            "is_replay": True,
                            "pool_type": None,
                            "mask_ref": {
                                "npz_path": encode_alias_path("pkg_root", f"assets/mmh/masks/{uhex}.npz"),
                                "npz_sha256": r["npz_sha256"],
                                "stroke_count": r["stroke_count"],
                                "maskable_stroke_ids": r["maskable_stroke_ids"],
                                "stroke_areas_448": r["stroke_areas"],
                                "stroke_order_preserved": True,
                            },
                            "transform": {
                                "op": "mmh_svg_agg_nonzero_4x_box_downsample",
                                "svg_viewbox": [1024, 1024],
                                "coord_map": "x'=x, y'=900-y",
                                "render_canvas": [image_size * 4, image_size * 4],
                                "target_size": [image_size, image_size],
                                "fill_rule": "nonzero",
                                "downsample": "4x4_box_average",
                                "foreground_threshold": fg_thr,
                                "mask_version": "mmh-agg-nonzero-v1",
                            },
                            "allowed_tasks": allowed_tasks,
                            "ref_eligible": True,
                            "target_eligible": target_eligible,
                            "quality_flags": qflags,
                            "provenance": {
                                "font_name": "MMH Arphic Kaiti",
                                "graphics_source": encode_alias_path("mmh_root", "graphics.txt"),
                                "dictionary_source": encode_alias_path("mmh_root", "dictionary.txt"),
                                "stratum": STRATUM_NAMES[s_idx],
                                "idc": it["idc"],
                                "radical": it["radical"],
                                "decomposition": it["decomposition"],
                                "has_cp_novel_component": it["has_cp_novel_component"],
                                "novel_cp_components": it["novel_cp_components"],
                                "sort_key": it["sort_key"],
                                "full_ink_px": r["full_ink_px"],
                                "union_ink_px": r["union_ink_px"],
                                "union_diff_px": r["union_diff_px"],
                                "union_diff_ratio": r["union_diff_ratio"],
                                "med_hits": r["med_hits"],
                                "med_total": r["med_total"],
                                "med_hit_rate": r["med_hit_rate"],
                                "bounds_1024": r["bounds_1024"],
                            },
                        }
                    )

    assert selected_target_by_stratum == quotas, (
        f"MMH target quotas not met: {selected_target_by_stratum} != {quotas}"
    )

    # Sort stably by record_id and write records/mmh.jsonl
    selected_records.sort(key=lambda x: x["record_id"])
    n_written, mmh_jsonl_sha = write_jsonl(records_path, selected_records)
    assert n_written == len(selected_records)

    # Verify assets/mmh files exactly match records/mmh.jsonl
    actual_imgs = len(list(assets_img_dir.glob("*.png")))
    actual_masks = len(list(assets_mask_dir.glob("*.npz")))
    assert actual_imgs == actual_masks == n_written, (
        f"MMH asset count mismatch: imgs={actual_imgs} masks={actual_masks} records={n_written}"
    )

    # Write full 9,574 candidate & exclusion audit table
    all_audit_rows = [audit_meta_by_char[c] for c in sorted(audit_meta_by_char.keys(), key=ord)]
    _, cand_audit_sha = write_jsonl(candidates_audit_path, all_audit_rows)

    # Compute verification metrics
    diff_pxs = [r["provenance"]["union_diff_px"] for r in selected_records]
    diff_ratios = [r["provenance"]["union_diff_ratio"] for r in selected_records]
    med_rates = [r["provenance"]["med_hit_rate"] for r in selected_records]
    novel_count = sum(1 for r in selected_records if r["target_eligible"] and r["provenance"]["has_cp_novel_component"])
    idc_selected_dist = Counter(r["provenance"]["idc"] for r in selected_records if r["target_eligible"])
    rad_selected_count = len({r["provenance"]["radical"] for r in selected_records if r["target_eligible"]})
    worst_diff_top15 = [
        {
            "record_id": r["record_id"],
            "character": r["character"],
            "stroke_count": r["mask_ref"]["stroke_count"],
            "union_diff_px": r["provenance"]["union_diff_px"],
            "union_diff_ratio": r["provenance"]["union_diff_ratio"],
            "med_hit_rate": r["provenance"]["med_hit_rate"],
        }
        for r in sorted(selected_records, key=lambda x: (-x["provenance"]["union_diff_px"], x["record_id"]))[:15]
    ]

    ref_only_total = sum(selected_ref_only_by_stratum)
    target_total = sum(selected_target_by_stratum)
    unselected_complementary = n_complementary - target_total - ref_only_total - len(render_failures)
    assert 9574 == sum(first_exclude.values()) + len(render_failures) + unselected_complementary + ref_only_total + target_total

    summary = {
        "source": "mmh",
        "counts": {
            "raw_total": 9574,
            "raw_total_paths": total_paths,
            "matched_src_total": n_src_matched,
            "after_val107_total": n_after_val,
            "after_cp_total": n_after_cp,
            "after_font_total": n_after_font,
            "complementary_candidates_total": n_complementary,
            "complementary_by_stratum": dict(zip(STRATUM_NAMES, stratum_cand_counts)),
            "excluded_total": sum(first_exclude.values()),
            "first_exclude_counts": dict(first_exclude),
            "quarantined_total": len(render_failures),
            "unselected_complementary_total": unselected_complementary,
            "ref_only_total": ref_only_total,
            "ref_only_by_stratum": dict(zip(STRATUM_NAMES, selected_ref_only_by_stratum)),
            "target_eligible_total": target_total,
            "target_by_stratum": dict(zip(STRATUM_NAMES, selected_target_by_stratum)),
            "records_written_total": n_written,
        },
        "selection_coverage": {
            "target_with_cp_novel_component": novel_count,
            "target_with_cp_novel_component_ratio": round(novel_count / max(target_total, 1), 4),
            "unique_radicals_in_targets": rad_selected_count,
            "idc_distribution_in_targets": dict(sorted(idc_selected_dist.items())),
        },
        "verification": {
            "sanity_test_chars": sanity_results,
            "render_failures": render_failures,
            "union_diff_px_min_med_p95_max": [
                int(min(diff_pxs)),
                float(np.median(diff_pxs)),
                float(np.percentile(diff_pxs, 95)),
                int(max(diff_pxs)),
            ],
            "union_diff_ratio_med_max": [
                round(float(np.median(diff_ratios)), 6),
                round(float(max(diff_ratios)), 6),
            ],
            "med_hit_rate_min_med_mean": [
                round(float(min(med_rates)), 5),
                round(float(np.median(med_rates)), 5),
                round(float(np.mean(med_rates)), 5),
            ],
            "worst_union_diff_top15": worst_diff_top15,
        },
        "artifacts_sha256": {
            "records/mmh.jsonl": mmh_jsonl_sha,
            "mmh_candidates_audit.jsonl": cand_audit_sha,
        },
    }

    write_json(a4_audit_path, summary)
    save_shard_meta(out_dir, "a4_mmh", a4_fp, summary, [records_path])
    return summary
