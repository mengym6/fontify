"""Unified Fontify v9 offline diagnostic suite: D1, D2, D3, morphology, 36-glyph panel & blind cards.

Implements sections 5 (D1-D3) and 9 (9.1-9.3) of the Fontify v9 experiment specification:
  - D1: Controlled reference-swapping test (8 chars / 10 author pairs / 111 swaps / 222 main gens)
        plus 3 sensitivity controls (same-author swap, blank-white-255-before-norm ref, mismatched ref).
  - D2: General font transfer retention on A2-locked unseen-content (26 main + 2 CP-overlap) and
        unseen-style (256 pairs across 29 held-out fonts), equal-weight per font, tagging decoder type.
  - D3: Cross-author same-character leakage/bias check on 55 targets split strictly into 47 vs 8.
  - morph: Full 116-pair offline morphology metrics + JT component checks + 10,000x stratified paired bootstrap.
  - panel / blind: Fixed 36-glyph panel (18 Route-E + 18 source-complexity targets), dual-version
        blind cards (no-GT + with-GT), randomized left/right swap with separate blind_key.json,
        and explicit worst-failure panels.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import itertools
import json
from pathlib import Path
import random
import sys
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image, ImageDraw
from skimage.morphology import skeletonize
import torch
from torchvision.transforms import functional as TF

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.dual_dataset import MEAN, STD
from tools.dual_view_protocol import cache_hash, hash_files
from util.checkpoint import checkpoint_args, read_rgb_checkpoint
from util.dual_targets import load_cached_targets
from util.runb_data import DATA_PROFILES, NO_LEAK_ROOT, fixed_counts, validation_files
from util.stroke_rgb_validation import rgb01
from util.v8_gen_metrics import _iou, per_glyph_gen_metrics, shift_align_mask, summarize_gen_metrics
from util.v9_morphology import (
    evaluate_v3_screening,
    per_glyph_morphology,
    stratified_paired_bootstrap,
    summarize_morphology,
    summarize_v3_quality,
    to_gray01,
)

ARCH = "vit_base_patch16_input896x448_win_dec64_8glb_sl1"
BEIJING_TZ = timezone(timedelta(hours=8))
ALL_TASKS = ("d1", "d2", "d3", "morph", "panel", "blind")
IMAGE_SIZE = 448
BOOTSTRAP_METRICS = (
    "iou_shift16",
    "iou@0.5",
    "sk_missing4",
    "bF@2",
    "bF@2_shift16",
    "gt_endpoint_cov4",
    "fine_stroke_lt8_recall",
    "gt_thin_pos_recall_2px",
    "est_stroke_width_ratio",
    "skel_len_ratio",
    "diam_median_ratio",
    "err_skel_len",
    "err_diam_med",
    "err_thin_frac",
)


def now_beijing_str() -> str:
    return datetime.now(BEIJING_TZ).strftime("%Y-%m-%d %H:%M:%S")


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )


def load_glyph_rgb_448(path: Path | str, *, is_cp_target: bool = False) -> Image.Image:
    """Load glyph image on white background, pad non-square to square, bicubic resize to 448x448.

    Matches both DualDataset._load_image and A2 font preprocessing: composites alpha onto white,
    preserves aspect ratio without tight cropping/sharpening, and resizes with BICUBIC.
    """
    with Image.open(path) as raw:
        has_alpha = raw.mode in ("RGBA", "LA", "PA") or (
            raw.mode == "P" and "transparency" in raw.info
        )
        if has_alpha:
            rgba = raw.convert("RGBA")
            bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            image = Image.alpha_composite(bg, rgba).convert("RGB")
        else:
            image = raw.convert("RGB")
    if is_cp_target and image.size != (IMAGE_SIZE, IMAGE_SIZE):
        raise ValueError(f"CP GT image is not 448-square: {path} (got {image.size})")
    w, h = image.size
    if w != h:
        side = max(w, h)
        square = Image.new("RGB", (side, side), (255, 255, 255))
        square.paste(image, ((side - w) // 2, (side - h) // 2))
        image = square
    if image.size != (IMAGE_SIZE, IMAGE_SIZE):
        image = image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BICUBIC)
    return image


def make_blank_white_glyph_448() -> Image.Image:
    """Pure white uint8=255 448x448 RGB image (applied BEFORE ImageNet normalization)."""
    return Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE), (255, 255, 255))


def pil_to_norm_tensor(img: Image.Image) -> torch.Tensor:
    return TF.normalize(TF.to_tensor(img), MEAN, STD)


def pil_to_gray01(img: Image.Image) -> np.ndarray:
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    return (0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]).astype(np.float32)


def build_stacked_pair_tensors(
    ref_src: Image.Image,
    ref_gt: Image.Image,
    tgt_src: Image.Image,
    tgt_gt: Image.Image | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Assemble [3, 896, 448] image and target tensors.

    When tgt_gt is None (default for full-mask inference), fills the lower target slot with a
    white placeholder so GT pixels never even enter the forward tensor.
    """
    if tgt_gt is None:
        tgt_gt = make_blank_white_glyph_448()
    image = torch.cat((pil_to_norm_tensor(ref_src), pil_to_norm_tensor(tgt_src)), dim=1)
    target = torch.cat((pil_to_norm_tensor(ref_gt), pil_to_norm_tensor(tgt_gt)), dim=1)
    return image, target


def infer_decoder_type(ckpt: Mapping[str, Any]) -> str:
    """Determine checkpoint decoder head ('progressive' vs 'linear') and verify args agreement."""
    state = ckpt["model"]
    has_prog = any(k.startswith("progressive_decoder.") for k in state)
    has_lin = any(k.startswith(("decoder_embed.", "decoder_pred.")) for k in state)
    if has_prog and has_lin:
        raise ValueError("Checkpoint contains both progressive and linear decoder weights")
    inferred = "progressive" if has_prog else "linear"
    saved_dec = checkpoint_args(ckpt).get("decoder_type")
    if saved_dec is not None and saved_dec != inferred:
        raise ValueError(
            f"Checkpoint args.decoder_type={saved_dec!r} disagrees with state_dict ({inferred!r})"
        )
    return inferred


def load_model_for_diag(
    path: Path | str, device: torch.device, *, use_ema: bool = False
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Strictly load progressive or linear Fontify checkpoint (including ep14 and C1_linear_decoder)."""
    import models_train

    ckpt_path = Path(path)
    digest = sha256_file(ckpt_path)
    ckpt = read_rgb_checkpoint(ckpt_path)
    dec = infer_decoder_type(ckpt)
    model = getattr(models_train, ARCH)(dual_view=False, decoder_type=dec)
    model.load_state_dict(ckpt["model"], strict=True)
    ema_applied = False
    if use_ema and isinstance(ckpt.get("ema"), Mapping) and "shadow" in ckpt["ema"]:
        params = dict(model.named_parameters())
        with torch.no_grad():
            for name, buf in ckpt["ema"]["shadow"].items():
                if name in params:
                    params[name].data.copy_(buf.to(device=params[name].device, dtype=params[name].dtype))
        ema_applied = True
    model.fp32_decoder_pred = True
    model = model.to(device).eval()
    meta = {
        "path": str(ckpt_path.resolve()),
        "sha256": digest,
        "decoder_type": dec,
        "epoch": ckpt.get("epoch"),
        "use_ema": ema_applied,
    }
    return model, meta


@torch.no_grad()
def predict_lower_batch(
    model: torch.nn.Module,
    pairs: Sequence[tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
    bs: int = 8,
) -> list[np.ndarray]:
    """Run full-mask inference on stacked (image, target) pairs; return HxWx3 float32 RGB in [0, 1]."""
    outputs: list[np.ndarray] = []
    use_autocast = device.type == "cuda"
    for start in range(0, len(pairs), max(1, bs)):
        chunk = pairs[start : start + bs]
        imgs = torch.stack([p[0] for p in chunk], dim=0).to(device)
        tgts = torch.stack([p[1] for p in chunk], dim=0).to(device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_autocast):
            pred = model.predict_full(imgs, tgts)
        rgb = rgb01(pred[:, :, IMAGE_SIZE:]).permute(0, 2, 3, 1).cpu().numpy().astype(np.float32)
        for i in range(rgb.shape[0]):
            outputs.append(rgb[i])
    return outputs


def rgb_to_gray01(rgb: np.ndarray) -> np.ndarray:
    return (0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]).astype(np.float32)


def binary_iou_and_shift16(
    pred_gray: np.ndarray, gt_gray: np.ndarray, *, max_shift: int = 16
) -> dict[str, Any]:
    pred = to_gray01(pred_gray) < 0.5
    gt = to_gray01(gt_gray) < 0.5
    iou_raw = _iou(pred, gt)
    pred_s, (dy, dx) = shift_align_mask(pred, gt, max_shift=max_shift)
    iou_s16 = _iou(pred_s, gt)
    return {
        "iou@0.5": float(iou_raw),
        "iou_shift16": float(iou_s16),
        "shift_dy": int(dy),
        "shift_dx": int(dx),
    }


# ---------------------------------------------------------------------------
# Strict no_leak_116 dataset loader helpers
# ---------------------------------------------------------------------------

def _v_char(row: Mapping[str, Any]) -> str:
    return row.get("character") or Path(row["image_path"]).stem


def _v_author(row: Mapping[str, Any]) -> str:
    if row.get("calligrapher"):
        return str(row["calligrapher"])
    folder = str(row["font_folder"])
    return folder[:-2] if folder.endswith(("BF", "JT")) else folder


def _v_has_bf(row: Mapping[str, Any]) -> bool:
    if "has_bf" in row:
        return bool(row["has_bf"])
    return str(row["font_folder"]).endswith("BF")


def _v_has_jt(row: Mapping[str, Any]) -> bool:
    if "has_jt" in row:
        return bool(row["has_jt"])
    return str(row["font_folder"]).endswith("JT")


def load_no_leak_metadata(data_root: Path | str, *, verify_hashes: bool = True) -> dict[str, Any]:
    """Load and verify fontdata_runb_reviewed_no_leak train/val records and fixed pairing."""
    root = Path(data_root)
    profile = DATA_PROFILES["no_leak_116"]
    train_path = root / "train_json_dual_complete/train_dual.json"
    fixed_path = root / "val_pairs_fixed_clean.json"
    val_files = validation_files(root)
    cache_dir = root / "dual_targets_complete"

    train_sha = sha256_file(train_path)
    val_sha = hash_files(val_files)
    fixed_sha = sha256_file(fixed_path)
    c_sha = cache_hash(cache_dir)

    if verify_hashes:
        if train_sha != profile["train_sha256"]:
            raise ValueError(f"train_dual.json sha256 mismatch: {train_sha}")
        if fixed_counts(fixed_path) != profile["fixed_counts"]:
            raise ValueError("val_pairs_fixed_clean.json fixed_counts mismatch")
        if val_sha != profile["val_sha256"]:
            raise ValueError(f"val_json_clean_v2 sha256 mismatch: {val_sha}")
        if c_sha != profile["cache_sha256"]:
            raise ValueError(f"dual_targets_complete cache sha256 mismatch: {c_sha}")

    train_rows = json.loads(train_path.read_text(encoding="utf-8"))
    fixed_raw = json.loads(fixed_path.read_text(encoding="utf-8"))
    val_queries: list[dict[str, Any]] = []
    for vf in val_files:
        for r in json.loads(vf.read_text(encoding="utf-8")):
            if r["target_path"] in fixed_raw:
                val_queries.append(r)

    if len(train_rows) != 1040 or len(val_queries) != 116 or len(fixed_raw) != 116:
        raise ValueError(
            f"Unexpected no_leak_116 counts: train={len(train_rows)}, val={len(val_queries)}, fixed={len(fixed_raw)}"
        )

    # Validation order matches DualDataset: top = val_queries[idx], bottom = fixed_raw[top["target_path"]].
    val_items: list[dict[str, Any]] = []
    for idx, top in enumerate(val_queries):
        bot = fixed_raw[top["target_path"]]
        val_items.append(
            {
                "val_index": idx,
                "author": _v_author(bot),
                "character": _v_char(bot),
                "has_bf": _v_has_bf(bot),
                "has_jt": _v_has_jt(bot),
                "ref_char": _v_char(top),
                "ref_src_path": top["image_path"],
                "ref_gt_path": top["target_path"],
                "target_src_path": bot["image_path"],
                "target_gt_path": bot["target_path"],
                "bottom_record": bot,
            }
        )

    return {
        "root": str(root.resolve()),
        "train_sha256": train_sha,
        "val_sha256": val_sha,
        "fixed_pair_sha256": fixed_sha,
        "cache_sha256": c_sha,
        "train_rows": train_rows,
        "val_items": val_items,
    }


# ---------------------------------------------------------------------------
# D1: Controlled reference swapping (Section 5 D1)
# ---------------------------------------------------------------------------

def build_d1_manifest(data_root: Path | str, *, verify_hashes: bool = True) -> dict[str, Any]:
    """Build and lock deterministic D1 manifest (8 chars, 10 author pairs, 111 swaps, 222 main gens).

    For each (author, character) with multiple training scans, strictly sorts by record_id and picks
    the first scan (zero cherry-picking). Also locks deterministic same-author swap and mismatched-ref
    sensitivity controls.
    """
    meta = load_no_leak_metadata(data_root, verify_hashes=verify_hashes)
    train_rows = meta["train_rows"]
    val_items = meta["val_items"]

    # Group training records by (author, char), picking the first by record_id sort.
    train_by_author_char: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for r in train_rows:
        train_by_author_char.setdefault(r["calligrapher"], {}).setdefault(r["character"], []).append(r)
    first_train_rec: dict[tuple[str, str], dict[str, Any]] = {}
    for author, cmap in train_by_author_char.items():
        for ch, recs in cmap.items():
            recs_sorted = sorted(recs, key=lambda x: x["record_id"])
            first_train_rec[(author, ch)] = recs_sorted[0]

    val_by_char: dict[str, list[dict[str, Any]]] = {}
    for item in val_items:
        val_by_char.setdefault(item["character"], []).append(item)

    author_pairs_meta: list[dict[str, Any]] = []
    swaps: list[dict[str, Any]] = []
    swap_idx = 0

    for ch in sorted(val_by_char):
        entries = sorted(val_by_char[ch], key=lambda x: x["author"])
        if len(entries) < 2:
            continue
        for ent_a, ent_b in itertools.combinations(entries, 2):
            author_a, author_b = ent_a["author"], ent_b["author"]
            shared_refs = sorted(
                set(train_by_author_char[author_a]) & set(train_by_author_char[author_b])
            )
            pair_key = f"{ch}:{author_a}_vs_{author_b}"
            author_pairs_meta.append(
                {
                    "pair_key": pair_key,
                    "target_char": ch,
                    "author_a": author_a,
                    "author_b": author_b,
                    "n_shared_refs": len(shared_refs),
                    "target_gt_a_path": ent_a["target_gt_path"],
                    "target_gt_b_path": ent_b["target_gt_path"],
                }
            )
            n_shared = len(shared_refs)
            for k, ref_ch in enumerate(shared_refs):
                rec_a = first_train_rec[(author_a, ref_ch)]
                rec_b = first_train_rec[(author_b, ref_ch)]
                alt_ref_ch = shared_refs[(k + 1) % n_shared] if n_shared >= 2 else None
                alt_rec_a = first_train_rec[(author_a, alt_ref_ch)] if alt_ref_ch is not None else None
                alt_rec_b = first_train_rec[(author_b, alt_ref_ch)] if alt_ref_ch is not None else None

                swaps.append(
                    {
                        "swap_id": f"d1_{swap_idx:03d}",
                        "pair_key": pair_key,
                        "target_char": ch,
                        "target_src_path": ent_a["target_src_path"],
                        "author_a": author_a,
                        "author_b": author_b,
                        "target_gt_a_path": ent_a["target_gt_path"],
                        "target_gt_b_path": ent_b["target_gt_path"],
                        "ref_char": ref_ch,
                        "ref_src_path": rec_a["image_path"],
                        "ref_gt_a_path": rec_a["target_path"],
                        "ref_gt_b_path": rec_b["target_path"],
                        "ref_record_id_a": rec_a["record_id"],
                        "ref_record_id_b": rec_b["record_id"],
                        # Deterministic sensitivity controls (same author alt ref + mismatched src)
                        "alt_ref_char": alt_ref_ch,
                        "alt_ref_src_path": alt_rec_a["image_path"] if alt_rec_a else None,
                        "alt_ref_gt_a_path": alt_rec_a["target_path"] if alt_rec_a else None,
                        "alt_ref_gt_b_path": alt_rec_b["target_path"] if alt_rec_b else None,
                        "alt_swap_offset": (k + 1) % n_shared if n_shared >= 2 else None,
                    }
                )
                swap_idx += 1

    target_chars = sorted({p["target_char"] for p in author_pairs_meta})
    if len(target_chars) != 8 or len(author_pairs_meta) != 10 or len(swaps) != 111:
        raise ValueError(
            f"D1 manifest count mismatch: chars={len(target_chars)}, "
            f"author_pairs={len(author_pairs_meta)}, swaps={len(swaps)}"
        )

    return {
        "schema": "fontify-v9-d1-manifest-v1",
        "created_at_utc8": now_beijing_str(),
        "data_fingerprints": {
            "train_sha256": meta["train_sha256"],
            "val_sha256": meta["val_sha256"],
            "fixed_pair_sha256": meta["fixed_pair_sha256"],
        },
        "counts": {
            "n_chars": len(target_chars),
            "n_author_pairs": len(author_pairs_meta),
            "n_swaps": len(swaps),
            "n_main_generations": 2 * len(swaps),
        },
        "target_chars": target_chars,
        "author_pairs": author_pairs_meta,
        "swaps": swaps,
    }


def score_d1_quad(
    sim_aa: float,
    sim_ab: float,
    sim_ba: float,
    sim_bb: float,
    *,
    eps: float = 1e-12,
) -> dict[str, Any]:
    """Score one D1 swap from 4-way similarities; ties are separated and never counted as hits."""
    margin_a = float(sim_aa - sim_ab)
    margin_b = float(sim_bb - sim_ba)
    tie_a = abs(margin_a) <= eps
    tie_b = abs(margin_b) <= eps
    has_tie = tie_a or tie_b
    hit_a = margin_a > eps
    hit_b = margin_b > eps
    bi_hit = hit_a and hit_b
    return {
        "sim_aa": float(sim_aa),
        "sim_ab": float(sim_ab),
        "sim_ba": float(sim_ba),
        "sim_bb": float(sim_bb),
        "margin_a": margin_a,
        "margin_b": margin_b,
        "margin_mean": 0.5 * (margin_a + margin_b),
        "same_mean": 0.5 * (float(sim_aa) + float(sim_bb)),
        "other_mean": 0.5 * (float(sim_ab) + float(sim_ba)),
        "hit_a": hit_a,
        "hit_b": hit_b,
        "tie_a": tie_a,
        "tie_b": tie_b,
        "has_tie": has_tie,
        "bidirectional_hit": bi_hit,
    }


def _agg_d1_subset(rows: Sequence[Mapping[str, Any]], metric_prefix: str) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n_swaps": 0}
    bi_hits = sum(1 for r in rows if r[metric_prefix]["bidirectional_hit"])
    ties = sum(1 for r in rows if r[metric_prefix]["has_tie"])
    hit_a = sum(1 for r in rows if r[metric_prefix]["hit_a"])
    hit_b = sum(1 for r in rows if r[metric_prefix]["hit_b"])
    return {
        "n_swaps": n,
        "bidirectional_hit_count": bi_hits,
        "bidirectional_hit_rate": float(bi_hits / n),
        "tie_count": ties,
        "tie_rate": float(ties / n),
        "hit_a_rate": float(hit_a / n),
        "hit_b_rate": float(hit_b / n),
        "margin_mean": float(np.mean([r[metric_prefix]["margin_mean"] for r in rows])),
        "same_mean": float(np.mean([r[metric_prefix]["same_mean"] for r in rows])),
        "other_mean": float(np.mean([r[metric_prefix]["other_mean"] for r in rows])),
        "change_l1": float(np.mean([r["change_l1"] for r in rows])),
        "change_mask_diff": float(np.mean([r["change_mask_diff"] for r in rows])),
        "blank_gen_count": int(sum(int(r["a_is_blank"]) + int(r["b_is_blank"]) for r in rows)),
    }


def summarize_d1_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Average within each of the 10 author pairs first, then equal-weight macro-10 + per-char table."""
    by_pair_rows: dict[str, list[Mapping[str, Any]]] = {}
    by_char_pairs: dict[str, dict[str, list[Mapping[str, Any]]]] = {}
    for r in rows:
        pk = r["pair_key"]
        ch = r["target_char"]
        by_pair_rows.setdefault(pk, []).append(r)
        by_char_pairs.setdefault(ch, {}).setdefault(pk, []).append(r)

    summary: dict[str, Any] = {
        "note": "111 swaps share 8 target glyphs; do not compute CI assuming 111 independent glyphs.",
        "n_swaps": len(rows),
        "n_author_pairs": len(by_pair_rows),
        "n_chars": len(by_char_pairs),
    }
    for mkey in ("iou_shift16", "iou@0.5"):
        pair_table = {
            pk: _agg_d1_subset(prs, mkey) for pk, prs in sorted(by_pair_rows.items())
        }
        macro10_keys = (
            "bidirectional_hit_rate",
            "tie_rate",
            "hit_a_rate",
            "hit_b_rate",
            "margin_mean",
            "same_mean",
            "other_mean",
            "change_l1",
            "change_mask_diff",
        )
        macro10 = {
            k: float(np.mean([v[k] for v in pair_table.values()]))
            for k in macro10_keys
        }
        macro10["n_author_pairs"] = len(pair_table)
        macro10["total_bidirectional_hits"] = sum(
            v["bidirectional_hit_count"] for v in pair_table.values()
        )
        macro10["total_ties"] = sum(v["tie_count"] for v in pair_table.values())

        char_table = {}
        for ch, pmap in sorted(by_char_pairs.items()):
            flat = [x for rs in pmap.values() for x in rs]
            sub_pairs = [pair_table[pk] for pk in sorted(pmap)]
            char_table[ch] = {
                "n_author_pairs": len(pmap),
                "n_swaps": len(flat),
                "macro_over_pairs": {
                    k: float(np.mean([v[k] for v in sub_pairs])) for k in macro10_keys
                },
                "micro_over_swaps": _agg_d1_subset(flat, mkey),
            }

        summary[mkey] = {
            "macro10": macro10,
            "micro111": _agg_d1_subset(rows, mkey),
            "by_author_pair": pair_table,
            "by_char": char_table,
        }
    return summary


def _gray_diff_metrics(g1: np.ndarray, g2: np.ndarray) -> tuple[float, float]:
    l1 = float(np.abs(g1 - g2).mean())
    m1, m2 = g1 < 0.5, g2 < 0.5
    mask_diff = 1.0 - _iou(m1, m2)
    return l1, float(mask_diff)


def run_d1_eval(
    model: torch.nn.Module,
    manifest: Mapping[str, Any],
    data_root: Path | str,
    device: torch.device,
    *,
    bs: int = 8,
    run_controls: bool = True,
) -> dict[str, Any]:
    """Run D1 controlled reference swapping + 3 sensitivity controls."""
    root = Path(data_root)
    swaps = manifest["swaps"]

    img_cache: dict[tuple[str, bool], Image.Image] = {}
    gray_cache: dict[str, np.ndarray] = {}

    def get_img(rel: str, is_cp_target: bool = False) -> Image.Image:
        key = (rel, is_cp_target)
        if key not in img_cache:
            img_cache[key] = load_glyph_rgb_448(root / rel, is_cp_target=is_cp_target)
        return img_cache[key]

    def get_gt_gray(rel: str) -> np.ndarray:
        if rel not in gray_cache:
            gray_cache[rel] = pil_to_gray01(get_img(rel, is_cp_target=True))
        return gray_cache[rel]

    # 1) Main controlled swap: 222 generations (111 x {A, B})
    main_inputs: list[tuple[torch.Tensor, torch.Tensor]] = []
    for sw in swaps:
        ref_src = get_img(sw["ref_src_path"], is_cp_target=False)
        tgt_src = get_img(sw["target_src_path"], is_cp_target=False)
        ref_gt_a = get_img(sw["ref_gt_a_path"], is_cp_target=True)
        ref_gt_b = get_img(sw["ref_gt_b_path"], is_cp_target=True)
        main_inputs.append(build_stacked_pair_tensors(ref_src, ref_gt_a, tgt_src, None))
        main_inputs.append(build_stacked_pair_tensors(ref_src, ref_gt_b, tgt_src, None))

    main_preds = predict_lower_batch(model, main_inputs, device, bs=bs)
    main_grays = [rgb_to_gray01(p) for p in main_preds]

    rows: list[dict[str, Any]] = []
    # Keep lookup (pair_key, idx_within_pair) -> (a_gray, b_gray) for same-author swap control.
    by_pair_seq: dict[str, list[tuple[dict[str, Any], np.ndarray, np.ndarray]]] = {}

    for i, sw in enumerate(swaps):
        ga = main_grays[2 * i]
        gb = main_grays[2 * i + 1]
        gta = get_gt_gray(sw["target_gt_a_path"])
        gtb = get_gt_gray(sw["target_gt_b_path"])

        s_aa = binary_iou_and_shift16(ga, gta)
        s_ab = binary_iou_and_shift16(ga, gtb)
        s_ba = binary_iou_and_shift16(gb, gta)
        s_bb = binary_iou_and_shift16(gb, gtb)
        l1_ab, mdiff_ab = _gray_diff_metrics(ga, gb)

        row = {
            "swap_id": sw["swap_id"],
            "pair_key": sw["pair_key"],
            "target_char": sw["target_char"],
            "author_a": sw["author_a"],
            "author_b": sw["author_b"],
            "ref_char": sw["ref_char"],
            "ref_record_id_a": sw["ref_record_id_a"],
            "ref_record_id_b": sw["ref_record_id_b"],
            "a_is_blank": not bool((ga < 0.5).any()),
            "b_is_blank": not bool((gb < 0.5).any()),
            "change_l1": l1_ab,
            "change_mask_diff": mdiff_ab,
            "iou_shift16": score_d1_quad(
                s_aa["iou_shift16"], s_ab["iou_shift16"], s_ba["iou_shift16"], s_bb["iou_shift16"]
            ),
            "iou@0.5": score_d1_quad(
                s_aa["iou@0.5"], s_ab["iou@0.5"], s_ba["iou@0.5"], s_bb["iou@0.5"]
            ),
        }
        rows.append(row)
        by_pair_seq.setdefault(sw["pair_key"], []).append((sw, ga, gb))

    controls: dict[str, Any] = {}
    if run_controls:
        # Control 1: Same-author reference swap (compare k vs (k+1)%n_shared within same author)
        same_rows: list[dict[str, Any]] = []
        for pk, seq in sorted(by_pair_seq.items()):
            n_seq = len(seq)
            if n_seq < 2:
                continue
            for k, (sw, ga, gb) in enumerate(seq):
                sw_alt, ga_alt, gb_alt = seq[(k + 1) % n_seq]
                l1_a, md_a = _gray_diff_metrics(ga, ga_alt)
                l1_b, md_b = _gray_diff_metrics(gb, gb_alt)
                stab_a = binary_iou_and_shift16(ga, ga_alt)
                stab_b = binary_iou_and_shift16(gb, gb_alt)
                same_rows.append(
                    {
                        "swap_id": sw["swap_id"],
                        "pair_key": pk,
                        "ref_char": sw["ref_char"],
                        "alt_ref_char": sw_alt["ref_char"],
                        "a_l1_change": l1_a,
                        "b_l1_change": l1_b,
                        "mean_l1_change": 0.5 * (l1_a + l1_b),
                        "a_mask_diff": md_a,
                        "b_mask_diff": md_b,
                        "mean_mask_diff": 0.5 * (md_a + md_b),
                        "a_iou_shift16_self": stab_a["iou_shift16"],
                        "b_iou_shift16_self": stab_b["iou_shift16"],
                        "mean_iou_shift16_self": 0.5 * (stab_a["iou_shift16"] + stab_b["iou_shift16"]),
                    }
                )
        controls["same_author_swap"] = {
            "n_swaps": len(same_rows),
            "mean_l1_change": float(np.mean([r["mean_l1_change"] for r in same_rows])) if same_rows else None,
            "mean_mask_diff": float(np.mean([r["mean_mask_diff"] for r in same_rows])) if same_rows else None,
            "mean_iou_shift16_stability": (
                float(np.mean([r["mean_iou_shift16_self"] for r in same_rows])) if same_rows else None
            ),
            "per_swap": same_rows,
        }

        # Control 2: Remove upper calligraphy image (fill white=255 BEFORE normalization)
        white_pil = make_blank_white_glyph_448()
        blank_inputs: list[tuple[torch.Tensor, torch.Tensor]] = []
        unique_blank_keys: list[tuple[str, str]] = []
        blank_key_to_idx: dict[tuple[str, str], int] = {}
        for sw in swaps:
            key = (sw["ref_src_path"], sw["target_src_path"])
            if key not in blank_key_to_idx:
                blank_key_to_idx[key] = len(unique_blank_keys)
                unique_blank_keys.append(key)
                blank_inputs.append(
                    build_stacked_pair_tensors(
                        get_img(sw["ref_src_path"], is_cp_target=False),
                        white_pil,
                        get_img(sw["target_src_path"], is_cp_target=False),
                        None,
                    )
                )
        blank_grays = [
            rgb_to_gray01(p) for p in predict_lower_batch(model, blank_inputs, device, bs=bs)
        ]
        blank_rows: list[dict[str, Any]] = []
        for i, sw in enumerate(swaps):
            ga, gb = main_grays[2 * i], main_grays[2 * i + 1]
            g_blank = blank_grays[blank_key_to_idx[(sw["ref_src_path"], sw["target_src_path"])]]
            gta, gtb = get_gt_gray(sw["target_gt_a_path"]), get_gt_gray(sw["target_gt_b_path"])
            l1_a, md_a = _gray_diff_metrics(ga, g_blank)
            l1_b, md_b = _gray_diff_metrics(gb, g_blank)
            sim_a = binary_iou_and_shift16(g_blank, gta)
            sim_b = binary_iou_and_shift16(g_blank, gtb)
            blank_rows.append(
                {
                    "swap_id": sw["swap_id"],
                    "pair_key": sw["pair_key"],
                    "blank_out_is_blank": not bool((g_blank < 0.5).any()),
                    "delta_from_a_l1": l1_a,
                    "delta_from_b_l1": l1_b,
                    "mean_delta_l1": 0.5 * (l1_a + l1_b),
                    "mean_delta_mask_diff": 0.5 * (md_a + md_b),
                    "sim_to_gt_a_shift16": sim_a["iou_shift16"],
                    "sim_to_gt_b_shift16": sim_b["iou_shift16"],
                    "sim_to_gt_a_raw": sim_a["iou@0.5"],
                    "sim_to_gt_b_raw": sim_b["iou@0.5"],
                }
            )
        controls["blank_ref_gt_white255_before_norm"] = {
            "n_swaps": len(blank_rows),
            "n_unique_forward_calls": len(unique_blank_keys),
            "mean_delta_l1_vs_main": float(np.mean([r["mean_delta_l1"] for r in blank_rows])),
            "mean_delta_mask_diff_vs_main": float(np.mean([r["mean_delta_mask_diff"] for r in blank_rows])),
            "mean_sim_to_gt_shift16": float(
                np.mean([0.5 * (r["sim_to_gt_a_shift16"] + r["sim_to_gt_b_shift16"]) for r in blank_rows])
            ),
            "blank_output_rate": float(np.mean([float(r["blank_out_is_blank"]) for r in blank_rows])),
            "per_swap": blank_rows,
        }

        # Control 3: Mismatched upper computer glyph vs upper calligraphy GT
        mismatch_inputs: list[tuple[torch.Tensor, torch.Tensor]] = []
        for sw in swaps:
            wrong_src = get_img(sw["alt_ref_src_path"], is_cp_target=False)
            tgt_src = get_img(sw["target_src_path"], is_cp_target=False)
            ref_gt_a = get_img(sw["ref_gt_a_path"], is_cp_target=True)
            ref_gt_b = get_img(sw["ref_gt_b_path"], is_cp_target=True)
            mismatch_inputs.append(build_stacked_pair_tensors(wrong_src, ref_gt_a, tgt_src, None))
            mismatch_inputs.append(build_stacked_pair_tensors(wrong_src, ref_gt_b, tgt_src, None))
        mm_grays = [
            rgb_to_gray01(p) for p in predict_lower_batch(model, mismatch_inputs, device, bs=bs)
        ]
        mm_rows: list[dict[str, Any]] = []
        for i, sw in enumerate(swaps):
            ga, gb = main_grays[2 * i], main_grays[2 * i + 1]
            mga, mgb = mm_grays[2 * i], mm_grays[2 * i + 1]
            gta, gtb = get_gt_gray(sw["target_gt_a_path"]), get_gt_gray(sw["target_gt_b_path"])
            s_aa = binary_iou_and_shift16(mga, gta)
            s_ab = binary_iou_and_shift16(mga, gtb)
            s_ba = binary_iou_and_shift16(mgb, gta)
            s_bb = binary_iou_and_shift16(mgb, gtb)
            l1_ab, md_ab = _gray_diff_metrics(mga, mgb)
            l1_da, md_da = _gray_diff_metrics(ga, mga)
            l1_db, md_db = _gray_diff_metrics(gb, mgb)
            mm_rows.append(
                {
                    "swap_id": sw["swap_id"],
                    "pair_key": sw["pair_key"],
                    "target_char": sw["target_char"],
                    "author_a": sw["author_a"],
                    "author_b": sw["author_b"],
                    "ref_char": sw["ref_char"],
                    "wrong_ref_src_char": sw["alt_ref_char"],
                    "a_is_blank": not bool((mga < 0.5).any()),
                    "b_is_blank": not bool((mgb < 0.5).any()),
                    "change_l1": l1_ab,
                    "change_mask_diff": md_ab,
                    "delta_from_main_l1": 0.5 * (l1_da + l1_db),
                    "delta_from_main_mask_diff": 0.5 * (md_da + md_db),
                    "iou_shift16": score_d1_quad(
                        s_aa["iou_shift16"], s_ab["iou_shift16"], s_ba["iou_shift16"], s_bb["iou_shift16"]
                    ),
                    "iou@0.5": score_d1_quad(
                        s_aa["iou@0.5"], s_ab["iou@0.5"], s_ba["iou@0.5"], s_bb["iou@0.5"]
                    ),
                }
            )
        mm_summary = summarize_d1_rows(mm_rows)
        mm_summary["mean_delta_from_main_l1"] = float(
            np.mean([r["delta_from_main_l1"] for r in mm_rows])
        )
        mm_summary["mean_delta_from_main_mask_diff"] = float(
            np.mean([r["delta_from_main_mask_diff"] for r in mm_rows])
        )
        controls["mismatched_ref_src"] = {
            "summary": mm_summary,
            "per_swap": mm_rows,
        }

    return {
        "summary": summarize_d1_rows(rows),
        "controls": controls,
        "per_swap": rows,
    }


# ---------------------------------------------------------------------------
# D2: General font transfer retention (Section 5 D2)
# ---------------------------------------------------------------------------

def resolve_logical_path(
    spec: Any,
    roots: Mapping[str, str | Path],
    *,
    fallback_roots: Sequence[str | Path] = (),
) -> Path:
    """Resolve logical root-aliased path specs (alias:rel, ${alias}/rel, {root, path}, or relpath)."""
    if isinstance(spec, Mapping):
        alias = spec.get("root") or spec.get("alias")
        rel = spec.get("relpath") or spec.get("path") or spec.get("rel")
        if alias and rel:
            if alias not in roots:
                raise KeyError(f"Unknown logical root alias '{alias}'; available={sorted(roots)}")
            return Path(roots[alias]) / str(rel).lstrip("/")
        if rel:
            spec = str(rel)
        else:
            raise ValueError(f"Invalid path mapping: {spec}")

    text = str(spec)
    # Form 1: "${alias}/sub/file.png"
    if text.startswith("${") and "}" in text:
        end = text.index("}")
        alias = text[2:end]
        rel = text[end + 1 :].lstrip("/")
        if alias not in roots:
            raise KeyError(f"Unknown logical root alias '{alias}'; available={sorted(roots)}")
        return Path(roots[alias]) / rel

    # Form 2: "alias:sub/file.png"
    if ":" in text and not text.startswith("/"):
        alias, rel = text.split(":", 1)
        if alias in roots:
            return Path(roots[alias]) / rel.lstrip("/")

    p = Path(text)
    if p.is_absolute():
        return p
    for fb in fallback_roots:
        cand = Path(fb) / p
        if cand.exists():
            return cand
    for base in roots.values():
        cand = Path(base) / p
        if cand.exists():
            return cand
    if fallback_roots:
        return Path(fallback_roots[0]) / p
    return p


def _first_present(rec: Mapping[str, Any], keys: Sequence[str]) -> Any:
    for k in keys:
        if k in rec and rec[k] is not None and rec[k] != "":
            return rec[k]
    return None


def load_d2_jsonl(
    jsonl_path: Path | str,
    roots: Mapping[str, str | Path],
    *,
    fallback_roots: Sequence[str | Path] = (),
) -> list[dict[str, Any]]:
    """Parse A2-locked D2 JSONL manifest and resolve physical image paths via logical root aliases."""
    path = Path(jsonl_path)
    fb = [path.parent, path.parent.parent, *fallback_roots]
    parsed: list[dict[str, Any]] = []
    for line_no, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw_line.strip()
        if not line:
            continue
        rec = json.loads(line)
        font_id = str(_first_present(rec, ("font_id", "style_id", "font_folder", "font_name", "font")) or "unknown")
        ref_char = str(_first_present(rec, ("ref_character", "ref_char")) or "")
        tgt_char = str(_first_present(rec, ("target_character", "target_char", "character", "char")) or "")

        ref_gt_spec = _first_present(rec, ("ref_gt_path", "ref_target_path", "ref_glyph_path", "ref_path"))
        tgt_gt_spec = _first_present(rec, ("target_gt_path", "target_path", "gt_path"))
        ref_src_spec = _first_present(rec, ("ref_src_path", "ref_image_path", "ref_computer_path"))
        tgt_src_spec = _first_present(rec, ("target_src_path", "src_path", "target_image_path", "image_path"))

        if ref_src_spec is None and ref_char and "src_root" in roots:
            ref_src_spec = f"src_root:{ref_char}.png"
        if tgt_src_spec is None and tgt_char and "src_root" in roots:
            tgt_src_spec = f"src_root:{tgt_char}.png"
        if not all((ref_gt_spec, tgt_gt_spec, ref_src_spec, tgt_src_spec)):
            raise ValueError(f"Incomplete D2 record at {path}:{line_no}: {rec}")

        ref_src_p = resolve_logical_path(ref_src_spec, roots, fallback_roots=fb)
        ref_gt_p = resolve_logical_path(ref_gt_spec, roots, fallback_roots=fb)
        tgt_src_p = resolve_logical_path(tgt_src_spec, roots, fallback_roots=fb)
        tgt_gt_p = resolve_logical_path(tgt_gt_spec, roots, fallback_roots=fb)

        parsed.append(
            {
                "pair_id": str(rec.get("pair_id", f"{path.stem}_{line_no - 1:04d}")),
                "font_id": font_id,
                "ref_char": ref_char or ref_gt_p.stem,
                "target_char": tgt_char or tgt_gt_p.stem,
                "ref_src_path": str(ref_src_p),
                "ref_gt_path": str(ref_gt_p),
                "target_src_path": str(tgt_src_p),
                "target_gt_path": str(tgt_gt_p),
            }
        )
    return parsed


def _is_valid_font_glyph(path: Path) -> bool:
    try:
        img = load_glyph_rgb_448(path, is_cp_target=False)
        gray = pil_to_gray01(img)
        ink = float((gray < 0.5).mean())
        return 0.002 < ink < 0.98
    except Exception:
        return False


def build_d2_manifests_from_raw(
    font_root: Path | str,
    src_root: Path | str,
    cp_root: Path | str,
    out_dir: Path | str,
    *,
    seed: int = 20261212,
    n_samples: int = 256,
) -> dict[str, Path]:
    """Optional fallback builder for D2 manifests following Section 5 D2 & A2 rules."""
    froot = Path(font_root)
    sroot = Path(src_root)
    croot = Path(cp_root)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    meta = load_no_leak_metadata(croot, verify_hashes=False)
    val_chars = {item["character"] for item in meta["val_items"]}
    cp_train_chars = {r["character"] for r in meta["train_rows"]}
    src_chars = {p.stem for p in sroot.glob("*.png")}

    rng = random.Random(seed)

    def rel_font(p: Path) -> str:
        return f"font_root:{p.relative_to(froot).as_posix()}"

    def rel_src(ch: str) -> str:
        return f"src_root:{ch}.png"

    # 1) unseen_content: train font dirs matched by folder name against test_unknown_content
    train_chinese = froot / "train/chinese"
    uc_chinese = froot / "test_unknown_content/chinese"
    train_dirs = {p.name: p for p in sorted(train_chinese.iterdir()) if p.is_dir()}
    uc_dirs = [p for p in sorted(uc_chinese.iterdir()) if p.is_dir() and p.name in train_dirs]

    main_pool: dict[str, list[tuple[str, Path]]] = {}
    cp_overlap_pool: dict[str, list[tuple[str, Path]]] = {}
    for d in uc_dirs:
        for p in sorted(d.glob("*.png")):
            ch = p.stem
            if ch in val_chars or ch not in src_chars:
                continue
            if ch in cp_train_chars:
                cp_overlap_pool.setdefault(d.name, []).append((ch, p))
            else:
                main_pool.setdefault(d.name, []).append((ch, p))

    def sample_unseen_content(pool: Mapping[str, list[tuple[str, Path]]], limit: int) -> list[dict[str, Any]]:
        fonts = sorted(pool)
        rng.shuffle(fonts)
        queues = {f: list(pool[f]) for f in fonts}
        for q in queues.values():
            rng.shuffle(q)
        used_targets: set[str] = set()
        rows: list[dict[str, Any]] = []
        progress = True
        while len(rows) < limit and progress:
            progress = False
            for f in fonts:
                if len(rows) >= limit:
                    break
                q = queues[f]
                while q:
                    tgt_ch, tgt_p = q.pop()
                    if str(tgt_p) in used_targets or not _is_valid_font_glyph(tgt_p):
                        continue
                    ref_cands = [
                        p
                        for p in sorted(train_dirs[f].glob("*.png"))
                        if p.stem in src_chars and p.stem not in val_chars and p.stem != tgt_ch
                    ]
                    if not ref_cands:
                        continue
                    rng.shuffle(ref_cands)
                    ref_p = next((rp for rp in ref_cands if _is_valid_font_glyph(rp)), None)
                    if ref_p is None:
                        continue
                    used_targets.add(str(tgt_p))
                    rows.append(
                        {
                            "pair_id": f"d2_uc_{len(rows):04d}",
                            "font_id": f,
                            "ref_char": ref_p.stem,
                            "target_char": tgt_ch,
                            "ref_src_path": rel_src(ref_p.stem),
                            "ref_gt_path": rel_font(ref_p),
                            "target_src_path": rel_src(tgt_ch),
                            "target_gt_path": rel_font(tgt_p),
                        }
                    )
                    progress = True
                    break
        return rows

    uc_main_rows = sample_unseen_content(main_pool, n_samples)
    uc_cp_rows = sample_unseen_content(cp_overlap_pool, min(n_samples, sum(len(v) for v in cp_overlap_pool.values())))

    # 2) unseen_style: 29 held-out font directories
    us_chinese = froot / "test_unknown_style/chinese"
    train_font_chars = {
        p.stem for d in train_dirs.values() for p in d.glob("*.png") if p.stem in src_chars and p.stem not in val_chars
    }
    us_dirs = [p for p in sorted(us_chinese.iterdir()) if p.is_dir() and p.name not in train_dirs]
    us_fonts = [d.name for d in us_dirs]
    rng.shuffle(us_fonts)
    us_queues: dict[str, list[Path]] = {}
    us_all_by_font: dict[str, list[Path]] = {}
    for d in us_dirs:
        all_valid = [p for p in sorted(d.glob("*.png")) if p.stem in src_chars and p.stem not in val_chars]
        pref = [p for p in all_valid if p.stem in train_font_chars]
        other = [p for p in all_valid if p.stem not in train_font_chars]
        rng.shuffle(pref)
        rng.shuffle(other)
        us_queues[d.name] = pref + other
        us_all_by_font[d.name] = all_valid

    us_rows: list[dict[str, Any]] = []
    used_us: set[str] = set()
    progress = True
    while len(us_rows) < n_samples and progress:
        progress = False
        for f in us_fonts:
            if len(us_rows) >= n_samples:
                break
            q = us_queues[f]
            while q:
                tgt_p = q.pop(0)
                if str(tgt_p) in used_us or not _is_valid_font_glyph(tgt_p):
                    continue
                ref_cands = [p for p in us_all_by_font[f] if p.stem != tgt_p.stem]
                if not ref_cands:
                    continue
                rng.shuffle(ref_cands)
                ref_p = next((rp for rp in ref_cands if _is_valid_font_glyph(rp)), None)
                if ref_p is None:
                    continue
                used_us.add(str(tgt_p))
                us_rows.append(
                    {
                        "pair_id": f"d2_us_{len(us_rows):04d}",
                        "font_id": f,
                        "ref_char": ref_p.stem,
                        "target_char": tgt_p.stem,
                        "ref_src_path": rel_src(ref_p.stem),
                        "ref_gt_path": rel_font(ref_p),
                        "target_src_path": rel_src(tgt_p.stem),
                        "target_gt_path": rel_font(tgt_p),
                    }
                )
                progress = True
                break

    paths = {
        "unseen_content_256": out / "d2_unseen_content_256.jsonl",
        "unseen_content_in_cp": out / "d2_unseen_content_in_cp.jsonl",
        "unseen_style_256": out / "d2_unseen_style_256.jsonl",
    }
    for key, rows in (
        ("unseen_content_256", uc_main_rows),
        ("unseen_content_in_cp", uc_cp_rows),
        ("unseen_style_256", us_rows),
    ):
        paths[key].write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + ("\n" if rows else ""),
            encoding="utf-8",
        )
    return paths


def summarize_d2_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    decoder_type: str,
    split_name: str,
) -> dict[str, Any]:
    """Equal-weight per-font aggregation of D2 metrics, tagged with model decoder_type."""
    metric_keys = ("iou@0.5", "iou_shift16", "skel_cov4", "sk_missing4", "bF@2", "bF@2_shift16", "mid_gray", "inkR")
    by_font_rows: dict[str, list[Mapping[str, Any]]] = {}
    for r in rows:
        by_font_rows.setdefault(str(r["font_id"]), []).append(r)

    by_font: dict[str, Any] = {}
    for fid, rs in sorted(by_font_rows.items()):
        by_font[fid] = {
            "n_pairs": len(rs),
            "n_blank": sum(1 for x in rs if x["is_blank"]),
            **{k: float(np.mean([x[k] for x in rs])) for k in metric_keys},
        }

    macro_font = {
        k: float(np.mean([v[k] for v in by_font.values()])) if by_font else None
        for k in metric_keys
    }
    macro_font["blank_rate"] = (
        float(np.mean([v["n_blank"] / max(v["n_pairs"], 1) for v in by_font.values()]))
        if by_font
        else 0.0
    )
    micro = {
        k: float(np.mean([r[k] for r in rows])) if rows else None
        for k in metric_keys
    }
    micro["n_blank"] = sum(1 for r in rows if r["is_blank"])
    micro["blank_rate"] = float(micro["n_blank"] / len(rows)) if rows else 0.0

    return {
        "split": split_name,
        "decoder_type": decoder_type,
        "n_pairs": len(rows),
        "n_fonts": len(by_font),
        "macro_font": macro_font,
        "micro": micro,
        "by_font": by_font,
    }


def run_d2_eval(
    model: torch.nn.Module,
    model_meta: Mapping[str, Any],
    records: Sequence[Mapping[str, Any]],
    split_name: str,
    device: torch.device,
    *,
    bs: int = 8,
    panel_limit: int = 16,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, tuple[Image.Image, Image.Image, Image.Image, Image.Image, str]]]:
    """Evaluate one model on one D2 split and capture fixed comparison tiles."""
    inputs: list[tuple[torch.Tensor, torch.Tensor]] = []
    loaded_gt: list[Image.Image] = []
    loaded_ref: list[Image.Image] = []
    loaded_src: list[Image.Image] = []

    for rec in records:
        ref_src = load_glyph_rgb_448(rec["ref_src_path"], is_cp_target=False)
        ref_gt = load_glyph_rgb_448(rec["ref_gt_path"], is_cp_target=False)
        tgt_src = load_glyph_rgb_448(rec["target_src_path"], is_cp_target=False)
        tgt_gt = load_glyph_rgb_448(rec["target_gt_path"], is_cp_target=False)
        inputs.append(build_stacked_pair_tensors(ref_src, ref_gt, tgt_src, None))
        loaded_gt.append(tgt_gt)
        if len(loaded_ref) < panel_limit:
            loaded_ref.append(ref_gt)
            loaded_src.append(tgt_src)

    preds = predict_lower_batch(model, inputs, device, bs=bs)
    rows: list[dict[str, Any]] = []
    tiles: dict[str, tuple[Image.Image, Image.Image, Image.Image, Image.Image, str]] = {}

    for i, rec in enumerate(records):
        pred_rgb = preds[i]
        gt_rgb = np.asarray(loaded_gt[i], dtype=np.float32) / 255.0
        pg = rgb_to_gray01(pred_rgb)
        gg = rgb_to_gray01(gt_rgb)
        gmet = per_glyph_gen_metrics(pg, gg, pred_rgb, gt_rgb, vgg_dist=None)
        is_blank = not bool((pg < 0.5).any())
        row = {
            "pair_id": rec["pair_id"],
            "font_id": rec["font_id"],
            "ref_char": rec["ref_char"],
            "target_char": rec["target_char"],
            "is_blank": is_blank,
            "iou@0.5": gmet["iou@0.5"],
            "iou_shift16": gmet["iou_shift16"],
            "sk_missing4": gmet["sk_missing4"],
            "skel_cov4": float(1.0 - gmet["sk_missing4"]),
            "bF@2": gmet["bF@2"],
            "bF@2_shift16": gmet["bF@2_shift16"],
            "mid_gray": gmet["mid_gray"],
            "inkR": gmet["inkR"],
        }
        rows.append(row)
        if i < panel_limit:
            pred_pil = Image.fromarray((pred_rgb * 255.0).clip(0, 255).astype(np.uint8))
            tiles[rec["pair_id"]] = (
                loaded_ref[i],
                loaded_src[i],
                pred_pil,
                loaded_gt[i],
                f"{rec['pair_id']} | {rec['font_id'][:18]}",
            )

    summary = summarize_d2_rows(
        rows,
        decoder_type=str(model_meta.get("decoder_type", "unknown")),
        split_name=split_name,
    )
    return summary, rows, tiles


# ---------------------------------------------------------------------------
# D3: Cross-author same-character bias check (Section 5 D3)
# ---------------------------------------------------------------------------

def build_d3_manifest(data_root: Path | str, *, verify_hashes: bool = True) -> dict[str, Any]:
    """Build deterministic D3 manifest: 55 cross-author targets strictly split into 47 + 8."""
    meta = load_no_leak_metadata(data_root, verify_hashes=verify_hashes)
    train_rows = meta["train_rows"]
    val_items = meta["val_items"]

    train_by_char_author: dict[str, dict[str, list[dict[str, Any]]]] = {}
    bf_chars: set[str] = set()
    for r in train_rows:
        train_by_char_author.setdefault(r["character"], {}).setdefault(r["calligrapher"], []).append(r)
        if r["has_bf"]:
            bf_chars.add(r["character"])

    targets: list[dict[str, Any]] = []
    for item in val_items:
        ch = item["character"]
        au = item["author"]
        if ch not in train_by_char_author:
            continue
        other_map: dict[str, list[dict[str, Any]]] = {}
        for other_au, recs in sorted(train_by_char_author[ch].items()):
            if other_au == au:
                raise ValueError(f"Leak detected: ({au}, {ch}) present in both train and val")
            other_map[other_au] = [
                {
                    "record_id": r["record_id"],
                    "target_path": r["target_path"],
                    "pool_type": r["pool_type"],
                }
                for r in sorted(recs, key=lambda x: x["record_id"])
            ]
        subgroup = "bf_seen_47" if ch in bf_chars else "jt_only_new_8"
        targets.append(
            {
                "val_index": item["val_index"],
                "correct_author": au,
                "character": ch,
                "has_bf": item["has_bf"],
                "has_jt": item["has_jt"],
                "subgroup": subgroup,
                "ref_char": item["ref_char"],
                "ref_src_path": item["ref_src_path"],
                "ref_gt_path": item["ref_gt_path"],
                "target_src_path": item["target_src_path"],
                "target_gt_path": item["target_gt_path"],
                "other_author_scans": other_map,
            }
        )

    n_47 = sum(1 for t in targets if t["subgroup"] == "bf_seen_47")
    n_8 = sum(1 for t in targets if t["subgroup"] == "jt_only_new_8")
    if len(targets) != 55 or n_47 != 47 or n_8 != 8:
        raise ValueError(f"D3 manifest count mismatch: total={len(targets)}, 47={n_47}, 8={n_8}")

    return {
        "schema": "fontify-v9-d3-manifest-v1",
        "created_at_utc8": now_beijing_str(),
        "data_fingerprints": {
            "train_sha256": meta["train_sha256"],
            "val_sha256": meta["val_sha256"],
            "fixed_pair_sha256": meta["fixed_pair_sha256"],
        },
        "counts": {
            "total": len(targets),
            "bf_seen_47": n_47,
            "jt_only_new_8": n_8,
        },
        "targets": targets,
    }


def score_d3_target(
    gen_gray: np.ndarray,
    correct_author: str,
    correct_gt_gray: np.ndarray,
    other_author_gt_grays: Mapping[str, Sequence[np.ndarray]],
    *,
    eps: float = 1e-12,
) -> dict[str, Any]:
    """Compare one generation against correct-author GT and training other-author GTs.

    Multiple scans of the same other author are averaged first, then averaged equally across
    all other authors.
    """
    sim_correct_both = binary_iou_and_shift16(gen_gray, correct_gt_gray)
    out: dict[str, Any] = {}
    for mkey in ("iou_shift16", "iou@0.5"):
        sim_c = float(sim_correct_both[mkey])
        per_other: dict[str, float] = {}
        for other_au, gts in sorted(other_author_gt_grays.items()):
            vals = [binary_iou_and_shift16(gen_gray, g)[mkey] for g in gts]
            per_other[other_au] = float(np.mean(vals))
        mean_others = float(np.mean(list(per_other.values())))
        best_other_au, max_others = max(per_other.items(), key=lambda kv: (kv[1], kv[0]))
        closest_hit = sim_c > max_others + eps
        closest_tie = abs(sim_c - max_others) <= eps
        closest_author = (
            correct_author if closest_hit else ("TIE" if closest_tie else best_other_au)
        )
        out[mkey] = {
            "sim_correct": sim_c,
            "mean_sim_others": mean_others,
            "max_sim_others": float(max_others),
            "best_other_author": best_other_au,
            "correct_advantage": float(sim_c - mean_others),
            "closest_is_correct": closest_hit,
            "closest_is_tie": closest_tie,
            "closest_author": closest_author,
            "per_other_author": per_other,
        }
    return out


def _agg_d3_group(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    res: dict[str, Any] = {"n": n, "n_blank": sum(1 for r in rows if r["is_blank"])}
    for mkey in ("iou_shift16", "iou@0.5"):
        by_au: dict[str, list[Mapping[str, Any]]] = {}
        for r in rows:
            by_au.setdefault(r["correct_author"], []).append(r)

        def stats(sub: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
            m = len(sub)
            hits = sum(1 for r in sub if r[mkey]["closest_is_correct"])
            ties = sum(1 for r in sub if r[mkey]["closest_is_tie"])
            return {
                "n": m,
                "sim_correct": float(np.mean([r[mkey]["sim_correct"] for r in sub])),
                "mean_sim_others": float(np.mean([r[mkey]["mean_sim_others"] for r in sub])),
                "correct_advantage": float(np.mean([r[mkey]["correct_advantage"] for r in sub])),
                "closest_hit_count": hits,
                "closest_hit_rate": float(hits / m),
                "closest_tie_count": ties,
                "closest_tie_rate": float(ties / m),
            }

        per_au = {a: stats(rs) for a, rs in sorted(by_au.items())}
        macro_au = {
            k: float(np.mean([v[k] for v in per_au.values()]))
            for k in ("sim_correct", "mean_sim_others", "correct_advantage", "closest_hit_rate", "closest_tie_rate")
        }
        macro_au["n_authors"] = len(per_au)
        res[mkey] = {
            "overall": stats(rows),
            "macro_author": macro_au,
            "by_author": per_au,
        }
    return res


def summarize_d3_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {
        "all_55": _agg_d3_group(rows),
        "bf_seen_47": _agg_d3_group([r for r in rows if r["subgroup"] == "bf_seen_47"]),
        "jt_only_new_8": _agg_d3_group([r for r in rows if r["subgroup"] == "jt_only_new_8"]),
    }


def run_d3_eval(
    model: torch.nn.Module | None,
    manifest: Mapping[str, Any],
    data_root: Path | str,
    device: torch.device,
    *,
    bs: int = 8,
    cached_val116_preds: Mapping[int, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Run D3 cross-author bias check, reusing val116 predictions if already computed."""
    root = Path(data_root)
    targets = manifest["targets"]
    gray_cache: dict[str, np.ndarray] = {}

    def get_gt_gray(rel: str) -> np.ndarray:
        if rel not in gray_cache:
            gray_cache[rel] = pil_to_gray01(load_glyph_rgb_448(root / rel, is_cp_target=True))
        return gray_cache[rel]

    gen_by_idx: dict[int, np.ndarray] = {}
    missing_targets = [
        t for t in targets if cached_val116_preds is None or t["val_index"] not in cached_val116_preds
    ]
    if missing_targets:
        if model is None:
            raise ValueError("Model is required when cached_val116_preds does not cover D3 targets")
        inputs = [
            build_stacked_pair_tensors(
                load_glyph_rgb_448(root / t["ref_src_path"], is_cp_target=False),
                load_glyph_rgb_448(root / t["ref_gt_path"], is_cp_target=True),
                load_glyph_rgb_448(root / t["target_src_path"], is_cp_target=False),
                None,
            )
            for t in missing_targets
        ]
        preds = predict_lower_batch(model, inputs, device, bs=bs)
        for t, pred_rgb in zip(missing_targets, preds):
            gen_by_idx[t["val_index"]] = rgb_to_gray01(pred_rgb)

    rows: list[dict[str, Any]] = []
    for t in targets:
        vidx = t["val_index"]
        if cached_val116_preds is not None and vidx in cached_val116_preds:
            gen_gray = rgb_to_gray01(cached_val116_preds[vidx])
        else:
            gen_gray = gen_by_idx[vidx]
        correct_gt = get_gt_gray(t["target_gt_path"])
        other_gts = {
            au: [get_gt_gray(sc["target_path"]) for sc in scans]
            for au, scans in t["other_author_scans"].items()
        }
        scored = score_d3_target(gen_gray, t["correct_author"], correct_gt, other_gts)
        rows.append(
            {
                "val_index": vidx,
                "correct_author": t["correct_author"],
                "character": t["character"],
                "subgroup": t["subgroup"],
                "target_gt_path": t["target_gt_path"],
                "n_other_authors": len(other_gts),
                "is_blank": not bool((gen_gray < 0.5).any()),
                **scored,
            }
        )
    return {
        "summary": summarize_d3_rows(rows),
        "per_target": rows,
    }


# ---------------------------------------------------------------------------
# Fixed 116 inference + extended morphology + JT component check
# ---------------------------------------------------------------------------

def run_val116_inference(
    model: torch.nn.Module,
    meta: Mapping[str, Any],
    data_root: Path | str,
    device: torch.device,
    *,
    bs: int = 8,
) -> dict[int, np.ndarray]:
    """Run full-mask inference across all 116 fixed validation pairs."""
    root = Path(data_root)
    val_items = meta["val_items"]
    inputs = [
        build_stacked_pair_tensors(
            load_glyph_rgb_448(root / item["ref_src_path"], is_cp_target=False),
            load_glyph_rgb_448(root / item["ref_gt_path"], is_cp_target=True),
            load_glyph_rgb_448(root / item["target_src_path"], is_cp_target=False),
            None,
        )
        for item in val_items
    ]
    preds = predict_lower_batch(model, inputs, device, bs=bs)
    return {item["val_index"]: pred for item, pred in zip(val_items, preds)}


def evaluate_val116_morphology(
    preds_116: Mapping[int, np.ndarray],
    meta: Mapping[str, Any],
    data_root: Path | str,
) -> dict[str, Any]:
    """Compute Route-E geometry + v9 offline morphology + JT component checks on 116 pairs."""
    root = Path(data_root)
    cache_dir = root / "dual_targets_complete"
    cache_index = json.loads((cache_dir / "index.json").read_text(encoding="utf-8"))
    cache_metadata = json.loads((cache_dir / "metadata.json").read_text(encoding="utf-8"))

    train_chars = {r["character"] for r in meta["train_rows"]}
    bf_chars = {r["character"] for r in meta["train_rows"] if r["has_bf"]}

    rows: list[dict[str, Any]] = []
    for item in meta["val_items"]:
        vidx = item["val_index"]
        pred_rgb = preds_116[vidx]
        gt_pil = load_glyph_rgb_448(root / item["target_gt_path"], is_cp_target=True)
        gt_rgb = np.asarray(gt_pil, dtype=np.float32) / 255.0
        pg = rgb_to_gray01(pred_rgb)
        gg = rgb_to_gray01(gt_rgb)

        jt_regions = None
        jt_classes = None
        if item["has_jt"] and item["target_gt_path"] in cache_index:
            cached = load_cached_targets(
                cache_dir,
                item["bottom_record"],
                verify=False,
                index=cache_index,
                metadata=cache_metadata,
            )
            jt_regions = cached["regions"]
            jt_classes = cached["classes"]

        gmet = per_glyph_gen_metrics(pg, gg, pred_rgb, gt_rgb, vgg_dist=None)
        mmet = per_glyph_morphology(
            pg, gg, jt_regions=jt_regions, jt_classes=jt_classes, require_448=True
        )
        ch = item["character"]
        if ch not in train_chars:
            char_stratum = "unseen_global_61"
        elif ch in bf_chars:
            char_stratum = "cross_author_bf_seen_47"
        else:
            char_stratum = "cross_author_jt_only_8"

        row: dict[str, Any] = {
            "index": vidx,
            "author": item["author"],
            "character": ch,
            "has_bf": item["has_bf"],
            "has_jt": item["has_jt"],
            "char_stratum": char_stratum,
            "target_path": item["target_gt_path"],
            "target_src_path": item["target_src_path"],
            "reference_target_path": item["ref_gt_path"],
            "LPIPS_VGG": None,
            **gmet,
            **mmet,
        }
        rows.append(row)

    route_e = summarize_gen_metrics(rows, train_chars=train_chars)
    # Add 47 vs 8 explicit strata on top of Route-E 61/55 strata.
    route_e["strata_47_8"] = {
        "cross_author_bf_seen_47": {
            "n": sum(1 for r in rows if r["char_stratum"] == "cross_author_bf_seen_47"),
            "iou@0.5": float(np.mean([r["iou@0.5"] for r in rows if r["char_stratum"] == "cross_author_bf_seen_47"])),
            "iou_shift16": float(np.mean([r["iou_shift16"] for r in rows if r["char_stratum"] == "cross_author_bf_seen_47"])),
            "sk_missing4": float(np.mean([r["sk_missing4"] for r in rows if r["char_stratum"] == "cross_author_bf_seen_47"])),
        },
        "cross_author_jt_only_8": {
            "n": sum(1 for r in rows if r["char_stratum"] == "cross_author_jt_only_8"),
            "iou@0.5": float(np.mean([r["iou@0.5"] for r in rows if r["char_stratum"] == "cross_author_jt_only_8"])),
            "iou_shift16": float(np.mean([r["iou_shift16"] for r in rows if r["char_stratum"] == "cross_author_jt_only_8"])),
            "sk_missing4": float(np.mean([r["sk_missing4"] for r in rows if r["char_stratum"] == "cross_author_jt_only_8"])),
        },
    }
    morph_summary = summarize_morphology(rows, author_key="author")
    return {
        "route_e": route_e,
        "morphology": morph_summary,
        "quality_v3": morph_summary["quality_v3"],
        "per_sample": rows,
    }


# ---------------------------------------------------------------------------
# Fixed 36-glyph panel & paired blind evaluation (Section 9.3)
# ---------------------------------------------------------------------------

def _select_route_e_18(val_items: Sequence[Mapping[str, Any]]) -> list[int]:
    """Deterministic Route-E 18 selection: 1 BF + 1 JT per author across 9 calligraphers."""
    by_author_bf: dict[str, list[int]] = {}
    by_author_jt: dict[str, list[int]] = {}
    for item in val_items:
        au = item["author"]
        idx = int(item["val_index"])
        if item["has_bf"]:
            by_author_bf.setdefault(au, []).append(idx)
        else:
            by_author_jt.setdefault(au, []).append(idx)
    chosen: list[int] = []
    for au in sorted(set(by_author_bf) | set(by_author_jt)):
        bf_list = by_author_bf.get(au, [])
        jt_list = by_author_jt.get(au, [])
        picked: list[int] = []
        if bf_list:
            picked.append(bf_list[0])
        if jt_list and len(picked) < 2:
            picked.append(jt_list[0])
        for extra in bf_list[1:] + jt_list[1:]:
            if len(picked) >= 2:
                break
            picked.append(extra)
        chosen.extend(picked)
    return chosen


def _source_glyph_features(src_path: Path) -> dict[str, float]:
    """Extract deterministic complexity proxies purely from the computer source glyph."""
    img = load_glyph_rgb_448(src_path, is_cp_target=False)
    gray = pil_to_gray01(img)
    ink = gray < 0.5
    skel = skeletonize(ink).astype(bool)
    skel_len = int(skel.sum())
    ink_area = int(ink.sum())
    ys, xs = np.nonzero(ink)
    if xs.size:
        x0, x1 = int(xs.min()), int(xs.max())
        w = x1 - x0 + 1
        col_proj = ink.sum(axis=0)
        if w >= 6:
            t1 = x0 + w // 3
            t2 = x0 + (2 * w) // 3
            l_mass = float(col_proj[x0:t1].sum())
            r_mass = float(col_proj[t2 : x1 + 1].sum())
            mid_min = float(col_proj[t1:t2].min()) if t2 > t1 else 0.0
            lr_score = (min(l_mass, r_mass) / max(l_mass, r_mass, 1.0)) * (
                1.0 - mid_min / max(float(col_proj.max()), 1.0)
            )
        else:
            lr_score = 0.0
    else:
        lr_score = 0.0
    s = skel.astype(np.uint8)
    diag = int(
        (s[1:-1, 1:-1] & ((s[:-2, :-2] & s[2:, 2:]) | (s[:-2, 2:] & s[2:, :-2]))).sum()
    )
    diag_ratio = float(diag / max(skel_len, 1))
    return {
        "src_ink_area": float(ink_area),
        "src_skel_len": float(skel_len),
        "src_lr_score": float(lr_score),
        "src_diag_ratio": float(diag_ratio),
    }


def build_36_panel_manifest(data_root: Path | str, *, verify_hashes: bool = True) -> dict[str, Any]:
    """Build and lock fixed 36-glyph panel manifest: 18 Route-E + 18 source-complexity targets.

    Complexity categories covered across the 18 additional targets:
      - lishu (4, Caoqb clerical script)
      - dense (4, highest source skeleton length)
      - sparse (3, lowest source skeleton length)
      - left_right (4, strongest vertical-projection left/right valley)
      - long_pie_na (3, highest diagonal stroke ratio)
    Selection depends strictly on source glyph geometry and calligrapher identity (never model outputs).
    """
    root = Path(data_root)
    meta = load_no_leak_metadata(root, verify_hashes=verify_hashes)
    val_items = meta["val_items"]
    by_idx = {int(item["val_index"]): item for item in val_items}

    route_e_indices = _select_route_e_18(val_items)
    if len(route_e_indices) != 18:
        raise ValueError(f"Expected 18 Route-E panel indices, got {len(route_e_indices)}")

    used_indices = set(route_e_indices)
    used_chars = {by_idx[i]["character"] for i in route_e_indices}

    rem_feats: dict[int, dict[str, float]] = {}
    for item in val_items:
        idx = int(item["val_index"])
        if idx not in used_indices:
            rem_feats[idx] = _source_glyph_features(root / item["target_src_path"])

    def pick_from_ranked(
        ranked_indices: Sequence[int], count: int, *, prefer_new_author: bool = True, prefer_new_char: bool = True
    ) -> list[int]:
        picked: list[int] = []
        seen_authors: set[str] = set()
        for pass_id in range(3):
            for idx in ranked_indices:
                if len(picked) >= count:
                    break
                if idx in used_indices:
                    continue
                item = by_idx[idx]
                if pass_id == 0 and prefer_new_char and item["character"] in used_chars:
                    continue
                if pass_id <= 1 and prefer_new_author and item["author"] in seen_authors:
                    continue
                picked.append(idx)
                used_indices.add(idx)
                used_chars.add(item["character"])
                seen_authors.add(item["author"])
        if len(picked) != count:
            raise ValueError(f"Could only pick {len(picked)}/{count} glyphs")
        return picked

    # 1) lishu: 4 Caoqb samples spanning low -> high source skeleton length
    caoqb_rem = sorted(
        [i for i in rem_feats if by_idx[i]["author"] == "Caoqb"],
        key=lambda i: (rem_feats[i]["src_skel_len"], i),
    )
    if len(caoqb_rem) < 4:
        raise ValueError(f"Insufficient Caoqb candidates for lishu category: {len(caoqb_rem)}")
    lishu_positions = [0, len(caoqb_rem) // 3, (2 * len(caoqb_rem)) // 3, len(caoqb_rem) - 1]
    lishu_picks = pick_from_ranked(
        [caoqb_rem[p] for p in lishu_positions] + caoqb_rem,
        4,
        prefer_new_author=False,
        prefer_new_char=True,
    )

    # 2) dense: 4 highest source skeleton length
    dense_ranked = sorted(rem_feats, key=lambda i: (-rem_feats[i]["src_skel_len"], i))
    dense_picks = pick_from_ranked(dense_ranked, 4)

    # 3) sparse: 3 lowest source skeleton length
    sparse_ranked = sorted(rem_feats, key=lambda i: (rem_feats[i]["src_skel_len"], i))
    sparse_picks = pick_from_ranked(sparse_ranked, 3)

    # 4) left_right: 4 highest left/right projection valley score
    lr_ranked = sorted(rem_feats, key=lambda i: (-rem_feats[i]["src_lr_score"], i))
    lr_picks = pick_from_ranked(lr_ranked, 4)

    # 5) long_pie_na: 3 highest diagonal stroke ratio
    diag_ranked = sorted(rem_feats, key=lambda i: (-rem_feats[i]["src_diag_ratio"], i))
    diag_picks = pick_from_ranked(diag_ranked, 3)

    items_out: list[dict[str, Any]] = []
    for idx in route_e_indices:
        it = by_idx[idx]
        items_out.append(
            {
                "panel_slot": len(items_out),
                "val_index": idx,
                "panel_group": "route_e_18",
                "category": "route_e_bf" if it["has_bf"] else "route_e_jt",
                "author": it["author"],
                "character": it["character"],
                "has_bf": it["has_bf"],
                "has_jt": it["has_jt"],
                "ref_src_path": it["ref_src_path"],
                "ref_gt_path": it["ref_gt_path"],
                "target_src_path": it["target_src_path"],
                "target_gt_path": it["target_gt_path"],
            }
        )
    for cat_name, picks in (
        ("lishu", lishu_picks),
        ("dense", dense_picks),
        ("sparse", sparse_picks),
        ("left_right", lr_picks),
        ("long_pie_na", diag_picks),
    ):
        for idx in picks:
            it = by_idx[idx]
            items_out.append(
                {
                    "panel_slot": len(items_out),
                    "val_index": idx,
                    "panel_group": "complexity_18",
                    "category": cat_name,
                    "author": it["author"],
                    "character": it["character"],
                    "has_bf": it["has_bf"],
                    "has_jt": it["has_jt"],
                    "ref_src_path": it["ref_src_path"],
                    "ref_gt_path": it["ref_gt_path"],
                    "target_src_path": it["target_src_path"],
                    "target_gt_path": it["target_gt_path"],
                    "source_features": rem_feats[idx],
                }
            )

    if len(items_out) != 36 or len({x["val_index"] for x in items_out}) != 36:
        raise ValueError("36-glyph panel manifest must contain 36 unique targets")

    cat_counts: dict[str, int] = {}
    for x in items_out:
        cat_counts[x["category"]] = cat_counts.get(x["category"], 0) + 1

    return {
        "schema": "fontify-v9-panel36-manifest-v1",
        "created_at_utc8": now_beijing_str(),
        "data_fingerprints": {
            "val_sha256": meta["val_sha256"],
            "fixed_pair_sha256": meta["fixed_pair_sha256"],
        },
        "counts": {
            "n_route_e": 18,
            "n_complexity": 18,
            "n_total": 36,
            "by_category": cat_counts,
        },
        "items": items_out,
    }


def _resize_preserve(img: Image.Image, cell: int) -> Image.Image:
    if img.size == (cell, cell):
        return img.convert("RGB")
    return img.convert("RGB").resize((cell, cell), Image.Resampling.BICUBIC)


def _pred_to_pil(pred_rgb: np.ndarray) -> Image.Image:
    return Image.fromarray((pred_rgb * 255.0).clip(0, 255).astype(np.uint8), mode="RGB")


def save_grid_panel(
    path: Path,
    col_titles: Sequence[str],
    rows: Sequence[tuple[str, Sequence[Image.Image]]],
    *,
    cell: int = 256,
    label_w: int = 190,
) -> None:
    """Save a multi-row comparison sheet preserving identical scale and canvas margins."""
    pad = 4
    step = cell + pad
    top = 28
    width = label_w + len(col_titles) * step
    height = top + len(rows) * step
    canvas = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    for c_idx, title in enumerate(col_titles):
        draw.text((label_w + c_idx * step + 4, 6), str(title), fill=(0, 0, 0))
    for r_idx, (row_label, imgs) in enumerate(rows):
        y = top + r_idx * step
        draw.text((6, y + cell // 2 - 8), str(row_label), fill=(0, 0, 0))
        for c_idx, im in enumerate(imgs):
            canvas.paste(_resize_preserve(im, cell), (label_w + c_idx * step, y))
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def export_panel_and_blind(
    out_dir: Path,
    manifest_36: Mapping[str, Any],
    data_root: Path | str,
    model_preds_116: Mapping[str, Mapping[int, np.ndarray]],
    model_metas: Mapping[str, Mapping[str, Any]],
    *,
    make_panel: bool = True,
    make_blind: bool = True,
    blind_pair: tuple[str, str] | None = None,
    seed: int = 20261212,
    cell_size: int = 256,
    worst_k: int = 12,
    morph_rows_by_model: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Export 36-glyph overview panel, dual-version blind cards + blind_key.json, and worst-failure panels."""
    root = Path(data_root)
    items = manifest_36["items"]
    model_names = list(model_preds_116)
    artifacts: dict[str, Any] = {}

    ref_imgs = {it["val_index"]: load_glyph_rgb_448(root / it["ref_gt_path"], is_cp_target=True) for it in items}
    src_imgs = {it["val_index"]: load_glyph_rgb_448(root / it["target_src_path"], is_cp_target=False) for it in items}
    gt_imgs = {it["val_index"]: load_glyph_rgb_448(root / it["target_gt_path"], is_cp_target=True) for it in items}

    if make_panel and model_names:
        col_titles = [
            "RefGT",
            "Source",
            *[f"{m} ({model_metas[m]['decoder_type'][:4]})" for m in model_names],
            "GT",
        ]
        grid_rows = []
        for it in items:
            vidx = it["val_index"]
            label = f"#{it['panel_slot'] + 1:02d} {it['author']} v{vidx}\n[{it['category']}]"
            imgs = [
                ref_imgs[vidx],
                src_imgs[vidx],
                *[_pred_to_pil(model_preds_116[m][vidx]) for m in model_names],
                gt_imgs[vidx],
            ]
            grid_rows.append((label, imgs))
        overview_path = out_dir / "panel_36_overview.png"
        save_grid_panel(overview_path, col_titles, grid_rows, cell=cell_size)
        artifacts["panel_36_overview"] = str(overview_path.resolve())

    if make_blind:
        if blind_pair is None:
            if len(model_names) < 2:
                raise ValueError("Paired blind evaluation requires at least 2 models (--ckpt A=... --ckpt B=...)")
            blind_pair = (model_names[0], model_names[1])
        model_a, model_b = blind_pair
        if model_a not in model_preds_116 or model_b not in model_preds_116:
            raise ValueError(f"Blind pair {blind_pair} not in evaluated models {model_names}")

        rng = random.Random(int(seed))
        cards_no_gt_dir = out_dir / "blind_cards_no_gt"
        cards_with_gt_dir = out_dir / "blind_cards_with_gt"
        cards_no_gt_dir.mkdir(parents=True, exist_ok=True)
        cards_with_gt_dir.mkdir(parents=True, exist_ok=True)

        key_entries: list[dict[str, Any]] = []
        no_gt_rows = []
        with_gt_rows = []

        for slot_i, it in enumerate(items):
            vidx = it["val_index"]
            blind_id = f"B{slot_i + 1:02d}"
            swapped = bool(rng.getrandbits(1))
            opt_a_model = model_b if swapped else model_a
            opt_b_model = model_a if swapped else model_b

            img_opt_a = _pred_to_pil(model_preds_116[opt_a_model][vidx])
            img_opt_b = _pred_to_pil(model_preds_116[opt_b_model][vidx])

            row_label = f"{blind_id} | {it['author']}\n[{it['category']}]"
            no_gt_imgs = [ref_imgs[vidx], src_imgs[vidx], img_opt_a, img_opt_b]
            with_gt_imgs = [ref_imgs[vidx], src_imgs[vidx], img_opt_a, img_opt_b, gt_imgs[vidx]]

            no_gt_rows.append((row_label, no_gt_imgs))
            with_gt_rows.append((row_label, with_gt_imgs))

            # Per-item cards for convenient side-by-side human blind rating
            save_grid_panel(
                cards_no_gt_dir / f"{blind_id}.png",
                ["RefGT", "Source", "Option A", "Option B"],
                [(row_label, no_gt_imgs)],
                cell=cell_size,
            )
            save_grid_panel(
                cards_with_gt_dir / f"{blind_id}.png",
                ["RefGT", "Source", "Option A", "Option B", "GT"],
                [(row_label, with_gt_imgs)],
                cell=cell_size,
            )

            key_entries.append(
                {
                    "blind_id": blind_id,
                    "panel_slot": slot_i,
                    "val_index": vidx,
                    "panel_group": it["panel_group"],
                    "category": it["category"],
                    "author": it["author"],
                    "character": it["character"],
                    "target_gt_path": it["target_gt_path"],
                    "option_a_model": opt_a_model,
                    "option_b_model": opt_b_model,
                    "swapped": swapped,
                }
            )

        no_gt_sheet = out_dir / "blind_panel_36_no_gt.png"
        with_gt_sheet = out_dir / "blind_panel_36_with_gt.png"
        save_grid_panel(
            no_gt_sheet,
            ["RefGT", "Source", "Option A", "Option B"],
            no_gt_rows,
            cell=cell_size,
        )
        save_grid_panel(
            with_gt_sheet,
            ["RefGT", "Source", "Option A", "Option B", "GT"],
            with_gt_rows,
            cell=cell_size,
        )

        blind_key_path = out_dir / "blind_key.json"
        write_json(
            blind_key_path,
            {
                "schema": "fontify-v9-blind-key-v1",
                "created_at_utc8": now_beijing_str(),
                "seed": int(seed),
                "model_pair": [model_a, model_b],
                "models": {m: model_metas[m] for m in (model_a, model_b)},
                "n_items": len(key_entries),
                "n_swapped": sum(1 for e in key_entries if e["swapped"]),
                "entries": key_entries,
            },
        )

        rating_csv = out_dir / "blind_ratings_template.csv"
        with rating_csv.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=(
                    "blind_id",
                    "rater_id",
                    "stage1_no_gt_winner",
                    "stage2_with_gt_winner",
                    "failure_reasons",
                    "notes",
                ),
            )
            writer.writeheader()
            for e in key_entries:
                writer.writerow({"blind_id": e["blind_id"]})

        artifacts["blind"] = {
            "no_gt_sheet": str(no_gt_sheet.resolve()),
            "with_gt_sheet": str(with_gt_sheet.resolve()),
            "no_gt_cards_dir": str(cards_no_gt_dir.resolve()),
            "with_gt_cards_dir": str(cards_with_gt_dir.resolve()),
            "blind_key": str(blind_key_path.resolve()),
            "ratings_template": str(rating_csv.resolve()),
        }

    # Worst-failure panels (never cherry-pick only best glyphs)
    if morph_rows_by_model:
        worst_summary: dict[str, Any] = {}
        for mname, mrows in morph_rows_by_model.items():
            ranked = sorted(
                mrows,
                key=lambda r: (
                    0 if r.get("is_blank") else 1,
                    float(r.get("iou_shift16", 0.0)),
                    -float(r.get("sk_missing4", 1.0)),
                    int(r["index"]),
                ),
            )[:worst_k]
            w_rows = []
            w_meta = []
            for rank_i, r in enumerate(ranked, 1):
                vidx = int(r["index"])
                ref_p = load_glyph_rgb_448(root / r["reference_target_path"], is_cp_target=True)
                src_rel = r.get("target_src_path") or f"ttf/SourceHanSansSC-Regular/{r['character']}.png"
                src_p = load_glyph_rgb_448(root / src_rel, is_cp_target=False)
                gt_p = load_glyph_rgb_448(root / r["target_path"], is_cp_target=True)
                gen_p = _pred_to_pil(model_preds_116[mname][vidx])
                lbl = (
                    f"W{rank_i:02d} {r['author']} v{vidx}\n"
                    f"s16={r['iou_shift16']:.3f} raw={r['iou@0.5']:.3f}\n"
                    f"skM={r['sk_missing4']:.2f} blk={int(bool(r['is_blank']))}"
                )
                w_rows.append((lbl, [ref_p, src_p, gen_p, gt_p]))
                w_meta.append(
                    {
                        "rank": rank_i,
                        "val_index": vidx,
                        "author": r["author"],
                        "character": r["character"],
                        "is_blank": bool(r["is_blank"]),
                        "iou_shift16": r["iou_shift16"],
                        "iou@0.5": r["iou@0.5"],
                        "sk_missing4": r["sk_missing4"],
                        "target_path": r["target_path"],
                    }
                )
            w_path = out_dir / f"worst_failures_{mname}.png"
            save_grid_panel(
                w_path,
                ["RefGT", "Source", f"{mname}", "GT"],
                w_rows,
                cell=cell_size,
            )
            worst_summary[mname] = {"panel": str(w_path.resolve()), "items": w_meta}
        wf_json = out_dir / "worst_failures.json"
        write_json(wf_json, worst_summary)
        artifacts["worst_failures"] = str(wf_json.resolve())

    return artifacts


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------

def _parse_kv_list(specs: Sequence[str], flag_name: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for spec in specs:
        k, sep, v = spec.partition("=")
        if not sep or not k or not v or k in out:
            raise ValueError(f"{flag_name} requires unique NAME=VALUE entries, got: {spec!r}")
        out[k] = v
    return out


def _load_roots(roots_json: Path | None, root_overrides: Sequence[str]) -> dict[str, str]:
    roots: dict[str, str] = {}
    if roots_json is not None:
        raw = json.loads(Path(roots_json).read_text(encoding="utf-8"))
        mapping = raw.get("roots") if isinstance(raw.get("roots"), Mapping) else raw
        for k, v in mapping.items():
            if isinstance(v, str):
                roots[k] = v
    if root_overrides:
        roots.update(_parse_kv_list(root_overrides, "--root"))
    return roots


def _parse_tasks(task_str: str) -> list[str]:
    if task_str.strip().lower() == "all":
        return list(ALL_TASKS)
    tasks = [t.strip().lower() for t in task_str.split(",") if t.strip()]
    bad = [t for t in tasks if t not in ALL_TASKS]
    if bad:
        raise ValueError(f"Unknown tasks: {bad}; valid={ALL_TASKS}")
    return tasks


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tasks",
        default="d1,d3,morph,panel",
        help="Comma-separated tasks from {d1,d2,d3,morph,panel,blind} or 'all'",
    )
    parser.add_argument("--data", type=Path, default=NO_LEAK_ROOT, help="no_leak_116 root")
    parser.add_argument("--out", type=Path, required=True, help="Output directory")
    parser.add_argument(
        "--ckpt",
        metavar="NAME=PATH",
        action="append",
        default=[],
        help="Model checkpoint(s), repeatable (supports progressive & linear decoders)",
    )
    parser.add_argument("--use-ema", action="store_true", help="Apply EMA shadow weights if present")
    parser.add_argument("--device", default="cpu", help="cpu, cuda, or mps")
    parser.add_argument("--bs", type=int, default=8, help="Inference batch size")
    parser.add_argument("--seed", type=int, default=20261212, help="Deterministic seed for bootstrap & blind swap")
    parser.add_argument("--bootstrap-resamples", type=int, default=10000)
    parser.add_argument("--baseline", default=None, help="Baseline model name for paired bootstrap comparisons")
    parser.add_argument("--blind-pair", default=None, help="Model pair 'A:B' for blind cards (default: first 2 ckpts)")
    parser.add_argument("--cell-size", type=int, default=256, help="Panel tile size in pixels")
    parser.add_argument("--worst-k", type=int, default=12, help="Number of worst failures per model")
    parser.add_argument("--manifest-only", action="store_true", help="Only lock and write manifests (no model inference)")
    parser.add_argument("--skip-d1-controls", action="store_true", help="Skip the 3 D1 sensitivity perturbations")

    # Manifest overrides
    parser.add_argument("--d1-manifest", type=Path, default=None)
    parser.add_argument("--d3-manifest", type=Path, default=None)
    parser.add_argument("--panel-manifest", type=Path, default=None)

    # D2 inputs and logical root aliases
    parser.add_argument("--v9-dataset-dir", type=Path, default=None, help="v9 dataset dir containing eval/d2_*.jsonl")
    parser.add_argument("--d2-unseen-content", type=Path, default=None)
    parser.add_argument("--d2-unseen-content-cp", type=Path, default=None)
    parser.add_argument("--d2-unseen-style", type=Path, default=None)
    parser.add_argument("--roots", type=Path, default=None, help="JSON mapping logical root aliases to local paths")
    parser.add_argument("--root", metavar="ALIAS=PATH", action="append", default=[], help="Override logical root alias")
    parser.add_argument("--build-d2-from-raw", action="store_true", help="Build D2 jsonl manifests from font_root/src_root")
    parser.add_argument("--d2-panel-limit", type=int, default=16)

    args = parser.parse_args(argv)
    tasks = _parse_tasks(args.tasks)
    args.out.mkdir(parents=True, exist_ok=True)
    started_at = now_beijing_str()

    roots = _load_roots(args.roots, args.root)
    if args.v9_dataset_dir is not None:
        resolved_pkg = str(args.v9_dataset_dir.resolve())
        roots.setdefault("dataset_root", resolved_pkg)
        roots.setdefault("pkg_root", resolved_pkg)

    # Lock / load manifests
    no_leak_meta = load_no_leak_metadata(args.data, verify_hashes=True)
    d1_manifest = None
    d3_manifest = None
    panel36_manifest = None

    if "d1" in tasks:
        if args.d1_manifest is not None:
            d1_manifest = json.loads(args.d1_manifest.read_text(encoding="utf-8"))
        else:
            d1_manifest = build_d1_manifest(args.data, verify_hashes=True)
            write_json(args.out / "d1_manifest.json", d1_manifest)

    if "d3" in tasks:
        if args.d3_manifest is not None:
            d3_manifest = json.loads(args.d3_manifest.read_text(encoding="utf-8"))
        else:
            d3_manifest = build_d3_manifest(args.data, verify_hashes=True)
            write_json(args.out / "d3_manifest.json", d3_manifest)

    if "panel" in tasks or "blind" in tasks:
        if args.panel_manifest is not None:
            panel36_manifest = json.loads(args.panel_manifest.read_text(encoding="utf-8"))
        else:
            panel36_manifest = build_36_panel_manifest(args.data, verify_hashes=True)
            write_json(args.out / "eval_36_panel_manifest.json", panel36_manifest)

    d2_splits: dict[str, list[dict[str, Any]]] = {}
    if "d2" in tasks:
        if args.build_d2_from_raw:
            if "font_root" not in roots or "src_root" not in roots:
                parser.error("--build-d2-from-raw requires font_root and src_root via --roots or --root")
            built = build_d2_manifests_from_raw(
                roots["font_root"], roots["src_root"], args.data, args.out / "d2_manifests", seed=args.seed
            )
            uc_path, uc_cp_path, us_path = (
                built["unseen_content_256"],
                built["unseen_content_in_cp"],
                built["unseen_style_256"],
            )
        else:
            eval_dir = (args.v9_dataset_dir / "eval") if args.v9_dataset_dir else None
            uc_path = args.d2_unseen_content or (eval_dir / "d2_unseen_content_256.jsonl" if eval_dir else None)
            uc_cp_path = args.d2_unseen_content_cp or (eval_dir / "d2_unseen_content_in_cp.jsonl" if eval_dir else None)
            us_path = args.d2_unseen_style or (eval_dir / "d2_unseen_style_256.jsonl" if eval_dir else None)

        for sname, spath in (
            ("unseen_content_256", uc_path),
            ("unseen_content_in_cp", uc_cp_path),
            ("unseen_style_256", us_path),
        ):
            if spath is not None and Path(spath).exists():
                d2_splits[sname] = load_d2_jsonl(spath, roots)
        if not d2_splits:
            parser.error("Task 'd2' requires at least one existing D2 JSONL manifest or --build-d2-from-raw")

    if args.manifest_only:
        write_json(
            args.out / "v9_diag_manifest_report.json",
            {
                "started_at_utc8": started_at,
                "finished_at_utc8": now_beijing_str(),
                "tasks": tasks,
                "data_root": no_leak_meta["root"],
                "d1_counts": d1_manifest["counts"] if d1_manifest else None,
                "d3_counts": d3_manifest["counts"] if d3_manifest else None,
                "panel36_counts": panel36_manifest["counts"] if panel36_manifest else None,
                "d2_counts": {k: len(v) for k, v in d2_splits.items()},
            },
        )
        return

    if not args.ckpt:
        parser.error("Provide at least one --ckpt NAME=PATH (or pass --manifest-only)")
    ckpts = _parse_kv_list(args.ckpt, "--ckpt")
    device = torch.device(args.device)

    model_metas: dict[str, dict[str, Any]] = {}
    d1_results: dict[str, Any] = {}
    d2_results: dict[str, Any] = {}
    d2_tiles_by_split: dict[str, dict[str, dict[str, Any]]] = {k: {} for k in d2_splits}
    d3_results: dict[str, Any] = {}
    morph_results: dict[str, Any] = {}
    morph_rows_by_model: dict[str, list[dict[str, Any]]] = {}
    val116_preds_by_model: dict[str, dict[int, np.ndarray]] = {}

    need_val116 = any(t in tasks for t in ("d3", "morph", "panel", "blind"))

    for name, ckpt_path in ckpts.items():
        model, mmeta = load_model_for_diag(ckpt_path, device, use_ema=args.use_ema)
        model_metas[name] = mmeta

        if need_val116:
            preds_116 = run_val116_inference(model, no_leak_meta, args.data, device, bs=args.bs)
            val116_preds_by_model[name] = preds_116
            if "morph" in tasks or "panel" in tasks or "blind" in tasks:
                mres = evaluate_val116_morphology(preds_116, no_leak_meta, args.data)
                morph_rows_by_model[name] = mres["per_sample"]
                if "morph" in tasks:
                    morph_results[name] = {
                        "decoder_type": mmeta["decoder_type"],
                        "route_e": mres["route_e"],
                        "morphology": mres["morphology"],
                        "quality_v3": mres["quality_v3"],
                    }
                    write_json(args.out / f"{name}_morph_per_sample.json", {"val": mres["per_sample"]})

        if "d1" in tasks and d1_manifest is not None:
            res_d1 = run_d1_eval(
                model,
                d1_manifest,
                args.data,
                device,
                bs=args.bs,
                run_controls=not args.skip_d1_controls,
            )
            d1_results[name] = {
                "decoder_type": mmeta["decoder_type"],
                "summary": res_d1["summary"],
                "controls_summary": {
                    k: (v["summary"] if "summary" in v else {kk: vv for kk, vv in v.items() if kk != "per_swap"})
                    for k, v in res_d1["controls"].items()
                },
            }
            write_json(args.out / f"{name}_d1_detail.json", res_d1)

        if "d2" in tasks and d2_splits:
            d2_results[name] = {"decoder_type": mmeta["decoder_type"], "splits": {}}
            for sname, recs in d2_splits.items():
                s_sum, s_rows, s_tiles = run_d2_eval(
                    model, mmeta, recs, sname, device, bs=args.bs, panel_limit=args.d2_panel_limit
                )
                d2_results[name]["splits"][sname] = s_sum
                d2_tiles_by_split[sname][name] = s_tiles
                write_json(args.out / f"{name}_d2_{sname}_per_sample.json", s_rows)

        if "d3" in tasks and d3_manifest is not None:
            res_d3 = run_d3_eval(
                model,
                d3_manifest,
                args.data,
                device,
                bs=args.bs,
                cached_val116_preds=val116_preds_by_model.get(name),
            )
            d3_results[name] = {
                "decoder_type": mmeta["decoder_type"],
                "summary": res_d3["summary"],
            }
            write_json(args.out / f"{name}_d3_detail.json", res_d3)

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # D2 fixed comparison panels
    d2_panels: dict[str, str] = {}
    if "d2" in tasks and d2_splits:
        model_names = list(ckpts)
        for sname, m_tiles in d2_tiles_by_split.items():
            if not m_tiles:
                continue
            first = m_tiles[model_names[0]]
            if not first:
                continue
            col_titles = [
                "RefGT",
                "Source",
                *[f"{m} ({model_metas[m]['decoder_type'][:4]})" for m in model_names],
                "GT",
            ]
            grid_rows = []
            for pid in first:
                ref_im, src_im, _, gt_im, label = first[pid]
                grid_rows.append(
                    (label, [ref_im, src_im, *[m_tiles[m][pid][2] for m in model_names], gt_im])
                )
            p_path = args.out / f"d2_{sname}_panel.png"
            save_grid_panel(p_path, col_titles, grid_rows, cell=args.cell_size)
            d2_panels[sname] = str(p_path.resolve())

    # Stratified paired bootstrap & v3 screening when >= 2 models ran morph
    bootstrap_results: dict[str, Any] = {}
    v3_screening_results: dict[str, Any] = {}
    if "morph" in tasks and len(morph_rows_by_model) >= 2:
        names = list(morph_rows_by_model)
        base_name = args.baseline or names[0]
        if base_name not in morph_rows_by_model:
            parser.error(f"--baseline {base_name!r} not in --ckpt names {names}")
        for cand_name in names:
            if cand_name == base_name:
                continue
            pair_key = f"{cand_name}_minus_{base_name}"
            bootstrap_results[pair_key] = {}
            for mkey in BOOTSTRAP_METRICS:
                paired_cand = []
                paired_base = []
                for rc, rb in zip(morph_rows_by_model[cand_name], morph_rows_by_model[base_name]):
                    if rc.get(mkey) is not None and rb.get(mkey) is not None:
                        paired_cand.append(rc)
                        paired_base.append(rb)
                if paired_cand:
                    bootstrap_results[pair_key][mkey] = stratified_paired_bootstrap(
                        paired_cand,
                        paired_base,
                        mkey,
                        n_resamples=args.bootstrap_resamples,
                        seed=args.seed,
                    )
            v3_screening_results[pair_key] = evaluate_v3_screening(
                morph_rows_by_model[cand_name],
                morph_rows_by_model[base_name],
                cand_route_e=morph_results[cand_name].get("route_e"),
                base_route_e=morph_results[base_name].get("route_e"),
                cand_d1=d1_results.get(cand_name),
                base_d1=d1_results.get(base_name),
                cand_d2=d2_results.get(cand_name),
                base_d2=d2_results.get(base_name),
                cand_d3=d3_results.get(cand_name),
                base_d3=d3_results.get(base_name),
            )
        write_json(args.out / "bootstrap_comparisons.json", bootstrap_results)
        write_json(args.out / "v3_quality_screening.json", v3_screening_results)

    # 36-glyph fixed panel + paired blind evaluation + worst failures
    panel_artifacts: dict[str, Any] = {}
    if ("panel" in tasks or "blind" in tasks) and panel36_manifest is not None:
        bp = None
        if args.blind_pair:
            a, sep, b = args.blind_pair.partition(":")
            if not sep or not a or not b:
                parser.error("--blind-pair requires MODEL_A:MODEL_B")
            bp = (a, b)
        panel_artifacts = export_panel_and_blind(
            args.out,
            panel36_manifest,
            args.data,
            val116_preds_by_model,
            model_metas,
            make_panel="panel" in tasks,
            make_blind="blind" in tasks,
            blind_pair=bp,
            seed=args.seed,
            cell_size=args.cell_size,
            worst_k=args.worst_k,
            morph_rows_by_model=morph_rows_by_model if morph_rows_by_model else None,
        )

    master_summary = {
        "schema": "fontify-v9-diag-summary-v1",
        "started_at_utc8": started_at,
        "finished_at_utc8": now_beijing_str(),
        "tasks": tasks,
        "device": str(device),
        "seed": int(args.seed),
        "data_root": no_leak_meta["root"],
        "data_fingerprints": {
            "train_sha256": no_leak_meta["train_sha256"],
            "val_sha256": no_leak_meta["val_sha256"],
            "fixed_pair_sha256": no_leak_meta["fixed_pair_sha256"],
            "cache_sha256": no_leak_meta["cache_sha256"],
        },
        "denominators": {
            "val116": 116,
            "d1": d1_manifest["counts"] if d1_manifest else None,
            "d2": {k: len(v) for k, v in d2_splits.items()} if d2_splits else None,
            "d3": d3_manifest["counts"] if d3_manifest else None,
            "panel36": panel36_manifest["counts"] if panel36_manifest else None,
        },
        "models": model_metas,
        "d1": d1_results if d1_results else None,
        "d2": {"results": d2_results, "panels": d2_panels} if d2_results else None,
        "d3": d3_results if d3_results else None,
        "morph": morph_results if morph_results else None,
        "bootstrap": bootstrap_results if bootstrap_results else None,
        "v3_quality_screening": v3_screening_results if v3_screening_results else None,
        "panel_and_blind": panel_artifacts if panel_artifacts else None,
    }
    write_json(args.out / "v9_diag_summary.json", master_summary)


if __name__ == "__main__":
    main()
