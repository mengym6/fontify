"""Route-E generalization evaluation and model-selection metrics for v8-gen (no-leak 116)."""

from contextlib import contextmanager
import math
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage.metrics import structural_similarity
from skimage.morphology import skeletonize
import torch
import torch.nn as nn
import torch.nn.functional as F

from util.vgg_perceptual_loss import VGGPerceptualLoss

WIDTH_BINS = ((0, 8), (8, 14), (14, 20), (20, 30), (30, 999))
GEN_SCALARS = (
    "iou@0.5",
    "iou_shift16",
    "iou_bbox_aligned",
    "tolR@4",
    "tolP@4",
    "tolF1@4",
    "tolR@8",
    "bF@2",
    "bF@2_shift16",
    "perim_ratio",
    "prec",
    "rec",
    "inkR",
    "mid_gray",
    "sk_missing4",
    "MAE",
    "PSNR",
    "SSIM",
    "vgg_dist",
    "vgg_sim",
)


def _iou(pred, gt):
    return float((pred & gt).sum() / max((pred | gt).sum(), 1))


def _bbox(mask):
    ys, xs = np.nonzero(mask)
    if ys.size:
        return slice(int(ys.min()), int(ys.max()) + 1), slice(int(xs.min()), int(xs.max()) + 1)
    return None


def _bbox_aligned_iou(pred, gt):
    bp, bg = _bbox(pred), _bbox(gt)
    if bp is None or bg is None:
        return 0.0
    crop = Image.fromarray(pred[bp].astype(np.uint8) * 255)
    h, w = gt[bg].shape
    aligned = np.zeros_like(gt)
    aligned[bg] = np.asarray(crop.resize((w, h), Image.Resampling.NEAREST)) > 127
    return _iou(aligned, gt)


def _dist(mask):
    return ndi.distance_transform_edt(~mask) if mask.any() else np.full(mask.shape, 999.0)


def _boundary_f2(pred, gt):
    bp = pred & ~ndi.binary_erosion(pred)
    bg = gt & ~ndi.binary_erosion(gt)
    bp_hit = float((_dist(bg)[bp] <= 2).mean()) if bp.any() else 0.0
    bg_hit = float((_dist(bp)[bg] <= 2).mean()) if bg.any() else 0.0
    return 2.0 * bp_hit * bg_hit / max(bp_hit + bg_hit, 1e-8), bp, bg


def shift_align_mask(pred, gt, max_shift=16):
    """Find integer rigid shift (dy, dx) in [-max_shift, max_shift] maximizing overlap.

    Preserves exact glyph scale (so shrinkage is never hidden) while forgiving legitimate
    single-reference calligraphic placement offsets.
    """
    if not pred.any() or not gt.any():
        return pred, (0, 0)
    h, w = gt.shape
    # Fast 2D FFT cross-correlation on zero-padded arrays.
    fh = 1 << (h + 2 * max_shift - 1).bit_length()
    fw = 1 << (w + 2 * max_shift - 1).bit_length()
    corr = np.fft.irfft2(
        np.fft.rfft2(gt.astype(np.float32), (fh, fw))
        * np.conj(np.fft.rfft2(pred.astype(np.float32), (fh, fw))),
        (fh, fw),
    )
    # Extract shifts dy in [-max_shift, max_shift], dx in [-max_shift, max_shift].
    ys = np.arange(-max_shift, max_shift + 1) % fh
    xs = np.arange(-max_shift, max_shift + 1) % fw
    window = corr[np.ix_(ys, xs)]
    iy, ix = np.unravel_index(int(np.argmax(window)), window.shape)
    dy, dx = int(iy - max_shift), int(ix - max_shift)
    if dy == 0 and dx == 0:
        return pred, (0, 0)
    shifted = np.zeros_like(pred)
    sy0, sy1 = max(0, dy), min(h, h + dy)
    sx0, sx1 = max(0, dx), min(w, w + dx)
    py0, py1 = max(0, -dy), min(h, h - dy)
    px0, px1 = max(0, -dx), min(w, w - dx)
    shifted[sy0:sy1, sx0:sx1] = pred[py0:py1, px0:px1]
    return shifted, (dy, dx)


def per_glyph_gen_metrics(pred_gray, gt_gray, pred_rgb=None, gt_rgb=None, *, vgg_dist=None):
    """Compute Route-E per-glyph geometry, fine-stroke, and image quality metrics."""
    pred, gt = pred_gray < 0.5, gt_gray < 0.5
    inter = (pred & gt).sum()
    dp, dg = _dist(pred), _dist(gt)
    bf2_raw, bp, bg = _boundary_f2(pred, gt)

    pred_s, (dy, dx) = shift_align_mask(pred, gt, max_shift=16)
    iou_s = _iou(pred_s, gt)
    bf2_s, _, _ = _boundary_f2(pred_s, gt) if (dy != 0 or dx != 0) else (bf2_raw, bp, bg)

    tol_r4 = float((dp[gt] <= 4).mean()) if gt.any() else 0.0
    tol_p4 = float((dg[pred] <= 4).mean()) if pred.any() else 0.0
    tol_f1_4 = 2.0 * tol_r4 * tol_p4 / max(tol_r4 + tol_p4, 1e-8)
    tol_r8 = float((dp[gt] <= 8).mean()) if gt.any() else 0.0

    sk = skeletonize(gt)
    widths = 2.0 * ndi.distance_transform_edt(gt)[sk]
    sk_dist = dp[sk]

    row = {
        "iou@0.5": _iou(pred, gt),
        "iou_shift16": iou_s,
        "shift_dy": dy,
        "shift_dx": dx,
        "iou_bbox_aligned": _bbox_aligned_iou(pred, gt),
        "tolR@4": tol_r4,
        "tolP@4": tol_p4,
        "tolF1@4": tol_f1_4,
        "tolR@8": tol_r8,
        "bF@2": bf2_raw,
        "bF@2_shift16": bf2_s,
        "perim_ratio": float(bp.sum() / max(bg.sum(), 1)),
        "prec": float(inter / max(pred.sum(), 1)),
        "rec": float(inter / max(gt.sum(), 1)),
        "inkR": float(pred.sum() / max(gt.sum(), 1)),
        "mid_gray": float(((pred_gray >= 0.15) & (pred_gray <= 0.85)).mean()),
        "sk_missing4": float((sk_dist > 4).mean()) if sk_dist.size else 0.0,
    }
    for lo, hi in WIDTH_BINS:
        sel = (widths >= lo) & (widths < hi)
        cnt = int(sel.sum())
        hit = int(((sk_dist <= 2) & sel).sum())
        row[f"skN_{lo}_{hi}"] = cnt
        row[f"skHit_{lo}_{hi}"] = hit
        row[f"skRecall_w{lo}-{hi}"] = hit / max(cnt, 1)

    if pred_rgb is not None and gt_rgb is not None:
        err = pred_rgb - gt_rgb
        row["MAE"] = float(np.abs(err).mean())
        row["PSNR"] = -10.0 * math.log10(max(float(np.square(err).mean()), 1e-12))
        row["SSIM"] = float(
            structural_similarity(gt_rgb, pred_rgb, channel_axis=-1, win_size=7, data_range=1.0)
        )
    else:
        err = pred_gray - gt_gray
        row["MAE"] = float(np.abs(err).mean())
        row["PSNR"] = -10.0 * math.log10(max(float(np.square(err).mean()), 1e-12))
        row["SSIM"] = float(
            structural_similarity(gt_gray, pred_gray, win_size=7, data_range=1.0)
        )

    if vgg_dist is not None:
        vd = float(vgg_dist)
        row["vgg_dist"] = vd
        row["vgg_sim"] = float(math.exp(-2.0 * max(0.0, vd)))
    else:
        row["vgg_dist"] = None
        row["vgg_sim"] = None
    return row


class OfflineVGGPerceptual(nn.Module):
    """Offline 4-layer VGG19 perceptual distance using repo-bundled vgg19-dcbb9e9d.pth."""

    def __init__(self, vgg_module=None):
        super().__init__()
        self.vgg = vgg_module if vgg_module is not None else VGGPerceptualLoss()
        self.vgg.eval()

    @torch.no_grad()
    def per_sample_distance(self, pred_norm, gt_norm):
        """Return per-sample L1 distance across first 4 VGG19 blocks on ImageNet-normalized tensors."""
        dev = next(self.vgg.parameters()).device
        pred_f = pred_norm.to(device=dev, dtype=torch.float32)
        gt_f = gt_norm.to(device=dev, dtype=torch.float32)
        if pred_f.shape[-1] > 224:
            pred_f = F.interpolate(pred_f, size=(224, 224), mode="bilinear", align_corners=False)
            gt_f = F.interpolate(gt_f, size=(224, 224), mode="bilinear", align_corners=False)
        feats_p = self.vgg.vgg(pred_f)[:4]
        feats_g = self.vgg.vgg(gt_f)[:4]
        dists = torch.zeros(pred_f.shape[0], device=dev, dtype=torch.float32)
        for fp, fg in zip(feats_p, feats_g):
            dists = dists + (fp - fg).abs().mean(dim=(1, 2, 3))
        return (dists / len(feats_p)).cpu().tolist()


class ModelEMA:
    """FP32 exponential moving average of trainable generator weights (excludes VGG/D)."""

    def __init__(self, model, decay):
        self.decay = float(decay)
        self.updates = 0
        self.shadow = {}
        for name, param in model.named_parameters():
            if param.requires_grad and not name.startswith(("vgg_loss.", "discriminator.")):
                self.shadow[name] = param.detach().float().clone()

    @torch.no_grad()
    def update(self, model):
        self.updates += 1
        eff = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        params = dict(model.named_parameters())
        for name, buf in self.shadow.items():
            buf.lerp_(params[name].detach().float().to(buf.device), 1.0 - eff)

    @contextmanager
    def applied(self, model):
        params = dict(model.named_parameters())
        backup = {}
        with torch.no_grad():
            for name, buf in self.shadow.items():
                p = params[name]
                backup[name] = p.detach().clone()
                p.data.copy_(buf.to(device=p.device, dtype=p.dtype))
        try:
            yield model
        finally:
            with torch.no_grad():
                for name, prev in backup.items():
                    params[name].data.copy_(prev)

    def state_dict(self):
        return {
            "decay": self.decay,
            "updates": self.updates,
            "shadow": {k: v.cpu() for k, v in self.shadow.items()},
        }

    def load_state_dict(self, state):
        self.decay = float(state["decay"])
        self.updates = int(state["updates"])
        for k, v in state["shadow"].items():
            if k in self.shadow:
                self.shadow[k].copy_(v.to(device=self.shadow[k].device, dtype=self.shadow[k].dtype))


def _aggregate_cohort(rows):
    if not rows:
        return {"n": 0}
    stats = {"n": len(rows)}
    for k in GEN_SCALARS:
        vals = [r[k] for r in rows if r.get(k) is not None]
        stats[k] = float(np.mean(vals)) if vals else None
    lpips_vals = [r["LPIPS_VGG"] for r in rows if r.get("LPIPS_VGG") is not None]
    stats["LPIPS_VGG"] = float(np.mean(lpips_vals)) if lpips_vals else None
    for lo, hi in WIDTH_BINS:
        cnt = sum(r[f"skN_{lo}_{hi}"] for r in rows)
        hit = sum(r[f"skHit_{lo}_{hi}"] for r in rows)
        stats[f"skRecall_w{lo}-{hi}"] = hit / max(cnt, 1)
    bf_rows = [r for r in rows if r.get("has_bf") and r.get("bf_total_refs", 0) > 0]
    if bf_rows:
        tot = sum(r["bf_total_refs"] for r in bf_rows)
        mat = sum(r["bf_matched_count"] for r in bf_rows)
        stats["n_bf"] = len(bf_rows)
        stats["bf_match_rate"] = float(mat / tot) if tot else None
    else:
        stats["n_bf"] = 0
        stats["bf_match_rate"] = None
    return stats


def compute_g_score(by_author, overall):
    """Route-E composite generalization score in [0, 1] (higher is better).

    Balances Macro-9 shift-tolerant structure (0.35), fine-stroke & BF alignment (0.30),
    and perceptual edge sharpness (0.35), gated by smooth anti-blur (`mid_gray <= 0.018`)
    and per-author ink-ratio (`[0.85, 1.15]`) guardrails.
    """
    authors = list(by_author.values())
    if not authors:
        return {"G_score": 0.0, "S_struct": 0.0, "S_stroke": 0.0, "S_percept": 0.0, "p_gray": 1.0, "p_ink": 1.0}

    def m9(key, default=0.0):
        vals = [a[key] for a in authors if a.get(key) is not None]
        return float(np.mean(vals)) if vals else default

    m9_bbox = m9("iou_bbox_aligned")
    m9_tolf1 = m9("tolF1@4")
    m9_sk8 = m9("skRecall_w0-8")
    m9_sk4 = 1.0 - m9("sk_missing4")
    bf_vals = [a["bf_match_rate"] for a in authors if a.get("bf_match_rate") is not None]
    m9_bf = float(np.mean(bf_vals)) if bf_vals else None

    m9_bf2s = m9("bF@2_shift16")
    m9_ssim = m9("SSIM")
    vgg_vals = [a["vgg_sim"] for a in authors if a.get("vgg_sim") is not None]
    m9_vgg = float(np.mean(vgg_vals)) if vgg_vals else None

    s_struct = 0.50 * m9_bbox + 0.50 * m9_tolf1
    if m9_bf is not None:
        s_stroke = 0.35 * m9_sk8 + 0.35 * m9_sk4 + 0.30 * m9_bf
    else:
        s_stroke = 0.50 * m9_sk8 + 0.50 * m9_sk4
    if m9_vgg is not None:
        s_percept = 0.40 * m9_bf2s + 0.30 * m9_ssim + 0.30 * m9_vgg
    else:
        s_percept = 0.55 * m9_bf2s + 0.45 * m9_ssim

    mid_gray = float(overall.get("mid_gray") or 0.0)
    p_gray = float(math.exp(-50.0 * max(0.0, mid_gray - 0.018)))
    ink_excess = [max(0.0, abs(float(a["inkR"]) - 1.0) - 0.15) for a in authors if a.get("inkR") is not None]
    p_ink = float(math.exp(-4.0 * float(np.mean(ink_excess)))) if ink_excess else 1.0

    raw_score = 0.35 * s_struct + 0.30 * s_stroke + 0.35 * s_percept
    g_score = float(raw_score * p_gray * p_ink)
    return {
        "G_score": g_score,
        "G_score_raw": float(raw_score),
        "S_struct": float(s_struct),
        "S_stroke": float(s_stroke),
        "S_percept": float(s_percept),
        "p_gray": p_gray,
        "p_ink": p_ink,
    }


def summarize_gen_metrics(rows, *, train_chars=None):
    """Aggregate Route-E metrics across overall, Macro-9, authors, and unseen difficulty strata."""
    groups = {}
    for r in rows:
        groups.setdefault(r["author"], []).append(r)
    by_author = {a: _aggregate_cohort(rs) for a, rs in sorted(groups.items())}
    overall = _aggregate_cohort(rows)

    macro9 = {}
    for k in (
        "iou@0.5", "iou_shift16", "iou_bbox_aligned", "tolR@4", "tolF1@4", "tolR@8",
        "bF@2", "bF@2_shift16", "perim_ratio", "inkR", "mid_gray",
        "skRecall_w0-8", "sk_missing4", "SSIM", "vgg_dist", "vgg_sim", "LPIPS_VGG", "bf_match_rate",
    ):
        vals = [a[k] for a in by_author.values() if a.get(k) is not None]
        macro9[k] = float(np.mean(vals)) if vals else None

    worst_author = min(by_author.items(), key=lambda kv: kv[1]["iou_bbox_aligned"])
    g_parts = compute_g_score(by_author, overall)

    strata = {
        "bf_unseen": _aggregate_cohort([r for r in rows if r.get("has_bf")]),
        "jt_unseen": _aggregate_cohort([r for r in rows if not r.get("has_bf")]),
    }
    if train_chars is not None:
        tset = set(train_chars)
        strata["unseen_global_char"] = _aggregate_cohort(
            [r for r in rows if r.get("character") not in tset]
        )
        strata["cross_author_char"] = _aggregate_cohort(
            [r for r in rows if r.get("character") in tset]
        )

    return {
        "G_score": g_parts["G_score"],
        "g_components": g_parts,
        "overall": overall,
        "macro9": macro9,
        "worst_author": {
            "author": worst_author[0],
            "iou_bbox_aligned": worst_author[1]["iou_bbox_aligned"],
            "iou@0.5": worst_author[1]["iou@0.5"],
            "inkR": worst_author[1]["inkR"],
        },
        "strata": strata,
        "by_author": by_author,
    }
