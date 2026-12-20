"""Run B RGB reconstruction on the stacked canvas and its lower target glyph."""

from contextlib import contextmanager
from typing import NamedTuple

import numpy as np
import torch
from torch.nn import functional as F


from stroke_extraction import BF_WEIGHT

EPS = 1e-8
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)
_LUMA = (0.299, 0.587, 0.114)


class PenLoss(NamedTuple):
    total: torch.Tensor
    pixel: torch.Tensor   # Base reconstruction only.
    style: torch.Tensor
    edge: torch.Tensor
    adv: torch.Tensor
    bf_local: torch.Tensor
    bf_extra: torch.Tensor
    bf_missing: torch.Tensor
    global_extra: torch.Tensor
    global_missing: torch.Tensor
    bf_extra_boost: torch.Tensor
    bf_missing_boost: torch.Tensor


def pixel_error(kind, pred, target, *, beta=0.01):
    if kind == "smoothl1":
        return F.smooth_l1_loss(pred, target, reduction="none", beta=beta)
    if kind == "l1":
        return (pred - target).abs()
    if kind == "l2":
        return (pred - target).square()
    if kind == "l1l2":
        return ((pred - target).abs() + (pred - target).square()) * 0.5
    raise ValueError(f"Unknown pixel loss {kind}")


def linear_gray01(image, *, clamp=False):
    """Map ImageNet-normalized RGB [B,3,H,W] to FP32 grayscale [B,1,H,W] without cutting grad."""
    mean = image.new_tensor(_IMAGENET_MEAN, dtype=torch.float32)[None, :, None, None]
    std = image.new_tensor(_IMAGENET_STD, dtype=torch.float32)[None, :, None, None]
    luma = image.new_tensor(_LUMA, dtype=torch.float32)[None, :, None, None]
    rgb = image.float() * std + mean
    if clamp:
        rgb = rgb.clamp(0.0, 1.0)
    return (rgb * luma).sum(dim=1, keepdim=True)


def uniform_rgb_loss(pred, target, support, *, beta=0.01):
    """Per-sample uniform Smooth L1 reconstruction inside valid masked channels.

    Keeps symmetric foreground/background pixel weight (Bayes median threshold = 0.5)
    so stroke thickness never bloats on larger masks (JT/FULL) while still decoupling
    each sample's denominator across modes.
    """
    with torch.autocast(device_type=pred.device.type, enabled=False):
        pred_f, target_f = pred.float(), target.float()
        sup = support.bool().expand_as(pred_f)
        err = F.smooth_l1_loss(pred_f, target_f, reduction="none", beta=beta)
        all_n = sup.sum(dim=(1, 2, 3))
        return torch.where(all_n > 0, (err * sup).sum(dim=(1, 2, 3)) / (all_n + EPS), pred_f.new_zeros(()))


def _erode3(x):
    return -F.max_pool2d(-x, 3, 1, 1)


def _dilate3(x):
    return F.max_pool2d(x, 3, 1, 1)


@torch.no_grad()
def binary_skeleton(ink, iters=48):
    """Lantuéjoul morphological skeleton of a {0,1} map [B,1,H,W] with a 3x3 square element.

    skel = U_k [E^k(X) - open(E^k(X))]; covers medial points of strokes up to ~2*iters px wide.
    Pure max-pool morphology on the GPU (no gradient, no CPU transfer).
    """
    x = ink.float()
    skel = torch.zeros_like(x)
    for _ in range(int(iters)):
        if not bool(x.any()):
            break
        opened = _dilate3(_erode3(x))
        skel = torch.maximum(skel, (x - opened).clamp_min(0.0))
        x = _erode3(x)
    return skel


def skeleton_recall_loss(
    pred,
    target,
    support,
    *,
    tube_radius=1,
    ink_threshold=0.5,
    min_pixels=16,
    iters=48,
    match_gt_gray=False,
):
    """Per-sample Skeleton Recall loss (Kirchhoff et al., ECCV 2024) on the GT ink skeleton.

    The tubed skeleton of the *full* GT glyph is restricted to the supervised `support`; the
    loss is the mean predicted gray (or `relu(gray - gt_gray)` when `match_gt_gray=True` so
    soft-gray strokes are never crushed to pitch-black) along it. Every unit of stroke length
    counts equally regardless of stroke width, so thin strokes are no longer outvoted by thick
    ones. The target is anchored on fixed GT strokes (no teacher threshold cliff).
    support: bool [B,1,H,W]. Returns [B].
    """
    with torch.autocast(device_type=pred.device.type, enabled=False):
        sup = support.bool()
        gt_gray = linear_gray01(target.detach(), clamp=True)
        ink = (gt_gray < ink_threshold).float()
        tube = binary_skeleton(ink, iters=iters)
        if tube_radius > 0:
            k = 2 * int(tube_radius) + 1
            tube = F.max_pool2d(tube, k, 1, int(tube_radius))
        tube = tube * ink * sup.float()
        n = tube.sum(dim=(1, 2, 3))
        gray = linear_gray01(pred, clamp=False)
        deficit = F.relu(gray - gt_gray) if match_gt_gray else gray.clamp_min(0.0)
        value = (deficit * tube).sum(dim=(1, 2, 3)) / (n + EPS)
        return torch.where(n >= float(min_pixels), value, gray.new_zeros(()))


def multiscale_soft_dice_loss(
    pred,
    target,
    support,
    *,
    kernels=(1, 5, 11),
    weights=(0.5, 0.25, 0.25),
    beta=0.01,
    eps=1e-4,
    min_ink_mass=16.0,
):
    """Per-sample translation-invariant multi-scale continuous L1-Dice loss on ink density.

    For binary masks this equals classical Dice loss `1 - 2|P∩G|/(|P|+|G|)`; for continuous
    gray ink and multi-scale pooled maps `smooth_l1(p, g) / (clamp(p, 0, 1) + g)` has its
    strict unique minimum at `p == g` (blocking all-white erasure, stroke bloating, over-
    blackening below gray=0, and hard-threshold gray-ghost evasion). support: bool [B,1,H,W].
    Returns [B].
    """
    if len(kernels) != len(weights) or not kernels:
        raise ValueError("kernels and weights must be non-empty and match in length")
    with torch.autocast(device_type=pred.device.type, enabled=False):
        sup = support.bool()
        gt_ink = (1.0 - linear_gray01(target.detach(), clamp=True)).clamp(0.0, 1.0)
        pred_ink_raw = 1.0 - linear_gray01(pred, clamp=False)
        comp_raw = torch.where(sup, pred_ink_raw, gt_ink)
        comp_pos = torch.where(sup, pred_ink_raw.clamp(0.0, 1.0), gt_ink)
        sup_f = sup.float()
        gt_mass = (gt_ink * sup_f).sum(dim=(1, 2, 3))
        w_norm = float(sum(weights))
        total = pred_ink_raw.new_zeros((pred_ink_raw.shape[0],), dtype=torch.float32)
        h, w = pred_ink_raw.shape[-2], pred_ink_raw.shape[-1]
        for k, sw in zip(kernels, weights):
            k_int = int(k)
            if k_int > 1 and h >= k_int and w >= k_int:
                pad = k_int // 2
                ps_raw = F.avg_pool2d(comp_raw, k_int, 1, pad, count_include_pad=False)
                ps_pos = F.avg_pool2d(comp_pos, k_int, 1, pad, count_include_pad=False)
                gs = F.avg_pool2d(gt_ink, k_int, 1, pad, count_include_pad=False)
                area = F.max_pool2d(sup_f, k_int, 1, pad)
            else:
                ps_raw, ps_pos, gs, area = comp_raw, comp_pos, gt_ink, sup_f
            num = (F.smooth_l1_loss(ps_raw, gs, reduction="none", beta=beta) * area).sum(dim=(1, 2, 3))
            denom = ((ps_pos + gs) * area).sum(dim=(1, 2, 3))
            total = total + (float(sw) / w_norm) * (num / (denom + eps))
        return torch.where(gt_mass >= float(min_ink_mass), total, pred_ink_raw.new_zeros(()))


def terminal_region(ink, *, radius=6, spur_len=8, cc_frac=0.03, cc_min=10, cc_pad=3):
    """Bool [H,W] region around GT stroke terminals and small components (dots) of a bool ink map.

    Terminals are skeleton endpoints; endpoints on branches shorter than `spur_len` that hang off
    a junction are rubbing-edge spurs and are dropped.
    """
    from scipy import ndimage as ndi
    from skimage.morphology import skeletonize

    if not ink.any():
        return np.zeros_like(ink)
    sk = skeletonize(ink)
    nb = ndi.convolve(sk.astype(np.uint8), np.ones((3, 3), np.uint8), mode="constant") - 1
    end, junc = sk & (nb == 1), sk & (nb >= 3)
    if junc.any() and end.any():
        lab, _ = ndi.label(sk & ~ndi.binary_dilation(junc, np.ones((3, 3), bool)), np.ones((3, 3), int))
        size = np.bincount(lab.ravel())
        size[0] = 0
        end &= size[lab] >= spur_len
    region = ndi.distance_transform_edt(~end) <= radius if end.any() else np.zeros_like(ink)
    lab, n = ndi.label(ink)
    if n > 1:
        area = np.bincount(lab.ravel())
        small = (area >= cc_min) & (area < cc_frac * ink.sum())
        small[0] = False
        if small.any():
            region |= ndi.distance_transform_edt(~small[lab]) <= cc_pad
    return region


def terminal_detail_loss(pred, target, support, *, radius=6, missing_k=2.0, beta=0.01, min_pixels=32):
    """Per-sample Smooth L1 on gray restricted to GT stroke terminals and small components.

    Calligraphic tails (燕尾/撇锋) and dots are a few hundred pixels, so the uniform RGB term
    barely sees them; this term is normalized over that region only. GT-ink pixels weigh
    `missing_k` (truncated tails and dropped dots are the observed failure). support: bool
    [B,1,H,W] lower glyph. Returns [B].
    """
    with torch.autocast(device_type=pred.device.type, enabled=False):
        gt_gray = linear_gray01(target.detach(), clamp=True)
        ink = (gt_gray < 0.5).cpu().numpy()[:, 0]
        region = torch.from_numpy(np.stack([terminal_region(m, radius=radius) for m in ink]))
        region = region.to(pred.device)[:, None] & support.bool()
        gray = linear_gray01(pred, clamp=False)
        err = F.smooth_l1_loss(gray, gt_gray, reduction="none", beta=beta)
        w = torch.where(gt_gray < 0.5, float(missing_k), 1.0) * region
        n = region.sum(dim=(1, 2, 3)).float()
        value = (err * w).sum(dim=(1, 2, 3)) / (n + EPS)
        return torch.where(n >= float(min_pixels), value, gray.new_zeros(()))


def ink_spread_loss(pred, target, support, *, light=0.8, min_mass=50.0):
    """Per-sample placement-free size/slant loss on ink second moments of the lower glyph.

    Pixel losses under unpredictable placement favour shrunken glyphs and truncated tails; this
    compares centred spreads |sigma_x^p/sigma_x^g - 1| + |sigma_y^p/sigma_y^g - 1| and the x-y
    correlation (slant). Ink mass = clamp((light - gray)/light, 0, 1) so near-white background
    does not count. composite = pred in `support`, GT outside. Returns [B].
    """
    with torch.autocast(device_type=pred.device.type, enabled=False):
        g = linear_gray01(target.detach(), clamp=True)
        p = torch.where(support.bool(), linear_gray01(pred, clamp=False), g)
        h, w = g.shape[-2:]
        ys = torch.arange(h, device=g.device, dtype=torch.float32)[:, None] / h
        xs = torch.arange(w, device=g.device, dtype=torch.float32)[None, :] / w

        def moments(gray):
            m = ((light - gray) / light).clamp(0.0, 1.0)[:, 0]
            mass = m.sum(dim=(1, 2))
            mx = (m * xs).sum(dim=(1, 2)) / (mass + EPS)
            my = (m * ys).sum(dim=(1, 2)) / (mass + EPS)
            dx, dy = xs - mx[:, None, None], ys - my[:, None, None]
            vx = (m * dx * dx).sum(dim=(1, 2)) / (mass + EPS)
            vy = (m * dy * dy).sum(dim=(1, 2)) / (mass + EPS)
            cxy = (m * dx * dy).sum(dim=(1, 2)) / (mass + EPS)
            return mass, vx.clamp_min(1e-8).sqrt(), vy.clamp_min(1e-8).sqrt(), cxy

        mg, sxg, syg, cg = moments(g)
        _, sxp, syp, cp = moments(p)
        slant = (cp / (sxp * syp) - cg / (sxg * syg)).abs()
        value = (sxp / sxg - 1).abs() + (syp / syg - 1).abs() + slant
        return torch.where(mg >= float(min_mass), value, g.new_zeros(()))


def vgg_content_per_sample(model, pred, target, support, *, layers=4):
    """Per-sample native-resolution VGG19 feature L1 (perceptual content) on a composite.

    composite = pred inside `support`, GT outside, so gradients stay inside the masked area while
    features see true context. Uses the first `layers` VGG slices (conv1_2..conv4_2) with the
    model's existing content weights. pred/target: [B,3,H,W] ImageNet-normalized. Returns [B].
    """
    vgg_mod = model.vgg_loss
    with torch.autocast(device_type=pred.device.type, enabled=False):
        sup = support.bool().expand_as(pred)
        comp = torch.where(sup, pred.float(), target.float().detach())
        with torch.no_grad():
            fy = vgg_mod.vgg(target.float())
        fx = vgg_mod.vgg(comp)
        total = pred.new_zeros((pred.shape[0],), dtype=torch.float32)
        for w, a, b in list(zip(vgg_mod.weights, fx, fy))[: int(layers)]:
            total = total + float(w) * (a - b).abs().mean(dim=(1, 2, 3))
        return total


def blur_pyramid_loss(pred, target, support, *, kernels=(7, 15, 31), beta=0.01):
    """Per-sample displacement-tolerant gray L1 between box-blurred composite and GT.

    composite = pred gray inside `support`, GT gray outside. Blurring with stride-1 overlapping
    box kernels (no grid) turns a stroke drawn a few pixels off into a small, smooth error with a
    gradient pointing toward the right place, instead of the double miss+extra pixel penalty.
    Normalized over the support dilated by each kernel. support: bool [B,1,H,W]. Returns [B].
    """
    with torch.autocast(device_type=pred.device.type, enabled=False):
        sup = support.bool()
        pg = linear_gray01(pred, clamp=False)
        gg = linear_gray01(target.detach(), clamp=True)
        comp = torch.where(sup, pg, gg)
        total = pg.new_zeros((pg.shape[0],), dtype=torch.float32)
        for k in kernels:
            k = int(k)
            pad = k // 2
            bp = F.avg_pool2d(comp, k, 1, pad, count_include_pad=False)
            bg = F.avg_pool2d(gg, k, 1, pad, count_include_pad=False)
            area = F.max_pool2d(sup.float(), k, 1, pad)
            err = F.smooth_l1_loss(bp, bg, reduction="none", beta=beta) * area
            total = total + err.sum(dim=(1, 2, 3)) / (area.sum(dim=(1, 2, 3)) + EPS)
        return total / float(len(kernels))


def smooth_multiscale_edge_loss(
    pred,
    target,
    support,
    *,
    beta=0.02,
    scales=(1, 3, 5),
    scale_weights=(0.35, 0.35, 0.30),
):
    """Translation-invariant (stride=1) multi-scale adjacent-difference edge loss.

    Uses adjacent finite differences (I[..., 1:] - I[..., :-1]) at stride=1 smoothed scales
    (1x1, 3x3, 5x5) with NO global mean/RMS conservation term:
    - Eliminates the 1-3px edge sawtooth caused by mean/RMS sharpness conservation.
    - Eliminates the 2px checkerboard nullspace of Sobel [-1, 0, 1] and 2px/4px stride grids.
    - Tolerates subtle calligraphic stroke shifts via 3x3 and 5x5 overlapping smoothing.
    support: bool [B, 1, H, W]. Returns per-sample edge loss [B].
    """
    if len(scales) != len(scale_weights) or not scales:
        raise ValueError("scales and scale_weights must be non-empty and match in length")
    with torch.autocast(device_type=pred.device.type, enabled=False):
        pred_gray = linear_gray01(pred, clamp=False)
        gt_gray = linear_gray01(target.detach(), clamp=True)
        sup = support.bool()
        comp_gray = torch.where(sup, pred_gray, gt_gray)

        all_n = sup.sum(dim=(1, 2, 3))
        sup_x = (sup[:, :, :, 1:] | sup[:, :, :, :-1]).float()
        sup_y = (sup[:, :, 1:, :] | sup[:, :, :-1, :]).float()
        nx = sup_x.sum(dim=(1, 2, 3)) + EPS
        ny = sup_y.sum(dim=(1, 2, 3)) + EPS

        w_norm = float(sum(scale_weights))
        total = pred_gray.new_zeros((pred_gray.shape[0],), dtype=torch.float32)
        h, w = pred_gray.shape[-2], pred_gray.shape[-1]
        for k, sw in zip(scales, scale_weights):
            k_int = int(k)
            if k_int > 1 and h >= k_int and w >= k_int:
                pad = k_int // 2
                p_s = F.avg_pool2d(comp_gray, k_int, stride=1, padding=pad)
                g_s = F.avg_pool2d(gt_gray, k_int, stride=1, padding=pad)
            else:
                p_s, g_s = comp_gray, gt_gray
            dx_p = p_s[:, :, :, 1:] - p_s[:, :, :, :-1]
            dx_g = g_s[:, :, :, 1:] - g_s[:, :, :, :-1]
            dy_p = p_s[:, :, 1:, :] - p_s[:, :, :-1, :]
            dy_g = g_s[:, :, 1:, :] - g_s[:, :, :-1, :]
            lx = (F.smooth_l1_loss(dx_p, dx_g, reduction="none", beta=beta) * sup_x).sum(
                dim=(1, 2, 3)
            ) / nx
            ly = (F.smooth_l1_loss(dy_p, dy_g, reduction="none", beta=beta) * sup_y).sum(
                dim=(1, 2, 3)
            ) / ny
            total = total + (float(sw) / w_norm) * 0.5 * (lx + ly)
        return torch.where(all_n > 0, total, pred_gray.new_zeros(()))


def sharp_edge_loss(
    pred,
    target,
    support,
    *,
    beta=0.02,
    pool_size=4,
    charbonnier_eps=1e-3,
):
    """Shift-tolerant multi-scale Sobel edge alignment + sharpness conservation.

    Combines 4x4 pooled directional+magnitude Sobel Smooth L1 (tolerating +-3px
    calligraphic placement shift without double-penalizing crisp shifted strokes)
    with mean & RMS Sobel magnitude conservation (explicitly penalizing gray blur).
    support: bool [B, 1, H, W]. Returns per-sample edge loss [B].
    """
    with torch.autocast(device_type=pred.device.type, enabled=False):
        pred_gray = linear_gray01(pred, clamp=False)
        gt_gray = linear_gray01(target.detach(), clamp=True)
        sup = support.bool()
        comp_gray = torch.where(sup, pred_gray, gt_gray)

        kx = pred_gray.new_tensor(
            [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]
        ).view(1, 1, 3, 3) / 8.0
        ky = kx.transpose(-2, -1).contiguous()

        comp_pad = F.pad(comp_gray, (1, 1, 1, 1), mode="replicate")
        gt_pad = F.pad(gt_gray, (1, 1, 1, 1), mode="replicate")
        gx_p = F.conv2d(comp_pad, kx)
        gy_p = F.conv2d(comp_pad, ky)
        gx_g = F.conv2d(gt_pad, kx)
        gy_g = F.conv2d(gt_pad, ky)

        eps2 = charbonnier_eps * charbonnier_eps
        mag_p = torch.sqrt(gx_p.square() + gy_p.square() + eps2)
        mag_g = torch.sqrt(gx_g.square() + gy_g.square() + eps2)

        sup_f = sup.float()
        all_n = sup_f.sum(dim=(1, 2, 3))
        area = all_n + EPS

        # 1) Multi-scale pooled directional + magnitude alignment (shift-tolerant).
        k = int(pool_size)
        if k > 1 and pred_gray.shape[-2] >= k and pred_gray.shape[-1] >= k:
            p_gxp = F.avg_pool2d(gx_p * sup_f, k, stride=k)
            p_gyp = F.avg_pool2d(gy_p * sup_f, k, stride=k)
            p_mp = F.avg_pool2d(mag_p * sup_f, k, stride=k)
            p_gxg = F.avg_pool2d(gx_g * sup_f, k, stride=k)
            p_gyg = F.avg_pool2d(gy_g * sup_f, k, stride=k)
            p_mg = F.avg_pool2d(mag_g * sup_f, k, stride=k)
            p_sup = (F.avg_pool2d(sup_f, k, stride=k) > 0.1).float()
        else:
            p_gxp, p_gyp, p_mp = gx_p, gy_p, mag_p
            p_gxg, p_gyg, p_mg = gx_g, gy_g, mag_g
            p_sup = sup_f
        p_n = p_sup.sum(dim=(1, 2, 3)) + EPS
        ms_err = (
            0.25 * F.smooth_l1_loss(p_gxp, p_gxg, reduction="none", beta=beta)
            + 0.25 * F.smooth_l1_loss(p_gyp, p_gyg, reduction="none", beta=beta)
            + 0.50 * F.smooth_l1_loss(p_mp, p_mg, reduction="none", beta=beta)
        )
        ms_loss = (ms_err * p_sup).sum(dim=(1, 2, 3)) / p_n

        # 2) Edge sharpness conservation (mean & RMS magnitude): blurring strokes reduces mag_p -> penalized.
        mean_p = (mag_p * sup_f).sum(dim=(1, 2, 3)) / area
        mean_g = (mag_g * sup_f).sum(dim=(1, 2, 3)) / area
        rms_p = torch.sqrt(((mag_p.square() * sup_f).sum(dim=(1, 2, 3)) / area) + eps2)
        rms_g = torch.sqrt(((mag_g.square() * sup_f).sum(dim=(1, 2, 3)) / area) + eps2)
        sharp_loss = (
            F.smooth_l1_loss(mean_p, mean_g, reduction="none", beta=0.01)
            + F.smooth_l1_loss(rms_p, rms_g, reduction="none", beta=0.01)
        )
        return torch.where(all_n > 0, ms_loss + sharp_loss, pred_gray.new_zeros(()))


def fg_bg_rgb_loss(pred, target, support, *, beta=0.05, fg_weight=0.5, ink_threshold=0.5):
    """Per-sample foreground/background decoupled Smooth L1 reconstruction.

    support: bool [B, C, H, W] (or [B, 1, H, W] broadcastable to pred).
    Returns (loss, fg_mean, bg_mean), each shape [B].
    """
    with torch.autocast(device_type=pred.device.type, enabled=False):
        pred_f, target_f = pred.float(), target.float()
        sup = support.bool().expand_as(pred_f)
        err = F.smooth_l1_loss(pred_f, target_f, reduction="none", beta=beta)
        gt_gray = linear_gray01(target_f.detach(), clamp=True)
        is_fg = (gt_gray < ink_threshold).expand_as(pred_f)
        fg_mask = sup & is_fg
        bg_mask = sup & ~is_fg

        fg_n = fg_mask.sum(dim=(1, 2, 3))
        bg_n = bg_mask.sum(dim=(1, 2, 3))
        all_n = sup.sum(dim=(1, 2, 3))

        fg_mean = (err * fg_mask).sum(dim=(1, 2, 3)) / (fg_n + EPS)
        bg_mean = (err * bg_mask).sum(dim=(1, 2, 3)) / (bg_n + EPS)
        all_mean = (err * sup).sum(dim=(1, 2, 3)) / (all_n + EPS)

        both = (fg_n > 0) & (bg_n > 0)
        decoupled = fg_weight * fg_mean + (1.0 - fg_weight) * bg_mean
        loss = torch.where(all_n > 0, torch.where(both, decoupled, all_mean), pred_f.new_zeros(()))
        return loss, fg_mean, bg_mean


def effective_edge_loss(
    pred,
    target,
    support,
    *,
    beta=0.02,
    edge_band_weight=0.7,
    edge_threshold=0.05,
    charbonnier_eps=1e-3,
):
    """Non-saturated [0,1] directional+magnitude Sobel edge loss with dilated-band decoupling.

    support: bool [B, 1, H, W]. Returns per-sample edge loss [B].
    """
    with torch.autocast(device_type=pred.device.type, enabled=False):
        pred_gray = linear_gray01(pred, clamp=False)
        gt_gray = linear_gray01(target.detach(), clamp=True)
        sup = support.bool()
        comp_gray = torch.where(sup, pred_gray, gt_gray)

        kx = pred_gray.new_tensor(
            [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]
        ).view(1, 1, 3, 3) / 8.0
        ky = kx.transpose(-2, -1).contiguous()

        comp_pad = F.pad(comp_gray, (1, 1, 1, 1), mode="replicate")
        gt_pad = F.pad(gt_gray, (1, 1, 1, 1), mode="replicate")
        gx_p = F.conv2d(comp_pad, kx)
        gy_p = F.conv2d(comp_pad, ky)
        gx_g = F.conv2d(gt_pad, kx)
        gy_g = F.conv2d(gt_pad, ky)

        eps2 = charbonnier_eps * charbonnier_eps
        mag_p = torch.sqrt(gx_p.square() + gy_p.square() + eps2)
        mag_g = torch.sqrt(gx_g.square() + gy_g.square() + eps2)

        dir_err = 0.5 * (
            F.smooth_l1_loss(gx_p, gx_g, reduction="none", beta=beta)
            + F.smooth_l1_loss(gy_p, gy_g, reduction="none", beta=beta)
        )
        mag_err = F.smooth_l1_loss(mag_p, mag_g, reduction="none", beta=beta)
        err = 0.5 * dir_err + 0.5 * mag_err

        raw_edge = (mag_g > edge_threshold).float()
        dilated = F.max_pool2d(raw_edge, kernel_size=3, stride=1, padding=1) > 0.5
        edge_band = sup & dilated
        flat_band = sup & ~dilated

        edge_n = edge_band.sum(dim=(1, 2, 3))
        flat_n = flat_band.sum(dim=(1, 2, 3))
        all_n = sup.sum(dim=(1, 2, 3))

        edge_mean = (err * edge_band).sum(dim=(1, 2, 3)) / (edge_n + EPS)
        flat_mean = (err * flat_band).sum(dim=(1, 2, 3)) / (flat_n + EPS)
        all_mean = (err * sup).sum(dim=(1, 2, 3)) / (all_n + EPS)

        both = (edge_n > 0) & (flat_n > 0)
        decoupled = edge_band_weight * edge_mean + (1.0 - edge_band_weight) * flat_mean
        return torch.where(all_n > 0, torch.where(both, decoupled, all_mean), pred_gray.new_zeros(()))


def local_bf_loss(
    pred_lower,
    target_lower,
    valid_lower,
    bf,
    has_bf,
    *,
    bf_extra_domain=None,
    bf_missing_domain=None,
    defect_k=1.5,
    extra_defect_k=None,
    missing_defect_k=None,
    overlap_policy="independent",
    beta=0.01,
    min_support_pixels=64,
    norm_mode="full",
):
    """Per-sample pure Local BF loss with bounded full-area (default) or union denominator.

    Supports asymmetric defect weighting (extra_defect_k vs missing_defect_k): keeping
    extra_defect_k gentle (~1.0) avoids the teacher gray=0.50 gray-block cliff, while
    boosting missing_defect_k (~4.0) recovers thin/missing GT strokes without bloating
    white background. Returns (per_sample_loss [B], active_mask [B]).
    """
    with torch.autocast(device_type=pred_lower.device.type, enabled=False):
        pg, gt = pred_lower.float(), target_lower.float()
        valid_rgb = valid_lower.bool().expand_as(pg)
        full = valid_rgb.all(dim=1, keepdim=True)
        if bf.shape != full.shape or has_bf.shape != (pg.shape[0],):
            raise ValueError("BF support or label shape differs from the lower glyph batch")
        union = full & bf.bool().to(pg.device) & has_bf.to(pg.device).bool()[:, None, None, None]
        active = union.sum(dim=(1, 2, 3)) >= int(min_support_pixels)
        union = union & active[:, None, None, None]

        rgb_error = F.smooth_l1_loss(pg, gt, reduction="none", beta=beta)
        base_mask = valid_rgb & union
        weight = base_mask.to(pg.dtype)
        ek = float(defect_k if extra_defect_k is None else extra_defect_k)
        mk = float(defect_k if missing_defect_k is None else missing_defect_k)
        if ek != 1.0 or mk != 1.0:
            if (
                bf_extra_domain is None
                or bf_missing_domain is None
                or bf_extra_domain.shape != union.shape
                or bf_missing_domain.shape != union.shape
            ):
                raise ValueError("regional BF weighting requires extra and missing masks")
            extra_domain = bf_extra_domain.detach().to(pg.device).bool() & union
            missing_domain = bf_missing_domain.detach().to(pg.device).bool() & union
            if overlap_policy == "extra":
                missing_domain = missing_domain & ~extra_domain
            elif overlap_policy == "missing":
                extra_domain = extra_domain & ~missing_domain
            elif overlap_policy != "independent":
                raise ValueError(f"Unknown BF overlap policy: {overlap_policy}")
            extra_ink = pg < gt
            if ek != 1.0:
                weight = torch.where(extra_ink & extra_domain & base_mask, weight.new_tensor(ek), weight)
            if mk != 1.0:
                weight = torch.where((~extra_ink) & missing_domain & base_mask, weight.new_tensor(mk), weight)

        w_sum = weight.sum(dim=(1, 2, 3))
        if norm_mode == "full":
            denom = valid_rgb.to(pg.dtype).sum(dim=(1, 2, 3))
        elif norm_mode == "union":
            denom = w_sum
        else:
            raise ValueError(f"Unknown Local BF norm_mode: {norm_mode}")
        loss = torch.where(
            (w_sum > 0) & (denom > 0),
            (rgb_error * weight).sum(dim=(1, 2, 3)) / (denom + EPS),
            pg.new_zeros(()),
        )
        return loss, (w_sum > 0)


STYLE_GEOMS = ("canvas_224", "canvas_448x224", "split_224", "lower_224", "lower_448")


def vgg_style_per_sample(model, pred, target, *, geom=None):
    """Per-sample 5-layer Gram L1 style loss with configurable input geometry.

    Supported geometries (`geom`, default `getattr(model, "style_geom", "canvas_224")`):
      - `canvas_224` (V0): original YingXu124 full-canvas 896x448 -> 224x224 Gram L1.
      - `canvas_448x224` (V1): full canvas 896x448 -> 448x224 (224x224 per glyph).
      - `split_224` (V2): split top/bottom rows, resize each to 224x224, average 0.5*(s_top+s_bot).
      - `lower_224` (V2-L): lower row only 448x448 -> 224x224.
      - `lower_448` (V3): lower row only at native 448x448 resolution.
    """
    eff_geom = getattr(model, "style_geom", "canvas_224") if geom is None else geom
    if eff_geom not in STYLE_GEOMS:
        raise ValueError(f"Unknown style_geom: {eff_geom!r}; expected one of {STYLE_GEOMS}")
    with torch.autocast(device_type=pred.device.type, enabled=False):
        if eff_geom == "canvas_224":
            p224 = F.interpolate(
                pred.float(), size=(224, 224), mode="bilinear", align_corners=False, antialias=True
            )
            t224 = F.interpolate(
                target.float(), size=(224, 224), mode="bilinear", align_corners=False, antialias=True
            )
            return model.vgg_loss(p224, t224, per_sample=True)
        if eff_geom == "canvas_448x224":
            p_in = F.interpolate(
                pred.float(), size=(448, 224), mode="bilinear", align_corners=False, antialias=True
            )
            t_in = F.interpolate(
                target.float(), size=(448, 224), mode="bilinear", align_corners=False, antialias=True
            )
            return model.vgg_loss(p_in, t_in, per_sample=True)
        half = pred.shape[2] // 2
        if eff_geom == "split_224":
            p_top = F.interpolate(
                pred[:, :, :half].float(),
                size=(224, 224),
                mode="bilinear",
                align_corners=False,
                antialias=True,
            )
            t_top = F.interpolate(
                target[:, :, :half].float(),
                size=(224, 224),
                mode="bilinear",
                align_corners=False,
                antialias=True,
            )
            p_bot = F.interpolate(
                pred[:, :, half:].float(),
                size=(224, 224),
                mode="bilinear",
                align_corners=False,
                antialias=True,
            )
            t_bot = F.interpolate(
                target[:, :, half:].float(),
                size=(224, 224),
                mode="bilinear",
                align_corners=False,
                antialias=True,
            )
            s_top = model.vgg_loss(p_top, t_top, per_sample=True)
            s_bot = model.vgg_loss(p_bot, t_bot, per_sample=True)
            return 0.5 * (s_top + s_bot)
        if eff_geom == "lower_224":
            p_bot = F.interpolate(
                pred[:, :, half:].float(),
                size=(224, 224),
                mode="bilinear",
                align_corners=False,
                antialias=True,
            )
            t_bot = F.interpolate(
                target[:, :, half:].float(),
                size=(224, 224),
                mode="bilinear",
                align_corners=False,
                antialias=True,
            )
            return model.vgg_loss(p_bot, t_bot, per_sample=True)
        return model.vgg_loss(
            pred[:, :, half:].float(), target[:, :, half:].float(), per_sample=True
        )


def pixel_domain(mask, target, patch_size):
    b, _, h, w = target.shape
    if mask.numel() == b * h * w:
        return mask.reshape(b, 1, h, w).bool()
    patches = mask.reshape(b, 1, h // patch_size, w // patch_size)
    return patches.repeat_interleave(patch_size, 2).repeat_interleave(patch_size, 3).bool()


def masked_mean(error, mask):
    """One mean per glyph. A zero-area glyph contributes zero to the batch mean."""
    return (error * mask).sum((1, 2, 3)) / (mask.sum((1, 2, 3)) + EPS)


def _terms(model, pred, target, pixel, edge, local, epoch, bf_weight,
           bf_extra=None, bf_missing=None, global_extra=None, global_missing=None,
           bf_extra_boost=None, bf_missing_boost=None):
    def vgg_input(canvas):
        return F.interpolate(canvas, size=(224, 224), mode="bilinear",
                             align_corners=False, antialias=True)

    style = model.vgg_loss(vgg_input(pred), vgg_input(target))
    _, edge_weight = model.get_dynamic_loss_weights(epoch)
    total = (pixel + getattr(model, "style_weight", 1.0) * style
             + edge_weight * edge + bf_weight * local)
    zero = pred.new_zeros(())
    return PenLoss(total, pixel, style, edge, zero, local,
                   zero if bf_extra is None else bf_extra,
                   zero if bf_missing is None else bf_missing,
                   zero if global_extra is None else global_extra,
                   zero if global_missing is None else global_missing,
                   zero if bf_extra_boost is None else bf_extra_boost,
                   zero if bf_missing_boost is None else bf_missing_boost)


def region_pen_loss(model, pred, target, support, valid, epoch, *, rgb_sums=None):
    """Forward 1 keeps the original masked pixel and contextual Edge terms."""
    with torch.autocast(device_type=pred.device.type, enabled=False):
        pred, target = pred.float(), target.float()
        error = pixel_error(model.loss_func, pred, target)
        if rgb_sums is not None:
            # v7 pools the raw error and unweighted count across all modes on this rank.
            rgb_valid = (support.bool() & valid.bool()).expand_as(error)
            numerator, channels = (error * rgb_valid).sum(), rgb_valid.sum()
            rgb_sums.append((numerator, channels))
        support = support.bool() & valid.bool().all(1, keepdim=True)
        composite = torch.where(support, pred, target)
        if rgb_sums is None:
            pixel = masked_mean(error.mean(1, True), support).mean()
        else:
            pixel = numerator / (channels + 1e-2)
        edge = masked_mean((model.improved_edge_detection(composite)
                            - model.improved_edge_detection(target)).abs(), support).mean()
        return _terms(model, pred, target, pixel, edge, pred.new_zeros(()), epoch, 0.0)


def full_glyph_loss(model, pred, target, valid, bf, has_bf, epoch, bf_weight=BF_WEIGHT,
                    *, bf_extra_domain=None, bf_missing_domain=None, rgb_sums=None):
    """Weight the F2 global RGB error by valid area and average BF errors per glyph."""
    with torch.autocast(device_type=pred.device.type, enabled=False):
        pred, target = pred.float(), target.float()
        lower = pred.shape[2] // 2
        pg, gt = pred[:, :, lower:], target[:, :, lower:]
        valid_rgb = valid[:, :, lower:].expand_as(pg)
        if rgb_sums is not None:
            valid_rgb = valid_rgb.bool()  # count active channels, independent of their error weights
        valid_rgb = valid_rgb.to(pg.dtype)
        full = valid_rgb.bool().all(1, keepdim=True)
        if bf.shape != full.shape or has_bf.shape != (pred.shape[0],):
            raise ValueError("BF support or label shape differs from the lower glyph batch")
        union = full & bf.bool() & has_bf.to(pred.device).bool()[:, None, None, None]
        rgb_error = pixel_error("smoothl1", pg, gt)
        # Normalization has positive channel scales, so the sign also holds in RGB.
        # Both directions use the SAME original union area, including zero errors.
        extra_ink = pg < gt
        extra_error = torch.where(extra_ink, rgb_error, 0.0)
        missing_error = torch.where(extra_ink, 0.0, rgb_error)
        global_k = getattr(model, "f2_extra_ink_weight", 1.0)
        global_error = (rgb_error if global_k == 1.0 else
                        torch.where(extra_ink, global_k * rgb_error, rgb_error))
        global_numerator = (global_error * valid_rgb).sum()
        valid_channels = valid_rgb.sum()
        if rgb_sums is not None:
            rgb_sums.append((global_numerator, valid_channels))
        global_denominator = valid_channels + 1e-2
        pixel = global_numerator / global_denominator
        global_extra = (extra_error * valid_rgb).sum() / global_denominator
        global_missing = (missing_error * valid_rgb).sum() / global_denominator
        bf_extra = masked_mean(extra_error.mean(1, keepdim=True), union).mean()
        bf_missing = masked_mean(missing_error.mean(1, keepdim=True), union).mean()
        k = getattr(model, "bf_extra_ink_weight", 1.0)
        # Keep the original reduction order exactly when k=1.
        local_error = torch.where(extra_ink, k * rgb_error, rgb_error)
        defect_k = getattr(model, "bf_defect_ink_weight", 1.0)
        bf_extra_boost = bf_missing_boost = pred.new_zeros(())
        if defect_k != 1.0:
            if k != 1.0:
                raise ValueError("regional BF weighting requires uniform bf_extra_ink_weight=1")
            if (bf_extra_domain is None or bf_missing_domain is None
                    or bf_extra_domain.shape != union.shape
                    or bf_missing_domain.shape != union.shape):
                raise ValueError("regional BF weighting requires extra and missing masks")
            extra_domain = bf_extra_domain.detach().to(pred.device).bool() & union
            missing_domain = bf_missing_domain.detach().to(pred.device).bool() & union
            policy = getattr(model, "bf_overlap_policy", "independent")
            if policy == "extra":
                missing_domain = missing_domain & ~extra_domain
            elif policy == "missing":
                extra_domain = extra_domain & ~missing_domain
            elif policy != "independent":
                raise ValueError(f"Unknown BF overlap policy: {policy}")
            # Count each RGB error once, retaining the original union denominator.
            boost_extra = extra_ink & extra_domain
            boost_missing = ~extra_ink & missing_domain
            local_error = torch.where(boost_extra | boost_missing, defect_k * rgb_error, rgb_error)
            bf_extra_boost = (defect_k - 1.0) * masked_mean(
                extra_error.mean(1, keepdim=True) * extra_domain, union).mean()
            bf_missing_boost = (defect_k - 1.0) * masked_mean(
                missing_error.mean(1, keepdim=True) * missing_domain, union).mean()
        local = masked_mean(local_error.mean(1, keepdim=True), union).mean()
        edge = masked_mean((model.improved_edge_detection(torch.where(full, pg, gt))
                            - model.improved_edge_detection(gt)).abs(), full).mean()
        return _terms(model, pred, target, pixel, edge, local, epoch, bf_weight,
                      bf_extra, bf_missing, global_extra, global_missing,
                      bf_extra_boost, bf_missing_boost)


@contextmanager
def observe_rgb_inputs(layer, enabled):
    """Capture the inputs of the existing 1x1 RGB projection once per epoch."""
    features = []
    handle = None
    if enabled:
        handle = layer.register_forward_pre_hook(
            lambda module, inputs: features.append(inputs[0].detach())
        )
    try:
        yield features
    finally:
        if handle is not None:
            handle.remove()


def rgb_gradient_diagnostics(pen, second, predictions, features):
    """Read gradients at the outputs, before DDP wraps the returned loss.

    Contract them with the recorded input features to get both contributions
    to the same 1x1 convolution weights, without visiting any parameter hooks.
    """
    gradients = torch.autograd.grad((pen, second), predictions, retain_graph=True)
    with torch.no_grad(), torch.autocast(device_type=pen.device.type, enabled=False):
        a, b = [torch.einsum("bohw,bihw->oi", grad.float(), feature.float()).flatten()
                for grad, feature in zip(gradients, features)]
        return {"rgb_grad_F1": a.norm(), "rgb_grad_F2": b.norm(),
                "rgb_grad_cosine": F.cosine_similarity(a, b, dim=0)}
