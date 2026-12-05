"""Run B RGB reconstruction on the stacked canvas and its lower target glyph."""

from contextlib import contextmanager
from typing import NamedTuple

import torch
from torch.nn import functional as F


from stroke_extraction import BF_WEIGHT

EPS = 1e-8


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


def pixel_error(kind, pred, target):
    if kind == "smoothl1":
        return F.smooth_l1_loss(pred, target, reduction="none", beta=0.01)
    if kind == "l1":
        return (pred - target).abs()
    if kind == "l2":
        return (pred - target).square()
    if kind == "l1l2":
        return ((pred - target).abs() + (pred - target).square()) * 0.5
    raise ValueError(f"Unknown pixel loss {kind}")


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
