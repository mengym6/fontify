"""Original Fontify pen terms, reduced on an explicit pixel support."""

import torch
from torch.nn import functional as F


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
    return (
        patches.repeat_interleave(patch_size, 2).repeat_interleave(patch_size, 3).bool()
    )


def region_pen_loss(model, pred, target, support, valid, epoch):
    support = support.bool() & valid.bool().all(1, keepdim=True)
    # True surrounding image is context for Sobel/VGG. Outside pixels have zero
    # generator gradient, and the mask boundary introduces no black fill edge.
    with torch.autocast(device_type=pred.device.type, enabled=False):
        pred, target = pred.float(), target.float()
        composite = torch.where(support, pred, target)
        weight = support.float()
        area = weight.sum((1, 2, 3)).clamp_min(1)
        error = pixel_error(model.loss_func, composite, target).mean(1, keepdim=True)
        pixel = ((error * weight).sum((1, 2, 3)) / area).mean()
        edge_error = (
            model.improved_edge_detection(composite)
            - model.improved_edge_detection(target)
        ).abs()
        edge = ((edge_error * weight).sum((1, 2, 3)) / area).mean()
        size = (224, 224)

        def vgg_input(img):
            return F.interpolate(
                img, size=size, mode="bilinear", align_corners=False, antialias=True
            )

        style = model.vgg_loss(
            vgg_input(composite), vgg_input(target), region_mask=weight
        )
        _, edge_weight = model.get_dynamic_loss_weights(epoch)
        total = pixel + getattr(model, "style_weight", 1.0) * style + edge_weight * edge
    return total, pixel, style, edge, pred.new_zeros(())
