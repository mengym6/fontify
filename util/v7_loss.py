"""v7 loss routing. Only one call to the RGB generator for a mixed batch."""

import torch

from util.pen_loss import full_glyph_loss, pixel_domain, region_pen_loss


GLOBAL_RGB_EXTRA_WEIGHT = 1.0
BF_WARMUP_EPOCHS = 10
BF_WARMUP_DURATION = 8
BF_WEIGHT_FINAL = 0.5
SMUDGE_GRAY_BAND = (0.50, 0.88)
SMUDGE_GT_BG_MIN = 230.0 / 255.0
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)
_LUMA = (0.299, 0.587, 0.114)


def configure_v7(model, teacher):
    if getattr(model, "dual_view", False):
        raise ValueError("construct the generator with dual_view=False")
    model.runb_v7 = True
    model.loss_func = "smoothl1"
    model.style_weight = 14.73
    model.edge_warmup_epochs, model.loss_warmup_duration, model.edge_weight_final = 10, 8, 0.2
    model.bf_warmup_epochs = BF_WARMUP_EPOCHS
    model.bf_warmup_duration = BF_WARMUP_DURATION
    model.bf_weight_final = BF_WEIGHT_FINAL
    model.bf_smudge_gray_band = SMUDGE_GRAY_BAND
    model.bf_smudge_gt_bg_min = SMUDGE_GT_BG_MIN
    model.fp32_decoder_pred = True
    model.fusion_lambda = 0.5
    model.bf_extra_ink_weight, model.bf_defect_ink_weight = 1.0, 1.5
    model.f2_extra_ink_weight = GLOBAL_RGB_EXTRA_WEIGHT
    model.bf_overlap_policy = "independent"
    model.stroke_regions = teacher
    model.discriminator.requires_grad_(False)
    model.vgg_loss.requires_grad_(False)
    return model


def bf_local_weight(model, epoch):
    """Dynamic Local BF schedule for v7. Defaults to 1.0 when warmup attributes are absent."""
    final = float(getattr(model, "bf_weight_final", 1.0))
    start = int(getattr(model, "bf_warmup_epochs", 0))
    duration = int(getattr(model, "bf_warmup_duration", 0))
    if epoch < start:
        return 0.0
    if duration > 0 and epoch < start + duration:
        return final * (epoch - start) / duration
    return final


@torch.no_grad()
def gray_smudge_mask(
    pred_lower,
    gt_lower,
    *,
    gray_band=SMUDGE_GRAY_BAND,
    gt_bg_min=SMUDGE_GT_BG_MIN,
):
    """Mid-gray smudges on GT white background that fall below the frozen teacher's 0.5 ink gate."""
    low, high = gray_band
    if not (0.0 <= low < high <= 1.0):
        raise ValueError(f"invalid smudge gray band: {gray_band}")
    mean = pred_lower.new_tensor(_IMAGENET_MEAN, dtype=torch.float32)[None, :, None, None]
    std = pred_lower.new_tensor(_IMAGENET_STD, dtype=torch.float32)[None, :, None, None]
    luma = pred_lower.new_tensor(_LUMA, dtype=torch.float32)[None, :, None, None]
    pg01 = (pred_lower.detach().float() * std + mean).clamp(0.0, 1.0)
    gt01 = (gt_lower.detach().float() * std + mean).clamp(0.0, 1.0)
    pred_gray = (pg01 * luma).sum(dim=1, keepdim=True)
    gt_gray = (gt01 * luma).sum(dim=1, keepdim=True)
    return (gt_gray >= gt_bg_min) & (pred_gray >= low) & (pred_gray < high)


def expand_bf_domains(model, pred, target, union, extra):
    """Include gray-smudge blind-spot pixels in both local BF union and extra-ink domains."""
    band = getattr(model, "bf_smudge_gray_band", None)
    if not band:
        return union, extra
    lower = target.shape[2] // 2
    smudge = gray_smudge_mask(
        pred[:, :, lower:],
        target[:, :, lower:],
        gray_band=band,
        gt_bg_min=getattr(model, "bf_smudge_gt_bg_min", SMUDGE_GT_BG_MIN),
    ).to(device=union.device)
    return union | smudge, extra | smudge


def teacher_row(batch, i):
    # These are collated metadata only. Never substitute the upper partner's labels.
    return {
        "has_bf": batch["has_bf"][i : i + 1],
        "stroke_reference": {k: v[i : i + 1] for k, v in batch["stroke_reference"].items()},
    }


def local_batch_objective(model, rgb_sums, groups, epoch):
    """One RGB denominator per physical forward. Other terms retain their per-glyph means.

    Each group is (number of glyphs, PenLoss). Only RGB crosses mode boundaries
    by area. DDP and gradient accumulation operate on the already reduced loss.
    """
    numerators, counts = zip(*rgb_sums)
    rgb = sum(numerators) / (sum(counts) + 0.01)
    n = sum(k for k, _ in groups)

    def glyph_mean(attr, weight=1.0):
        if len(groups) == 1:
            return weight * getattr(groups[0][1], attr)
        return sum(k * (weight * getattr(terms, attr)) for k, terms in groups) / n

    _, edge_weight = model.get_dynamic_loss_weights(epoch)
    bf_weight = bf_local_weight(model, epoch)
    parts = (
        rgb,
        glyph_mean("style", model.style_weight),
        glyph_mean("edge", edge_weight),
        glyph_mean("bf_local", bf_weight),
    )
    return sum(parts), parts


def detached_parts(parts):
    return torch.stack([v.detach() for v in parts]).double()


def mixed_objective(model, pred, target, mask, valid, epoch, batch, *, part_sums=None):
    area = pixel_domain(mask, target, model.patch_size)
    modes = batch["mode"]
    if len(modes) != len(pred):
        raise ValueError("one mode is required for every prediction")
    domains = [None] * len(pred)
    rgb_sums, groups = [], []
    bf_rows = [i for i, mode in enumerate(modes) if mode == "BF"]
    if bf_rows:
        if not batch["has_bf"][bf_rows].all():
            raise ValueError("BF mask requires a BF label")
        pen = region_pen_loss(
            model,
            pred[bf_rows],
            target[bf_rows],
            area[bf_rows],
            valid[bf_rows],
            epoch,
            rgb_sums=rgb_sums,
        )
        groups.append((len(bf_rows), pen))
    bf_weight = bf_local_weight(model, epoch)
    for i, mode in enumerate(modes):
        if mode == "BF":
            continue
        if mode not in ("JT", "FULL"):
            raise ValueError(f"unknown mode {mode}")
        sl = slice(i, i + 1)
        gt, p, m = target[sl], pred[sl], area[sl]
        v = valid[sl]
        if mode == "JT":
            # Both teacher and style see a complete glyph. Gradients outside
            # the actual removed patches (including the reference row) vanish.
            p = torch.where(m, p, gt)
            v = v.bool() & m
        has_bf = batch["has_bf"][sl].to(p.device)
        if has_bf.item():
            with torch.no_grad():
                d = model.stroke_regions(p.detach(), gt.detach(), teacher_row(batch, i))
            union, extra, missing = d.bf, d.bf_extra, d.bf_missing
            union, extra = expand_bf_domains(model, p, gt, union, extra)
            domains[i] = d
        else:
            union = torch.zeros_like(m[:, :, gt.shape[2] // 2 :])
            extra = missing = union
        # The teacher and local BF union remain per glyph. RGB contributes its
        # numerator and channel count to the same forward as the BF rows above.
        terms = full_glyph_loss(
            model,
            p,
            gt,
            v,
            union,
            has_bf,
            epoch,
            bf_weight=bf_weight,
            bf_extra_domain=extra,
            bf_missing_domain=missing,
            rgb_sums=rgb_sums,
        )
        groups.append((1, terms))
    loss, parts = local_batch_objective(model, rgb_sums, groups, epoch)
    if part_sums is not None:
        part_sums.append(detached_parts(parts) * len(pred))
    return loss, domains


def single_forward(model, image, target, mask, valid, epoch, batch):
    mask = mask.flatten(1).bool()
    slots = (target.shape[2] // model.patch_size) * (target.shape[3] // model.patch_size)
    if mask.shape != (len(target), slots):
        raise ValueError("v7 expects the actual patch mask for every sample")
    pred = model.forward_decoder(model.forward_encoder(image, target, mask))
    parts = [] if batch.get("report_loss_parts", False) else None
    loss, domains = mixed_objective(model, pred, target, mask, valid, epoch, batch, part_sums=parts)
    if parts is not None:
        return loss, pred.detach(), domains, torch.stack(parts).sum(0)
    return loss, pred.detach(), domains
