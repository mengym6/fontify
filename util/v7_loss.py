"""v7 loss routing. Only one call to the RGB generator for a mixed batch."""

import torch

from util.pen_loss import full_glyph_loss, pixel_domain, region_pen_loss


GLOBAL_RGB_EXTRA_WEIGHT = 1.0


def configure_v7(model, teacher):
    if getattr(model, "dual_view", False):
        raise ValueError("construct the generator with dual_view=False")
    model.runb_v7 = True
    model.loss_func = "smoothl1"
    model.style_weight = 14.73
    model.edge_warmup_epochs, model.loss_warmup_duration, model.edge_weight_final = 10, 8, 0.2
    model.fusion_lambda = 0.5
    model.bf_extra_ink_weight, model.bf_defect_ink_weight = 1.0, 1.5
    model.f2_extra_ink_weight = GLOBAL_RGB_EXTRA_WEIGHT
    model.bf_overlap_policy = "independent"
    model.stroke_regions = teacher
    model.discriminator.requires_grad_(False)
    model.vgg_loss.requires_grad_(False)
    return model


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
    parts = (
        rgb,
        glyph_mean("style", model.style_weight),
        glyph_mean("edge", edge_weight),
        glyph_mean("bf_local"),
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
            bf_weight=1.0,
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
