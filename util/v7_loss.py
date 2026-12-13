"""v7.7 loss routing: uniform RGB, YingXu124 style, asymmetric full-area Local BF, smooth MS Edge,
plus optional Skeleton Recall and native-resolution VGG content on the JT/FULL lower glyph."""

from types import SimpleNamespace

import torch

from util.pen_loss import (
    blur_pyramid_loss,
    linear_gray01,
    local_bf_loss,
    masked_mean,
    multiscale_soft_dice_loss,
    pixel_domain,
    skeleton_recall_loss,
    smooth_multiscale_edge_loss,
    ink_spread_loss,
    terminal_detail_loss,
    uniform_rgb_loss,
    vgg_content_per_sample,
    vgg_style_per_sample,
)
from util.v7_gan import generator_adv_per_sample, get_discriminator


GLOBAL_RGB_EXTRA_WEIGHT = 1.0
SMOOTH_L1_BETA = 0.01
EDGE_BETA = 0.02
EDGE_SCALES = (1, 3, 5)
EDGE_SCALE_WEIGHTS = (0.35, 0.35, 0.30)
EDGE_WARMUP_EPOCHS = 5
EDGE_WARMUP_DURATION = 5
EDGE_WEIGHT_FINAL = 0.50
STYLE_WEIGHT_FINAL = 14.73
BF_WARMUP_EPOCHS = 5
BF_WARMUP_DURATION = 5
BF_WEIGHT_FINAL = 0.32
BF_EXTRA_DEFECT_WEIGHT = 1.0
BF_MISSING_DEFECT_WEIGHT = 4.0
BF_MIN_SUPPORT_PIXELS = 64
BF_NORM_MODE = "full"
DEFAULT_MODE_WEIGHTS = {"BF": 0.7, "JT": 0.2, "FULL": 0.1}
# v7.7 auxiliary terms (JT/FULL lower glyph only). Zero reproduces v7.6 exactly.
SKELETON_WEIGHT_FINAL = 0.0
SKELETON_TUBE_RADIUS = 1
CONTENT_WEIGHT_FINAL = 0.0
CONTENT_LAYERS = 4


def configure_v7(model, teacher):
    if getattr(model, "dual_view", False):
        raise ValueError("construct the generator with dual_view=False")
    model.runb_v7 = True
    model.loss_func = "smoothl1"
    model.smooth_l1_beta = SMOOTH_L1_BETA
    model.style_weight = STYLE_WEIGHT_FINAL
    model.style_geom = "canvas_224"
    model.bf_loss_lower_only = False
    model.edge_warmup_epochs = EDGE_WARMUP_EPOCHS
    model.loss_warmup_duration = EDGE_WARMUP_DURATION
    model.edge_weight_final = EDGE_WEIGHT_FINAL
    model.edge_mode = "smooth_ms"
    model.edge_beta = EDGE_BETA
    model.edge_scales = EDGE_SCALES
    model.edge_scale_weights = EDGE_SCALE_WEIGHTS
    model.bf_warmup_epochs = BF_WARMUP_EPOCHS
    model.bf_warmup_duration = BF_WARMUP_DURATION
    model.bf_weight_final = BF_WEIGHT_FINAL
    model.bf_source = "teacher"
    model.bf_extra_defect_weight = BF_EXTRA_DEFECT_WEIGHT
    model.bf_missing_defect_weight = BF_MISSING_DEFECT_WEIGHT
    model.bf_min_support_pixels = BF_MIN_SUPPORT_PIXELS
    model.bf_norm_mode = BF_NORM_MODE
    model.mode_weights = dict(DEFAULT_MODE_WEIGHTS)
    model.skeleton_weight = SKELETON_WEIGHT_FINAL
    model.skeleton_tube_radius = SKELETON_TUBE_RADIUS
    model.content_weight = CONTENT_WEIGHT_FINAL
    model.content_layers = CONTENT_LAYERS
    model.fp32_decoder_pred = True
    model.fusion_lambda = 0.5
    model.bf_extra_ink_weight, model.bf_defect_ink_weight = 1.0, 1.5
    model.f2_extra_ink_weight = GLOBAL_RGB_EXTRA_WEIGHT
    model.bf_overlap_policy = "independent"
    model.stroke_regions = teacher
    model.discriminator.requires_grad_(False)
    model.vgg_loss.requires_grad_(False)
    return model


def adv_schedule(model, epoch):
    """Adversarial weight: 0 before `adv_start_epoch`, then linear over `adv_ramp_epochs`."""
    final = float(getattr(model, "adv_weight", 0.0))
    if final <= 0 or get_discriminator(model) is None:
        return 0.0
    start = float(getattr(model, "adv_start_epoch", 1))
    ramp = float(getattr(model, "adv_ramp_epochs", 2))
    if epoch < start:
        return 0.0
    return final * min(1.0, (epoch - start + 1) / max(ramp, 1.0))


def bf_local_weight(model, epoch):
    """Dynamic Local BF schedule (5+5 warmup by default)."""
    final = float(getattr(model, "bf_weight_final", 1.0))
    start = int(getattr(model, "bf_warmup_epochs", 0))
    duration = int(getattr(model, "bf_warmup_duration", 0))
    if epoch < start:
        return 0.0
    if duration > 0 and epoch < start + duration:
        return final * (epoch - start) / duration
    return final


def teacher_row(batch, i):
    # These are collated metadata only. Never substitute the upper partner's labels.
    return {
        "has_bf": batch["has_bf"][i : i + 1],
        "stroke_reference": {k: v[i : i + 1] for k, v in batch["stroke_reference"].items()},
    }


def detached_parts(parts):
    return torch.stack([v.detach() for v in parts]).double()


def _edge_loss(model, pred, target, support, *, beta=EDGE_BETA, scales=EDGE_SCALES,
               scale_weights=EDGE_SCALE_WEIGHTS):
    if getattr(model, "edge_mode", "smooth_ms") == "legacy_sigmoid":
        with torch.autocast(device_type=pred.device.type, enabled=False):
            gt = target.detach().float()
            composite = torch.where(support.bool(), pred.float(), gt)
            difference = model.improved_edge_detection(composite) - model.improved_edge_detection(gt)
            return masked_mean(difference.abs(), support)
    return smooth_multiscale_edge_loss(
        pred, target, support, beta=beta, scales=scales, scale_weights=scale_weights
    )


@torch.no_grad()
def _static_bf_domains(model, pg, gt_l, stroke_reference):
    from stroke_extraction.pair import polygon_mask

    side = gt_l.shape[-1]
    refs = model.stroke_regions._references(stroke_reference, 0, side)
    polygons = [r["polygon"] for r in refs if r["level"] == "BF"]
    mask = polygon_mask(polygons, (side, side), (side, side))
    bf_gt = torch.from_numpy(mask).to(device=pg.device, dtype=torch.bool)[None, None]
    pred_ink = linear_gray01(pg.detach(), clamp=True) < 0.5
    gt_ink = linear_gray01(gt_l.detach(), clamp=True) < 0.5
    return SimpleNamespace(
        bf=bf_gt, bf_gt=bf_gt, bf_extra=bf_gt & ~gt_ink & pred_ink,
        bf_missing=bf_gt & gt_ink & ~pred_ink, bf_matched=bf_gt & gt_ink & pred_ink,
    )


def per_sample_losses(model, pred, target, mask, valid, batch, *, adv_active=None):
    """Compute unweighted per-sample (rgb, style, edge, bf_local) and teacher domains.

    - RGB: per-sample uniform Smooth L1 (beta=0.01, symmetric 1:1 FG/BG) — preserves exact
      0.5 Bayes ink threshold so larger masks (JT/FULL) never bloat stroke thickness.
    - Style: original Fontify (YingXu124) raw full-canvas 896x448 -> 224x224 5-layer Gram L1
      uniformly across BF, JT and FULL (weight 14.73).
    - Edge: translation-invariant (stride=1) multi-scale (1x1, 3x3, 5x5) adjacent-difference
      alignment with NO mean/RMS conservation term (eliminates 1-3px sawtooth and 2px/4px grids).
    - Local BF: pure frozen-teacher stroke domain normalized by full valid area with asymmetric
      defect weights (gentle extra_k=1.0 avoids gray=0.50 cliff; strong missing_k=4.0 recovers
      thin/missing strokes without inflating background ink).
    """
    area = pixel_domain(mask, target, model.patch_size)
    modes = batch["mode"]
    n = len(pred)
    if len(modes) != n:
        raise ValueError("one mode is required for every prediction")

    beta = float(getattr(model, "smooth_l1_beta", SMOOTH_L1_BETA))
    edge_beta = float(getattr(model, "edge_beta", EDGE_BETA))
    edge_scales = tuple(getattr(model, "edge_scales", EDGE_SCALES))
    edge_scale_weights = tuple(getattr(model, "edge_scale_weights", EDGE_SCALE_WEIGHTS))
    defect_k = float(getattr(model, "bf_defect_ink_weight", 1.5))
    extra_k = getattr(model, "bf_extra_defect_weight", BF_EXTRA_DEFECT_WEIGHT)
    missing_k = getattr(model, "bf_missing_defect_weight", BF_MISSING_DEFECT_WEIGHT)
    overlap_policy = getattr(model, "bf_overlap_policy", "independent")
    min_support = int(getattr(model, "bf_min_support_pixels", BF_MIN_SUPPORT_PIXELS))
    bf_norm_mode = getattr(model, "bf_norm_mode", BF_NORM_MODE)
    bf_active = float(getattr(model, "bf_weight_final", BF_WEIGHT_FINAL)) > 0
    bf_loss_lower_only = bool(getattr(model, "bf_loss_lower_only", False))

    skel_w = float(getattr(model, "skeleton_weight", 0.0))
    skel_match_gt = bool(getattr(model, "skeleton_match_gt", False))
    content_w = float(getattr(model, "content_weight", 0.0))
    tol_w = float(getattr(model, "tolerance_weight", 0.0))
    term_w = float(getattr(model, "terminal_weight", 0.0))
    spread_w = float(getattr(model, "spread_weight", 0.0))
    dice_w = float(getattr(model, "dice_weight", 0.0))
    disc = get_discriminator(model)
    adv_on = disc is not None and (
        bool(adv_active) if adv_active is not None else float(getattr(model, "adv_weight", 0.0)) > 0
    )
    image = batch.get("_image")
    is_replay_raw = batch.get("is_replay")
    if is_replay_raw is None:
        is_replay = [False] * n
    elif torch.is_tensor(is_replay_raw):
        is_replay = [bool(x) for x in is_replay_raw.tolist()]
    else:
        is_replay = [bool(x) for x in is_replay_raw]
    mask_kinds_raw = batch.get("mask_kind")
    if mask_kinds_raw is None:
        mask_kinds = [None] * n
    else:
        mask_kinds = [str(x).lower() if x is not None else None for x in mask_kinds_raw]
    tube_radius = int(getattr(model, "skeleton_tube_radius", SKELETON_TUBE_RADIUS))
    content_layers = int(getattr(model, "content_layers", CONTENT_LAYERS))

    def _is_external_local(i):
        return is_replay[i] and (
            mask_kinds[i] in ("patch", "stroke", "region")
            or modes[i] in ("PATCH", "STROKE", "REGION")
        )

    lower = target.shape[2] // 2
    bf_rows = [i for i, mode in enumerate(modes) if mode == "BF" and not _is_external_local(i)]
    cp_bf_rows = [i for i in bf_rows if not is_replay[i]]
    if bf_loss_lower_only and cp_bf_rows:
        loss_area = area.clone()
        loss_area[cp_bf_rows, :, :lower, :] = False
    else:
        loss_area = area

    # Composite unmasked pixels from GT before VGG Style so gradients stay strictly inside the
    # masked reconstruction domain (preventing seam-bar cheating on the unmasked upper reference).
    style_pred = torch.where(loss_area, pred, target.detach())
    style_ps = vgg_style_per_sample(model, style_pred, target)

    rgb_list = [None] * n
    edge_list = [None] * n
    bf_list = [pred.new_zeros((), dtype=torch.float32) for _ in range(n)]
    skel_list = [pred.new_zeros((), dtype=torch.float32) for _ in range(n)]
    content_list = [pred.new_zeros((), dtype=torch.float32) for _ in range(n)]
    tol_list = [pred.new_zeros((), dtype=torch.float32) for _ in range(n)]
    term_list = [pred.new_zeros((), dtype=torch.float32) for _ in range(n)]
    spread_list = [pred.new_zeros((), dtype=torch.float32) for _ in range(n)]
    dice_list = [pred.new_zeros((), dtype=torch.float32) for _ in range(n)]
    adv_list = [pred.new_zeros((), dtype=torch.float32) for _ in range(n)]
    bf_eligible = [False] * n
    domains = [None] * n

    if bf_rows:
        if cp_bf_rows and not batch["has_bf"][cp_bf_rows].all():
            raise ValueError("BF mask requires a BF label")
        rgb_valid = loss_area[bf_rows] & valid[bf_rows].bool()
        rgb_bf = uniform_rgb_loss(pred[bf_rows], target[bf_rows], rgb_valid, beta=beta)
        edge_sup = loss_area[bf_rows] & valid[bf_rows].bool().all(dim=1, keepdim=True)
        edge_bf = _edge_loss(
            model,
            pred[bf_rows],
            target[bf_rows],
            edge_sup,
            beta=edge_beta,
            scales=edge_scales,
            scale_weights=edge_scale_weights,
        )
        for pos, i in enumerate(bf_rows):
            rgb_list[i] = rgb_bf[pos]
            edge_list[i] = edge_bf[pos]
    for i, mode in enumerate(modes):
        if mode == "BF" and not _is_external_local(i):
            continue
        sl = slice(i, i + 1)
        p_raw, gt, m, v = pred[sl], target[sl], area[sl], valid[sl].bool()

        # External local completion (FONT PATCH, BCSS STROKE/REGION, MMH STROKE):
        # Reuse existing RGB, masked-composite VGG Style (above), and Edge on the masked
        # lower region only; never require has_bf, never invoke teacher/discriminator or
        # full-glyph auxiliary losses.
        if _is_external_local(i):
            v_eff = v & m
            pg, gt_l, v_l = p_raw[:, :, lower:], gt[:, :, lower:], v_eff[:, :, lower:]
            rgb_list[i] = uniform_rgb_loss(pg, gt_l, v_l, beta=beta)[0]
            edge_list[i] = _edge_loss(
                model,
                pg,
                gt_l,
                v_l.all(dim=1, keepdim=True),
                beta=edge_beta,
                scales=edge_scales,
                scale_weights=edge_scale_weights,
            )[0]
            continue

        if mode not in ("JT", "FULL"):
            raise ValueError(f"unknown mode {mode}")
        if mode == "JT":
            v_eff = v & m
            p_teacher = torch.where(m, p_raw, gt)
        else:
            v_eff = v
            p_teacher = p_raw
        pg, gt_l, v_l = p_raw[:, :, lower:], gt[:, :, lower:], v_eff[:, :, lower:]
        rgb_i = uniform_rgb_loss(pg, gt_l, v_l, beta=beta)
        edge_i = _edge_loss(
            model,
            pg,
            gt_l,
            v_l.all(dim=1, keepdim=True),
            beta=edge_beta,
            scales=edge_scales,
            scale_weights=edge_scale_weights,
        )
        rgb_list[i] = rgb_i[0]
        edge_list[i] = edge_i[0]
        aux_sup = v_l.all(dim=1, keepdim=True)
        if skel_w > 0:
            skel_list[i] = skeleton_recall_loss(
                pg, gt_l, aux_sup, tube_radius=tube_radius,
                min_pixels=int(getattr(model, "skeleton_min_pixels", 16)),
                match_gt_gray=skel_match_gt,
            )[0]
        if content_w > 0:
            content_list[i] = vgg_content_per_sample(
                model, pg, gt_l, aux_sup, layers=content_layers
            )[0]
        if tol_w > 0:
            tol_list[i] = blur_pyramid_loss(pg, gt_l, aux_sup)[0]
        if term_w > 0:
            term_list[i] = terminal_detail_loss(
                pg, gt_l, aux_sup,
                radius=int(getattr(model, "terminal_radius", 6)),
                missing_k=float(getattr(model, "terminal_missing_k", 2.0)),
            )[0]
        if spread_w > 0:
            spread_list[i] = ink_spread_loss(pg, gt_l, aux_sup)[0]
        if dice_w > 0:
            dice_list[i] = multiscale_soft_dice_loss(pg, gt_l, aux_sup)[0]
        if adv_on and not is_replay[i]:
            if image is None:
                raise ValueError("adversarial term needs batch['_image']")
            glyph = torch.where(aux_sup.expand_as(pg), pg, gt_l.detach())
            adv_list[i] = generator_adv_per_sample(disc, image[sl, :, lower:], glyph)[0]

        has_bf = batch["has_bf"][sl].to(p_raw.device).bool()
        if bf_active and has_bf.item() and not is_replay[i]:
            bf_eligible[i] = True
            labels = teacher_row(batch, i)
            with torch.no_grad():
                if getattr(model, "bf_source", "teacher") == "gt_static":
                    d = _static_bf_domains(model, pg, gt_l, labels["stroke_reference"])
                else:
                    d = model.stroke_regions(p_teacher.detach(), gt.detach(), labels)
            domains[i] = d
            bf_i, _ = local_bf_loss(
                pg,
                gt_l,
                v_l,
                d.bf,
                has_bf,
                bf_extra_domain=d.bf_extra,
                bf_missing_domain=d.bf_missing,
                defect_k=defect_k,
                extra_defect_k=extra_k,
                missing_defect_k=missing_k,
                overlap_policy=overlap_policy,
                beta=beta,
                min_support_pixels=min_support,
                norm_mode=bf_norm_mode,
            )
            bf_list[i] = bf_i[0]

    return (
        torch.stack(rgb_list),
        style_ps.float(),
        torch.stack(edge_list),
        torch.stack(bf_list),
        bf_eligible,
        domains,
        torch.stack(skel_list),
        torch.stack(content_list),
        torch.stack(tol_list),
        torch.stack(adv_list),
        torch.stack(term_list),
        torch.stack(spread_list),
        torch.stack(dice_list),
    )


def hard_sample_weights(model, keys, modes, losses):
    """Online hard-sample weights from a per-(record, mode) EMA of the detached RGB loss.

    w = clamp((ema / mode_mean) ** gamma, lo, hi), read before this step's EMA update; records not
    seen yet get 1. gamma=0 disables. State is per process (each DDP rank sees its own shard).
    """
    gamma = float(getattr(model, "hard_gamma", 0.0))
    if gamma <= 0 or keys is None:
        return None
    ema = model.__dict__.setdefault("_hard_ema", {})
    lo, hi = float(getattr(model, "hard_min", 0.5)), float(getattr(model, "hard_max", 2.0))
    out = []
    for k, m, v in zip(keys, modes, losses.tolist()):
        pool = [x for (_, mm), x in ema.items() if mm == m]
        key = (k, m)
        w = 1.0
        if key in ema and pool:
            w = min(hi, max(lo, (ema[key] / (sum(pool) / len(pool))) ** gamma))
        ema[key] = v if key not in ema else 0.7 * ema[key] + 0.3 * v
        out.append(w)
    return losses.new_tensor(out, dtype=torch.float32)


def mixed_objective(model, pred, target, mask, valid, epoch, batch, *, part_sums=None):
    """Aggregate per-sample losses with window-equivalent or standalone normalization.

    When `win_mode_count` (>0) is supplied by ModeSampler, each microbatch is weighted by
    `world_size * mode_weight[m] / win_mode_count` for base terms and
    `world_size * bf_weight(epoch) / win_bf_active_count` for Local BF, so summing over
    an accumulation window and DDP all-reduce(AVG) reproduces the exact 64-sample window
    objective independent of batch size, world size or accumulation steps.
    """
    adv_weight = adv_schedule(model, epoch)
    (rgb_ps, style_ps, edge_ps, bf_ps, bf_eligible, domains, skel_ps, content_ps, tol_ps,
     adv_ps, term_ps, spread_ps, dice_ps) = per_sample_losses(model, pred, target, mask, valid, batch, adv_active=adv_weight > 0)
    skel_weight = float(getattr(model, "skeleton_weight", 0.0))
    content_weight = float(getattr(model, "content_weight", 0.0))
    tol_weight = float(getattr(model, "tolerance_weight", 0.0))
    term_weight = float(getattr(model, "terminal_weight", 0.0))
    spread_weight = float(getattr(model, "spread_weight", 0.0))
    dice_weight = float(getattr(model, "dice_weight", 0.0))
    modes = batch["mode"]
    n = len(pred)
    _, edge_weight = model.get_dynamic_loss_weights(epoch)
    style_weight = float(getattr(model, "style_weight", STYLE_WEIGHT_FINAL))
    bf_weight = bf_local_weight(model, epoch)
    mode_weights = getattr(model, "mode_weights", DEFAULT_MODE_WEIGHTS)
    world_size = float(batch.get("world_size", 1))

    win_mode = batch.get("win_mode_count", None)
    win_bf = batch.get("win_bf_active_count", None)
    if win_mode is not None:
        win_mode_vals = [int(x) for x in (win_mode.tolist() if torch.is_tensor(win_mode) else win_mode)]
    else:
        win_mode_vals = [0] * n
    if win_bf is not None:
        win_bf_vals = [int(x) for x in (win_bf.tolist() if torch.is_tensor(win_bf) else win_bf)]
    else:
        win_bf_vals = [0] * n

    use_window = all(c > 0 for c in win_mode_vals)
    replay_ratio = float(getattr(model, "replay_ratio", 0.0))
    replay_mode_weights = getattr(model, "replay_mode_weights", {"BF": 0.5, "FULL": 0.5, "JT": 0.0})
    is_replay_raw = batch.get("is_replay")
    if is_replay_raw is None:
        is_replay = [False] * n
    elif torch.is_tensor(is_replay_raw):
        is_replay = [bool(x) for x in is_replay_raw.tolist()]
    else:
        is_replay = [bool(x) for x in is_replay_raw]

    win_src_mode = batch.get("win_source_mode_count", None)
    src_weight_raw = batch.get("source_weight", None)
    src_share_raw = batch.get("source_share", None)
    use_v9_window = False
    if win_src_mode is not None and src_weight_raw is not None:
        win_src_vals = [
            int(x) for x in (win_src_mode.tolist() if torch.is_tensor(win_src_mode) else win_src_mode)
        ]
        src_w_vals = [
            float(x) for x in (src_weight_raw.tolist() if torch.is_tensor(src_weight_raw) else src_weight_raw)
        ]
        if src_share_raw is not None:
            src_share_vals = [
                float(x) for x in (src_share_raw.tolist() if torch.is_tensor(src_share_raw) else src_share_raw)
            ]
        else:
            src_share_vals = [
                (1.0 - replay_ratio) if (replay_ratio > 0.0 and not r) else 1.0
                for r in is_replay
            ]
        use_v9_window = all(c > 0 for c in win_src_vals)

    if use_v9_window:
        base_w = pred.new_tensor(
            [world_size * sw / c for sw, c in zip(src_w_vals, win_src_vals)],
            dtype=torch.float32,
        )
        bf_w = pred.new_tensor(
            [
                (world_size * ss * bf_weight / bc)
                if (elig and not r_flag and bc > 0)
                else 0.0
                for elig, bc, r_flag, ss in zip(bf_eligible, win_bf_vals, is_replay, src_share_vals)
            ],
            dtype=torch.float32,
        )
    elif use_window:
        if replay_ratio > 0.0:
            calli_scale = 1.0 - replay_ratio
            base_w = pred.new_tensor(
                [
                    world_size * (replay_ratio * float(replay_mode_weights[m]) if r_flag else calli_scale * float(mode_weights[m])) / c
                    for m, c, r_flag in zip(modes, win_mode_vals, is_replay)
                ],
                dtype=torch.float32,
            )
            bf_w = pred.new_tensor(
                [
                    (world_size * calli_scale * bf_weight / bc) if (elig and not r_flag and bc > 0) else 0.0
                    for elig, bc, r_flag in zip(bf_eligible, win_bf_vals, is_replay)
                ],
                dtype=torch.float32,
            )
        else:
            base_w = pred.new_tensor(
                [world_size * float(mode_weights[m]) / c for m, c in zip(modes, win_mode_vals)],
                dtype=torch.float32,
            )
            bf_w = pred.new_tensor(
                [
                    (world_size * bf_weight / bc) if (elig and bc > 0) else 0.0
                    for elig, bc in zip(bf_eligible, win_bf_vals)
                ],
                dtype=torch.float32,
            )
    else:
        base_w = pred.new_full((n,), 1.0 / n, dtype=torch.float32)
        n_active = sum(bf_eligible)
        bf_coeff = (bf_weight / n_active) if n_active > 0 else 0.0
        bf_w = pred.new_tensor(
            [bf_coeff if elig else 0.0 for elig in bf_eligible], dtype=torch.float32
        )

    if model.training:
        hard_w = hard_sample_weights(model, batch.get("sample_key"), modes, rgb_ps.detach())
        if hard_w is not None:
            base_w = base_w * hard_w
            bf_w = bf_w * hard_w

    parts = (
        (base_w * rgb_ps).sum(),
        (base_w * (style_weight * style_ps)).sum(),
        (base_w * (edge_weight * edge_ps)).sum(),
        (bf_w * bf_ps).sum(),
        (base_w * (skel_weight * skel_ps)).sum(),
        (base_w * (content_weight * content_ps)).sum(),
        (base_w * (tol_weight * tol_ps)).sum(),
        (base_w * (adv_weight * adv_ps)).sum(),
        (base_w * (term_weight * term_ps)).sum(),
        (base_w * (spread_weight * spread_ps)).sum(),
        (base_w * (dice_weight * dice_ps)).sum(),
    )
    loss = sum(parts)
    if part_sums is not None:
        part_sums.append(detached_parts(parts))
    return loss, domains


def single_forward(model, image, target, mask, valid, epoch, batch):
    mask = mask.flatten(1).bool()
    patch_slots = (target.shape[2] // model.patch_size) * (target.shape[3] // model.patch_size)
    pixel_slots = target.shape[2] * target.shape[3]
    if mask.shape not in ((len(target), patch_slots), (len(target), pixel_slots)):
        raise ValueError("v7 expects either a pixel mask or a patch mask for every sample")
    pred = model.forward_decoder(model.forward_encoder(image, target, mask))
    batch = {**batch, "_image": image}
    parts = [] if batch.get("report_loss_parts", False) else None
    loss, domains = mixed_objective(model, pred, target, mask, valid, epoch, batch, part_sums=parts)
    if parts is not None:
        return loss, pred.detach(), domains, torch.stack(parts).sum(0)
    return loss, pred.detach(), domains
