"""Regression against the regional F1 and the directional v6.3 F2 objective."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from torch.nn import functional as F

from test_dual_model import sample_inputs, small_model
from util.lr_decay import get_layer_id_for_vit, param_groups_lrd
from util.pen_loss import full_glyph_loss, pixel_domain, region_pen_loss
from util.v7_loss import (
    BF_WEIGHT_FINAL,
    bf_local_weight,
    configure_v7,
    expand_bf_domains,
    gray_smudge_mask,
    mixed_objective,
)
from util.vitdet_utils import LayerNorm2D


def domain(p):
    mask = torch.zeros_like(p[:, :1, p.shape[2] // 2 :], dtype=torch.bool)
    mask[:, :, :, :5] = True
    extra, missing = torch.zeros_like(mask), torch.zeros_like(mask)
    extra[..., 1:3] = True
    missing[..., 2:4] = True
    return SimpleNamespace(bf=mask, bf_extra=extra, bf_missing=missing)


def layout(modes):
    im, gt, masks, valid = sample_inputs(len(modes))
    for i, mode in enumerate(modes):
        if mode == "FULL":
            masks[i].zero_()
            masks[i, 4:] = True
        elif mode == "JT":
            masks[i].zero_()
            masks[i, 5:7, 1:3] = True
    return im, gt, masks, valid


def meta(modes, has=None):
    return dict(
        mode=modes,
        has_bf=torch.tensor(has if has is not None else [True] * len(modes)),
        stroke_reference={"target": list(range(len(modes)))},
    )


def model_and_teacher():
    def teacher(p, t, labels):
        assert not torch.is_grad_enabled() and not p.requires_grad
        assert labels["has_bf"].tolist() == [True]
        return domain(p)

    teacher = Mock(side_effect=teacher)
    model = configure_v7(small_model(), teacher)
    model.loss_func = "smoothl1"
    model.improved_edge_detection = lambda x: F.avg_pool2d(x.mean(1, True), 3, 1, 1)
    return model, teacher


@pytest.mark.parametrize("modes", [["BF"], ["JT"], ["FULL"], ["BF", "JT", "FULL"]])
@pytest.mark.parametrize("epoch", [0, 30])
def test_one_encoder_decoder_and_no_disabled_networks(modes, epoch):
    m, teacher = model_and_teacher()
    assert not any(
        hasattr(m, name)
        for name in (
            "dual_head",
            "dual_head_loss",
            "dual_jieti_loss",
            "dual_fusion",
            "jieti_loss_mod",
        )
    )
    im, gt, mask, valid = layout(modes)
    with (
        patch.object(m, "forward_encoder", wraps=m.forward_encoder) as enc,
        patch.object(m, "forward_decoder", wraps=m.forward_decoder) as dec,
        patch.object(m, "forward_dual", side_effect=AssertionError),
        patch.object(m, "forward_loss", side_effect=AssertionError),
        patch.object(m, "_sample_f1_mask", side_effect=AssertionError),
        patch.object(m.discriminator, "forward", side_effect=AssertionError),
    ):
        loss, pred, ds = m(im, gt, mask, valid, epoch=epoch, no_gan=True, v7_batch=meta(modes))
        loss.backward()
    assert enc.call_count == dec.call_count == 1
    assert enc.call_args.kwargs == dec.call_args.kwargs == {}
    assert len(dec.call_args.args) == 1
    torch.testing.assert_close(enc.call_args.args[2], mask.flatten(1))
    assert teacher.call_count == sum(mode != "BF" for mode in modes)
    assert all((d is None) == (mode == "BF") for d, mode in zip(ds, modes))
    assert m.decoder_pred[-1].weight.grad.abs().sum() > 0 and not pred.requires_grad


@pytest.mark.parametrize("batch_size", [2, 3])
def test_bf_uses_original_batch_rgb_with_regional_edge_and_full_style(batch_size):
    m, teacher = model_and_teacher()
    ref, _ = model_and_teacher()
    ref.load_state_dict(m.state_dict())
    im, gt, mask, valid = layout(["BF"] * batch_size)
    gt = gt + 32  # keep the legacy blank-reference guard out of this RGB comparison
    mask[0, :6] = True  # different effective areas in the same BF batch
    valid[1, :, 4:6] = 0
    with patch.object(m, "forward_loss", side_effect=AssertionError("wrong v6 F1-only loss")):
        new = m(im, gt, mask, valid, epoch=30, no_gan=True, v7_batch=meta(["BF"] * batch_size))[0]
    p = ref.forward_decoder(ref.forward_encoder(im, gt, mask.flatten(1)))
    area = pixel_domain(mask, gt, ref.patch_size)
    old = region_pen_loss(ref, p, gt, area, valid, 30)
    original_rgb = ref.forward_loss(
        im, p, gt, mask.flatten(1), valid.clone(), epoch=30, no_gan=True
    )[1]
    expected = (
        original_rgb + ref.style_weight * old.style + ref.get_dynamic_loss_weights(30)[1] * old.edge
    )
    sums = []
    region_pen_loss(ref, p, gt, area, valid, 30, rgb_sums=sums)
    numerator, count = sums[0]
    new_rgb = numerator / (count + 0.01)
    torch.testing.assert_close(new_rgb, original_rgb, rtol=0, atol=0)
    torch.testing.assert_close(
        torch.autograd.grad(new_rgb, p, retain_graph=True)[0],
        torch.autograd.grad(original_rgb, p, retain_graph=True)[0],
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(new, expected, rtol=0, atol=0)
    new.backward()
    expected.backward()
    for (key, a), (_, b) in zip(m.named_parameters(), ref.named_parameters()):
        assert (a.grad is None) == (b.grad is None), key
        if b.grad is not None:
            # Independent graphs combine RGB, VGG and Edge gradients in a different FP32 order.
            torch.testing.assert_close(a.grad, b.grad, rtol=2e-6, atol=5e-7)
    # Outside-mask changes affect full-canvas style only.
    other = region_pen_loss(ref, p.detach() + 2 * (~area), gt, area, valid, 30)
    assert old.pixel == other.pixel and old.edge == other.edge and old.style != other.style
    teacher.assert_not_called()


def test_full_bf_union_gradient_matches_v63_including_direction_overlap_and_validity():
    m, _ = model_and_teacher()
    _, gt, mask, valid = layout(["FULL"])
    p = (gt + torch.tensor([-0.25, 0.25, -0.003])[None, :, None, None]).requires_grad_()
    valid[:, :, 10] = 0
    r = domain(p)
    old = full_glyph_loss(
        m,
        p,
        gt,
        valid,
        r.bf,
        torch.tensor([True]),
        30,
        bf_weight=bf_local_weight(m, 30),
        bf_extra_domain=r.bf_extra,
        bf_missing_domain=r.bf_missing,
    )
    # Capture the actual local term used by the v7 pipeline.
    seen = []

    def capture(*a, **kw):
        terms = full_glyph_loss(*a, **kw)
        seen.append(terms)
        return terms

    with patch("util.v7_loss.full_glyph_loss", side_effect=capture):
        new, _ = mixed_objective(m, p, gt, mask, valid, 30, meta(["FULL"]))
    for lhs, rhs in ((new, old.total), (seen[0].bf_local, old.bf_local)):
        torch.testing.assert_close(lhs, rhs, rtol=0, atol=0)
        (g1,) = torch.autograd.grad(lhs, p, retain_graph=True)
        (g2,) = torch.autograd.grad(rhs, p, retain_graph=True)
        torch.testing.assert_close(g1, g2, rtol=0, atol=0)
    (g,) = torch.autograd.grad(seen[0].bf_local, p)
    for ch, factors in ((0, [1, 1.5, 1.5, 1, 1]), (1, [1, 1, 1.5, 1.5, 1])):
        x = g[0, ch, 8, :5]
        torch.testing.assert_close(x / x[0], x.new_tensor(factors))
    assert not g[..., 10, :].any() and not g[:, :, :, 5:].any()


@pytest.mark.parametrize("has_bf", [False, True])
def test_jt_uses_mixed_teacher_image_and_has_zero_gradient_outside_removed_patches(has_bf):
    m, teacher = model_and_teacher()
    _, gt, mask, valid = layout(["JT"])
    p = (gt + torch.tensor([-0.02, 0.1, 0.003])[None, :, None, None]).requires_grad_()
    area = pixel_domain(mask, gt, m.patch_size)
    seen = []

    def capture(*a, **kw):
        terms = full_glyph_loss(*a, **kw)
        seen.append(terms)
        return terms

    with patch("util.v7_loss.full_glyph_loss", side_effect=capture):
        loss, ds = mixed_objective(m, p, gt, mask, valid, 30, meta(["JT"], [has_bf]))
    if has_bf:
        teacher.assert_called_once()
        torch.testing.assert_close(teacher.call_args.args[0], torch.where(area, p, gt))
    else:
        teacher.assert_not_called()
        assert ds == [None] and seen[0].bf_local == 0
    # Includes all valid RGB channels, including constant background channels.
    err = F.smooth_l1_loss(p, gt, reduction="none", beta=0.01)
    rgb_area = area.expand_as(gt)
    expect = err[rgb_area].sum() / (rgb_area.sum() + 0.01)
    torch.testing.assert_close(seen[0].pixel, expect)
    assert seen[0].edge > 0 and seen[0].style > 0
    (g,) = torch.autograd.grad(loss, p)
    assert g[rgb_area].abs().sum() > 0 and not g[~rgb_area].any()
    altered = torch.where(area, p, p.detach() + 9).requires_grad_()
    outside, _ = mixed_objective(m, altered, gt, mask, valid, 30, meta(["JT"], [has_bf]))
    torch.testing.assert_close(outside, loss, rtol=0, atol=0)


def independent_rgb(pred, gt, area, valid):
    channels = (area & valid.bool()).expand_as(pred)
    error = F.smooth_l1_loss(pred, gt, reduction="none", beta=0.01)
    return (error * channels).sum() / (channels.sum() + 0.01)


@pytest.mark.parametrize(
    "modes",
    [("BF", "BF"), ("BF", "JT"), ("BF", "FULL"), ("JT", "FULL"), ("JT", "JT"), ("FULL", "FULL")],
)
def test_two_glyph_rgb_shares_unweighted_channel_count_and_matches_gradients(modes):
    m, _ = model_and_teacher()
    m.style_weight = 0.0
    m.get_dynamic_loss_weights = lambda epoch: (0.0, 0.0)
    _, gt, mask, valid = layout(modes)
    valid[0, :, :, 1:] = 0  # force unequal area, including all-FULL case
    valid[1, 1, ::2, :] = 0  # channel-specific validity
    delta = gt.new_tensor([[-0.004, 0.07, -0.2], [-0.25, 0.003, 0.6]])[:, :, None, None]
    p = (gt + delta).requires_grad_()
    flags = [mode == "BF" for mode in modes]  # isolate global RGB (no local annotations on F2)
    loss, _ = mixed_objective(m, p, gt, mask, valid, 30, meta(modes, flags))
    area = pixel_domain(mask, gt, m.patch_size)
    want = independent_rgb(p, gt, area, valid)
    torch.testing.assert_close(loss, want, rtol=2e-6, atol=1e-7)
    (grad,) = torch.autograd.grad(loss, p)
    (expected_grad,) = torch.autograd.grad(want, p)
    torch.testing.assert_close(grad, expected_grad, rtol=1e-6, atol=1e-8)
    per_glyph = torch.stack(
        [
            independent_rgb(p[i : i + 1], gt[i : i + 1], area[i : i + 1], valid[i : i + 1])
            for i, mode in enumerate(modes)
        ]
    ).mean()
    assert not torch.isclose(want, per_glyph, atol=1e-3)
    # No weighted count, per-mode mean, DDP collective or accumulation window in this reduction.
    assert torch.count_nonzero(grad.masked_select(~(area & valid.bool()))) == 0


def test_only_rgb_uses_area_weighting_and_empty_domains_stay_finite():
    modes = ["BF", "JT", "JT", "FULL"]
    m, _ = model_and_teacher()
    _, gt, mask, valid = layout(modes)
    p = (gt + torch.randn_like(gt) * 0.2).requires_grad_()
    mask[2, 4:] = True
    valid[2].zero_()
    has = [True, True, False, True]
    parts = []
    loss, _ = mixed_objective(m, p, gt, mask, valid, 30, meta(modes, has), part_sums=parts)
    area = pixel_domain(mask, gt, m.patch_size)
    expected_rgb = independent_rgb(p, gt, area, valid)
    nonrgb = []
    for i, mode in enumerate(modes):
        sl = slice(i, i + 1)
        if mode == "BF":
            term = region_pen_loss(m, p[sl], gt[sl], area[sl], valid[sl], 30)
        else:
            img, v = p[sl], valid[sl]
            if mode == "JT":
                img, v = torch.where(area[sl], img, gt[sl]), v.bool() & area[sl]
            d = domain(img)
            term = full_glyph_loss(
                m,
                img,
                gt[sl],
                v,
                d.bf,
                torch.tensor([has[i]]),
                30,
                bf_weight=bf_local_weight(m, 30),
                bf_extra_domain=d.bf_extra,
                bf_missing_domain=d.bf_missing,
            )
        nonrgb.append(
            torch.stack(
                (
                    m.style_weight * term.style,
                    m.get_dynamic_loss_weights(30)[1] * term.edge,
                    bf_local_weight(m, 30) * term.bf_local,
                )
            )
        )
    others = torch.stack(nonrgb).mean(0)
    want = expected_rgb + others.sum()
    torch.testing.assert_close(loss, want)
    torch.testing.assert_close(parts[0] / len(p), torch.cat((expected_rgb[None], others)).double())
    torch.testing.assert_close(
        torch.autograd.grad(loss, p, retain_graph=True)[0], torch.autograd.grad(want, p)[0]
    )
    mask[2].zero_()
    empty, _ = mixed_objective(m, p[2:3], gt[2:3], mask[2:3], valid[2:3], 30, meta(["JT"], [False]))
    assert empty.item() == 0 and not torch.autograd.grad(empty, p)[0].any()


def _norm_rgb(gray01):
    mean = torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
    std = torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)
    return (gray01 - mean) / std


def test_local_bf_warmup_schedule_and_zero_early_gradient():
    m, _ = model_and_teacher()
    assert bf_local_weight(m, 0) == 0.0
    assert bf_local_weight(m, 9) == 0.0
    assert bf_local_weight(m, 10) == 0.0
    assert bf_local_weight(m, 14) == pytest.approx(0.5 * BF_WEIGHT_FINAL)
    assert bf_local_weight(m, 18) == pytest.approx(BF_WEIGHT_FINAL)
    assert bf_local_weight(m, 30) == pytest.approx(BF_WEIGHT_FINAL)

    m.style_weight = 0.0
    m.get_dynamic_loss_weights = lambda epoch: (0.0, 0.0)
    _, gt, mask, valid = layout(["FULL"])
    p = (gt + 0.2).requires_grad_()
    parts0, parts14 = [], []
    loss0, _ = mixed_objective(m, p, gt, mask, valid, 0, meta(["FULL"]), part_sums=parts0)
    loss14, _ = mixed_objective(m, p, gt, mask, valid, 14, meta(["FULL"]), part_sums=parts14)
    area = pixel_domain(mask, gt, m.patch_size)
    rgb_only = independent_rgb(p, gt, area, valid)
    assert parts0[0][3].item() == 0.0
    torch.testing.assert_close(loss0, rgb_only, rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(
        torch.autograd.grad(loss0, p, retain_graph=True)[0],
        torch.autograd.grad(rgb_only, p, retain_graph=True)[0],
        rtol=1e-6,
        atol=1e-7,
    )
    assert parts14[0][3].item() > 0.0
    torch.testing.assert_close(parts14[0].sum(), loss14.double(), rtol=2e-6, atol=1e-7)
    assert loss14 > loss0


def test_gray_smudge_blind_spot_gets_extra_ink_penalty_without_touching_matched_ink():
    m, _ = model_and_teacher()
    m.style_weight = 0.0
    m.get_dynamic_loss_weights = lambda epoch: (0.0, 0.0)
    _, _, mask, valid = layout(["FULL"])
    # Lower half is 8x8. Construct GT white background (cols 0..3) and GT ink (col 4).
    gt_gray = torch.ones((1, 1, 16, 8))
    gt_gray[:, :, 8:, 4] = 0.0
    pred_gray = gt_gray.clone()
    pred_gray[:, :, 8:, 0] = 0.55  # mid-gray smudge inside teacher union, outside teacher bf_extra
    pred_gray[:, :, 8:, 1] = 0.70  # mid-gray smudge OUTSIDE teacher union completely
    pred_gray[:, :, 8:, 2] = 0.20  # sharp dark matched stroke on white GT (<0.50: teacher handles)
    pred_gray[:, :, 8:, 3] = 0.95  # near-white background (>0.88: no smudge boost)
    pred_gray[:, :, 8:, 4] = 0.55  # missing ink on GT black stroke (gt_gray=0 -> not smudge)
    gt = _norm_rgb(gt_gray)
    p = _norm_rgb(pred_gray).requires_grad_()

    smudge = gray_smudge_mask(p[:, :, 8:], gt[:, :, 8:])
    assert smudge[:, :, :, 0].all() and smudge[:, :, :, 1].all()
    assert not smudge[:, :, :, 2:].any()

    bf = torch.zeros((1, 1, 8, 8), dtype=torch.bool)
    bf[:, :, :, [0, 2, 4]] = True  # col 1 is outside teacher bf; col 0 & 2 are inside bf
    extra = torch.zeros_like(bf)
    missing = torch.zeros_like(bf)
    missing[:, :, :, 4] = True
    m.stroke_regions = Mock(
        return_value=SimpleNamespace(bf=bf, bf_extra=extra, bf_missing=missing)
    )
    union_exp, extra_exp = expand_bf_domains(m, p, gt, bf, extra)
    assert union_exp[:, :, :, [0, 1, 2, 4]].all() and not union_exp[:, :, :, 3].any()
    assert extra_exp[:, :, :, [0, 1]].all() and not extra_exp[:, :, :, 2:].any()

    # Check local BF term gradient directly: cols 0 & 1 get 1.5x whitening grad, col 2 stays 1.0x.
    terms = full_glyph_loss(
        m,
        p,
        gt,
        valid,
        union_exp,
        torch.tensor([True]),
        30,
        bf_weight=bf_local_weight(m, 30),
        bf_extra_domain=extra_exp,
        bf_missing_domain=missing,
    )
    (g_local,) = torch.autograd.grad(terms.bf_local, p, retain_graph=True)
    # All pixels at cols 0, 1, 2 are in the linear SmoothL1 regime (|p - gt| > 0.01) and p < gt,
    # so raw d(smoothl1)/dp = -1. Ratio of cols 0 & 1 to col 2 must be exactly 1.5.
    assert (g_local[:, :, 8:, [0, 1]] < 0).all()  # negative grad pushes pred upward toward white
    torch.testing.assert_close(
        g_local[0, 0, 8, 0] / g_local[0, 0, 8, 2], g_local.new_tensor(1.5), rtol=1e-5, atol=1e-6
    )
    torch.testing.assert_close(
        g_local[0, 0, 8, 1] / g_local[0, 0, 8, 2], g_local.new_tensor(1.5), rtol=1e-5, atol=1e-6
    )
    assert not g_local[:, :, 8:, 3].any()

    # In JT mode, gradients outside the removed patch mask must still remain strictly zero.
    _, _, jt_mask, _ = layout(["JT"])
    jt_area = pixel_domain(jt_mask, gt, m.patch_size)
    loss_jt, _ = mixed_objective(m, p, gt, jt_mask, valid, 30, meta(["JT"]))
    (g_jt,) = torch.autograd.grad(loss_jt, p)
    assert not g_jt[~jt_area.expand_as(g_jt)].any()


def test_input_tokens_receive_layer0_lrd_and_decoder_pred_runs_fp32_under_bf16_autocast():
    m = small_model()
    num_layers = len(m.blocks) + 1
    for name in ("cls_token", "pos_embed", "mask_token", "segment_token_x", "segment_token_y"):
        assert get_layer_id_for_vit(name, num_layers) == 0
    assert get_layer_id_for_vit("patch_embed.proj.weight", num_layers) == 0
    assert get_layer_id_for_vit("blocks.0.projection.weight", num_layers) == 1
    assert get_layer_id_for_vit("decoder_pred.0.weight", num_layers) == num_layers

    groups = param_groups_lrd(m, weight_decay=0.1, no_weight_decay_list=m.no_weight_decay(), layer_decay=0.8)
    scale_by_id = {id(p): g["lr_scale"] for g in groups for p in g["params"]}
    layer0_scale = 0.8 ** num_layers
    for param in (m.mask_token, m.segment_token_x, m.segment_token_y, m.patch_embed.proj.weight):
        assert scale_by_id[id(param)] == pytest.approx(layer0_scale)
    assert scale_by_id[id(m.decoder_pred[-1].weight)] == pytest.approx(1.0)

    # LayerNorm2D computes normalization in FP32 even under bfloat16 autocast.
    ln = LayerNorm2D(8)
    x = torch.randn(2, 8, 4, 4) * 10.0 + 50.0
    ref_ln = ln(x)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out_ln = ln(x)
    assert out_ln.dtype == torch.float32
    torch.testing.assert_close(out_ln, ref_ln, rtol=1e-6, atol=1e-6)

    # Configure v7 and verify decoder_pred stays FP32 under bfloat16 autocast with exact white RGB.
    m, _ = model_and_teacher()
    assert m.fp32_decoder_pred is True
    # Set final 1x1 conv bias to exact normalized ImageNet white where BF16 ULP=0.015625 > beta=0.01.
    white = torch.tensor((2.2489083, 2.4285715, 2.6400001))
    with torch.no_grad():
        m.decoder_pred[-1].weight.zero_()
        m.decoder_pred[-1].bias.copy_(white)
    taps = [torch.randn(1, 8, 4, 8) for _ in range(4)]
    with torch.autocast("cpu", dtype=torch.bfloat16):
        pred_fp32 = m.forward_decoder(taps)
    assert pred_fp32.dtype == torch.float32
    torch.testing.assert_close(
        pred_fp32[0, :, 0, 0], white, rtol=0, atol=1e-6
    )
    # Without fp32_decoder_pred, bfloat16 rounds white to multiples of 1/64 (error > 0.006 on green).
    m.fp32_decoder_pred = False
    with torch.autocast("cpu", dtype=torch.bfloat16):
        pred_bf16 = m.forward_decoder(taps)
    assert pred_bf16.dtype == torch.bfloat16
    assert (pred_bf16[0, :, 0, 0].float() - white).abs().max().item() > 0.005
