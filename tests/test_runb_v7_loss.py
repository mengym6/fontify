"""Unit tests for v7.6 patch/pixel routing, YingXu124 style, uniform RGB, asym Local BF & smooth MS Edge."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from torch.nn import functional as F

from test_dual_model import sample_inputs, small_model
from util.lr_decay import get_layer_id_for_vit, param_groups_lrd
from util.pen_loss import (
    local_bf_loss,
    pixel_domain,
    smooth_multiscale_edge_loss,
    uniform_rgb_loss,
    vgg_style_per_sample,
)
from util.v7_loss import (
    BF_WEIGHT_FINAL,
    bf_local_weight,
    configure_v7,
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


def layout(modes, *, pixel=False):
    im, gt, masks, valid = sample_inputs(len(modes))
    if pixel:
        b, _, h, w = gt.shape
        pm = torch.zeros((b, h, w), dtype=torch.bool)
        for i, mode in enumerate(modes):
            if mode == "FULL":
                pm[i, h // 2 :] = True
            elif mode == "JT":
                pm[i, h // 2 + 2 : h - 2, 2 : w - 2] = True
            else:
                pm[i, ::2, :] = True
        return im, gt, pm, valid
    for i, mode in enumerate(modes):
        if mode == "FULL":
            masks[i].zero_()
            masks[i, 4:] = True
        elif mode == "JT":
            masks[i].zero_()
            masks[i, 5:7, 1:3] = True
    return im, gt, masks, valid


def meta(modes, has=None, *, win_mode=None, win_bf=None, world_size=1):
    d = dict(
        mode=modes,
        has_bf=torch.tensor(has if has is not None else [True] * len(modes)),
        stroke_reference={"target": list(range(len(modes)))},
        world_size=world_size,
    )
    if win_mode is not None:
        d["win_mode_count"] = torch.tensor(win_mode)
    if win_bf is not None:
        d["win_bf_active_count"] = torch.tensor(win_bf)
    return d


def model_and_teacher(*, min_support=1):
    def teacher(p, t, labels):
        assert not torch.is_grad_enabled() and not p.requires_grad
        assert labels["has_bf"].tolist() == [True]
        return domain(p)

    teacher = Mock(side_effect=teacher)
    model = configure_v7(small_model(), teacher)
    model.bf_min_support_pixels = min_support
    return model, teacher


def _norm_rgb(gray01):
    mean = torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
    std = torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)
    return (gray01 - mean) / std


@pytest.mark.parametrize("modes", [["BF"], ["JT"], ["FULL"], ["BF", "JT", "FULL"]])
@pytest.mark.parametrize("epoch", [0, 30])
@pytest.mark.parametrize("pixel", [False, True])
def test_one_encoder_decoder_pixel_and_patch_masks_no_disabled_networks(modes, epoch, pixel):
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
    im, gt, mask, valid = layout(modes, pixel=pixel)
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


def test_jt_decouples_teacher_composite_from_yingxu124_full_canvas_vgg_style():
    m, teacher = model_and_teacher()
    _, gt, mask, valid = layout(["JT"], pixel=True)
    p = (gt + torch.tensor([-0.08, 0.12, -0.04])[None, :, None, None]).requires_grad_()
    area = pixel_domain(mask, gt, m.patch_size)

    # 1) With style_weight=0, RGB / Edge / Local BF must have strictly zero gradient outside mask.
    m.style_weight = 0.0
    loss_no_style, _ = mixed_objective(m, p, gt, mask, valid, 30, meta(["JT"], [True]))
    teacher.assert_called_once()
    torch.testing.assert_close(teacher.call_args.args[0], torch.where(area, p, gt))
    (g_no_style,) = torch.autograd.grad(loss_no_style, p, retain_graph=True)
    assert g_no_style[area.expand_as(g_no_style)].abs().sum() > 0
    assert not g_no_style[~area.expand_as(g_no_style)].any()

    # 2) With style_weight>0, VGG Style composites unmasked pixels from GT so gradient outside mask stays strictly zero.
    m.style_weight = 14.73
    loss_with_style, _ = mixed_objective(m, p, gt, mask, valid, 30, meta(["JT"], [True]))
    style_comp = torch.where(area, p, gt.detach())
    expected_style = 14.73 * vgg_style_per_sample(m, style_comp, gt).mean()
    torch.testing.assert_close(loss_with_style - loss_no_style, expected_style, rtol=1e-6, atol=1e-7)
    (g_style_only,) = torch.autograd.grad(loss_with_style - loss_no_style, p)
    (g_ref_style,) = torch.autograd.grad(expected_style, p)
    torch.testing.assert_close(g_style_only, g_ref_style, rtol=1e-6, atol=1e-7)
    assert not g_style_only[~area.expand_as(g_style_only)].any()


def test_uniform_rgb_loss_keeps_symmetric_fg_bg_weight_and_decouples_sample_area():
    # Build two glyphs with 10% ink vs 50% ink and different masked support sizes.
    gt_gray = torch.ones((2, 1, 10, 10))
    gt_gray[0, :, 0, :] = 0.0  # 10% ink, 90% white
    gt_gray[1, :, :5, :] = 0.0  # 50% ink, 50% white
    gt = _norm_rgb(gt_gray)
    # Give identical +0.5 error everywhere in linear SmoothL1 tail (beta=0.01).
    p = (gt + 0.5).requires_grad_()
    sup = torch.zeros((2, 3, 10, 10), dtype=torch.bool)
    sup[0, :, :, :] = True  # 100 pixels
    sup[1, :, :4, :5] = True  # 20 pixels (5x smaller support)
    loss = uniform_rgb_loss(p, gt, sup, beta=0.01)

    want = F.smooth_l1_loss(torch.tensor(0.5), torch.tensor(0.0), beta=0.01)
    torch.testing.assert_close(loss[0], want, rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(loss[1], want, rtol=1e-6, atol=1e-7)

    # Every masked FG pixel and BG pixel on sample 0 MUST carry identical per-pixel gradient (1:1)!
    (g,) = torch.autograd.grad(loss[0], p)
    fg_pixel_grad = g[0, :, 0, 0].abs().mean()
    bg_pixel_grad = g[0, :, 5, 5].abs().mean()
    torch.testing.assert_close(fg_pixel_grad, bg_pixel_grad, rtol=1e-6, atol=1e-7)


def test_local_bf_uses_full_area_denominator_min_support_guard_and_5_plus_5_warmup():
    m, _ = model_and_teacher(min_support=1)
    assert bf_local_weight(m, 0) == 0.0
    assert bf_local_weight(m, 4) == 0.0
    assert bf_local_weight(m, 5) == 0.0
    assert bf_local_weight(m, 7) == pytest.approx(0.4 * BF_WEIGHT_FINAL)
    assert bf_local_weight(m, 10) == pytest.approx(BF_WEIGHT_FINAL)
    assert bf_local_weight(m, 30) == pytest.approx(BF_WEIGHT_FINAL)

    # Full-area denominator verification: denominator is total valid area (64 px), so shrinking
    # stroke union NEVER blows up per-pixel gradients, while boosted defect pixels stay 1.5x.
    gt = torch.zeros((1, 3, 8, 8))
    p = (gt - 0.3).requires_grad_()  # extra_ink everywhere (p < gt)
    valid = torch.ones_like(gt)
    bf = torch.zeros((1, 1, 8, 8), dtype=torch.bool)
    bf[:, :, :4, :4] = True  # 16 pixels out of 64 valid pixels
    extra = torch.zeros_like(bf)
    extra[:, :, :2, :4] = True  # 8 boosted pixels (1.5x), 8 normal pixels (1.0x)
    missing = torch.zeros_like(bf)
    loss_ps, active = local_bf_loss(
        p,
        gt,
        valid,
        bf,
        torch.tensor([True]),
        bf_extra_domain=extra,
        bf_missing_domain=missing,
        defect_k=1.5,
        beta=0.01,
        min_support_pixels=10,
        norm_mode="full",
    )
    assert active.item() is True
    const_err = F.smooth_l1_loss(torch.tensor(-0.3), torch.tensor(0.0), beta=0.01)
    expected_full = const_err * ((8.0 * 1.5 + 8.0 * 1.0) / 64.0)
    torch.testing.assert_close(loss_ps[0], expected_full, rtol=1e-6, atol=1e-7)
    (g,) = torch.autograd.grad(loss_ps[0], p)
    torch.testing.assert_close(g[0, 0, 0, 0] / g[0, 0, 3, 0], g.new_tensor(1.5), rtol=1e-5, atol=1e-6)
    assert not g[:, :, 4:, :].any()

    # Asymmetric full-area Local BF verification: extra_defect_k=1.0 keeps extra-ink gentle
    # while missing_defect_k=4.0 boosts missing-stroke recall 4.0x over matched pixels.
    gt_asym = torch.zeros((1, 3, 8, 8))
    p_asym = torch.zeros((1, 3, 8, 8))
    p_asym[:, :, :2, :4] = -0.3  # extra ink (p < gt) in extra_domain
    p_asym[:, :, 2:4, :4] = 0.3  # missing ink (p > gt) in missing_domain
    p_asym.requires_grad_()
    miss_dom = torch.zeros_like(bf)
    miss_dom[:, :, 2:4, :2] = True  # 4 missing pixels (4.0x) vs 4 normal pixels (1.0x)
    loss_asym, active_asym = local_bf_loss(
        p_asym,
        gt_asym,
        valid,
        bf,
        torch.tensor([True]),
        bf_extra_domain=extra,
        bf_missing_domain=miss_dom,
        extra_defect_k=1.0,
        missing_defect_k=4.0,
        beta=0.01,
        min_support_pixels=10,
        norm_mode="full",
    )
    assert active_asym.item() is True
    (g_asym,) = torch.autograd.grad(loss_asym[0], p_asym)
    # Extra-ink pixel (0,0) has 1.0x magnitude equal to normal matched pixel (2,3).
    torch.testing.assert_close(
        g_asym[0, 0, 0, 0].abs(), g_asym[0, 0, 2, 3].abs(), rtol=1e-5, atol=1e-6
    )
    # Missing-stroke pixel (2,0) has exact 4.0x magnitude of normal matched pixel (2,3).
    torch.testing.assert_close(
        g_asym[0, 0, 2, 0].abs() / g_asym[0, 0, 2, 3].abs(),
        g_asym.new_tensor(4.0),
        rtol=1e-5,
        atol=1e-6,
    )

    # Legacy union denominator option still returns exact const_err when requested explicitly.
    loss_union, active_union = local_bf_loss(
        p,
        gt,
        valid,
        bf,
        torch.tensor([True]),
        bf_extra_domain=extra,
        bf_missing_domain=missing,
        defect_k=1.5,
        beta=0.01,
        min_support_pixels=10,
        norm_mode="union",
    )
    assert active_union.item() is True
    torch.testing.assert_close(loss_union[0], const_err, rtol=1e-6, atol=1e-7)

    # Minimum support guard: 16 < 64 => cleanly zeroed with zero gradient.
    loss_small, active_small = local_bf_loss(
        p,
        gt,
        valid,
        bf,
        torch.tensor([True]),
        bf_extra_domain=extra,
        bf_missing_domain=missing,
        defect_k=1.5,
        beta=0.01,
        min_support_pixels=64,
        norm_mode="full",
    )
    assert active_small.item() is False and loss_small[0].item() == 0.0


def test_smooth_multiscale_edge_loss_penalizes_sawtooth_and_checkerboard_and_respects_support():
    # Sharp black vertical stroke on white background (32x32).
    gt_gray = torch.ones((1, 1, 32, 32))
    gt_gray[:, :, 8:24, 12:18] = 0.0
    gt = _norm_rgb(gt_gray)

    # Exact match gives strictly zero loss.
    sup = torch.ones((1, 1, 32, 32), dtype=torch.bool)
    assert smooth_multiscale_edge_loss(gt, gt, sup).item() == pytest.approx(0.0, abs=1e-7)

    # 1px sawtooth serration along stroke boundary MUST incur strictly positive loss & gradient.
    saw_gray = gt_gray.clone()
    saw_gray[:, :, 8:24:2, 11] = 0.0  # alternating 1px teeth sticking out along left edge
    p_saw = _norm_rgb(saw_gray).requires_grad_()
    loss_saw = smooth_multiscale_edge_loss(p_saw, gt, sup)
    assert loss_saw.item() > 1e-3
    (g_saw,) = torch.autograd.grad(loss_saw[0], p_saw)
    # Gradient on protruding black teeth (0.0 vs white 1.0) is strictly negative (pushes teeth back to white).
    assert g_saw[:, :, 8:24:2, 11].mean().item() < -5e-5

    # 2px alternating checkerboard (Sobel [-1,0,1] nullspace) MUST incur strong positive loss!
    y, x = torch.meshgrid(torch.arange(32), torch.arange(32), indexing="ij")
    checker = ((x + y) % 2).float().view(1, 1, 32, 32)
    flat_white = torch.ones((1, 1, 32, 32))
    loss_chk = smooth_multiscale_edge_loss(_norm_rgb(checker), _norm_rgb(flat_white), sup)
    assert loss_chk.item() > 0.15

    # Masked support: zero gradient strictly outside support.
    partial_sup = torch.zeros_like(sup)
    partial_sup[:, :, 8:24, 10:20] = True
    p2 = _norm_rgb(saw_gray).requires_grad_()
    loss2 = smooth_multiscale_edge_loss(p2, gt, partial_sup)
    (g2,) = torch.autograd.grad(loss2[0], p2)
    assert g2[partial_sup.expand_as(g2)].abs().sum() > 0
    assert not g2[~partial_sup.expand_as(g2)].any()


def test_window_weighting_is_exact_across_batch_size_and_accumulation_splits():
    # 4-sample window: 2 BF + 1 JT(dual) + 1 FULL(has_bf).
    m, _ = model_and_teacher(min_support=1)
    m.mode_weights = {"BF": 0.5, "JT": 0.1, "FULL": 0.4}
    modes = ["BF", "BF", "JT", "FULL"]
    has = [True, True, True, True]
    win_m = [2, 2, 1, 1]
    win_bf = [2, 2, 2, 2]
    im, gt, mask, valid = layout(modes, pixel=True)
    p_full = (gt + 0.25 * torch.randn_like(gt)).requires_grad_()

    # Single combined forward over the entire 4-sample window.
    loss_all, _ = mixed_objective(
        m,
        p_full,
        gt,
        mask,
        valid,
        epoch=30,
        batch=meta(modes, has, win_mode=win_m, win_bf=win_bf, world_size=1),
    )
    (g_all,) = torch.autograd.grad(loss_all, p_full)

    # Split into 2 microbatches of size 2 across world_size=2 (averaged by DDP all_reduce).
    g_split = torch.zeros_like(p_full)
    loss_split = 0.0
    for sl in (slice(0, 2), slice(2, 4)):
        p_sub = p_full.detach()[sl].requires_grad_()
        b_sub = meta(
            modes[sl],
            has[sl],
            win_mode=win_m[sl],
            win_bf=win_bf[sl],
            world_size=2,
        )
        l_sub, _ = mixed_objective(m, p_sub, gt[sl], mask[sl], valid[sl], epoch=30, batch=b_sub)
        (g_sub,) = torch.autograd.grad(l_sub, p_sub)
        # DDP AVG divides summed rank gradients by world_size=2.
        g_split[sl] = g_sub / 2.0
        loss_split += l_sub.item() / 2.0

    assert loss_split == pytest.approx(loss_all.item(), rel=1e-6, abs=1e-7)
    torch.testing.assert_close(g_split, g_all, rtol=1e-6, atol=1e-7)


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

    ln = LayerNorm2D(8)
    x = torch.randn(2, 8, 4, 4) * 10.0 + 50.0
    ref_ln = ln(x)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out_ln = ln(x)
    assert out_ln.dtype == torch.float32
    torch.testing.assert_close(out_ln, ref_ln, rtol=1e-6, atol=1e-6)

    m, _ = model_and_teacher()
    assert m.fp32_decoder_pred is True
    white = torch.tensor((2.2489083, 2.4285715, 2.6400001))
    with torch.no_grad():
        m.decoder_pred[-1].weight.zero_()
        m.decoder_pred[-1].bias.copy_(white)
    taps = [torch.randn(1, 8, 4, 8) for _ in range(4)]
    with torch.autocast("cpu", dtype=torch.bfloat16):
        pred_fp32 = m.forward_decoder(taps)
    assert pred_fp32.dtype == torch.float32
    torch.testing.assert_close(pred_fp32[0, :, 0, 0], white, rtol=0, atol=1e-6)
    m.fp32_decoder_pred = False
    with torch.autocast("cpu", dtype=torch.bfloat16):
        pred_bf16 = m.forward_decoder(taps)
    assert pred_bf16.dtype == torch.bfloat16
    assert (pred_bf16[0, :, 0, 0].float() - white).abs().max().item() > 0.005


# ---------------------------------------------------------------- v7.7 auxiliary terms
def _norm_gray(gray01):
    """[B,1,H,W] gray in [0,1] -> ImageNet-normalized RGB with that luma."""
    mean = torch.tensor((0.485, 0.456, 0.406))[None, :, None, None]
    std = torch.tensor((0.229, 0.224, 0.225))[None, :, None, None]
    return (gray01.expand(-1, 3, -1, -1) - mean) / std


def _strokes():
    g = torch.ones(1, 1, 64, 64)
    g[..., 10:12, 4:60] = 0.0  # thin horizontal stroke, 2 px
    g[..., 30:50, 4:60] = 0.0  # thick horizontal stroke, 20 px
    return g


def test_binary_skeleton_covers_thin_and_thick_strokes_once_per_length():
    from util.pen_loss import binary_skeleton

    ink = (_strokes() < 0.5).float()
    skel = binary_skeleton(ink)
    thin, thick = skel[..., 8:14, :].sum(), skel[..., 28:52, :].sum()
    assert thin > 0 and thick > 0
    assert (skel * (1 - ink)).sum() == 0  # skeleton never leaves GT ink
    # width-normalized: the 20 px stroke contributes the same order of skeleton length, not 10x
    assert thick / thin < 3.0


def test_skeleton_recall_zero_when_perfect_and_penalizes_missing_thin_stroke_only_inside_support():
    from util.pen_loss import skeleton_recall_loss

    gt = _norm_gray(_strokes())
    sup = torch.ones(1, 1, 64, 64, dtype=torch.bool)
    assert skeleton_recall_loss(gt, gt, sup).item() == pytest.approx(0.0, abs=1e-5)
    miss_thin = _strokes()
    miss_thin[..., 10:12, :] = 1.0
    pred = _norm_gray(miss_thin).requires_grad_(True)
    loss = skeleton_recall_loss(pred, gt, sup)
    assert loss.item() > 0.2  # thin stroke is a large share of skeleton length
    loss.sum().backward()
    g = pred.grad.abs().sum(1)
    assert g[..., 10:12, 4:60].sum() > 0 and g[..., 0:8, :].sum() == 0  # no push on background
    half = sup.clone()
    half[..., :20, :] = False
    pred2 = _norm_gray(miss_thin).requires_grad_(True)
    skeleton_recall_loss(pred2, gt, half).sum().backward()
    assert pred2.grad[..., :20, :].abs().sum() == 0


def test_vgg_content_composite_keeps_gradients_inside_support():
    from util.pen_loss import vgg_content_per_sample

    class TinyVGG(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.c = torch.nn.Conv2d(3, 4, 3, padding=1)

        def forward(self, x):
            y = self.c(x)
            return [y, y * 2, y * 3, y * 4, y * 5]

    model = SimpleNamespace(vgg_loss=SimpleNamespace(vgg=TinyVGG(), weights=[1.0] * 5))
    gt = torch.randn(2, 3, 16, 16)
    pred = torch.randn(2, 3, 16, 16, requires_grad=True)
    sup = torch.zeros(2, 1, 16, 16, dtype=torch.bool)
    sup[..., 4:12, 4:12] = True
    out = vgg_content_per_sample(model, pred, gt, sup, layers=4)
    assert out.shape == (2,)
    out.sum().backward()
    assert pred.grad[..., :4, :].abs().sum() == 0 and pred.grad[..., 4:12, 4:12].abs().sum() > 0
    assert vgg_content_per_sample(model, gt, gt, sup).abs().max() == 0


def test_zero_aux_weights_reproduce_v76_objective_and_aux_parts_join_total():
    m, teacher = model_and_teacher()
    im, gt, mask, valid = layout(["FULL", "JT"])
    gt[:, :, gt.shape[2] // 2 :, ::2] = _norm_gray(torch.zeros(1, 1, 1, 1))  # GT ink columns
    m.skeleton_min_pixels = 1
    p = torch.randn_like(gt)
    parts = []
    base, _ = mixed_objective(m, p, gt, mask, valid, 30, meta(["FULL", "JT"], [True, True]),
                              part_sums=parts)
    assert parts[0][4:].abs().max() == 0
    m.skeleton_weight, m.content_weight = 0.5, 0.0
    parts2 = []
    with_skel, _ = mixed_objective(m, p, gt, mask, valid, 30, meta(["FULL", "JT"], [True, True]),
                                   part_sums=parts2)
    assert parts2[0][4] > 0
    assert with_skel.item() == pytest.approx(float(parts2[0].sum()), rel=1e-5)
    assert with_skel.item() == pytest.approx(base.item() + float(parts2[0][4]), rel=1e-5)


def test_full40_mode_cycle_ratios():
    from train_runb_v7 import MODE_CYCLES, mode_ratios

    r = mode_ratios(MODE_CYCLES["full40"])
    assert r == {"BF": 0.4, "JT": 0.2, "FULL": 0.4}
    assert mode_ratios(MODE_CYCLES["bf70"]) == pytest.approx({"BF": 0.7, "JT": 0.2, "FULL": 0.1})


def test_blur_pyramid_tolerates_small_shift_and_points_gradient_inside_support():
    from util.pen_loss import blur_pyramid_loss

    gt_g = torch.ones(1, 1, 64, 64)
    gt_g[..., 20:24, 8:56] = 0.0
    near, far = torch.ones_like(gt_g), torch.ones_like(gt_g)
    near[..., 22:26, 8:56] = 0.0  # 2 px off
    far[..., 44:48, 8:56] = 0.0  # 24 px off
    gt, sup = _norm_gray(gt_g), torch.ones(1, 1, 64, 64, dtype=torch.bool)
    l_near = blur_pyramid_loss(_norm_gray(near), gt, sup)
    l_far = blur_pyramid_loss(_norm_gray(far), gt, sup)
    assert blur_pyramid_loss(gt, gt, sup).item() == pytest.approx(0.0, abs=1e-6)
    assert 0 < l_near.item() < 0.5 * l_far.item()
    half = sup.clone()
    half[..., :, :32] = False
    p = _norm_gray(far).requires_grad_(True)
    blur_pyramid_loss(p, gt, half).sum().backward()
    assert p.grad[..., :, :32].abs().sum() == 0 and p.grad[..., :, 32:].abs().sum() > 0


def test_adversarial_part_and_schedule_with_attached_discriminator():
    from util.v7_gan import PatchDiscriminator, attach_discriminator, discriminator_hinge
    from util.v7_loss import adv_schedule

    m, _ = model_and_teacher()
    assert adv_schedule(m, 5) == 0.0  # no discriminator => off
    m.adv_weight, m.adv_start_epoch, m.adv_ramp_epochs = 0.1, 1, 2
    disc = PatchDiscriminator(width=8)
    attach_discriminator(m, disc)
    assert "_v7_disc" not in dict(m.named_modules()) and not any(
        n.startswith("_v7_disc") for n, _ in m.named_parameters()
    )
    assert [adv_schedule(m, e) for e in (0, 1, 2, 3)] == pytest.approx([0.0, 0.05, 0.1, 0.1])
    # Spatial size large enough for the 5-layer PatchGAN.
    gt = torch.randn(1, 3, 64, 32)
    im = torch.randn_like(gt)
    p = torch.randn_like(gt, requires_grad=True)
    mask = torch.zeros(1, 64, 32, dtype=torch.bool)
    mask[:, 32:] = True  # pixel mask: whole lower glyph (FULL)
    from util.v7_loss import single_forward  # noqa: F401  (routing sanity)
    from util.v7_loss import mixed_objective as mo

    parts0 = []
    mo(m, p, gt, mask, torch.ones_like(gt), 0, {**meta(["FULL"], [False]), "_image": im},
       part_sums=parts0)
    assert parts0[0][7] == 0
    u_before = [b.clone() for n, b in disc.named_buffers() if n.endswith("_u")]
    parts = []
    loss, _ = mo(m, p, gt, mask, torch.ones_like(gt), 2,
                 {**meta(["FULL"], [False]), "_image": im}, part_sums=parts)
    assert parts[0][7] != 0
    loss.backward()
    assert p.grad[:, :, 32:].abs().sum() > 0
    assert all(dp.grad is None for dp in disc.parameters())
    assert all(torch.equal(a, b) for a, b in zip(
        u_before, [b for n, b in disc.named_buffers() if n.endswith("_u")]
    ))
    d_loss, _, _ = discriminator_hinge(disc, im[:, :, 32:], gt[:, :, 32:], p[:, :, 32:])
    assert torch.isfinite(d_loss)
    d_loss.backward()
    assert any(dp.grad is not None and dp.grad.abs().sum() > 0 for dp in disc.parameters())


def test_progressive_decoder_shape_fp32_head_and_linear_encoder_transfer():
    import models_train

    lin = models_train.Fontify(
        img_size=(32, 16), patch_size=4, embed_dim=16, depth=12,
        num_heads=2, use_abs_pos=False, decoder_embed_dim=8, decoder_type="linear",
    )
    prog = models_train.Fontify(
        img_size=(32, 16), patch_size=4, embed_dim=16, depth=12,
        num_heads=2, use_abs_pos=False, decoder_embed_dim=8, decoder_type="progressive",
    )
    assert prog.decoder_embed is None and prog.decoder_pred is None
    assert prog.progressive_decoder is not None
    # Transfer encoder weights from linear checkpoint with zero unexpected keys.
    filtered = {
        k: v for k, v in lin.state_dict().items()
        if not k.startswith(("decoder_embed.", "decoder_pred."))
    }
    missing, unexpected = prog.load_state_dict(filtered, strict=False)
    assert not unexpected and missing and all(k.startswith("progressive_decoder.") for k in missing)
    im = torch.randn(2, 3, 32, 16)
    gt = torch.randn(2, 3, 32, 16)
    mask = prog.full_target_mask(im)
    prog.fp32_decoder_pred = True
    out = prog.forward_decoder(prog.forward_encoder(im, gt, mask))
    assert out.shape == (2, 3, 32, 16) and out.dtype == torch.float32 and torch.isfinite(out).all()
    out.square().mean().backward()
    assert prog.progressive_decoder.head[-1].weight.grad.abs().sum() > 0


def test_skeleton_tube_radius_zero_restricts_loss_to_centerline():
    from util.pen_loss import skeleton_recall_loss

    gt = torch.full((1, 3, 64, 64), 2.2)  # white background in ImageNet space
    gt[:, :, 24:40, 12:52] = -2.0  # 16px thick black horizontal stroke
    sup = torch.ones((1, 1, 64, 64), dtype=torch.bool)
    # Centerline is black (-2.0), but adjacent +-1px rows are white (+2.2): radius=0 -> ~0, radius=1 -> >0.
    pred = gt.clone()
    pred[:, :, 30:34, 12:52] = 2.2
    pred[:, :, 31:33, 12:52] = -2.0
    l0 = skeleton_recall_loss(pred, gt, sup, tube_radius=0)
    l1 = skeleton_recall_loss(pred, gt, sup, tube_radius=1)
    assert torch.isfinite(l0) and torch.isfinite(l1) and l0.item() < l1.item()
