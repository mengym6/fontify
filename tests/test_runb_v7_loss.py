"""Regression against the regional F1 and the directional v6.3 F2 objective."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from torch.nn import functional as F

from test_dual_model import sample_inputs, small_model
from util.pen_loss import full_glyph_loss, pixel_domain, region_pen_loss
from util.v7_loss import configure_v7, mixed_objective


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
    err = F.smooth_l1_loss(p, gt, reduction="none", beta=0.01) * torch.where(p < gt, 1.5, 1.0)
    rgb_area = area.expand_as(gt)
    expect = err[rgb_area].sum() / (rgb_area.sum() + 0.01)
    torch.testing.assert_close(seen[0].pixel, expect)
    assert seen[0].edge > 0 and seen[0].style > 0
    (g,) = torch.autograd.grad(loss, p)
    assert g[rgb_area].abs().sum() > 0 and not g[~rgb_area].any()
    altered = torch.where(area, p, p.detach() + 9).requires_grad_()
    outside, _ = mixed_objective(m, altered, gt, mask, valid, 30, meta(["JT"], [has_bf]))
    torch.testing.assert_close(outside, loss, rtol=0, atol=0)


def independent_rgb(pred, gt, area, valid, modes):
    weight = torch.ones_like(pred)
    for i, mode in enumerate(modes):
        if mode != "BF":
            weight[i] = torch.where(pred[i] < gt[i], 1.5, 1.0)
    channels = (area & valid.bool()).expand_as(pred)
    error = F.smooth_l1_loss(pred, gt, reduction="none", beta=0.01)
    return (weight * error * channels).sum() / (channels.sum() + 0.01)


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
    want = independent_rgb(p, gt, area, valid, modes)
    torch.testing.assert_close(loss, want, rtol=2e-6, atol=1e-7)
    (grad,) = torch.autograd.grad(loss, p)
    (expected_grad,) = torch.autograd.grad(want, p)
    torch.testing.assert_close(grad, expected_grad, rtol=1e-6, atol=1e-8)
    per_glyph = torch.stack(
        [
            independent_rgb(p[i : i + 1], gt[i : i + 1], area[i : i + 1], valid[i : i + 1], [mode])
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
    expected_rgb = independent_rgb(p, gt, area, valid, modes)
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
                bf_extra_domain=d.bf_extra,
                bf_missing_domain=d.bf_missing,
            )
        nonrgb.append(
            torch.stack(
                (
                    m.style_weight * term.style,
                    m.get_dynamic_loss_weights(30)[1] * term.edge,
                    term.bf_local,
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
