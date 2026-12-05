"""Region-specific direction weights with unchanged F1 and quality metrics."""

import copy
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch.nn import functional as F

from test_dual_model import instance_targets, sample_inputs, small_model
from test_stroke_regions import loss_model
from util.pen_loss import EPS, full_glyph_loss, region_pen_loss


@pytest.mark.parametrize("policy,overlap", [
    ("independent", (1.5, 1.5)), ("extra", (1.5, 1.0)), ("missing", (1.0, 1.5)),
])
def test_exact_region_and_global_values_gradients_and_denominators(policy, overlap):
    target = torch.full((3, 3, 8, 6), .4)
    pred = target.clone()
    pred[:, :, 4, :5] += torch.tensor([-.2, .2, -.002])[None, :, None]
    pred.requires_grad_()
    valid = torch.ones_like(target)
    bf = torch.zeros(3, 1, 4, 6, dtype=torch.bool)
    bf[:2, :, 0, :4] = True
    extra = torch.zeros_like(bf)
    missing = torch.zeros_like(bf)
    extra[:, :, 0, [0, 3, 4]] = True  # col4 is outside the BF union
    missing[:, :, 0, [1, 3, 4]] = True
    flags = torch.tensor([True, False, True])
    model = loss_model()
    base = full_glyph_loss(model, pred, target, valid, bf, flags, 30)
    model.bf_defect_ink_weight = model.f2_extra_ink_weight = 1.5
    model.bf_overlap_policy = policy
    new = full_glyph_loss(model, pred, target, valid, bf, flags, 30,
                          bf_extra_domain=extra, bf_missing_domain=missing)
    local_error = F.smooth_l1_loss(pred[0, :, 4, :4], target[0, :, 4, :4],
                                  reduction="none", beta=.01)
    weights = local_error.new_tensor([[1.5, 1, 1, overlap[0]],
                                      [1, 1.5, 1, overlap[1]],
                                      [1.5, 1, 1, overlap[0]]])
    expected = (local_error * weights).mean(0).sum() / (4 + EPS) / 3
    torch.testing.assert_close(new.bf_local, expected, rtol=0, atol=0)
    torch.testing.assert_close(new.bf_local, base.bf_local + new.bf_extra_boost + new.bf_missing_boost)
    torch.testing.assert_close(new.pixel, 1.5 * new.global_extra + new.global_missing)
    expected_grad = torch.autograd.grad(expected, pred, retain_graph=True)[0]
    got_grad = torch.autograd.grad(new.bf_local, pred, retain_graph=True)[0]
    torch.testing.assert_close(got_grad, expected_grad, rtol=0, atol=0)
    assert got_grad[1:].count_nonzero() == got_grad[:, :, :4].count_nonzero() == 0
    assert got_grad[0, :, 4, 4].count_nonzero() == 0
    old_grad = torch.autograd.grad(base.bf_local, pred, retain_graph=True)[0]
    torch.testing.assert_close(got_grad[0, :, 4, 2], old_grad[0, :, 4, 2], rtol=0, atol=0)
    for field in ("edge", "style", "adv"):
        torch.testing.assert_close(getattr(new, field), getattr(base, field), rtol=0, atol=0)
    empty = full_glyph_loss(model, pred, target, valid, torch.zeros_like(bf), flags, 30,
                            bf_extra_domain=extra, bf_missing_domain=missing)
    assert empty.bf_local == empty.bf_extra_boost == empty.bf_missing_boost == 0
    assert torch.autograd.grad(empty.bf_local, pred)[0].count_nonzero() == 0


def test_v63_real_dual_forward_and_f1_stage():
    base = small_model(dual=True)
    base.f1_only_epochs = 30
    new = copy.deepcopy(base)
    new.bf_extra_ink_weight = 1.0
    new.bf_defect_ink_weight = new.f2_extra_ink_weight = 1.5
    new.bf_overlap_policy = "independent"
    labels = instance_targets([True, False])
    labels.update(has_bf=torch.tensor([True, False]), stroke_reference=(None, None))
    parts = labels["voro"][:, None] == torch.arange(1, 5)[None, :, None, None]
    union = parts[:, :1]
    regions = SimpleNamespace(bf=union, bf_extra=union, bf_missing=union,
                              gen_parts=parts, gt_parts=parts, matched=labels["instance_valid"])
    inputs = sample_inputs()
    for m in (base, new):
        m.stroke_regions = Mock(return_value=regions)
    a = base(*inputs, epoch=30, no_gan=True, dual_targets=labels)
    b = new(*inputs, epoch=30, no_gan=True, dual_targets=labels)
    for key in ("L_pen", "J", "L_H", "R_pen", "E_pen", "S_pen", "E_global", "S_global"):
        torch.testing.assert_close(a[8][key], b[8][key], rtol=0, atol=0)
    torch.testing.assert_close(a[7], b[7], rtol=0, atol=0)
    delta = .5 * a[8]["R_global_extra"] + b[8]["R_BF_extra_boost"] + b[8]["R_BF_missing_boost"]
    torch.testing.assert_close(b[0] - a[0], base.dual_lambda_full * delta)
    for epoch in (0, 29):
        outputs = []
        for m in (base, new):
            torch.manual_seed(19)
            outputs.append(m(*inputs, epoch=epoch, no_gan=True, dual_targets=labels))
        for actual, expected in zip(outputs[0][:8], outputs[1][:8]):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_protocol_binds_masks_direction_and_overlap(tmp_path):
    from tools.dual_view_protocol import region_protocol
    for name in ("sdnet_model.pth", "model.pth", "model_extract.pth"):
        (tmp_path / name).write_bytes(b"teacher")
    args = SimpleNamespace(stroke_region_weights=tmp_path, bf_extra_ink_weight=1.0,
                           bf_defect_ink_weight=1.5, f2_extra_ink_weight=1.5,
                           bf_overlap_policy="independent")
    value = region_protocol(args)
    assert value["bf_defect_directional_loss"]["other_weight"] == 1
    assert value["bf_defect_directional_loss"]["missing_region_missing_weight"] == 1.5
    assert value["f2_global_directional_loss"] == {"extra_weight": 1.5, "missing_weight": 1.0}
    args.bf_overlap_policy = "extra"
    assert value != region_protocol(args)
    args.bf_extra_ink_weight = 1.5
    with pytest.raises(ValueError, match="uniform"):
        region_protocol(args)
