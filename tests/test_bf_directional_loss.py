"""Directional BF loss must change only F2 local reconstruction."""

import copy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch.nn import functional as F

from test_dual_model import instance_targets, sample_inputs, small_model
from test_stroke_regions import loss_model
from util.pen_loss import EPS, full_glyph_loss, region_pen_loss


@pytest.mark.parametrize("k", [1.0, 1.5])
def test_directional_values_gradients_and_shared_denominator(k):
    # Opposite errors within RGB, tiny errors inside Smooth L1's quadratic part,
    # gray GT, exact matches, unlabelled glyph and empty support.
    target = torch.full((3, 3, 8, 4), 0.4)
    pred = target.clone()
    pred[0, :, 4, 0] += torch.tensor([-0.2, 0.2, -0.002])
    pred[0, :, 4, 1] += torch.tensor([0.002, 0.0, -0.4])
    pred[1] -= 0.2
    pred.requires_grad_()
    bf = torch.zeros(3, 1, 4, 4, dtype=torch.bool)
    bf[:2, :, 0, :3] = True  # includes an exact-match pixel in the denominator
    flags = torch.tensor([True, False, True])
    valid = torch.ones_like(target)
    model = loss_model()
    model.bf_extra_ink_weight = k
    terms = full_glyph_loss(model, pred, target, valid, bf, flags, 30)
    error = F.smooth_l1_loss(pred[0, :, 4, :3], target[0, :, 4, :3],
                           reduction="none", beta=0.01)
    over = pred[0, :, 4, :3] < target[0, :, 4, :3]
    expected = torch.where(over, k * error, error).mean(0).sum() / (3 + EPS) / 3
    torch.testing.assert_close(terms.bf_local, expected, rtol=0, atol=0)
    torch.testing.assert_close(terms.bf_local, k * terms.bf_extra + terms.bf_missing)
    grad = torch.autograd.grad(terms.bf_local, pred, retain_graph=True)[0]
    reference = torch.autograd.grad(expected, pred)[0]
    torch.testing.assert_close(grad, reference, rtol=0, atol=0)
    assert grad[1:].count_nonzero() == grad[:, :, :4].count_nonzero() == 0
    assert grad[0, 0, 4, 0].item() == pytest.approx(-k / 27)
    assert grad[0, 1, 4, 0].item() == pytest.approx(1 / 27)


def test_k_one_is_exact_legacy_and_other_terms_do_not_change():
    torch.manual_seed(41)
    pred = torch.randn(2, 3, 32, 16, requires_grad=True)
    target = torch.randn_like(pred)
    valid = torch.ones_like(pred)
    bf = torch.rand(2, 1, 16, 16) > 0.4
    flags = torch.tensor([True, True])
    model = loss_model()
    base = full_glyph_loss(model, pred, target, valid, bf, flags, 30)
    error = F.smooth_l1_loss(pred[:, :, 16:], target[:, :, 16:],
                           reduction="none", beta=0.01).mean(1, True)
    old = ((error * bf).sum((1, 2, 3)) / (bf.sum((1, 2, 3)) + EPS)).mean()
    torch.testing.assert_close(base.bf_local, old, rtol=0, atol=0)
    torch.testing.assert_close(torch.autograd.grad(base.bf_local, pred, retain_graph=True)[0],
                               torch.autograd.grad(old, pred, retain_graph=True)[0], rtol=0, atol=0)
    support = valid[:, :1].bool()
    first = region_pen_loss(model, pred, target, support, valid, 30)
    model.bf_extra_ink_weight = 1.5
    changed = full_glyph_loss(model, pred, target, valid, bf, flags, 30)
    for name in ("pixel", "style", "edge", "adv"):
        torch.testing.assert_close(getattr(base, name), getattr(changed, name), rtol=0, atol=0)
    for a, b in zip(first, region_pen_loss(model, pred, target, support, valid, 30)):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    torch.testing.assert_close(changed.total - base.total, 0.5 * base.bf_extra)
    empty = full_glyph_loss(model, pred, target, valid, torch.zeros_like(bf), flags, 30)
    assert empty.bf_local == empty.bf_extra == empty.bf_missing == 0
    assert torch.autograd.grad(empty.bf_local, pred)[0].count_nonzero() == 0


def test_real_dual_forward_changes_only_local_bf():
    base = small_model(dual=True)
    base.f1_only_epochs = 30
    model = copy.deepcopy(base)
    model.bf_extra_ink_weight = 1.5
    labels = instance_targets([True, False])
    labels.update(has_bf=torch.tensor([True, False]), stroke_reference=(None, None))
    parts = labels["voro"][:, None] == torch.arange(1, 5)[None, :, None, None]
    regions = SimpleNamespace(bf=parts[:, :1], gen_parts=parts, gt_parts=parts,
                              matched=labels["instance_valid"])
    inputs = sample_inputs()
    for m in (base, model):
        m.stroke_regions = Mock(return_value=regions)
    a = base(*inputs, epoch=30, no_gan=True, dual_targets=labels)
    b = model(*inputs, epoch=30, no_gan=True, dual_targets=labels)
    for key in ("L_pen", "J", "L_H", "R_pen", "E_pen", "S_pen",
                "R_global", "E_global", "S_global"):
        torch.testing.assert_close(a[8][key], b[8][key], rtol=0, atol=0)
    torch.testing.assert_close(a[7], b[7], rtol=0, atol=0)
    delta = base.dual_lambda_full * 0.5 * a[8]["R_BF_extra"]
    torch.testing.assert_close(b[0] - a[0], delta)
    for m in (base, model):
        torch.manual_seed(9)
        output = m(*inputs, epoch=29, no_gan=True, dual_targets=labels)
        if m is base:
            before = output
        else:
            for actual, expected in zip(output[:8], before[:8]):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_protocol_binds_direction_and_rejects_invalid_weight(tmp_path):
    from tools.dual_view_protocol import region_protocol

    for name in ("sdnet_model.pth", "model.pth", "model_extract.pth"):
        (tmp_path / name).write_bytes(b"teacher")
    args = SimpleNamespace(stroke_region_weights=tmp_path)
    legacy = region_protocol(args)
    args.bf_extra_ink_weight = 1.0
    assert region_protocol(args) == legacy
    args.bf_extra_ink_weight = 1.5
    changed = region_protocol(args)
    assert changed.pop("bf_directional_loss")["extra_weight"] == 1.5
    assert changed == legacy
    for invalid in (0, -1, float("nan"), float("inf")):
        args.bf_extra_ink_weight = invalid
        with pytest.raises(ValueError, match="bf_extra_ink_weight"):
            region_protocol(args)


def test_fixed_remeasurement_preserves_coefficients(monkeypatch, tmp_path):
    import json
    import tools.dual_view_protocol as protocol
    import tools.dual_gradient_probe as probe

    weights = dict(lambda_full=0.5778, w_j=1.5126, w_h=3.5841,
                   coef=dict(centroid=1.36, logsigma=0.65, shape=1.0))
    hashes = {key: "a" * 64 for key in (
        "parent_checkpoint_sha256", "sample_manifest_sha256",
        "train_manifest_sha256", "target_cache_sha256")}
    hashes["stroke_regions"] = {"bf_directional_loss": {"extra_weight": 1.5}}
    prior = {**weights, **hashes, "stroke_regions": {}}
    args = SimpleNamespace(prior_calibration="prior", samples="samples",
                           checkpoint="warm", device="cpu", seed=0,
                           stroke_region_weights="teacher", data_path="data",
                           bf_extra_ink_weight=1.5, output=str(tmp_path / "new.json"))
    model = SimpleNamespace(enable_stroke_regions=Mock(), enable_dual_losses=Mock())
    monkeypatch.setattr(protocol, "validate_calibration", lambda _: prior)
    monkeypatch.setattr(protocol, "current_hashes", lambda _: hashes)
    monkeypatch.setattr(protocol, "check_samples", lambda *_: {"fixed": True})
    monkeypatch.setattr(protocol, "check_eval_inputs", lambda *_: None)
    monkeypatch.setattr(protocol, "read_json", lambda _: {"status": "validated", **hashes})
    monkeypatch.setattr(protocol, "build_dataset", lambda _: "dataset")
    monkeypatch.setattr(protocol, "load_dual_model", lambda *_: (model, {"dual_warmup": hashes}))
    monkeypatch.setattr(protocol, "sha256_file", lambda _: "b" * 64)
    measure = Mock(return_value=[{"measured": True}])
    monkeypatch.setattr(probe, "measure_batches", measure)
    monkeypatch.setattr(protocol, "weight_summary", lambda *_: {
        group: {module: {"norms": {"base": {"mean": 2.0}}}
                for module in ("vit", "decoder")}
        for group in ("jt", "bf_only", "mixed")})
    protocol.remeasure_fixed(args)
    value = json.loads(Path(args.output).read_text())
    assert {key: value[key] for key in weights} == weights
    assert value["ratio_targets_enforced"] is False
    assert model.bf_extra_ink_weight == 1.5
    measure.assert_called_once()
    prior["train_manifest_sha256"] = "c" * 64
    with pytest.raises(ValueError, match="fixed coefficient input changed"):
        protocol.remeasure_fixed(args)


def test_v63_global_weight_does_not_change_unconfigured_local_or_f1():
    torch.manual_seed(63)
    pred = torch.randn(2, 3, 32, 16, requires_grad=True)
    target = torch.randn_like(pred)
    valid = torch.ones_like(pred)
    valid[0, :, 16:20] = 0
    bf = torch.rand(2, 1, 16, 16) > .5
    flags = torch.tensor([True, False])
    model = loss_model()
    base = full_glyph_loss(model, pred, target, valid, bf, flags, 30)
    first = region_pen_loss(model, pred, target, valid[:, :1].bool(), valid, 30)
    model.f2_extra_ink_weight = 1.5
    changed = full_glyph_loss(model, pred, target, valid, bf, flags, 30)
    torch.testing.assert_close(changed.pixel, 1.5 * base.global_extra + base.global_missing)
    torch.testing.assert_close(changed.total - base.total, .5 * base.global_extra)
    for field in ("bf_local", "style", "edge"):
        torch.testing.assert_close(getattr(changed, field), getattr(base, field), rtol=0, atol=0)
    for actual, expected in zip(region_pen_loss(model, pred, target, valid[:, :1].bool(), valid, 30), first):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    e = F.smooth_l1_loss(pred[:, :, 16:], target[:, :, 16:], reduction="none", beta=.01)
    reference = (torch.where(pred[:, :, 16:] < target[:, :, 16:], 1.5 * e, e)
                 * valid[:, :, 16:]).sum() / (valid[:, :, 16:].sum() + 1e-2)
    torch.testing.assert_close(changed.pixel, reference, rtol=0, atol=0)
    torch.testing.assert_close(torch.autograd.grad(changed.pixel, pred, retain_graph=True)[0],
                               torch.autograd.grad(reference, pred)[0], rtol=0, atol=0)
