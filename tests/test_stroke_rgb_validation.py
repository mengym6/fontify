"""Experiment B monitoring and fixed validation contracts."""

import io
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from data.dual_dataset import DualDataset, MEAN, STD
from stroke_extraction.regions import Domains
from test_dual_data import synthetic_data  # noqa: F401  (shared real dataset fixture)
from test_dual_model import instance_targets, sample_inputs, small_model
from util.dual_training import unpack_batch
from util.masking_generator import MaskingGenerator
from util.pen_loss import observe_rgb_inputs, rgb_gradient_diagnostics
from util.stroke_rgb_validation import Metrics, collect_quality, preview_png


def test_fixed_pair_has_stable_semantic_and_random_views_without_changing_training_rng(synthetic_data):
    root, _, _, _, val, fixed, cache = synthetic_data
    data = DualDataset(root, [val], cache, MaskingGenerator((56, 28), 784, max_num_patches=392),
                       is_train=False, fixed_pair_path=fixed, stroke_references=True)
    before = torch.get_rng_state(), random.getstate(), np.random.get_state()
    for i in (0, 1, 4):
        a, b = data[i], data[i]
        assert a["fixed_index"] == i and not a["mask"][:28].any() and a["mask"][28:].all()
        assert torch.equal(a["pen_mask"], b["pen_mask"])
        assert torch.equal(a["random_mask"], b["random_mask"]) and a["random_mask"].sum() == 784
        assert torch.equal(a["pen_mask"], a["random_mask"]) != bool(a["has_bf"])
        _, _, _, _, kwargs = unpack_batch(torch.utils.data.default_collate([a]), "cpu")
        assert bool(kwargs["dual_targets"]["has_bf"][0]) == bool(a["has_bf"])
    assert not torch.equal(data[0]["random_mask"], data[1]["random_mask"])
    assert torch.equal(torch.get_rng_state(), before[0]) and random.getstate() == before[1]
    assert np.array_equal(np.random.get_state()[1], before[2][1])


def test_quality_uses_fixed_gt_support_not_teacher_union_and_handles_empty_denominators():
    side = 24
    target = torch.ones(1, 3, 2 * side, side)
    target[:, :, side + 8:side + 12, 5:9] = 0
    pred = target.clone()
    pred[:, :, side + 8:side + 12, 5:7] = 1
    pred[:, :, side + 8:side + 12, 10:12] = 0
    normalize = lambda x: (x - x.new_tensor(MEAN)[None, :, None, None]) / x.new_tensor(STD)[None, :, None, None]
    target, pred = normalize(target), normalize(pred)
    gt_support = torch.zeros(1, 1, side, side, dtype=torch.bool)
    gt_support[:, :, 8:12, 5:12] = True
    parts = torch.zeros(1, 4, side, side, dtype=torch.bool)
    matched = torch.zeros(1, 4, dtype=torch.bool)
    observed = []
    for union in (gt_support, torch.ones_like(gt_support)):
        domains = Domains(union, parts, parts, matched, gt_support, torch.tensor([[1, 3]]))
        metrics = Metrics("cpu")
        collect_quality(metrics, pred, target, torch.ones_like(pred), domains, matched)
        observed.append(metrics.result())
    assert observed[0] == observed[1]
    q = observed[0]
    for key, expected in (("BF_foreground_L1", .5), ("BF_background_L1", 2/3),
                          ("precision", .5), ("recall", .5), ("IoU", 1/3),
                          ("far_background_brightness", 255), ("BF_match_coverage", 1/3)):
        assert q[key] == pytest.approx(expected)
    assert q["JT_match_coverage"] is None and 0 < q["SSIM"] < 1
    mask = torch.zeros_like(target[:, :1], dtype=torch.bool)
    image = preview_png(0, target, target, pred, mask, True, (pred, mask, pred, mask), domains)
    assert Image.open(io.BytesIO(image)).size == (896, 1177)


def test_output_layer_probe_matches_direct_weight_gradients_without_accumulation():
    conv = torch.nn.Conv2d(4, 3, 1)
    x = torch.randn(2, 4, 12, 12)
    with observe_rgb_inputs(conv, True) as captured:
        a, b = conv(x), conv(x.square())
    losses = a.square().mean(), b.abs().mean() * 0.4
    observed = rgb_gradient_diagnostics(*losses, (a, b), captured)
    first, second = [torch.autograd.grad(loss, conv.weight, retain_graph=True)[0].flatten()
                     for loss in losses]
    for key, expected in (("rgb_grad_F1", first.norm()), ("rgb_grad_F2", second.norm()),
                          ("rgb_grad_cosine", torch.nn.functional.cosine_similarity(first, second, dim=0))):
        torch.testing.assert_close(observed[key], expected)
    assert conv.weight.grad is None
    sum(losses).backward()
    torch.testing.assert_close(conv.weight.grad.flatten(), first + second)


@pytest.mark.parametrize("has_bf,has_jt", [(True, True), (True, False), (False, True)])
def test_b_loss_routes_with_an_open_fusion(has_bf, has_jt):
    model = small_model(dual=True)
    model.loss_func = "smoothl1"
    model.dual_jieti_loss.soft_fg = "sigmoid"
    model.dual_jieti_loss.pred_mass_ratio = 0
    torch.nn.init.normal_(model.dual_fusion.projection.weight, std=.03)
    targets = instance_targets([has_jt])
    targets.update(has_bf=torch.tensor([has_bf]), stroke_reference={})
    parts = targets["instance_occupancy"].repeat_interleave(2, 2).repeat_interleave(2, 3).bool()
    # Intentionally provide a nonempty BF mask even without BF labels.
    model.stroke_regions = lambda *args: SimpleNamespace(
        bf=parts[:, :1], gt_parts=parts, gen_parts=parts, matched=targets["instance_valid"])
    extra = model(*sample_inputs(1), no_gan=True, dual_targets=targets)[-1]
    assert bool(extra["R_BF"] > 0) == has_bf
    params = [model.patch_embed.proj.weight, model.decoder_embed.weight,
              model.dual_fusion.projection.weight, model.dual_head.slot_queries]
    masks = {"L_pen": (True, True, False, False),
             "R_global": (True, True, True, has_jt),
             "R_BF": (has_bf, has_bf, has_bf, has_bf and has_jt),
             "J": (has_jt, has_jt, has_jt, has_jt),
             "L_H": (has_jt, False, False, has_jt)}
    for key, wanted in masks.items():
        gs = torch.autograd.grad(extra[key], params, retain_graph=True, allow_unused=True)
        assert tuple(g is not None and bool(g.abs().sum() > 0) for g in gs) == wanted, key


def test_standalone_uses_the_same_historical_pairs_coefficients_and_score(tmp_path):
    import json
    from tools.dual_view_protocol import hash_files, sha256_file
    from tools.evaluate_stroke_rgb_b import validate_reference
    from util.dual_training import historical_score

    val, fixed, coef, base = [tmp_path / f"{name}.json" for name in ("val", "fixed", "coef", "base")]
    val.write_text("[]")
    fixed.write_text("{}")
    ids = {"fixed_pair_sha256": sha256_file(fixed), "val_manifest_sha256": hash_files([val])}
    coef.write_text(json.dumps(dict(purpose="evaluation", **ids)))
    base.write_text(json.dumps(dict(purpose="s_baseline", L1_JT=2., L1_BF=3., J=4.,
                                    eval_coef_sha256=sha256_file(coef), **ids)))
    denominator = validate_reference([val], fixed, coef, base)
    assert historical_score(dict(L1_JT=2., L1_BF=6., jieti_J=12.), denominator) == 6.
    assert historical_score({}, denominator) is None
    fixed.write_text("{ }")
    with pytest.raises(ValueError, match="differ"):
        validate_reference([val], fixed, coef, base)


def test_original_rgb_checkpoint_can_read_saved_argparse_namespace(tmp_path):
    from argparse import Namespace
    from util.checkpoint import read_rgb_checkpoint

    path = tmp_path / "rgb.pth"
    torch.save({"model": {"weight": torch.ones(2)}, "args": Namespace(dual_view=True)}, path)
    saved = read_rgb_checkpoint(path)
    assert saved["args"].dual_view
    torch.testing.assert_close(saved["model"]["weight"], torch.ones(2))
