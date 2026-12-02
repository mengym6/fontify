"""Run B spatial loss contracts. No external checkpoint or GPU is required."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from util.pen_loss import pixel_domain, region_pen_loss
from stroke_extraction.regions import _augmented_polygon
from util.dual_loss import DualJietiLoss
from util.vgg_perceptual_loss import VGGPerceptualLoss, gram, region_gram


class FeaturePyramid(nn.Module):
    def forward(self, x):
        return [x, F.avg_pool2d(x, 4)]


def loss_model():
    style = VGGPerceptualLoss.__new__(VGGPerceptualLoss)
    nn.Module.__init__(style)
    style.vgg = FeaturePyramid()
    return SimpleNamespace(
        loss_func="smoothl1",
        vgg_loss=style,
        improved_edge_detection=lambda x: F.avg_pool2d(
            x.mean(1, keepdim=True), 3, 1, 1
        ),
        get_dynamic_loss_weights=lambda epoch: (0.0, 0.2),
        style_weight=14.73,
    )


def test_all_pen_terms_exclude_outside_pixels_even_across_feature_boundaries():
    torch.manual_seed(31)
    target = torch.randn(2, 3, 32, 16)
    pred = (target + 0.3).requires_grad_()
    mask = torch.zeros(2, 1, 32, 16, dtype=torch.bool)
    mask[0, :, 7:16, 3:11] = True  # second glyph has no BF domain
    valid = torch.ones_like(target)
    model = loss_model()
    values = region_pen_loss(model, pred, target, mask, valid, 12)
    modified = region_pen_loss(
        model, torch.where(mask, pred, pred + 100), target, mask, valid, 12
    )
    for original, updated in zip(values[1:4], modified[1:4]):
        assert torch.equal(original, updated)
        (grad,) = torch.autograd.grad(original, pred, retain_graph=True)
        assert grad[mask.expand_as(grad)].abs().sum() > 0
        assert torch.count_nonzero(grad.masked_select(~mask)) == 0
    empty = region_pen_loss(model, pred, target, torch.zeros_like(mask), valid, 12)
    assert all(term.item() == 0 for term in empty)
    all_pixels = torch.ones_like(mask)
    assert torch.allclose(region_gram(pred, all_pixels), gram(pred))
    patches = torch.tensor([[0, 1], [1, 0]]).reshape(2, 2)
    assert pixel_domain(patches, pred, 16).shape == mask.shape
    assert pixel_domain(mask.flatten(1), pred, 16).equal(mask)


def test_j_uses_two_independent_footprints_and_gates_unlabelled_glyphs():
    torch.manual_seed(11)
    side = 32
    mod = DualJietiLoss(pool=side // 2)
    pred = torch.randn(2, 3, 2 * side, side, requires_grad=True)
    target = torch.randn_like(pred)
    gt = torch.zeros(2, 4, side, side)
    gt[:, 0, 3:12, 2:12], gt[:, 1, 11:24, 13:22] = 1, 1
    gen = gt.roll(5, -1)
    valid = torch.tensor([[1, 1, 0, 0]] * 2).bool()
    has_jt = torch.tensor([True, False])
    legacy = None  # The regional objective uses only the two corresponding polygons.
    val, parts, _ = mod(pred, target, legacy, valid, has_jt, region_masks=(gen, gt))
    (grad,) = torch.autograd.grad(val, pred)
    assert val > 0 and parts["per_sample"][1] == 0
    assert grad[1].count_nonzero() == grad[0, :, :side].count_nonzero() == 0
    bottom_grad = grad[0, :, side:]
    assert bottom_grad.abs().sum() > 0
    assert (bottom_grad * (1 - gen[0].amax(0))).count_nonzero() == 0
    different, _, _ = mod(pred, target, legacy, valid, has_jt, region_masks=(gt, gt))
    assert not torch.allclose(val, different)
    empty, _, _ = mod(
        pred, target, legacy, valid, ~torch.ones_like(has_jt), region_masks=(gen, gt)
    )
    assert empty == 0


def test_coco_vertices_follow_square_padding_and_actual_crop():
    polygon = {"segmentation": [[0, 0, 40, 0, 40, 20, 0, 20]]}
    outline = _augmented_polygon(
        polygon, {"width": 40, "height": 20}, "pad_square", (56, 0, 336, 448), 448
    )
    assert outline[0] == pytest.approx([0, 448 / 6])
    assert outline[2] == pytest.approx([448, 448 * 5 / 6])


def test_union_keeps_missing_gt_shifted_gen_and_independent_extras(monkeypatch):
    import cv2
    import numpy as np
    from data.dual_dataset import MEAN, STD
    from stroke_extraction.pair import polygon_mask
    from stroke_extraction.regions import FrozenStrokeRegions

    def rect(x, y):
        return [[x, y], [x + 28, y], [x + 28, y + 28], [x, y + 28]]

    wh = (448, 448)
    refs = [
        dict(id="a", level="BF", polygon=rect(80, 90), stroke_type="横"),
        dict(id="b", level="BF", polygon=rect(140, 110), stroke_type="竖"),
        dict(id="c", level="JT", polygon=rect(70, 80), slot=2),
    ]
    moved, extra, fragment = [np.zeros((256, 256), dtype=bool) for _ in range(3)]
    moved[60:78, 55:75] = True
    extra[62:79, 66:85] = True  # overlaps the matched phase
    fragment[115:118, 64:70] = True
    result = dict(
        by_ref=[
            dict(gt_region_id="c", status="matched", target_polygons=[rect(85, 82)]),
            dict(gt_region_id="b", status="missing"),
            dict(gt_region_id="a", status="matched", target_mask=moved),
        ],
        extras=[dict(target_mask=extra)],
    )
    teacher = FrozenStrokeRegions(".", ".")
    teacher.pipeline = SimpleNamespace(
        device=torch.device("cpu"),
        predict=lambda s: result,
        missing_segments=lambda s: [dict(target_mask=fragment)],
    )
    monkeypatch.setattr(teacher, "_references", lambda *args: refs)
    gt_region = polygon_mask([refs[0]["polygon"]], wh, wh) | polygon_mask(
        [refs[1]["polygon"]], wh, wh
    )
    rgb = torch.ones(1, 3, 896, 448)
    # GT phase includes some white; only the GT ink belongs to the pen domain.
    ink = gt_region.astype(bool)
    ink[:, 80:85] = False
    rgb[0, :, 448:, :][:, torch.from_numpy(ink)] = 0
    target = (rgb - torch.tensor(MEAN)[None, :, None, None]) / torch.tensor(STD)[
        None, :, None, None
    ]
    domains = teacher(
        target, target, {"stroke_reference": {}, "instance_valid": torch.ones(1, 4)}
    )
    expected = ink | cv2.resize(
        (moved | extra | fragment).astype(np.uint8), wh, interpolation=cv2.INTER_NEAREST
    )
    np.testing.assert_array_equal(domains.bf[0, 0], expected)
    assert domains.matched.tolist() == [[False, False, True, False]]
    np.testing.assert_array_equal(
        domains.gt_parts[0, 2], polygon_mask([rect(70, 80)], wh, wh)
    )
    np.testing.assert_array_equal(
        domains.gen_parts[0, 2], polygon_mask([rect(85, 82)], wh, wh)
    )


def test_calibration_identity_includes_teacher_and_mask_mode(tmp_path):
    from tools.dual_view_protocol import region_protocol

    for i, name in enumerate(("sdnet_model.pth", "model.pth", "model_extract.pth")):
        (tmp_path / name).write_bytes(bytes([i]))
    args = SimpleNamespace(stroke_region_weights=tmp_path, dual_pixel_mask=False)
    patch = region_protocol(args)
    args.dual_pixel_mask = True
    assert patch != region_protocol(args)
    args.dual_pixel_mask = False
    (tmp_path / "model_extract.pth").write_bytes(b"changed")
    assert patch["teacher_sha256"] != region_protocol(args)["teacher_sha256"]
    assert region_protocol(SimpleNamespace()) is None
