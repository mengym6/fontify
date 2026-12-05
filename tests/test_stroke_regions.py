"""Run B spatial loss contracts. No external checkpoint or GPU is required."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from util.pen_loss import EPS, full_glyph_loss, pixel_domain, region_pen_loss
from stroke_extraction.regions import _augmented_polygon
from util.dual_loss import DualJietiLoss
from util.vgg_perceptual_loss import VGGPerceptualLoss, gram, region_gram


class FeaturePyramid(nn.Module):
    def forward(self, x):
        return [F.avg_pool2d(x, k) for k in (1, 2, 4, 8, 16)]


def loss_model():
    style = VGGPerceptualLoss.__new__(VGGPerceptualLoss)
    nn.Module.__init__(style)
    style.vgg = FeaturePyramid()
    style.criterion = F.l1_loss
    return SimpleNamespace(
        loss_func="smoothl1",
        vgg_loss=style,
        improved_edge_detection=lambda x: F.avg_pool2d(
            x.mean(1, keepdim=True), 3, 1, 1
        ),
        get_dynamic_loss_weights=lambda epoch: (0.0, 0.2),
        style_weight=14.73,
    )


def test_local_pixel_edge_and_unmasked_full_canvas_style_domains():
    torch.manual_seed(31)
    target = torch.randn(2, 3, 32, 16)
    pred = (target + 0.3).requires_grad_()
    mask = torch.zeros(2, 1, 32, 16, dtype=torch.bool)
    mask[0, :, 7:16, 3:11] = True
    valid, model = torch.ones_like(target), loss_model()
    actual = region_pen_loss(model, pred, target, mask, valid, 12)
    other = region_pen_loss(model, torch.where(mask, pred, pred + 0.7), target, mask, valid, 12)
    for name in ("pixel", "edge"):
        val = getattr(actual, name)
        assert torch.equal(val, getattr(other, name))
        grad, = torch.autograd.grad(val, pred, retain_graph=True)
        assert grad.masked_select(mask).abs().sum() > 0
        assert grad.masked_select(~mask).count_nonzero() == 0
    from torchvision.transforms import Resize
    reference = model.vgg_loss(Resize((224, 224))(pred), Resize((224, 224))(target))
    torch.testing.assert_close(actual.style, reference)
    assert not torch.isclose(actual.style, other.style)
    grad, = torch.autograd.grad(actual.style, pred)
    assert grad.masked_select(~mask).abs().sum() > 0
    empty = region_pen_loss(model, pred, target, torch.zeros_like(mask), valid, 12)
    assert empty.pixel == empty.edge == 0 and empty.style > 0
    assert torch.allclose(region_gram(pred, torch.ones_like(mask)), gram(pred))
    patches = torch.tensor([[0, 1], [1, 0]])
    assert pixel_domain(patches, pred, 16).shape == mask.shape
    assert pixel_domain(mask.flatten(1), pred, 16).equal(mask)


def test_f2_global_matches_fontify_area_weighting_and_bf_stays_per_glyph():
    torch.manual_seed(17)
    target = torch.rand(3, 3, 32, 16)
    pred = (target + torch.randn_like(target)).requires_grad_()
    valid = torch.ones_like(target)
    valid[0, :, 18:20, :] = 0
    valid[0, 0, 17, 4] = 0
    valid[2] = 0
    bf = torch.zeros(3, 1, 16, 16, dtype=torch.bool)
    bf[:2, :, 1:7, 3:9] = True
    flags = torch.tensor([True, False, True])  # labelled, JT only, empty BF
    model = loss_model()
    valid_rgb = valid[:, :, 16:].bool()
    union = bf & flags[:, None, None, None] & valid_rgb.all(1, keepdim=True)
    pg, gt = pred[:, :, 16:], target[:, :, 16:]
    expected_pixel = F.smooth_l1_loss(
        pg[valid_rgb], gt[valid_rgb], reduction="sum", beta=.01
    ) / (valid_rgb.sum() + 1e-2)
    spatial_error = F.smooth_l1_loss(pg, gt, reduction="none", beta=.01).mean(1, True)
    expected_bf = ((spatial_error * union).sum((1, 2, 3))
                   / (union.sum((1, 2, 3)) + EPS)).mean()
    for coeff in (0.0, 1.0, 2.0):
        terms = full_glyph_loss(model, pred, target, valid, bf, flags, 12, coeff)
        torch.testing.assert_close(terms.pixel, expected_pixel)
        torch.testing.assert_close(terms.bf_local, expected_bf)
        torch.testing.assert_close(
            terms.total, expected_pixel + model.style_weight * terms.style
            + .2 * terms.edge + coeff * expected_bf
        )
        assert torch.isfinite(terms.total)
    grad, = torch.autograd.grad(terms.bf_local, pred, retain_graph=True)
    assert grad[0].abs().sum() > 0 and grad[1:].count_nonzero() == 0
    assert grad[:, :, :16].count_nonzero() == 0
    assert grad[:, :, 16:].masked_select(~union).count_nonzero() == 0
    global_grad, = torch.autograd.grad(terms.pixel, pred, retain_graph=True)
    reference_grad, = torch.autograd.grad(expected_pixel, pred)
    torch.testing.assert_close(global_grad, reference_grad)
    empty = full_glyph_loss(model, pred, target, torch.zeros_like(valid), bf, flags, 12)
    assert empty.pixel.item() == 0
    assert torch.autograd.grad(empty.pixel, pred)[0].count_nonzero() == 0
    delta = pred.detach().clone()
    delta[:, :, :16] += .8
    changed = full_glyph_loss(model, delta, target, valid, bf, flags, 12)
    assert torch.equal(changed.pixel, terms.pixel) and torch.equal(changed.edge, terms.edge)
    assert not torch.isclose(changed.style, terms.style)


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
    def predict(sample, *, include_extras):
        assert include_extras
        assert np.array_equal(sample["anchors"], sample["regions"] & (sample["gt"] > 0.5))
        assert sample["regions"][0].sum() > sample["anchors"][0].sum()
        return result

    teacher.pipeline = SimpleNamespace(
        device=torch.device("cpu"),
        predict=predict,
        missing_segments=lambda s: [dict(target_mask=fragment)],
    )
    monkeypatch.setattr(teacher, "_references", lambda *args: refs)
    gt_region = polygon_mask([refs[0]["polygon"]], wh, wh) | polygon_mask(
        [refs[1]["polygon"]], wh, wh
    )
    rgb = torch.ones(1, 3, 896, 448)
    # Both white and antialiased pixels inside the annotation remain supervised.
    ink = gt_region.astype(bool)
    ink[:, 80:85] = False
    rgb[0, :, 448:, :][:, torch.from_numpy(ink)] = 0
    rgb[0, :, 448 + 97, 83] = 0.62
    target = (rgb - torch.tensor(MEAN)[None, :, None, None]) / torch.tensor(STD)[
        None, :, None, None
    ]
    domains = teacher(
        target, target, {"stroke_reference": {}, "instance_valid": torch.ones(1, 4),
                         "has_bf": torch.tensor([True])}
    )
    expected = gt_region | cv2.resize(
        (moved | extra | fragment).astype(np.uint8), wh, interpolation=cv2.INTER_NEAREST
    )
    np.testing.assert_array_equal(domains.bf[0, 0], expected)
    np.testing.assert_array_equal(domains.bf_gt[0, 0], gt_region)
    np.testing.assert_array_equal(domains.bf_extra[0, 0], cv2.resize(
        extra.astype(np.uint8), wh, interpolation=cv2.INTER_NEAREST).astype(bool))
    np.testing.assert_array_equal(domains.bf_missing[0, 0],
        polygon_mask([refs[1]["polygon"]], wh, wh).astype(bool) | cv2.resize(
            fragment.astype(np.uint8), wh, interpolation=cv2.INTER_NEAREST).astype(bool))
    assert domains.bf_counts.tolist() == [[1, 2]]
    # White ground, transition, missed GT and extra GEN all get real RGB gradients.
    pred = (target + 0.3).requires_grad_()
    bf_loss = full_glyph_loss(loss_model(), pred, target, torch.ones_like(pred),
                              domains.bf, torch.tensor([True]), 12).bf_local
    grad, = torch.autograd.grad(bf_loss, pred)
    for y, x in [(98, 83), (97, 83), (115, 145), (133, 143), (203, 115)]:
        assert grad[0, :, 448 + y, x].abs().sum() > 0
    assert domains.matched.tolist() == [[False, False, True, False]]
    np.testing.assert_array_equal(
        domains.gt_parts[0, 2], polygon_mask([rect(70, 80)], wh, wh)
    )
    np.testing.assert_array_equal(
        domains.gen_parts[0, 2], polygon_mask([rect(85, 82)], wh, wh)
    )


def test_jt_only_skips_bf_extras_but_retains_registration(monkeypatch):
    from stroke_extraction.regions import FrozenStrokeRegions

    teacher = FrozenStrokeRegions(".", ".")
    jt = dict(id="j", level="JT", polygon=[[50, 50], [100, 50], [75, 100]], slot=1)
    def predict(sample, *, include_extras):
        assert not include_extras
        assert sample["refs"] == [jt]
        assert not len(sample["bf_indices"])
        return {"by_ref": [dict(gt_region_id="j", status="matched", target_polygons=[jt["polygon"]])]}
    teacher.pipeline = SimpleNamespace(device=torch.device("cpu"), predict=predict)
    monkeypatch.setattr(teacher, "_references", lambda *args: [jt])
    rgb = torch.ones(1, 3, 896, 448)
    d = teacher(rgb, rgb, {"stroke_reference": {}, "has_bf": torch.tensor([False]),
                           "instance_valid": torch.ones(1, 4)})
    assert d.matched[0, 1] and d.gen_parts.any()
    assert not d.bf.any() and not d.bf_gt.any() and not d.bf_counts.any()
    assert not d.bf_extra.any() and not d.bf_missing.any()


def test_v3_f2_keeps_only_uncovered_gt_defect_pixels_in_the_loss(monkeypatch):
    import cv2
    import numpy as np
    from stroke_extraction.pair import SIZE, polygon_mask
    from stroke_extraction.regions import FrozenStrokeRegions

    phase = dict(id="bf", level="BF", polygon=[[20, 20], [45, 20], [45, 45], [20, 45]], stroke_type="横")
    matched = np.zeros((SIZE, SIZE), dtype=bool)
    matched[95:108, 110:121] = True
    fragment = np.zeros_like(matched)
    fragment[95:103, 90:107] = True
    extra = np.zeros_like(matched)
    extra[118:123, 93:99] = True
    yy, xx = np.indices(matched.shape)
    grid = np.stack((xx + 20, yy), axis=-1)

    def predict(sample, *, include_extras, include_local_missing, include_registration):
        assert include_extras and include_local_missing and include_registration
        return {
            "by_ref": [{"gt_region_id": "bf", "status": "matched", "target_mask": matched}],
            "extras": [{"target_mask": extra}],
            "missing_segments": [{"target_mask": fragment}],
            "gt_to_gen_xy": grid,
        }

    teacher = FrozenStrokeRegions(".", ".")
    teacher.pipeline = SimpleNamespace(device=torch.device("cpu"), predict=predict, joint_missing=True)
    monkeypatch.setattr(teacher, "_references", lambda *args: [phase])
    target = torch.zeros(1, 3, 896, 448)
    has_bf = torch.tensor([True])
    labels = {"stroke_reference": {}, "instance_valid": torch.ones(1, 4), "has_bf": has_bf}
    domains = teacher(target, target, labels)

    def high(mask):
        return cv2.resize(mask.astype(np.uint8), (448, 448), interpolation=cv2.INTER_NEAREST).astype(bool)

    residual = np.zeros_like(fragment)
    residual[95:103, 101:107] = True
    fixed = polygon_mask([phase["polygon"]], (448, 448), (448, 448)).astype(bool)
    expected = fixed | high(matched | extra | residual)
    np.testing.assert_array_equal(domains.bf[0, 0], expected)
    np.testing.assert_array_equal(domains.bf_gt[0, 0], fixed)
    np.testing.assert_array_equal(domains.bf_extra[0, 0], high(extra))
    np.testing.assert_array_equal(domains.bf_missing[0, 0], high(residual))
    assert domains.bf_counts.tolist() == [[1, 1]]

    pred = (target + 0.3).requires_grad_()
    local = full_glyph_loss(loss_model(), pred, target, torch.ones_like(pred), domains.bf, has_bf, 12).bf_local
    (grad,) = torch.autograd.grad(local, pred)
    lower_grad = grad[0, :, 448:]
    assert lower_grad[:, high(fragment & ~residual)].count_nonzero() == 0
    for support in (residual, matched, extra):
        assert lower_grad[:, high(support)].abs().sum() > 0


def test_calibration_identity_includes_teacher_and_mask_mode(tmp_path):
    from tools.dual_view_protocol import region_protocol

    for i, name in enumerate(("sdnet_model.pth", "model.pth", "model_extract.pth")):
        (tmp_path / name).write_bytes(bytes([i]))
    args = SimpleNamespace(stroke_region_weights=tmp_path, dual_pixel_mask=False)
    patch = region_protocol(args)
    assert patch["definition"] == "runb-rgb-b-global-local-v2" and patch["bf_weight"] == 1
    args.dual_pixel_mask = True
    assert patch != region_protocol(args)
    args.dual_pixel_mask = False
    (tmp_path / "model_extract.pth").write_bytes(b"changed")
    assert patch["teacher_sha256"] != region_protocol(args)["teacher_sha256"]
    assert region_protocol(SimpleNamespace()) is None


def test_rgb_preflight_checks_actual_teacher_parent_and_geometry(tmp_path, monkeypatch):
    import json
    from pathlib import Path
    from tools import dual_view_protocol as protocol
    from stroke_extraction import BASELINE_TEACHER_SHA256, RGB_PARENT_SHA256

    root = tmp_path / "cache"
    root.mkdir()
    (root / "index.json").write_text("{}")
    metadata = root / "metadata.json"
    metadata.write_text(json.dumps({"native_geometry": "pad_square"}))
    p = tmp_path / "input"
    p.write_text("{}")
    args = SimpleNamespace(json_path=[p], val_json_path=[p], target_cache=root, samples=p,
                           checkpoint=p, parent_checkpoint=p, fixed_pair_path=p, eval_coef=p, s_baseline=p)
    teacher = dict(teacher_sha256=BASELINE_TEACHER_SHA256, pixel_masking=False)
    monkeypatch.setattr(protocol, "region_protocol", lambda args: teacher)
    sha = protocol.sha256_file
    parent = tmp_path / "parent"
    args.parent_checkpoint = parent
    monkeypatch.setattr(protocol, "sha256_file", lambda f: RGB_PARENT_SHA256 if f == parent else sha(f))
    assert protocol.current_hashes(args)["stroke_regions"] == teacher
    metadata.write_text(json.dumps({"native_geometry": "direct_resize"}))
    with pytest.raises(ValueError, match="pad_square"):
        protocol.current_hashes(args)
    metadata.write_text(json.dumps({"native_geometry": "pad_square"}))
    teacher["pixel_masking"] = True
    with pytest.raises(ValueError, match="patch masks"):
        protocol.current_hashes(args)
    teacher["pixel_masking"] = False
    args.parent_checkpoint = p
    with pytest.raises(ValueError, match="RGB checkpoint"):
        protocol.current_hashes(args)
    teacher["teacher_sha256"] = "other"
    with pytest.raises(ValueError, match="70-epoch"):
        protocol.current_hashes(args)


def test_old_rgb_coefficients_are_kept_only_if_new_objective_meets_existing_checks():
    from tools.dual_view_protocol import rgb_weights_fit
    values = {"jt": {"decoder": {"norms": {"weighted_full": {"mean": 0.8},
                                           "pen": {"mean": 1.0}}},
                     "vit": {"j_base_ratio": 0.5, "h_j_ratio": 0.5}}}
    assert rgb_weights_fit(values)
    values["jt"]["vit"]["j_base_ratio"] = 0.2
    assert not rgb_weights_fit(values)
    values["jt"]["vit"]["j_base_ratio"] = 0.5
    values["jt"]["decoder"]["norms"]["weighted_full"]["mean"] = 0.1
    assert not rgb_weights_fit(values)


def test_relocalizer_artifact_is_part_of_calibration(tmp_path):
    from tools.dual_view_protocol import region_protocol
    from stroke_extraction import weight_files, V3_BF_MISSING_SUPPORT, V3_BRANCH_FILE
    for name in ("sdnet_model.pth", "model.pth", "model_extract.pth"):
        (tmp_path / name).write_bytes(b"base")
    args = SimpleNamespace(stroke_region_weights=tmp_path)
    old = region_protocol(args)
    (tmp_path / V3_BRANCH_FILE).write_bytes(b"head10")
    assert len(weight_files(tmp_path)) == 4
    first = region_protocol(args)
    assert "bf_missing_support" not in old
    assert first["bf_missing_support"] == V3_BF_MISSING_SUPPORT
    (tmp_path / V3_BRANCH_FILE).write_bytes(b"head30")
    assert first != old and first != region_protocol(args)
