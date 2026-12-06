"""Opt-in local acceptance with the reviewed image/cache files and actual four teacher weights."""

import os
from unittest.mock import patch

import pytest
import torch
from torch.utils.data import default_collate

from data.v7_sampler import Draw
from train_runb_v7 import check_inputs, datasets, generator, parser
from util.pen_loss import full_glyph_loss, pixel_domain, region_pen_loss
from util.v7_loss import bf_local_weight, expand_bf_domains, mixed_objective, teacher_row
from stroke_extraction.regions import FrozenStrokeRegions


@pytest.mark.skipif(
    os.environ.get("RUNB_V7_REAL") != "1",
    reason="requires local reviewed pixels, RGB ep14, VGG and v3 weights",
)
def test_real_pretrained_generator_and_frozen_v3_on_all_routes():
    args = parser().parse_args([])
    files = check_inputs(args)
    train, val = datasets(args, *files[:3])
    assert (len(train), len(val)) == (1073, 229)
    train.augment_bf = False
    raw = generator(args).cpu().eval()
    assert raw.stroke_regions.pipeline is None
    real_teacher = raw.stroke_regions
    with (
        patch.object(raw, "forward_encoder", wraps=raw.forward_encoder) as enc,
        patch.object(raw, "forward_decoder", wraps=raw.forward_decoder) as dec,
        patch.object(raw, "forward_loss", side_effect=AssertionError("wrong F1 baseline")),
        patch.object(raw, "stroke_regions", wraps=real_teacher) as teacher,
    ):
        for mode, pool in (("BF", "dual"), ("JT", "dual"), ("FULL", "dual"), ("JT", "jt_only")):
            i = next(i for i, r in enumerate(train.pairs) if r["pool_type"] == pool)
            batch = default_collate([train[Draw(i, mode, 17)]])
            im, gt, mask, valid = [batch[k] for k in ("image", "target", "mask", "valid")]
            with torch.no_grad():
                loss, pred, regions = raw(
                    im, gt, mask, valid, epoch=30, no_gan=True, v7_batch=batch
                )
            assert enc.call_count == dec.call_count == 1
            enc.reset_mock()
            dec.reset_mock()
            assert loss.isfinite() and not pred.requires_grad
            area = pixel_domain(mask, gt, raw.patch_size)
            if mode == "BF" or pool == "jt_only":
                teacher.assert_not_called()
                assert regions == [None]
            else:
                teacher.assert_called_once()
                torch.testing.assert_close(
                    teacher.call_args.args[0], torch.where(area, pred, gt) if mode == "JT" else pred
                )
                d = regions[0]
                assert torch.equal(d.bf, d.bf_gt | d.bf_matched | d.bf_extra | d.bf_missing)
                assert (d.bf & area[:, :, 448:]).any()
                assert all(
                    not p.requires_grad and not net.training
                    for net in (
                        *real_teacher.pipeline.model.base.models,
                        real_teacher.pipeline.model.branch,
                    )
                    for p in net.parameters()
                )
            if regions[0] is not None:
                # Disabling JT decoding cannot alter BF matching, anomaly attribution or the loss union.
                jointly = FrozenStrokeRegions(args.teacher, args.data_path, capture_matched=True)
                jointly.pipeline = real_teacher.pipeline
                teacher_input = torch.where(area, pred, gt) if mode == "JT" else pred
                old = jointly(teacher_input, gt, teacher_row(batch, 0))
                for k in ("bf", "bf_gt", "bf_extra", "bf_missing", "bf_matched", "bf_counts"):
                    assert torch.equal(getattr(regions[0], k), getattr(old, k)), k
                assert not regions[0].matched.any() and not regions[0].gen_parts.any()
                with patch.object(
                    real_teacher.pipeline.model.base,
                    "jt_polygons",
                    side_effect=AssertionError("v7 must not decode JT"),
                ):
                    real_teacher(teacher_input, gt, teacher_row(batch, 0))
            teacher.reset_mock()
            p = pred.detach().requires_grad_()
            # Exercise the actual VGG, actual frozen domains and actual image-domain gradients.
            with patch.object(raw, "stroke_regions", return_value=regions[0]):
                candidate, _ = mixed_objective(raw, p, gt, mask, valid, 30, batch)
                (g,) = torch.autograd.grad(candidate, p)
            # CPU conv2d in improved_edge_detection can differ by 1 ULP between no_grad and grad modes.
            torch.testing.assert_close(loss, candidate, rtol=1e-6, atol=1e-6)
            if mode == "BF":
                terms = region_pen_loss(raw, p, gt, area, valid, 30)
                channels = (area & valid.bool()).expand_as(p)
                err = torch.nn.functional.smooth_l1_loss(p, gt, reduction="none", beta=0.01)
                rgb = (err * channels).sum() / (channels.sum() + 0.01)
                base = (
                    rgb
                    + raw.style_weight * terms.style
                    + raw.get_dynamic_loss_weights(30)[1] * terms.edge
                )
            elif mode == "FULL":
                d = regions[0]
                union, extra = expand_bf_domains(raw, p, gt, d.bf, d.bf_extra)
                base = full_glyph_loss(
                    raw,
                    p,
                    gt,
                    valid,
                    union,
                    batch["has_bf"],
                    30,
                    bf_weight=bf_local_weight(raw, 30),
                    bf_extra_domain=extra,
                    bf_missing_domain=d.bf_missing,
                ).total
            else:
                assert not g.masked_select(~area.expand_as(g)).any()
                assert g.masked_select(area.expand_as(g)).abs().sum() > 0
                continue
            (baseline_grad,) = torch.autograd.grad(base, p)
            torch.testing.assert_close(candidate, base, rtol=0, atol=0)
            if mode == "BF":
                # The independent RGB and VGG/Edge reference graphs sum gradients in a different order.
                torch.testing.assert_close(g, baseline_grad, rtol=2e-6, atol=1e-10)
            else:
                torch.testing.assert_close(g, baseline_grad, rtol=0, atol=0)
