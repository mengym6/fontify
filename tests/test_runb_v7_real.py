"""Opt-in local acceptance with the reviewed image/cache files and actual four teacher weights."""

import os
from unittest.mock import patch

import pytest
import torch
from torch.utils.data import default_collate

from data.v7_sampler import Draw
from stroke_extraction.regions import FrozenStrokeRegions
from train_runb_v7 import check_inputs, datasets, generator, parser
from util.pen_loss import (
    local_bf_loss,
    pixel_domain,
    smooth_multiscale_edge_loss,
    uniform_rgb_loss,
    vgg_style_per_sample,
)
from util.v7_loss import bf_local_weight, mixed_objective, teacher_row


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
            assert mask.shape == (1, 56, 28)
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
            with patch.object(raw, "stroke_regions", return_value=regions[0]):
                candidate, _ = mixed_objective(raw, p, gt, mask, valid, 30, batch)
                (g,) = torch.autograd.grad(candidate, p)
            torch.testing.assert_close(loss, candidate, rtol=1e-6, atol=1e-6)

            # Independent reference check across all 4 terms including masked-composite style.
            _, edge_w = raw.get_dynamic_loss_weights(30)
            style_ref = raw.style_weight * vgg_style_per_sample(raw, torch.where(area, p, gt.detach()), gt)[0]
            if mode == "BF":
                rgb_ref = uniform_rgb_loss(p, gt, area & valid.bool(), beta=raw.smooth_l1_beta)
                edge_ref = smooth_multiscale_edge_loss(
                    p,
                    gt,
                    area & valid.bool().all(1, keepdim=True),
                    beta=raw.edge_beta,
                    scales=raw.edge_scales,
                    scale_weights=raw.edge_scale_weights,
                )
                base = rgb_ref[0] + style_ref + edge_w * edge_ref[0]
            else:
                v_eff = (valid.bool() & area) if mode == "JT" else valid.bool()
                pg, gt_l, v_l = p[:, :, 448:], gt[:, :, 448:], v_eff[:, :, 448:]
                rgb_ref = uniform_rgb_loss(pg, gt_l, v_l, beta=raw.smooth_l1_beta)
                edge_ref = smooth_multiscale_edge_loss(
                    pg,
                    gt_l,
                    v_l.all(1, keepdim=True),
                    beta=raw.edge_beta,
                    scales=raw.edge_scales,
                    scale_weights=raw.edge_scale_weights,
                )
                bf_ref = p.new_zeros(())
                if regions[0] is not None:
                    d = regions[0]
                    bf_ps, _ = local_bf_loss(
                        pg,
                        gt_l,
                        v_l,
                        d.bf,
                        batch["has_bf"],
                        bf_extra_domain=d.bf_extra,
                        bf_missing_domain=d.bf_missing,
                        defect_k=raw.bf_defect_ink_weight,
                        extra_defect_k=raw.bf_extra_defect_weight,
                        missing_defect_k=raw.bf_missing_defect_weight,
                        overlap_policy=raw.bf_overlap_policy,
                        beta=raw.smooth_l1_beta,
                        min_support_pixels=raw.bf_min_support_pixels,
                        norm_mode=raw.bf_norm_mode,
                    )
                    bf_ref = bf_local_weight(raw, 30) * bf_ps[0]
                base = rgb_ref[0] + style_ref + edge_w * edge_ref[0] + bf_ref
            (baseline_grad,) = torch.autograd.grad(base, p)
            torch.testing.assert_close(candidate, base, rtol=1e-6, atol=1e-7)
            torch.testing.assert_close(g, baseline_grad, rtol=2e-6, atol=1e-7)
