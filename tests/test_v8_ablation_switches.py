import csv
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from PIL import Image
from skimage.metrics import structural_similarity

import train_runb_v7 as train
from data.v7_sampler import ModeSampler
from test_runb_v7_loss import _norm_rgb, layout, meta, model_and_teacher
from test_runb_v7_runtime import TinyRecords, WindowProbe, tiny_generator
from util.pen_loss import masked_mean, pixel_domain, smooth_multiscale_edge_loss
from util.v7_loss import mixed_objective, per_sample_losses


@pytest.mark.parametrize("switches, changes", [
    ([], {}),
    (["--bf-extra-k", "2", "--bf-missing-k", "5", "--bf-source", "gt_static",
      "--edge-mode", "legacy_sigmoid", "--sampler-mode", "naive_random"],
     dict(bf_extra_defect_weight=2., bf_missing_defect_weight=5., bf_source="gt_static",
          edge_mode="legacy_sigmoid", sampler_mode="naive_random")),
])
def test_resume_checks_exact_84a07d3c_signature(monkeypatch, switches, changes):
    signature = dict(
        fixture="test", version="runb-v7.7-full-budget-9", sampler_version=2,
        rgb_reduction="per_sample_uniform_window_mean", smooth_l1_beta=0.01,
        f2_extra_ink_weight=1., style_scope="yingxu124_full_raw_canvas", style_weight=14.73,
        edge_formulation="stride1_adjdiff_ms_1_3_5", edge_beta=0.02, edge_scales=[1, 3, 5],
        edge_scale_weights=[0.35, 0.35, 0.30], edge_warmup_epochs=5, edge_warmup_duration=5,
        edge_weight_final=0.5, bf_local_reduction="window_conditional_active_full_area_asym_norm",
        bf_norm_mode="full", bf_warmup_epochs=5, bf_warmup_duration=5, bf_weight_final=0.32,
        bf_extra_defect_weight=1., bf_missing_defect_weight=4., bf_min_support_pixels=64,
        pixel_masking=False, background_gray_threshold=None, modes=[0.7, 0.2, 0.1],
        mode_weights=dict(BF=0.7, JT=0.2, FULL=0.1), mode_cycle_name="bf70",
        skeleton_weight=0., skeleton_tube_radius=1, content_weight=0., tolerance_weight=0.,
        adv_weight=0., adv_start_epoch=1, adv_ramp_epochs=2, adv_discriminator=None,
        disc_accum=0, decoder_type="linear", content_layers=4, init_from_sha256=None,
        loss_warmups_disabled=False, fp32_decoder_pred=True, input_tokens_lrd_layer0=True,
        bf16_grad_scaler_enabled=False, batch_size=2, effective_batch=64, epochs=51, seed=0,
        world_size=1, device="cpu", augment_bf=True, color_jitter=False, lr=0.00195699,
        warmup_epochs=10, min_lr=0.,
    )
    signature.update(changes)
    checkpoint = dict(version=signature["version"], signature=signature, model={})
    monkeypatch.setattr(train, "check_inputs", lambda args: (None, None, None, {"fixture": "test"}))
    monkeypatch.setattr(train, "datasets", lambda *args: (None, None))
    monkeypatch.setattr(train, "read_rgb_checkpoint", lambda path: checkpoint)
    reached_generator = Mock(side_effect=StopIteration)
    monkeypatch.setattr(train, "generator", reached_generator)
    args = train.parser().parse_args(["--resume", "--device", "cpu", *switches])
    with pytest.raises(StopIteration):
        train.fit(args, 0, 1, torch.device("cpu"))
    reached_generator.assert_called_once_with(args, checkpoint["model"])


def test_cli_zero_bf_skips_training_teacher_but_preserves_validation_matches(monkeypatch):
    modes = ["BF", "JT", "FULL"]
    raw, teacher = model_and_teacher()
    teacher.side_effect = tiny_generator().stroke_regions
    teacher._references.return_value = []
    monkeypatch.setitem(sys.modules, "models_train", SimpleNamespace(**{train.ARCH: lambda **kw: raw}))
    monkeypatch.setattr(train, "FrozenStrokeRegions", lambda *a, **kw: teacher)
    args = train.parser().parse_args(["--bf-weight", "0", "--bf-source", "gt_static",
                                     "--bf-extra-k", "2", "--bf-missing-k", "5",
                                     "--edge-mode", "legacy_sigmoid", "--mode-cycle", "bf50_full50"])
    model = train.generator(args, state=raw.state_dict())
    assert (model.bf_weight_final, model.bf_extra_defect_weight, model.bf_missing_defect_weight) == (0, 2, 5)
    assert (model.bf_source, model.edge_mode) == ("gt_static", "legacy_sigmoid")
    assert model.mode_weights == {"BF": 0.5, "JT": 0., "FULL": 0.5}
    im, gt, mask, valid = layout(modes)
    batch = meta(modes)
    parts = per_sample_losses(model, gt, gt, mask, valid, batch)
    assert parts[3].tolist() == [0., 0., 0.]
    assert parts[4] == [False, False, False]
    loss, _, domains = model(im, gt, mask, valid, epoch=10, no_gan=True, v7_batch=batch)
    loss.backward()
    assert domains == [None, None, None]
    teacher.assert_not_called()
    assert model.decoder_pred[-1].weight.grad.abs().sum() > 0
    validation = torch.utils.data.DataLoader(TinyRecords(val=True), batch_size=32)
    stats, _ = train.validate(model, validation, torch.device("cpu"), 10, 1, render_cards=False)
    assert teacher.call_count == 133 and stats["BF_match_rate"] == 0.5


@pytest.mark.parametrize("extra_k, missing_k", [(1., 4.), (2., 5.), (1., 1.)])
def test_static_teacher_domains_direction_and_full_area_normalization(extra_k, missing_k):
    model, teacher = model_and_teacher(min_support=64)
    model.bf_source = "gt_static"
    model.bf_extra_defect_weight, model.bf_missing_defect_weight = extra_k, missing_k
    side = 448
    teacher._references.return_value = [
        dict(level="BF", polygon=[[0, 0], [32, 0], [32, 32], [0, 32]]),
    ]
    gray = torch.ones(1, 1, 2 * side, side)
    gray[:, :, side + 6, 6] = 0.
    gt = _norm_rgb(gray)
    changed = gray.clone()
    changed[:, :, side + 6, 6] = 1.
    changed[:, :, side + 8, 8] = 0.
    changed[:, :, side + 80, 80] = 0.
    pred = _norm_rgb(changed).requires_grad_()
    mask = torch.ones_like(gray[:, 0], dtype=torch.bool)
    batch = meta(["FULL"])
    parts = per_sample_losses(model, pred, gt, mask, torch.ones_like(gt), batch)
    local, eligible, domains = parts[3:6]
    assert eligible == [True] and local.item() > 0 and local.isfinite().all()
    domain = domains[0]
    assert domain.bf.shape == (1, 1, side, side) and domain.bf.dtype == torch.bool
    assert domain.bf_missing.sum() == domain.bf_extra.sum() == 1
    assert domain.bf_missing[0, 0, 6, 6] and domain.bf_extra[0, 0, 8, 8]
    assert not domain.bf[0, 0, 80, 80]
    local.sum().backward()
    torch.testing.assert_close(pred.grad[0, :, side + 6, 6] * (3 * side**2),
                               torch.full((3,), missing_k))
    torch.testing.assert_close(pred.grad[0, :, side + 8, 8] * (3 * side**2),
                               torch.full((3,), -extra_k))
    assert torch.count_nonzero(pred.grad) == 6
    teacher.assert_not_called()
    teacher.pipeline.assert_not_called()
    teacher._references.assert_called_once_with(batch["stroke_reference"], 0, side)


@pytest.mark.parametrize("kind", ["smooth_ms", "legacy_sigmoid"])
def test_edge_modes_match_operator_and_support_in_all_three_modes(kind):
    modes = ["BF", "JT", "FULL"]
    model, _ = model_and_teacher()
    assert model.edge_mode == "smooth_ms" and model.bf_source == "teacher"
    model.edge_mode = kind
    model.bf_weight_final = 0
    _, gt, mask, valid = layout(modes, pixel=True)
    p = (gt + torch.randn_like(gt) * 0.3).requires_grad_()
    edge = per_sample_losses(model, p, gt, mask, valid, meta(modes))[2]
    area = pixel_domain(mask, gt, model.patch_size)
    half = gt.shape[2] // 2
    for i, mode in enumerate(modes):
        h = slice(None) if mode == "BF" else slice(half, None)
        pi, ti = p[i:i+1, :, h], gt[i:i+1, :, h]
        sup = valid[i:i+1, :, h].bool().all(1, keepdim=True)
        if mode != "FULL":
            sup = sup & area[i:i+1, :, h]
        if kind == "smooth_ms":
            expected = smooth_multiscale_edge_loss(pi, ti, sup, beta=0.02, scales=(1, 3, 5),
                                                   scale_weights=(0.35, 0.35, 0.30))
        else:
            comp = torch.where(sup, pi, ti)
            diff = (model.improved_edge_detection(comp) - model.improved_edge_detection(ti)).abs()
            expected = masked_mean(diff, sup)
        torch.testing.assert_close(edge[i], expected[0], atol=0, rtol=0)
    edge.sum().backward()
    assert torch.isfinite(p.grad).all()
    assert (p.grad.abs().flatten(1).sum(1) > 0).all()


def sampler_rows():
    return [dict(record_id=str(i), has_bf=i != 2, has_jt=i != 1, calligrapher="A", pool_type=pool)
            for i, pool in enumerate(("dual", "bf_only", "jt_only"))]


def test_default_sampler_reproduces_84a07d3c_draws_and_identity():
    s = ModeSampler(sampler_rows(), [1, 1, 1], 17, microbatch_size=2, update_size=8)
    assert s.identity == "1d444aeeacbca82d60eb0c3bb0ad347d0ca0fa299fa68c4082e5e4d476d436e5"
    s.begin(0, 8)
    assert s.plan == [
        (0, "BF", 3372281378596125783, 6, 1), (1, "BF", 1611215127882032026, 6, 1),
        (1, "BF", 2566647810112906861, 6, 1), (0, "BF", 8462379561340081252, 6, 1),
        (0, "JT", 8717875125157305735, 2, 1), (2, "JT", 9209048192664332770, 2, 1),
        (0, "BF", 3869817244013019505, 6, 1), (1, "BF", 7929377921563375858, 6, 1),
    ]


@pytest.mark.parametrize("sampler_mode", ["v2", "naive_random"])
@pytest.mark.parametrize("cycle", ["full100", "bf50_full50", "full40"])
def test_sampler_subsets_random_and_mid_epoch_resume(cycle, sampler_mode):
    rows = sampler_rows() if cycle == "full40" else [sampler_rows()[1]]
    config = dict(mode_cycle=train.MODE_CYCLES[cycle], microbatch_size=2, update_size=8,
                  sampler_mode=sampler_mode)
    a, b = [ModeSampler(rows, [1.] * len(rows), seed, **config) for seed in (9, 44)]
    a.begin(0, 32)
    a.advance(8)
    b.load_state_dict(a.state_dict())
    for epoch in range(3):
        if epoch:
            a.begin(epoch, 32)
            b.begin(epoch, 32)
        assert a.state_dict() == b.state_dict()
        left, right = a.shard(0, 2), b.shard(1, 2)
        rebuilt = [d for k in range(0, len(left), 2) for d in left[k:k+2] + right[k:k+2]]
        assert rebuilt == a.plan[a.cursor:]
        assert all(a.plan[k].mode == a.plan[k+1].mode for k in range(0, 32, 2))
        assert set(d.mode for d in a.plan) <= set(config["mode_cycle"])
        assert all(rows[d.index]["has_jt" if d.mode == "JT" else "has_bf"] for d in a.plan)
        if sampler_mode == "naive_random":
            assert all((d.win_mode_count, d.win_bf_active_count) == (0, 0) for d in a.plan)
        for obj in (a, b):
            obj.advance(len(obj.plan) - obj.cursor)
        stats = a.statistics()
        assert stats == b.statistics() and stats["records"]["uses"] == 32
        assert stats["modes"] == Counter(d.mode for d in a.plan)
        assert stats["records"]["cumulative_uses"] == (epoch + 1) * 32


def test_naive_draws_route_to_microbatch_mean_and_backpropagate():
    model = WindowProbe()
    model.bf_weight_final = 0.
    sampler = ModeSampler(sampler_rows(), [1.] * 3, mode_cycle=("FULL",),
                          sampler_mode="naive_random")
    sampler.begin(0, 64)
    _, inputs, mask, valid, _, _ = model.inputs(0, 12)
    pred = inputs * model.scale
    batch = meta(["FULL"] * 2, win_mode=[d.win_mode_count for d in sampler.plan[:2]],
                 win_bf=[d.win_bf_active_count for d in sampler.plan[:2]], world_size=2)
    loss, _ = mixed_objective(model, pred, torch.zeros_like(pred), mask, valid, 30, batch)
    expected = torch.nn.functional.smooth_l1_loss(pred[:, :, 2:], torch.zeros_like(pred[:, :, 2:]),
                                                   beta=0.01)
    torch.testing.assert_close(loss, expected, rtol=1e-5, atol=1e-7)
    loss.backward()
    assert torch.isfinite(model.scale.grad) and model.scale.grad != 0


def test_eval_float_rgb_geometry_and_help():
    from tools.eval_ablation_suite import geometry_metrics, image_metrics

    gt = np.ones((16, 16), np.float32)
    gt[3:13, 5:7] = 0.
    pred = gt.copy()
    pred[3:13, 6] = 0.5011
    geom = geometry_metrics(pred, gt)
    assert geom["iou@0.5"] == pytest.approx(0.5)
    assert geom["prec"] == pytest.approx(1) and geom["rec"] == pytest.approx(0.5)
    assert geom["mid_gray"] == pytest.approx(10/256)
    assert geom["bF@2"] == pytest.approx(1)
    assert geom["skHit_0_8"] == geom["skN_0_8"] > 0
    g = np.repeat(gt[:, :, None], 3, axis=2)
    p = np.repeat(pred[:, :, None], 3, axis=2)
    p[:, :, 2] *= 0.9
    result = image_metrics(p, g)
    assert result["MAE"] == pytest.approx(np.abs(p - g).mean(), rel=1e-6)
    assert result["PSNR"] == pytest.approx(-10 * np.log10(np.square(p - g).mean()), rel=1e-6)
    assert result["SSIM"] == pytest.approx(structural_similarity(
        p, g, channel_axis=2, win_size=7, data_range=1.
    ))
    script = Path(__file__).resolve().parents[1] / "tools/eval_ablation_suite.py"
    proc = subprocess.run([sys.executable, str(script), "--help"], check=True, capture_output=True,
                          text=True, timeout=30)
    assert "--skip-lpips" in proc.stdout and "--spotlight" in proc.stdout


def test_eval_summaries_counts_artifacts_and_optional_lpips(monkeypatch, tmp_path):
    from tools import eval_ablation_suite as suite

    monkeypatch.setitem(sys.modules, "lpips", None)
    with pytest.raises(SystemExit, match="--skip-lpips"):
        suite._lpips(torch.device("cpu"))

    gray = torch.ones(1, 1, 448 + 8, 8)
    gray[..., 448:, 2:4] = 0.
    image = _norm_rgb(gray)[0]
    samples = [
        dict(image=image, target=image, has_bf=i < 133, fixed_index=i,
             target_path=f"font/train/new/A{i % 9}BF/{i}.png", reference_target_path="ref.png",
             stroke_reference={"key": i})
        for i in range(229)
    ]
    monkeypatch.setattr(suite, "DualDataset", lambda *a, **kw: samples)
    monkeypatch.setattr(suite, "fixed_counts", lambda f: (133, 96))
    monkeypatch.setattr(suite, "hash_files", lambda fs: suite.VAL_SHA if not fs else suite.V3_TEACHER_SHA256)
    monkeypatch.setattr(suite, "cache_hash", lambda f: suite.CACHE_SHA)
    monkeypatch.setattr(suite, "_model", lambda path, device: SimpleNamespace(
        predict_full=lambda x, target: target
    ))

    def frozen_teacher(pred, target, labels, *, capture):
        assert labels["has_bf"].tolist() == [True]
        stages = [dict(level="BF", status=s) for s in ("matched", "missing", "unknown")]
        capture.append((None, {"by_ref": stages}))
        return SimpleNamespace(
            bf_counts=torch.tensor([[1, 3]]),
            bf_extra=torch.tensor([[[[True, False, False, False]]]]),
            bf_missing=torch.tensor([[[[True, True, False, False]]]]),
        )

    teacher = Mock(side_effect=frozen_teacher)
    monkeypatch.setattr(suite, "FrozenStrokeRegions", lambda *a, **kw: teacher)
    monkeypatch.setattr(sys, "argv", ["eval", "--data", str(tmp_path), "--ckpt", "a=first",
                                    "--ckpt", "b=second", "--out", str(tmp_path), "--device", "cpu",
                                    "--bs", "16", "--skip-lpips", "--spotlight"])
    suite.main()
    assert teacher.call_count == 2 * 133
    saved = json.loads((tmp_path / "ablation_eval_summary.json").read_text())
    assert set(saved) == {"a", "b"}
    with (tmp_path / "ablation_eval_summary.csv").open(newline="") as f:
        csv_rows = list(csv.DictReader(f))
    assert len(csv_rows) == 2 * (1 + 9)
    for name, summary in saved.items():
        overall = summary["overall"]
        assert len(summary["by_author"]) == 9 and overall["n"] == 229
        assert overall["n_bf"] == overall["bf_matched_count"] == 133
        assert overall["bf_total_refs"] == 3 * 133
        assert overall["bf_missing_stage_rate"] == overall["bf_match_rate"] == pytest.approx(1 / 3)
        assert overall["bf_extra_area_ratio"] == 0.25 and overall["bf_missing_area_ratio"] == 0.50
        assert overall["LPIPS_VGG"] is None and overall["macro9_iou"] == 1.
        records = json.loads((tmp_path / f"{name}_per_sample.json").read_text())["val"]
        assert [r["index"] for r in records] == list(range(229))
    with Image.open(tmp_path / "ablation_spotlight_12.png") as panel:
        assert panel.height >= 12 * 192 and panel.width >= 4 * 192
