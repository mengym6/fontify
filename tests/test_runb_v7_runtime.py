"""End-to-end CPU tests of the real v7.6 trainer, DDP routing, checkpoints and event tags."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from torch.utils.data import Dataset

import train_runb_v7 as train
from data.v7_sampler import ModeSampler
from test_dual_model import small_model
from test_runb_v7_loss import layout, meta
from util.checkpoint import read_rgb_checkpoint
from util.v7_loss import BF_WEIGHT_FINAL, configure_v7


class TinyRecords(Dataset):
    def __init__(self, val=False):
        self.val = val
        self.pairs = [
            dict(record_id=f"r{i}", calligrapher="A", pool_type="dual", has_jt=True, has_bf=True)
            for i in range(229 if val else 128)
        ]
        self.weights = [1.0] * len(self.pairs)

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, key):
        if self.val:
            i, mode, seed, wm, wb = key, "FULL", key, 0, 0
        else:
            i, mode, seed = key[:3]
            wm = int(key[3]) if len(key) >= 4 else 0
            wb = int(key[4]) if len(key) >= 5 else 0
        rng = torch.Generator().manual_seed(seed)
        target = torch.randn(3, 16, 8, generator=rng)
        if self.val:
            mask = torch.zeros(8, 4, dtype=torch.bool)
            mask[4:] = True
        else:
            mask = torch.zeros(16, 8, dtype=torch.bool)
            if mode == "FULL":
                mask[8:] = True
            elif mode == "JT":
                mask[10:14, 2:6] = True
            else:
                mask[::2, 2:6] = True
        return dict(
            image=target * 0.4,
            target=target,
            valid=torch.ones_like(target),
            mask=mask,
            mode=mode,
            win_mode_count=wm,
            win_bf_active_count=wb,
            component_id=7 if mode == "JT" else -1,
            component="left",
            target_path=f"{i}.png",
            reference_path="ref.png",
            fixed_index=i,
            has_bf=(i < 133 if self.val else True),
            has_jt=(i >= 133 if self.val else True),
            stroke_reference={"key": str(i)},
        )


def tiny_generator(args=None, state=None):
    raw = small_model()
    raw.blocks[0].projection = torch.nn.Sequential(
        raw.blocks[0].projection, torch.nn.Dropout(p=0.1)
    )

    def teacher(p, t, b, *, capture=None):
        m = p[:, :1, 8:] < t[:, :1, 8:]
        return SimpleNamespace(
            bf=m,
            bf_extra=m,
            bf_missing=~m,
            bf_matched=m,
            bf_counts=torch.tensor([[1, 2]], dtype=torch.long),
        )

    raw = configure_v7(raw, teacher)
    raw.bf_min_support_pixels = 1
    if state is not None:
        raw.load_state_dict(state, strict=True)
    return raw


def shim(args):
    return (None, None, None, {"fixture": "tiny"})


def test_training_state_roundtrip_after_mid_epoch_interrupt_and_exact_tb_tags(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(train, "generator", tiny_generator)
    monkeypatch.setattr(
        train,
        "validation_card",
        lambda batch, i, pred, teacher, patch, epoch, **kw: train.png(
            train.card(batch, i, pred, None, patch)
        ),
    )
    monkeypatch.setattr(train, "check_inputs", shim)
    monkeypatch.setattr(train, "datasets", lambda *unused: (TinyRecords(), TinyRecords(True)))
    monkeypatch.setattr(
        train,
        "jt_training_card",
        lambda b, i, p, t, patch, caption: train.png(
            train.card(b, i, p, None, patch, caption=caption)
        ),
    )
    args = train.parser().parse_args(
        [
            "--device",
            "cpu",
            "--epochs",
            "2",
            "--workers",
            "0",
            "--batch-size",
            "16",
            "--save-every-updates",
            "1",
            "--train-preview-count",
            "8",
        ]
    )
    args.output = tmp_path / "uninterrupted"
    train.fit(args, 0, 1, torch.device("cpu"))
    args.output = tmp_path / "resumed"
    original = train.checkpoint

    def interrupt(*a, **kw):
        original(*a, **kw)
        if a[4].cursor == 64 and a[4].epoch == 0:
            raise InterruptedError("simulated stop after a committed optimizer step")

    with patch.object(train, "checkpoint", side_effect=interrupt), pytest.raises(InterruptedError):
        train.fit(args, 0, 1, torch.device("cpu"))
    args.resume = True
    train.fit(args, 0, 1, torch.device("cpu"))
    ref, got = [
        read_rgb_checkpoint(tmp_path / p / "checkpoint-last.pth")
        for p in ("uninterrupted", "resumed")
    ]
    assert ref["sampler"] == got["sampler"] and ref["progress"] == got["progress"]
    for key in ref["model"]:
        torch.testing.assert_close(ref["model"][key], got["model"][key], atol=0, rtol=0)
    for i in ref["optimizer"]["state"]:
        for k, v in ref["optimizer"]["state"][i].items():
            torch.testing.assert_close(v, got["optimizer"]["state"][i][k], atol=0, rtol=0)
    for ep in range(2):
        f = Path("epochs") / f"epoch-{ep:03d}.json"
        left = json.loads((tmp_path / "uninterrupted" / f).read_text())
        right = json.loads((tmp_path / "resumed" / f).read_text())
        assert left == right and left["train_samples"] == 128 and left["optimizer_updates"] == 2
        assert left["train_generator_batch_calls"] == 8
        assert left["validation"]["samples"] == 229
        assert left["validation"]["n_bf_active"] == 133
    from util.v7_dashboard import (
        DASHBOARD,
        EXTRA_VAL_SCALARS,
        HISTORICAL_L1,
        PARTS,
        TRAIN_SLOTS,
        TRAIN_TAG,
    )
    from math import fsum

    directory = args.output / DASHBOARD
    tb = EventAccumulator(str(directory), size_guidance={"images": 0}).Reload()
    expected_scalars = {"train/total", "val/total", HISTORICAL_L1} | {
        tag for key, tag in EXTRA_VAL_SCALARS if key in right["validation"]
    }
    assert set(tb.Tags()["scalars"]) == expected_scalars
    assert set(tb.Tags()["images"]) == {TRAIN_TAG, "epoch:000/validation", "epoch:001/validation"}
    assert [i.step for i in tb.Images(TRAIN_TAG)] == [
        e * TRAIN_SLOTS + i for e in range(2) for i in range(8)
    ]
    for tag in ("epoch:000/validation", "epoch:001/validation"):
        assert [i.step for i in tb.Images(tag)] == list(range(40))
    series = {k: EventAccumulator(str(directory / k)).Reload() for k in PARTS}
    for split in ("train", "val"):
        for ep in range(2):
            sub = [series[k].Scalars(f"{split}/components")[ep].value for k in PARTS]
            assert fsum(sub) == pytest.approx(tb.Scalars(f"{split}/total")[ep].value, rel=2e-6)
    assert tb.Scalars(HISTORICAL_L1)[-1].value == pytest.approx(right["validation"]["loss"])
    assert right["validation"]["objective"] != right["validation"]["loss"]
    assert got["progress"]["best_val"] == pytest.approx(
        min(x.value for x in tb.Scalars(HISTORICAL_L1))
    )
    hparams = json.loads((args.output / "hparams.json").read_text())
    assert hparams["version"] == train.VERSION
    assert hparams["modes"] == [0.7, 0.2, 0.1]
    assert hparams["pixel_masking"] is False
    assert hparams["smooth_l1_beta"] == pytest.approx(0.01)
    assert hparams["style_weight"] == pytest.approx(14.73)
    assert hparams["bf_warmup_epochs"] == 5
    assert hparams["bf_warmup_duration"] == 5
    assert hparams["bf_weight_final"] == pytest.approx(BF_WEIGHT_FINAL)
    assert hparams["bf_extra_defect_weight"] == pytest.approx(1.0)
    assert hparams["bf_missing_defect_weight"] == pytest.approx(4.0)
    assert hparams["bf_norm_mode"] == "full"
    assert hparams["edge_warmup_epochs"] == 5
    assert hparams["edge_warmup_duration"] == 5
    assert hparams["edge_weight_final"] == pytest.approx(0.50)
    assert hparams["edge_scales"] == [1, 3, 5]
    assert hparams["lr"] == pytest.approx(0.00195699)
    assert hparams["warmup_epochs"] == 10
    assert hparams["fp32_decoder_pred"] is True
    assert hparams["input_tokens_lrd_layer0"] is True
    assert hparams["bf16_grad_scaler_enabled"] is False


class WindowProbe(torch.nn.Module):
    patch_size = 1
    loss_func = "smoothl1"
    smooth_l1_beta = 0.01
    style_weight = 0.0
    edge_weight_final = 0.0
    edge_scales = (1, 3, 5)
    edge_scale_weights = (0.35, 0.35, 0.30)
    bf_warmup_epochs = 0
    bf_warmup_duration = 0
    bf_weight_final = 0.32
    bf_extra_defect_weight = 1.0
    bf_missing_defect_weight = 4.0
    bf_norm_mode = "full"
    bf_defect_ink_weight = 1.5
    bf_overlap_policy = "independent"
    bf_min_support_pixels = 1
    mode_weights = {"BF": 0.7, "JT": 0.2, "FULL": 0.1}

    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(0.3))

    def get_dynamic_loss_weights(self, epoch):
        return 0.0, 0.0

    def vgg_loss(self, p, t, per_sample=False):
        return p.new_zeros(len(p)) if per_sample else p.new_zeros(())

    @staticmethod
    def stroke_regions(pred, target, batch):
        from types import SimpleNamespace

        h = target.shape[2] // 2
        bf = torch.ones((len(pred), 1, h, target.shape[3]), dtype=torch.bool, device=pred.device)
        z = torch.zeros_like(bf)
        return SimpleNamespace(bf=bf, bf_extra=z, bf_missing=z, jt=z)

    @staticmethod
    def inputs(rank, step):
        mode = "BF" if step < 8 else ("JT" if step < 10 else "FULL")
        features = torch.ones(2, 3, 4, 2) * (0.15 + rank + 0.05 * step)
        features[1, 0] *= -2.0
        mask = torch.zeros((2, 4, 2), dtype=torch.bool)
        if mode == "FULL":
            mask[:, 2:] = True
        elif mode == "JT":
            mask[:, 2:, 0] = True
        else:
            mask[:, ::2, :] = True
        valid = torch.ones_like(features)
        win_m = 32 if mode == "BF" else (8 if mode == "JT" else 24)
        has_bf = torch.tensor([True, False] if mode == "JT" else [True, True])
        return mode, features, mask, valid, win_m, has_bf

    def forward(self, rank, step):
        from util.v7_loss import mixed_objective

        mode, f, m, v, wm, has_bf = self.inputs(rank, step)
        return mixed_objective(
            self,
            self.scale * f,
            torch.zeros_like(f),
            m,
            v,
            10,
            {
                "mode": [mode, mode],
                "has_bf": has_bf,
                "stroke_reference": {"bf_count": torch.tensor([1, 1])},
                "win_mode_count": torch.tensor([wm, wm]),
                "win_bf_active_count": torch.tensor([28, 28]),
                "world_size": 2,
            },
        )[0]


def check_ddp_window_equivalence(rank):
    from contextlib import nullcontext
    from util.pen_loss import local_bf_loss, uniform_rgb_loss

    wrapped = torch.nn.parallel.DistributedDataParallel(WindowProbe())
    # Two ranks, 16 homogeneous microbatches of size 2 => 64-sample window (28 active Local BF).
    for j in range(16):
        with wrapped.no_sync() if j < 15 else nullcontext():
            wrapped(rank, j).backward()

    scale = torch.tensor(0.3, requires_grad=True)
    by_mode = {"BF": [], "JT": [], "FULL": []}
    bf_active = []
    for j in range(16):
        for r in range(2):
            mode, f, m, v, _, has_bf = WindowProbe.inputs(r, j)
            p = scale * f
            gt = torch.zeros_like(p)
            if mode == "BF":
                vals = uniform_rgb_loss(p, gt, m[:, None] & v.bool(), beta=0.01)
            else:
                v_eff = (v.bool() & m[:, None]) if mode == "JT" else v.bool()
                vals = uniform_rgb_loss(p[:, :, 2:], gt[:, :, 2:], v_eff[:, :, 2:], beta=0.01)
                bf_dom = torch.ones((2, 1, 2, 2), dtype=torch.bool)
                z_dom = torch.zeros_like(bf_dom)
                bf_vals, _ = local_bf_loss(
                    p[:, :, 2:],
                    gt[:, :, 2:],
                    v_eff[:, :, 2:],
                    bf_dom,
                    has_bf,
                    bf_extra_domain=z_dom,
                    bf_missing_domain=z_dom,
                    defect_k=1.5,
                    extra_defect_k=1.0,
                    missing_defect_k=4.0,
                    beta=0.01,
                    min_support_pixels=1,
                    norm_mode="full",
                )
                for idx in range(2):
                    if has_bf[idx]:
                        bf_active.append(bf_vals[idx])
            by_mode[mode].extend(vals.unbind(0))
    assert len(bf_active) == 28
    exact_window = sum(
        WindowProbe.mode_weights[m] * torch.stack(xs).mean() for m, xs in by_mode.items()
    ) + WindowProbe.bf_weight_final * torch.stack(bf_active).mean()
    (want_grad,) = torch.autograd.grad(exact_window, scale)
    torch.testing.assert_close(wrapped.module.scale.grad, want_grad, rtol=2e-6, atol=1e-7)


def _rank(rank, folder):
    dist = torch.distributed
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=f"file://{folder}/store")
    try:
        data = TinyRecords()
        s = ModeSampler(data.pairs, data.weights, seed=7, microbatch_size=2, update_size=64)
        s.begin(0, 128)
        mine = s.shard(rank, 2)
        shards = [None, None]
        dist.all_gather_object(shards, mine)
        rebuilt = []
        for t in range(len(mine) // 2):
            for sh in shards:
                rebuilt.extend(sh[2 * t : 2 * t + 2])
        assert rebuilt == s.plan
        model = torch.nn.parallel.DistributedDataParallel(tiny_generator())
        opt = torch.optim.SGD(model.parameters(), lr=0.01)
        for modes, has in ((["BF"], [True]), (["FULL"] if rank == 0 else ["JT"], [rank == 0])):
            im, t, mask, v = layout(modes, pixel=True)
            opt.zero_grad()
            loss, _, _ = model(im, t, mask, v, epoch=30, no_gan=True, v7_batch=meta(modes, has))
            loss.backward()
            opt.step()
        weights = [torch.zeros_like(model.module.decoder_pred[-1].weight) for _ in range(2)]
        dist.all_gather(weights, model.module.decoder_pred[-1].weight)
        assert torch.equal(*weights)
        check_ddp_window_equivalence(rank)
    finally:
        dist.destroy_process_group()


def test_two_real_gloo_ranks_share_global_plan_and_window_gradients(tmp_path):
    if not torch.distributed.is_gloo_available():
        pytest.skip("the installed PyTorch lacks Gloo")
    torch.multiprocessing.spawn(_rank, args=(str(tmp_path),), nprocs=2, join=True)


def test_offline_historical_quality_and_s_match_on_common_predictions(tmp_path):
    """Only the training-region J diagnostic disappears from the offline report."""
    from copy import deepcopy
    from torch.utils.data import default_collate
    from util.dual_loss import LowerJietiLoss
    from util.dual_training import evaluate_dual, historical_score

    rows = [TinyRecords(True)[i] for i in (0, 133)]
    for r in rows:
        r["random_mask"] = r["mask"].clone()
        r["random_mask"][1::2] = True
        r["pen_mask"] = r["random_mask"].clone()
        r["voro"] = torch.ones((4, 4), dtype=torch.long)
        r["voro"][:, 2:] = 2
        r["valid_parts"] = r["instance_valid"] = torch.tensor([True, True, False, False])
    batch = default_collate(rows)
    raw = tiny_generator()

    def regions(p, gt, b):
        assert not torch.is_grad_enabled()
        keep = p[:, :1, 8:] < gt[:, :1, 8:]
        parts = torch.zeros(len(p), 4, 8, 8, dtype=torch.bool)
        parts[:, 0, :, :4] = True
        parts[:, 1, :, 4:] = True
        valid = b["instance_valid"].bool()
        return SimpleNamespace(
            bf=keep,
            bf_gt=keep,
            bf_extra=keep,
            bf_missing=~keep,
            gen_parts=parts,
            gt_parts=parts,
            matched=valid,
            bf_counts=torch.tensor([[1, 2], [0, 0]]),
        )

    raw.stroke_regions = regions
    coef = tmp_path / "eval.json"
    coef.write_text(json.dumps({"coef": {"centroid": 1.2, "logsigma": 1.0, "shape": 0.7}}))
    settings = SimpleNamespace(
        dual_eval_calibration_json=coef,
        jieti_pool=4,
        jieti_k_max=4,
        jieti_soft_fg="linear",
        jieti_pred_mass_ratio=0.1,
    )
    legacy = deepcopy(raw)
    legacy.runb_v7 = False
    legacy.dual_jieti_loss = LowerJietiLoss(pool=4)
    old = evaluate_dual([batch], legacy, torch.device("cpu"), 30, settings)
    v7 = evaluate_dual([batch], raw, torch.device("cpu"), 30, settings)
    assert old.pop("stroke_region_J") is not None
    assert v7 == old and not hasattr(raw, "dual_jieti_loss")
    denom = dict(L1_BF=0.8, L1_JT=0.7, J=1.3)
    assert historical_score(v7, denom) == historical_score(old, denom)
    assert all(p.grad is None for p in raw.parameters())


def test_validation_uses_per_sample_uniform_rgb_and_conditional_local_bf(monkeypatch):
    from torch.utils.data import DataLoader, default_collate
    from util.pen_loss import uniform_rgb_loss

    class FixedProbe(WindowProbe):
        bf_weight_final = 0.20
        bf_min_support_pixels = 1

        def predict_full(self, image, target, mask):
            return image

        def stroke_regions(self, p, t, b, *, capture=None):
            z = torch.ones_like(p[:, :1, 2:], dtype=torch.bool)
            return SimpleNamespace(
                bf=z,
                bf_extra=torch.zeros_like(z),
                bf_missing=torch.zeros_like(z),
                bf_counts=torch.tensor([[2, 4]], dtype=torch.long),
            )

    items = []
    for i in range(229):
        gt = torch.zeros((3, 4, 2))
        v = torch.ones_like(gt)
        im = torch.ones_like(gt) * (0.8 if i % 2 else -0.2)
        mask = torch.zeros((4, 2), dtype=torch.bool)
        mask[2:] = True
        items.append(
            dict(
                image=im,
                target=gt,
                valid=v,
                mask=mask,
                has_bf=i < 133,
                has_jt=i >= 133,
                fixed_index=i,
                stroke_reference={},
            )
        )
    monkeypatch.setattr(train, "validation_card", lambda *a, **kw: b"unit test card")
    stats, _ = train.validate(
        FixedProbe(), DataLoader(items, batch_size=2), torch.device("cpu"), 10, 1
    )
    rgb_sum, bf_sum, historic = 0.0, 0.0, 0.0
    for i, item in enumerate(items):
        b = default_collate([item])
        pred, gt = b["image"], b["target"]
        active = b["valid"].bool() & b["mask"][:, None]
        val_rgb = uniform_rgb_loss(pred[:, :, 2:], gt[:, :, 2:], b["valid"][:, :, 2:].bool(), beta=0.01)
        rgb_sum += float(val_rgb[0])
        if i < 133:
            bf_sum += float(val_rgb[0])  # full-area bf=1 everywhere with extra/missing=0 equals uniform RGB
        historic += float(((pred - gt).abs() * active).sum() / (active.sum() + 0.01))
    assert stats["components"]["RGB"] == pytest.approx(rgb_sum / 229, rel=1e-6)
    # Conditional active mean divides by 133 active BF pairs, NOT 229!
    assert stats["components"]["Local BF"] == pytest.approx(0.20 * bf_sum / 133, rel=1e-6)
    assert stats["objective"] == pytest.approx(
        stats["components"]["RGB"] + stats["components"]["Local BF"], rel=1e-6
    )
    assert stats["loss"] == pytest.approx(historic / 229, rel=1e-6)
    assert stats["BF_match_rate"] == pytest.approx(0.5)
    assert "ink_ratio" in stats and "mid_gray" in stats
    assert 0.0 <= stats["mid_gray"] <= 1.0


def test_reject_retired_rgb_protocol_for_resume(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "check_inputs", shim)
    monkeypatch.setattr(train, "datasets", lambda *args: (TinyRecords(), TinyRecords(True)))
    args = train.parser().parse_args(["--resume", "--device", "cpu", "--output", str(tmp_path)])
    torch.save(
        {"version": "runb-v7-single-forward-1", "signature": {}}, tmp_path / "checkpoint-last.pth"
    )
    with pytest.raises(ValueError, match="compatible v7 checkpoint"):
        train.fit(args, 0, 1, torch.device("cpu"))


def _ddp_disc_rank(rank, folder):
    from util.v7_gan import PatchDiscriminator, discriminator_hinge

    dist = torch.distributed
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=f"file://{folder}/store")
    try:
        torch.manual_seed(123 + rank)
        disc = PatchDiscriminator(width=8)
        for t in list(disc.parameters()) + list(disc.buffers()):
            dist.broadcast(t.data, src=0)
        opt_d = torch.optim.Adam(disc.parameters(), lr=1e-3, betas=(0.5, 0.999))
        # Asymmetric step: only rank 1 sees a non-BF batch while rank 0 has 0 non-BF microbatches.
        d_mb = 0
        if rank == 1:
            im = torch.randn(2, 3, 64, 64)
            real = torch.randn(2, 3, 64, 64)
            fake = torch.randn(2, 3, 64, 64)
            d_loss, _, _ = discriminator_hinge(disc, im, real, fake)
            d_loss.backward()
            d_mb = 1
        d_mb = train._step_disc(disc, opt_d, d_mb, torch.device("cpu"), world=2)
        assert d_mb == 0
        for p in disc.parameters():
            out = [torch.zeros_like(p) for _ in range(2)]
            dist.all_gather(out, p.data)
            assert torch.allclose(out[0], out[1], atol=1e-6)
        for b in disc.buffers():
            out = [torch.zeros_like(b) for _ in range(2)]
            dist.all_gather(out, b.data)
            assert torch.equal(out[0], out[1])
    finally:
        dist.destroy_process_group()


def test_ddp_discriminator_step_syncs_asymmetric_ranks_and_buffers(tmp_path):
    if not torch.distributed.is_gloo_available():
        pytest.skip("the installed PyTorch lacks Gloo")
    torch.multiprocessing.spawn(_ddp_disc_rank, args=(str(tmp_path),), nprocs=2, join=True)


def test_discriminator_delay_gate_activates_one_epoch_before_adv_start():
    sentinel = object()
    assert [ep for ep in range(42) if train.disc_is_active(sentinel, ep, 40)] == [39, 40, 41]
    assert train.disc_is_active(sentinel, 0, 1) is True
    assert train.disc_is_active(None, 40, 40) is False
