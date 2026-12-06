"""End-to-end CPU tests of the real trainer, DDP routing, checkpoints and event tags."""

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
from util.v7_loss import configure_v7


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
            i, mode, seed = key, "FULL", key
        else:
            i, mode, seed = key
        rng = torch.Generator().manual_seed(seed)
        target = torch.randn(3, 16, 8, generator=rng)
        mask = torch.zeros(8, 4, dtype=torch.bool)
        if mode == "FULL":
            mask[4:] = True
        elif mode == "JT":
            mask[5:7, 1:3] = True
        else:
            mask[::2, 1:3] = True
        return dict(
            image=target * 0.4,
            target=target,
            valid=torch.ones_like(target),
            mask=mask,
            mode=mode,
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
    raw.improved_edge_detection = lambda x: x.mean(1, True)

    def teacher(p, t, b, *, capture=None):
        m = p[:, :1, 8:] < t[:, :1, 8:]
        return SimpleNamespace(bf=m, bf_extra=m, bf_missing=~m, bf_matched=m)

    raw = configure_v7(raw, teacher)
    if state is not None:
        raw.load_state_dict(state, strict=True)
    return raw


def shim(args):
    return (None, None, None, {"fixture": "tiny"})


def test_training_state_roundtrip_after_mid_epoch_interrupt_and_exact_tb_tags(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(train, "generator", tiny_generator)
    # Synthetic eight-pixel glyphs have no COCO references or real teacher.
    monkeypatch.setattr(
        train,
        "validation_card",
        lambda batch, i, pred, teacher, patch, epoch, **kw: train.png(
            train.card(batch, i, pred, None, patch)
        ),
    )
    monkeypatch.setattr(train, "check_inputs", shim)
    monkeypatch.setattr(train, "datasets", lambda *unused: (TinyRecords(), TinyRecords(True)))
    # This integration fixture has no COCO source. The scoped recognizer is covered separately.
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

    def interrupt(*a):
        original(*a)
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
    from util.v7_dashboard import DASHBOARD, PARTS, TRAIN_SLOTS, TRAIN_TAG, HISTORICAL_L1
    from math import fsum

    directory = args.output / DASHBOARD
    tb = EventAccumulator(str(directory), size_guidance={"images": 0}).Reload()
    assert set(tb.Tags()["scalars"]) == {"train/total", "val/total", HISTORICAL_L1}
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
    assert hparams["modes"] == [0.5, 0.1, 0.4]
    assert hparams["mask_background_patches"] is True
    assert hparams["bf_warmup_epochs"] == 10
    assert hparams["bf_weight_final"] == pytest.approx(0.5)
    assert hparams["fp32_decoder_pred"] is True
    assert hparams["input_tokens_lrd_layer0"] is True


class AreaProbe(torch.nn.Module):
    patch_size = 1
    loss_func = "smoothl1"
    style_weight = 0.0
    f2_extra_ink_weight = 1.0
    bf_defect_ink_weight = 1.5
    bf_extra_ink_weight = 1.0
    bf_overlap_policy = "independent"

    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(0.3))

    def get_dynamic_loss_weights(self, epoch):
        return 0.0, 0.0

    def vgg_loss(self, p, t):
        return p.new_zeros(())

    def improved_edge_detection(self, v):
        return v[:, :1]

    @staticmethod
    def inputs(rank, step):
        features = torch.ones(2, 3, 4, 2) * (0.15 + rank + 0.05 * step)
        features[1, 0] *= -2.0
        mask = torch.zeros((2, 4, 2), dtype=torch.bool)
        mask[0, 0, 0] = True
        mask[1, 2:] = True
        valid = torch.ones_like(features)
        if rank == 0 or step < 4:
            valid[1].zero_()
            valid[1, 0, 2, 1] = 1
        return features, mask, valid

    def forward(self, rank, step):
        from util.v7_loss import mixed_objective

        f, m, v = self.inputs(rank, step)
        return mixed_objective(
            self,
            self.scale * f,
            torch.zeros_like(f),
            m,
            v,
            0,
            {"mode": ["BF", "FULL"], "has_bf": torch.tensor([True, False])},
        )[0]


def check_ddp_accumulation_area(rank):
    from contextlib import nullcontext
    import torch.nn.functional as F

    wrapped = torch.nn.parallel.DistributedDataParallel(AreaProbe())
    # Two ranks, two real samples per local forward, and 16 accumulation steps.
    for j in range(16):
        with wrapped.no_sync() if j < 15 else nullcontext():
            (wrapped(rank, j) / 16).backward()
    scale = torch.tensor(0.3, requires_grad=True)
    local = []
    global_micro = []
    all_num = []
    all_count = []
    for j in range(16):
        nums = []
        counts = []
        for r in range(2):
            f, m, v = AreaProbe.inputs(r, j)
            p = scale * f
            active = (m[:, None] & v.bool()).expand_as(p)
            num = (
                F.smooth_l1_loss(p, torch.zeros_like(p), reduction="none", beta=0.01)
                * active
            ).sum()
            count = active.sum()
            local.append(num / (count + 0.01))
            nums.append(num)
            counts.append(count)
        global_micro.append(sum(nums) / (sum(counts) + 0.01))
        all_num.extend(nums)
        all_count.extend(counts)

    def grad(x):
        return torch.autograd.grad(x, scale, retain_graph=True)[0]

    got = wrapped.module.scale.grad
    torch.testing.assert_close(got, grad(sum(local) / 32), rtol=2e-6, atol=1e-7)
    assert not torch.isclose(got, grad(sum(global_micro) / 16), rtol=1e-3)
    assert not torch.isclose(got, grad(sum(all_num) / (sum(all_count) + 0.01)), rtol=1e-3)


def _rank(rank, folder):
    dist = torch.distributed
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=f"file://{folder}/store")
    try:
        data = TinyRecords()
        s = ModeSampler(data.pairs, data.weights, seed=7)
        s.begin(0, 128)
        mine = s.shard(rank, 2)
        shards = [None, None]
        dist.all_gather_object(shards, mine)
        assert [x for pair in zip(*shards) for x in pair] == s.plan
        # Different objectives on each rank still reduce the same generator weights.
        model = torch.nn.parallel.DistributedDataParallel(tiny_generator())
        opt = torch.optim.SGD(model.parameters(), lr=0.01)
        for modes, has in ((["BF"], [True]), (["FULL"] if rank == 0 else ["JT"], [rank == 0])):
            im, t, mask, v = layout(modes)
            opt.zero_grad()
            loss, _, _ = model(im, t, mask, v, epoch=30, no_gan=True, v7_batch=meta(modes, has))
            loss.backward()
            opt.step()
        weights = [torch.zeros_like(model.module.decoder_pred[-1].weight) for _ in range(2)]
        dist.all_gather(weights, model.module.decoder_pred[-1].weight)
        assert torch.equal(*weights)
        check_ddp_accumulation_area(rank)
    finally:
        dist.destroy_process_group()


def test_two_real_gloo_ranks_share_global_plan_and_mixed_gradients(tmp_path):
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
    # Hold all GEN/GT and domain answers fixed across the two evaluation paths.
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


def test_validation_uses_per_forward_rgb_while_historical_l1_stays_per_glyph(monkeypatch):
    from torch.utils.data import DataLoader, default_collate
    import torch.nn.functional as F

    class FixedProbe(AreaProbe):
        def predict_full(self, image, target, mask):
            return image

        def stroke_regions(self, p, t, b, *, capture=None):
            z = torch.zeros_like(p[:, :1, 2:], dtype=torch.bool)
            return SimpleNamespace(bf=z, bf_extra=z, bf_missing=z)

    items = []
    for i in range(229):
        gt = torch.zeros((3, 4, 2))
        v = torch.ones_like(gt)
        if i % 2 == 0:
            v.zero_()
            v[0, 2, 0] = 1
        im = torch.ones_like(gt) * (0.8 if i % 2 else -0.1)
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
    rgb, historic, old = 0.0, 0.0, 0.0
    for start in range(0, len(items), 2):
        b = default_collate(items[start : start + 2])
        pred, gt = b["image"], b["target"]
        active = b["valid"].bool() & b["mask"][:, None]
        num = (
            (
                F.smooth_l1_loss(pred, gt, reduction="none", beta=0.01)
                * active
            )
            .flatten(1)
            .sum(1)
        )
        count = active.flatten(1).sum(1)
        rgb += float(num.sum() / (count.sum() + 0.01)) * len(pred)
        old += float((num / (count + 0.01)).sum())
        historic += float((((pred - gt).abs() * active).flatten(1).sum(1) / (count + 0.01)).sum())
    assert stats["components"]["RGB"] == pytest.approx(rgb / 229, abs=1e-7)
    assert stats["objective"] == pytest.approx(rgb / 229, abs=1e-7)
    assert stats["loss"] == pytest.approx(historic / 229, abs=1e-7)
    assert abs(stats["objective"] - old / 229) > 0.1


def test_reject_retired_rgb_protocol_for_resume(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "check_inputs", shim)
    monkeypatch.setattr(train, "datasets", lambda *args: (TinyRecords(), TinyRecords(True)))
    args = train.parser().parse_args(["--resume", "--device", "cpu", "--output", str(tmp_path)])
    torch.save(
        {"version": "runb-v7-single-forward-1", "signature": {}}, tmp_path / "checkpoint-last.pth"
    )
    with pytest.raises(ValueError, match="compatible v7 checkpoint"):
        train.fit(args, 0, 1, torch.device("cpu"))
