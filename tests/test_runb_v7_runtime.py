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
