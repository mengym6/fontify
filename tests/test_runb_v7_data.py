import json
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
from PIL import Image

from data.dual_dataset import fixed_augmentation_seed
from data.v7_dataset import V7TrainDataset, affine_row, background_pixel_mask
from data.v7_sampler import (
    DEFAULT_MODE_CYCLE,
    DEFAULT_MODE_RATIOS,
    Draw,
    MODES,
    ModeSampler,
    epoch_draw_count,
)
from test_dual_data import RandomMask
from util.dual_targets import load_cached_targets, pool_weights


pytest_plugins = ("test_dual_data",)


@pytest.fixture
def training(synthetic_data):
    root, _, _, manifest, _, _, cache = synthetic_data
    return V7TrainDataset(root, [manifest], cache, RandomMask(), augment_bf=False)


def test_dual_record_keeps_one_id_target_and_patch_level_mode_masks(training):
    ds = training
    assert ds.pixel_masking is False
    i = next(i for i, r in enumerate(ds.pairs) if r["pool_type"] == "dual")
    row = ds.pairs[i]
    assert len({r["record_id"] for r in ds.pairs}) == len(ds)
    sample = {m: ds[Draw(i, m, 11, 44, 17)] for m in MODES}
    assert {s["sample_key"] for s in sample.values()} == {row["record_id"]}
    for s in sample.values():
        assert s["has_bf"] and s["has_jt"]
        assert s["target_path"] == row["target_path"] != row["jt_target_path"]
        assert torch.equal(s["target"], sample["BF"]["target"])
        assert torch.equal(s["image"], sample["BF"]["image"])
        assert s["mask"].shape == (56, 28) and s["mask"].dtype == torch.bool
        assert s["win_mode_count"] == 44 and s["win_bf_active_count"] == 17

    # FULL: upper visible, lower completely masked (28x28 patches).
    assert not sample["FULL"]["mask"][:28].any() and sample["FULL"]["mask"][28:].all()

    # JT: upper visible, lower = native component patch mask (no background union).
    assert not sample["JT"]["mask"][:28].any()
    ids = ds._cache_index[row["target_path"]]["annotation_ids"]
    slot = ids.index(sample["JT"]["component_id"])
    data = load_cached_targets(ds.target_cache_dir, row)
    comp_px = data["regions"][slot].astype(bool)
    comp_patches = comp_px.reshape(28, 16, 28, 16).mean((1, 3)) > ds.mask_coverage_threshold
    assert np.array_equal(comp_patches, sample["JT"]["mask"][28:].numpy())
    assert not sample["JT"]["mask"][28:].all()

    # BF: both rows = 11 selected native BF regions converted to 16x16 patches (no background union).
    with fixed_augmentation_seed(11):
        import random

        ref = random.choice(ds.pair_type_dict[(row["calligrapher"], row["pool_type"])])
        bf_top = ds._bf_mask(ds.pairs[ref])
        bf_bot = ds._bf_mask(row)
    expected_bf = ds._semantic_mask(bf_top, bf_bot).astype(bool)
    assert np.array_equal(sample["BF"]["mask"].numpy(), expected_bf)

    # Opt-in pixel_masking=True still works cleanly for 896x448 ablations.
    ds.pixel_masking = True
    px_bf = ds[Draw(i, "BF", 11)]
    px_jt = ds[Draw(i, "JT", 11)]
    px_full = ds[Draw(i, "FULL", 11)]
    assert px_bf["mask"].shape == (896, 448)
    assert px_jt["mask"].shape == (896, 448) and not px_jt["mask"][:448].any()
    assert px_full["mask"].shape == (896, 448) and px_full["mask"][448:].all()
    bg_lower = background_pixel_mask(ds._load_image(row["target_path"], is_target=True))
    assert np.array_equal(comp_px | bg_lower, px_jt["mask"][448:].numpy())
    ds.pixel_masking = False

    for i, row in enumerate(ds.pairs):
        invalid = [m for m in MODES if not row["has_jt" if m == "JT" else "has_bf"]]
        for mode in invalid:
            with pytest.raises(ValueError, match="Ineligible"):
                ds[Draw(i, mode, 11)]


def test_bf_affine_image_target_and_patch_mask_align_before_color_jitter(training):
    yy, xx = np.ogrid[:448, :448]
    sem = (((xx - 156) / 39) ** 2 + ((yy - 107) / 18) ** 2 < 1).astype(np.uint8)
    im = Image.fromarray(np.where(sem, 0, 255).astype(np.uint8)).convert("RGB")
    x, t, m = affine_row(im, im, sem, (21, -17), 0.94)
    assert np.array_equal(x, t) and set(np.unique(m)) == {0, 1}
    ink = np.asarray(t)[:, :, 0] < 128
    from scipy.ndimage import binary_dilation, binary_erosion

    inv = 1 / 0.94
    matrix = (inv, 0, 224 - (224 + 21) * inv, 0, inv, 224 - (224 - 17) * inv)
    expected = Image.fromarray(sem).transform(
        im.size, Image.Transform.AFFINE, matrix, resample=Image.Resampling.NEAREST
    )
    assert np.array_equal(m, np.asarray(expected))
    assert np.all(ink[binary_erosion(m)]) and not np.any(ink[~binary_dilation(m)])
    assert np.max(np.abs(np.argwhere(ink).mean(0) - np.argwhere(m).mean(0))) < 0.2

    ds = training
    ds.augment_bf = True
    idx = next(i for i, r in enumerate(ds.pairs) if r["has_bf"] and r["has_jt"])
    from data.v7_dataset import affine_row as affine

    with patch("data.v7_dataset.affine_row", wraps=affine) as transform:
        bf = ds[Draw(idx, "BF", 7)]
        assert transform.call_count == 2
        assert transform.call_args_list[0].args[-2:] == transform.call_args_list[1].args[-2:]
        shifts, scale = transform.call_args.args[-2:]
        assert max(map(abs, shifts)) <= 22 and 0.9 <= scale <= 1.1
        for mode in ("JT", "FULL"):
            ds[Draw(idx, mode, 7)]
        assert transform.call_count == 2

    # Patch mask is deterministic under fixed seed and invariant to color_jitter.
    assert bf["mask"].shape == (56, 28)
    assert torch.equal(bf["mask"], ds[Draw(idx, "BF", 7)]["mask"])
    ds.color_jitter = True
    bf_jitter = ds[Draw(idx, "BF", 7)]
    assert torch.equal(bf["mask"], bf_jitter["mask"])
    ds.color_jitter = False


def real_records():
    path = (
        Path(__file__).resolve().parents[1]
        / "fontdata_runb_reviewed/train_json_dual_complete/train_dual.json"
    )
    return json.loads(path.read_text())


def test_homogeneous_microbatches_no_jt_only_clustering_and_exact_70_20_10_quotas():
    rows = real_records()
    s = ModeSampler(rows, pool_weights(rows), seed=41, microbatch_size=2, update_size=64)
    subpool_streams = {sp: [] for sp in s.subpools}
    mode_counts = Counter()
    start = 0
    for epoch in range(15):
        n = epoch_draw_count(epoch, len(rows), 64)
        assert n in (1024, 1088)
        s.begin(epoch, n)
        # Every bs=2 physical microbatch must be 100% homogeneous in mode and share window metadata.
        for j in range(0, n, 2):
            a, b = s.plan[j], s.plan[j + 1]
            assert a.mode == b.mode
            assert a.win_mode_count == b.win_mode_count and a.win_mode_count > 0
            assert a.win_bf_active_count == b.win_bf_active_count
            assert 15 <= a.win_bf_active_count <= 19
        # Every 64-sample update window must match exact recorded window counts.
        for w0 in range(0, n, 64):
            win = s.plan[w0 : w0 + 64]
            wc = Counter(d.mode for d in win)
            assert wc["BF"] in (44, 46) and wc["JT"] in (12, 14) and wc["FULL"] in (6, 8)
            actual_active = sum(
                d.mode != "BF" and rows[d.index]["has_bf"] for d in win
            )
            for d in win:
                assert d.win_mode_count == wc[d.mode]
                assert d.win_bf_active_count == actual_active
        # JT_ONLY must NEVER cluster at 0% or 100% in any epoch (native ratio 193/810 = 23.83%).
        jt_draws = [d for d in s.plan if d.mode == "JT"]
        jt_only_frac = sum(not rows[d.index]["has_bf"] for d in jt_draws) / len(jt_draws)
        assert 0.21 <= jt_only_frac <= 0.27, f"epoch {epoch}: jt_only_frac={jt_only_frac:.3f}"

        for d in s.plan:
            assert rows[d.index]["has_jt" if d.mode == "JT" else "has_bf"]
            mode_counts[d.mode] += 1
            if d.mode == "JT":
                sp = "JT_DUAL" if rows[d.index]["has_bf"] else "JT_ONLY"
            else:
                sp = d.mode
            subpool_streams[sp].append(d.index)
        s.advance(n)
        stats = s.statistics()
        assert stats["records"]["uses"] == n
        assert stats["repeats"] == n - len(set(d.index for d in s.plan))
        start += n

    # Every subpool visits its entire population without replacement per cycle.
    for sp, stream in subpool_streams.items():
        cycle = len(s.subpools[sp])
        for j in range(0, len(stream), cycle):
            chunk = stream[j : j + cycle]
            assert len(set(chunk)) == len(chunk)

    assert DEFAULT_MODE_RATIOS == (0.7, 0.2, 0.1)
    for m, p in zip(MODES, DEFAULT_MODE_RATIOS):
        assert abs(mode_counts[m] - start * p) <= 2.0
    assert sum(s.counts) == start and min(s.counts) > 0


def test_rank_shards_preserve_whole_microbatches_and_resume_state(tmp_path):
    rows = real_records()
    a = ModeSampler(rows, pool_weights(rows), 19, microbatch_size=2, update_size=64)
    a.begin(0, 1088)
    original = list(a.plan)

    def reconstruct(shards, mb):
        out = []
        n_steps = len(shards[0]) // mb
        for t in range(n_steps):
            for sh in shards:
                out.extend(sh[t * mb : (t + 1) * mb])
        return out

    shards4 = [a.shard(rank, 4) for rank in range(4)]
    assert reconstruct(shards4, 2) == original
    for sh in shards4:
        for j in range(0, len(sh), 2):
            assert sh[j].mode == sh[j + 1].mode

    assert a.cursor == 0
    a.advance(192)
    path = tmp_path / "state.pth"
    torch.save(a.state_dict(), path)
    replicas = []
    for rank in range(4):
        b = ModeSampler(rows, pool_weights(rows), 999, microbatch_size=2, update_size=64)
        b.load_state_dict(torch.load(path, weights_only=True))
        replicas.append(b.shard(rank, 4))
    assert reconstruct(replicas, 2) == original[192:]
    for s in (a, b):
        s.advance(1088 - 192)
        s.begin(1, 1088)
    assert a.plan == b.plan and a.state_dict() == b.state_dict()
    swapped = ModeSampler(rows[::-1], pool_weights(rows[::-1]), 19)
    with pytest.raises(ValueError, match="manifest"):
        swapped.load_state_dict(a.state_dict())
    legacy_cycle = ("BF", "BF", "JT", "BF", "BF", "BF", "BF", "FULL", "BF", "BF")
    different_modes = ModeSampler(rows, pool_weights(rows), 19, mode_cycle=legacy_cycle)
    assert different_modes.mode_cycle != DEFAULT_MODE_CYCLE
    with pytest.raises(ValueError, match="mode cycle"):
        different_modes.load_state_dict(a.state_dict())


def test_author_balance_power_reweights_authors_without_starvation_and_resumes(tmp_path):
    # Imbalanced 2-author dataset: 90 A vs 10 B (9:1). With power=0.5, per-record rate ratio B/A = 3.0.
    rows = [
        dict(
            record_id=f"rec-{i}",
            pool_type="dual",
            calligrapher="A" if i < 90 else "B",
            has_bf=True,
            has_jt=True,
        )
        for i in range(100)
    ]
    w = [1.0] * len(rows)
    plain = ModeSampler(rows, w, seed=7, microbatch_size=2, update_size=64)
    bal = ModeSampler(rows, w, seed=7, microbatch_size=2, update_size=64, author_balance_power=0.5)
    assert bal.identity != plain.identity
    for ep in range(10):
        bal.begin(ep, 128)
        if ep == 4:
            bal.advance(64)
            snap = bal.state_dict()
            resumed = ModeSampler(
                rows, w, seed=999, microbatch_size=2, update_size=64, author_balance_power=0.5
            )
            resumed.load_state_dict(snap)
            assert resumed.shard(0, 2) == bal.shard(0, 2)
            bal.advance(64)
        else:
            bal.advance(128)
    stats = bal.statistics()["by_author"]
    # Per-record mean exposure ratio B/A should be close to sqrt(90/10) = 3.0 without starvation.
    ratio = stats["B"]["mean"] / stats["A"]["mean"]
    assert 2.85 <= ratio <= 3.15
    assert stats["A"]["cumulative_unique"] == 90 and stats["B"]["cumulative_unique"] == 10
    for sp in ("BF", "FULL", "JT_DUAL"):
        counts_a = [bal.subpool_counts[sp][i] for i in range(90)]
        counts_b = [bal.subpool_counts[sp][i] for i in range(90, 100)]
        assert max(counts_a) - min(counts_a) <= 2
        assert max(counts_b) - min(counts_b) <= 2
