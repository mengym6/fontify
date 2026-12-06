import json
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
from PIL import Image

from data.dual_dataset import fixed_augmentation_seed
from data.v7_dataset import V7TrainDataset, affine_row, pure_background_patches
from data.v7_sampler import (
    DEFAULT_MODE_CYCLE,
    DEFAULT_MODE_RATIOS,
    Draw,
    MODES,
    ModeSampler,
    epoch_draw_count,
    quotas,
)
from test_dual_data import RandomMask
from util.dual_targets import load_cached_targets, pool_weights


pytest_plugins = ("test_dual_data",)


@pytest.fixture
def training(synthetic_data):
    root, _, _, manifest, _, _, cache = synthetic_data
    return V7TrainDataset(root, [manifest], cache, RandomMask(), augment_bf=False)


def test_dual_record_keeps_one_id_target_and_mode_specific_annotation(training):
    ds = training
    i = next(i for i, r in enumerate(ds.pairs) if r["pool_type"] == "dual")
    row = ds.pairs[i]
    assert len({r["record_id"] for r in ds.pairs}) == len(ds)
    sample = {m: ds[Draw(i, m, 11)] for m in MODES}
    assert {s["sample_key"] for s in sample.values()} == {row["record_id"]}
    for s in sample.values():
        assert s["has_bf"] and s["has_jt"]
        assert s["target_path"] == row["target_path"] != row["jt_target_path"]
        assert torch.equal(s["target"], sample["BF"]["target"])
        assert torch.equal(s["image"], sample["BF"]["image"])
    assert not sample["JT"]["mask"][:28].any()
    ids = ds._cache_index[row["target_path"]]["annotation_ids"]
    slot = ids.index(sample["JT"]["component_id"])
    data = load_cached_targets(ds.target_cache_dir, row)
    selected = data["regions"][slot].astype(bool).reshape(28, 16, 28, 16).mean((1, 3)) > 0.1
    bg_lower = pure_background_patches(ds._load_image(row["target_path"], is_target=True), 16)
    assert np.array_equal(selected | bg_lower, sample["JT"]["mask"][28:].numpy()) and selected.any()
    assert bg_lower.any() and not np.array_equal(selected, sample["JT"]["mask"][28:].numpy())
    assert sample["FULL"]["mask"][28:].all() and not sample["FULL"]["mask"][:28].any()
    # Independently replay v6.3's per-row semantic draw plus pure-background patch union.
    with fixed_augmentation_seed(11):
        import random

        ref = random.choice(ds.pair_type_dict[(row["calligrapher"], row["pool_type"])])
        expected_bf = ds._semantic_mask(ds._bf_mask(ds.pairs[ref]), ds._bf_mask(row)).astype(bool)
    bg_upper = pure_background_patches(
        ds._load_image(ds.pairs[ref]["target_path"], is_target=True), 16
    )
    expected_union = expected_bf | np.concatenate((bg_upper, bg_lower), axis=0)
    assert np.array_equal(sample["BF"]["mask"].numpy(), expected_union)
    # Disabling background patch union reproduces the legacy semantic-only BF and JT masks.
    ds.mask_background_patches = False
    assert np.array_equal(ds[Draw(i, "BF", 11)]["mask"].numpy(), expected_bf)
    assert np.array_equal(ds[Draw(i, "JT", 11)]["mask"][28:].numpy(), selected)
    ds.mask_background_patches = True
    for i, row in enumerate(ds.pairs):
        invalid = [m for m in MODES if not row["has_jt" if m == "JT" else "has_bf"]]
        for mode in invalid:
            with pytest.raises(ValueError, match="Ineligible"):
                ds[Draw(i, mode, 11)]


def test_bf_affine_image_target_and_nearest_mask_are_in_same_native_coordinates(training):
    yy, xx = np.ogrid[:448, :448]
    sem = (((xx - 156) / 39) ** 2 + ((yy - 107) / 18) ** 2 < 1).astype(np.uint8)
    im = Image.fromarray(np.where(sem, 0, 255).astype(np.uint8)).convert("RGB")
    x, t, m = affine_row(im, im, sem, (21, -17), 0.94)
    assert np.array_equal(x, t) and set(np.unique(m)) == {0, 1}
    ink = np.asarray(t)[:, :, 0] < 128
    # RGB bicubic and binary nearest can differ on a one-pixel contour.
    # Check the mask against the independent inverse affine and the image interior.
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
    # Semantic-only mode aligns directly with the transformed black target.
    ds.mask_background_patches = False
    bf_sem = ds[Draw(idx, "BF", 7)]
    target_ink = bf_sem["target"][0].numpy() < 0.0
    gt_grid = target_ink.reshape(56, 16, 28, 16).mean((1, 3)) > 0.1
    assert (gt_grid == bf_sem["mask"].numpy()).mean() > 0.998
    # Default background-union mode masks all pure-white patches (even when color jitter is enabled).
    ds.mask_background_patches = True
    pure_bg = ~target_ink.reshape(56, 16, 28, 16).any((1, 3))
    assert bf["mask"].numpy()[pure_bg].all()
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


def test_global_mode_allocation_no_replacement_cycles_and_long_term_coverage():
    rows = real_records()
    s = ModeSampler(rows, pool_weights(rows), seed=41)
    streams = {m: [] for m in MODES}
    start = 0
    for epoch in range(12):
        n = epoch_draw_count(epoch, len(rows), 64)
        assert n in (1024, 1088)
        s.begin(epoch, n)
        assert Counter(x.mode for x in s.plan) == quotas(start, n)
        for d in s.plan:
            assert rows[d.index]["has_jt" if d.mode == "JT" else "has_bf"]
            streams[d.mode].append(d.index)
        s.advance(n)
        stats = s.statistics()
        assert stats["records"]["uses"] == n
        assert stats["repeats"] == n - len(set(d.index for d in s.plan))
        assert sum(p["uses"] for p in stats["by_pool"].values()) == n
        assert sum(p["unique"] for p in stats["by_author"].values()) == stats["records"]["unique"]
        if epoch == 0:
            # BF+FULL exceed 880, while JT-only can fill all JT seats.
            assert stats["records"]["unique"] == 880 + stats["modes"]["JT"]
        start += n
    for m, stream in streams.items():
        cycle = len(s.pools[m])
        for j in range(0, len(stream), cycle):
            assert len(set(stream[j : j + cycle])) == len(stream[j : j + cycle])
    assert sum(s.counts) == start and min(s.counts) > 0
    assert DEFAULT_MODE_RATIOS == (0.5, 0.1, 0.4)
    counts = Counter(d for m, stream in streams.items() for d in [m] * len(stream))
    assert all(
        abs(counts[m] - start * p) < 1.01 for m, p in zip(MODES, DEFAULT_MODE_RATIOS)
    )
    assert abs(start - 12 * 1073) <= 32


def test_rank_shards_and_mid_update_boundary_resume_from_serialized_state(tmp_path):
    rows = real_records()
    a = ModeSampler(rows, pool_weights(rows), 19)
    a.begin(0, 1088)
    # DataLoader can prefetch its entire shard without consuming committed state.
    original = list(a.plan)
    assert [
        draw for items in zip(*(a.shard(rank, 4) for rank in range(4))) for draw in items
    ] == original
    assert a.cursor == 0
    a.advance(192)
    path = tmp_path / "state.pth"
    torch.save(a.state_dict(), path)
    replicas = []
    for rank in range(4):
        b = ModeSampler(rows, pool_weights(rows), 999)
        b.load_state_dict(torch.load(path, weights_only=True))
        replicas.append(b.shard(rank, 4))
    assert [d for ds in zip(*replicas) for d in ds] == original[192:]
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
