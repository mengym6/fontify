"""CPU unit & integration regression suite for Fontify v9 training pipeline.

Covers:
  1. B0(846) vs B1(1040) FULL eligibility, exact win_bf_active (= 19 + 8 = 27) & zero-div guard
  2. Strict `_pick_reference_index` (no silent same-char/self-pair fallback) & explicit ref replay
  3. B2 (25% cross-author groups in same update) vs B2c (decoupled across updates, reunion -> 0)
  4. Four-source cumulative quotas (50/35/5/10 -> ep50 85/10/5/0, MMH hard stop) + ep49->51 resume parity + V9Dataset adapters & root migration
  5. Four-source loss routing: full-batch (64) vs 16x4 microbatch & DDP gradient equivalence (<1e-5), BCSS blank-upper zero grad, external has_bf=False skips teacher/adv
  6. F1/F2/F2-low/F3 freeze sets, effective LR multipliers, frozen SHA-256 immutability, & end-to-end trainer pause/snapshot/fork-resume
"""

from collections import Counter
import copy
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.v7_dataset import V7TrainDataset
from data.v7_sampler import (
    DEFAULT_MODE_CYCLE,
    Draw,
    ModeSampler,
    epoch_draw_count,
    is_mode_eligible,
)
from data.v9_dataset import (
    V9Dataset,
    load_rgb_white_bg_pad_bicubic,
    make_font_patch_mask,
    project_mask_to_patches_a5,
    resolve_v9_path,
)
from data.v9_sampler import (
    SOURCES,
    V9Draw,
    V9MultiSourceSampler,
    build_cross_author_combos,
    parse_source_ratios,
)
import train_runb_v7 as tv7
from util.dual_targets import pool_weights
from util.lr_decay import (
    apply_freeze_mode,
    inspect_param_groups,
    param_groups_lrd,
    parameter_sha256,
    set_frozen_modules_eval,
)
from util.masking_generator import MaskingGenerator
from util.runb_data import NO_LEAK_ROOT
from util.v7_gan import PatchDiscriminator, attach_discriminator
from util.v7_loss import configure_v7, mixed_objective, per_sample_losses


def _load_no_leak_cp_records():
    path = NO_LEAK_ROOT / "train_json_dual_complete/train_dual.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _make_glyph_png(path, *, size=(64, 64), rgba=False, strokes=None):
    """Draw a deterministic black-ink-on-white (or transparent RGBA) glyph PNG."""
    w, h = size
    if rgba:
        arr = np.zeros((h, w, 4), dtype=np.uint8)
        for y0, y1, x0, x1 in strokes or [(h // 4, h // 4 + max(4, h // 8), w // 5, 4 * w // 5)]:
            arr[y0:y1, x0:x1] = (0, 0, 0, 255)
        Image.fromarray(arr, mode="RGBA").save(path)
    else:
        arr = np.full((h, w, 3), 255, dtype=np.uint8)
        for y0, y1, x0, x1 in strokes or [(h // 4, h // 4 + max(4, h // 8), w // 5, 4 * w // 5)]:
            arr[y0:y1, x0:x1] = 0
        Image.fromarray(arr, mode="RGB").save(path)


class _DummyVGG(nn.Module):
    def __init__(self):
        super().__init__()
        self.weights = [0.25, 0.25, 0.25, 0.25]

    def vgg(self, x):
        # Differentiable multi-scale pooled feature list for vgg_content_per_sample
        f1 = x
        f2 = nn.functional.avg_pool2d(x, 2)
        f3 = nn.functional.avg_pool2d(f2, 2)
        f4 = nn.functional.avg_pool2d(f3, 2)
        return [f1, f2, f3, f4]

    def forward(self, pred, target, per_sample=False):
        diff = (pred - target).pow(2).mean(dim=(1, 2, 3))
        return diff if per_sample else diff.mean()


class _LossProbeModel(nn.Module):
    def __init__(self, patch_size=4):
        super().__init__()
        self.patch_size = patch_size
        self.scale = nn.Parameter(torch.tensor(0.85))
        self.bias = nn.Parameter(torch.tensor(0.05))
        self.discriminator = nn.Identity()
        self.vgg_loss = _DummyVGG()

    def get_dynamic_loss_weights(self, epoch):
        return 0.0, 0.50


class _MockViTBProgressive(nn.Module):
    """Lightweight 12-block ViT-B + ProgressiveDecoder mirroring exact Fontify parameter names."""

    def __init__(self, dim=16, depth=12):
        super().__init__()
        self.patch_size = 4
        self.depth = depth
        self.discriminator = nn.Linear(4, 1)
        self.vgg_loss = nn.Linear(4, 1)
        self.patch_embed = nn.Module()
        self.patch_embed.proj = nn.Conv2d(3, dim, kernel_size=4, stride=4)
        self.pos_embed = nn.Parameter(torch.randn(1, 17, dim) * 0.02)
        self.mask_token = nn.Parameter(torch.randn(1, 1, 1, dim) * 0.02)
        self.segment_token_x = nn.Parameter(torch.randn(1, 1, 1, dim) * 0.02)
        self.segment_token_y = nn.Parameter(torch.randn(1, 1, 1, dim) * 0.02)
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim))
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(dim)
        self.progressive_decoder = nn.Sequential(
            nn.Conv2d(dim * 4, dim, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(dim, 3, kernel_size=1),
        )
        self.decoder_type = "progressive"

    def no_weight_decay(self):
        return {"pos_embed", "cls_token"}

    def forward_taps_and_decode(self, x):
        # x: [B, 3, 16, 8] -> patch_embed [B, dim, 4, 2]
        h = self.patch_embed.proj(x).permute(0, 2, 3, 1)
        h = h + self.segment_token_x + self.segment_token_y + self.mask_token
        h = h + self.pos_embed[:, :1, :].view(1, 1, 1, -1)
        taps = []
        for idx, blk in enumerate(self.blocks):
            h = h + blk(h)
            if idx in (2, 5, 8, 11):
                taps.append(self.norm(h))
        feat = torch.cat(taps, dim=-1).permute(0, 3, 1, 2)
        return self.progressive_decoder(feat)


class TestV9EligibilityAndWinBfActive(unittest.TestCase):
    def test_b0_vs_b1_eligibility_and_exact_win_bf_active(self):
        if not NO_LEAK_ROOT.exists():
            self.skipTest("no_leak_116 dataset not present")
        rows = _load_no_leak_cp_records()
        self.assertEqual(len(rows), 1040)
        self.assertEqual(sum(is_mode_eligible(r, "BF", False) for r in rows), 846)
        self.assertEqual(sum(is_mode_eligible(r, "JT", False) for r in rows), 764)
        self.assertEqual(sum(is_mode_eligible(r, "FULL", False) for r in rows), 846)
        self.assertEqual(sum(is_mode_eligible(r, "FULL", True) for r in rows), 1040)
        self.assertFalse(is_mode_eligible(rows[0], "UNKNOWN", True))

        # Legacy 84a07d3c identity & exact 5-tuple draw parity when allow_jt_only_full=False.
        tiny_rows = [
            dict(record_id=str(i), has_bf=i != 2, has_jt=i != 1, calligrapher="A", pool_type=p)
            for i, p in enumerate(("dual", "bf_only", "jt_only"))
        ]
        s_legacy = ModeSampler(tiny_rows, [1, 1, 1], 17, microbatch_size=2, update_size=8)
        self.assertEqual(
            s_legacy.identity, "1d444aeeacbca82d60eb0c3bb0ad347d0ca0fa299fa68c4082e5e4d476d436e5"
        )
        s_legacy.begin(0, 8)
        self.assertEqual(
            s_legacy.plan,
            [
                (0, "BF", 3372281378596125783, 6, 1),
                (1, "BF", 1611215127882032026, 6, 1),
                (1, "BF", 2566647810112906861, 6, 1),
                (0, "BF", 8462379561340081252, 6, 1),
                (0, "JT", 8717875125157305735, 2, 1),
                (2, "JT", 9209048192664332770, 2, 1),
                (0, "BF", 3869817244013019505, 6, 1),
                (1, "BF", 7929377921563375858, 6, 1),
            ],
        )

        # B1 ModeSampler draws jt_only in FULL and records exact win_bf_active per window.
        weights = pool_weights(rows)
        b0 = ModeSampler(
            rows, weights, seed=0, mode_cycle=tv7.MODE_CYCLES["full40"],
            microbatch_size=2, update_size=64, allow_jt_only_full=False,
        )
        b1 = ModeSampler(
            rows, weights, seed=0, mode_cycle=tv7.MODE_CYCLES["full40"],
            microbatch_size=2, update_size=64, allow_jt_only_full=True,
        )
        self.assertNotEqual(b0.identity, b1.identity)
        self.assertEqual(len(b0.pools["FULL"]), 846)
        self.assertEqual(len(b1.pools["FULL"]), 1040)

        saw_jt_only_in_b1_full = False
        saw_smaller_win_bf_active = False
        for ep in range(3):
            sz = epoch_draw_count(ep, len(rows), 64)
            b0.begin(ep, sz)
            b1.begin(ep, sz)
            for w0 in range(0, sz, 64):
                w0_b0 = b0.plan[w0 : w0 + 64]
                w0_b1 = b1.plan[w0 : w0 + 64]
                # B0: zero jt_only in FULL
                self.assertTrue(all(rows[d.index]["has_bf"] for d in w0_b0 if d.mode == "FULL"))
                # B1: exact win_bf_active == actual JT/FULL draws with has_bf=True
                actual_active = sum(
                    1 for d in w0_b1 if d.mode in ("JT", "FULL") and rows[d.index]["has_bf"]
                )
                n_full_b1 = sum(1 for d in w0_b1 if d.mode == "FULL")
                n_jt_dual_b1 = sum(1 for d in w0_b1 if d.mode == "JT" and rows[d.index]["has_bf"])
                for d in w0_b1:
                    self.assertEqual(d.win_bf_active_count, actual_active)
                if any(not rows[d.index]["has_bf"] for d in w0_b1 if d.mode == "FULL"):
                    saw_jt_only_in_b1_full = True
                    self.assertLess(actual_active, n_full_b1 + n_jt_dual_b1)
                    saw_smaller_win_bf_active = True
            b0.advance(sz)
            b1.advance(sz)
        self.assertTrue(saw_jt_only_in_b1_full)
        self.assertTrue(saw_smaller_win_bf_active)

    def test_exact_19_plus_8_equals_27_and_zero_div_guard(self):
        # Construct the exact Spec §4 A7.2 scenario:
        # 64-sample window: 28 BF + 24 FULL (19 has_bf + 5 jt_only) + 12 JT (8 dual + 4 jt_only) -> 27 active
        modes = ["BF"] * 28 + ["FULL"] * 24 + ["JT"] * 12
        has_bf = [True] * 28 + [True] * 19 + [False] * 5 + [True] * 8 + [False] * 4
        expected_active = sum(1 for m, hb in zip(modes, has_bf) if m in ("JT", "FULL") and hb)
        self.assertEqual(expected_active, 27)

        m = _LossProbeModel(patch_size=4)
        teacher_calls = [0]

        def teacher(pred, target, labels):
            teacher_calls[0] += 1
            self.assertEqual(labels["has_bf"].tolist(), [True])
            h = target.shape[2] // 2
            bf = torch.ones((len(pred), 1, h, target.shape[3]), dtype=torch.bool)
            z = torch.zeros_like(bf)
            return SimpleNamespace(bf=bf, bf_extra=z, bf_missing=z, bf_matched=bf)

        configure_v7(m, teacher)
        m.style_weight = 0.0
        m.edge_weight_final = 0.0
        m.bf_weight_final = 0.32
        m.bf_warmup_epochs = 0
        m.bf_warmup_duration = 0
        m.bf_min_support_pixels = 1
        m.mode_weights = {"BF": 0.4, "JT": 0.2, "FULL": 0.4}

        pred = (torch.ones(64, 3, 16, 8) * 0.5).requires_grad_(True)
        target = torch.zeros_like(pred)
        mask = torch.zeros(64, 4, 2, dtype=torch.bool)
        for i, mode in enumerate(modes):
            if mode == "BF":
                mask[i, ::2, :] = True
            elif mode == "JT":
                mask[i, 2:, 0] = True
            else:
                mask[i, 2:, :] = True
        valid = torch.ones_like(pred)
        win_m = [28 if mode == "BF" else (24 if mode == "FULL" else 12) for mode in modes]
        batch = {
            "_image": target,
            "mode": modes,
            "has_bf": torch.tensor(has_bf),
            "stroke_reference": {"k": torch.arange(64)},
            "win_mode_count": torch.tensor(win_m),
            "win_bf_active_count": torch.tensor([27] * 64),
            "world_size": 1,
        }
        parts = []
        loss, _ = mixed_objective(m, pred, target, mask, valid, epoch=10, batch=batch, part_sums=parts)
        self.assertEqual(teacher_calls[0], 27)
        self.assertTrue(torch.isfinite(loss))
        # Local BF contribution with constant err and full mask = bf_weight * err (exact 27/27=1.0 scaling).
        const_err = nn.functional.smooth_l1_loss(torch.tensor(0.5), torch.tensor(0.0), beta=0.01).item()
        self.assertAlmostEqual(float(parts[0][3].item()), 0.32 * const_err, places=5)

        # Now test win_bf_active == 0 (all jt_only FULL & JT): zero division impossible, teacher untouched.
        teacher_calls[0] = 0
        modes_z = ["FULL"] * 4 + ["JT"] * 4
        has_bf_z = [False] * 8
        pred_z = (torch.ones(8, 3, 16, 8) * 0.4).requires_grad_(True)
        target_z = torch.zeros_like(pred_z)
        mask_z = torch.zeros(8, 4, 2, dtype=torch.bool)
        mask_z[:, 2:, :] = True
        valid_z = torch.ones_like(pred_z)
        batch_z = {
            "_image": target_z,
            "mode": modes_z,
            "has_bf": torch.tensor(has_bf_z),
            "stroke_reference": {"k": torch.arange(8)},
            "win_mode_count": torch.tensor([4] * 8),
            "win_bf_active_count": torch.tensor([0] * 8),
            "world_size": 1,
        }
        parts_z = []
        loss_z, _ = mixed_objective(
            m, pred_z, target_z, mask_z, valid_z, epoch=10, batch=batch_z, part_sums=parts_z
        )
        self.assertEqual(teacher_calls[0], 0)
        self.assertTrue(torch.isfinite(loss_z))
        self.assertEqual(float(parts_z[0][3].item()), 0.0)
        loss_z.backward()
        self.assertTrue(torch.isfinite(pred_z.grad).all())

    def test_v7_dataset_jt_only_full_and_bf_scale_mult(self):
        if not NO_LEAK_ROOT.exists():
            self.skipTest("no_leak_116 dataset not present")
        mask = MaskingGenerator((56, 28), 784, max_num_patches=392)
        ds_b0 = V7TrainDataset(
            NO_LEAK_ROOT,
            [NO_LEAK_ROOT / "train_json_dual_complete/train_dual.json"],
            NO_LEAK_ROOT / "dual_targets_complete",
            mask,
            no_self_pair=True,
            allow_jt_only_full=False,
            verify_sources=False,
        )
        ds_b1 = V7TrainDataset(
            NO_LEAK_ROOT,
            [NO_LEAK_ROOT / "train_json_dual_complete/train_dual.json"],
            NO_LEAK_ROOT / "dual_targets_complete",
            mask,
            no_self_pair=True,
            allow_jt_only_full=True,
            bf_aug_scale_mult=0.5,
            augment_scale=0.10,
            augment_shift=0.05,
            verify_sources=False,
        )
        jt_only_idx = next(i for i, r in enumerate(ds_b0.pairs) if r["pool_type"] == "jt_only")
        with self.assertRaises(ValueError):
            ds_b0[Draw(jt_only_idx, "FULL", 42)]
        sample = ds_b1[Draw(jt_only_idx, "FULL", 42)]
        self.assertFalse(sample["has_bf"])
        self.assertTrue(sample["has_jt"])
        self.assertTrue(sample["mask"][28:].all())
        self.assertFalse(sample["mask"][:28].any())

        # Verify bf_aug_scale_mult=0.5 halves scale range while translation range stays unchanged.
        bf_idx = next(i for i, r in enumerate(ds_b1.pairs) if r["has_bf"])
        captured = []
        orig_affine = ds_b1._sample_affine

        def spy_affine(*, scale_mult=1.0):
            res = orig_affine(scale_mult=scale_mult)
            captured.append((scale_mult, res))
            return res

        with patch.object(ds_b1, "_sample_affine", side_effect=spy_affine):
            for s in range(30):
                ds_b1[Draw(bf_idx, "BF", 500 + s)]
        self.assertEqual(len(captured), 30)
        self.assertTrue(all(sm == 0.5 for sm, _ in captured))
        scales = [sc for _, (_, sc) in captured]
        shifts = [abs(t) for _, (tr, _) in captured for t in tr]
        self.assertTrue(all(0.95 <= sc <= 1.05 for sc in scales))
        self.assertGreater(max(shifts), 10)  # translation stays in [-22, 22]


class TestV9StrictNoSelfPairAndExplicitRef(unittest.TestCase):
    def test_pick_reference_raises_instead_of_same_char_fallback(self):
        # Construct lightweight V7TrainDataset shell without disk IO for pure reference logic tests.
        ds = object.__new__(V7TrainDataset)
        ds.no_self_pair = True
        ds.pairs = [
            dict(record_id="A:0", calligrapher="A", pool_type="dual", character="之", original_path="a0.png", original_md5="m0"),
            dict(record_id="A:1", calligrapher="A", pool_type="dual", character="之", original_path="a1.png", original_md5="m1"),
            dict(record_id="A:2", calligrapher="A", pool_type="dual", character="人", original_path="a0.png", original_md5="m0"),
            dict(record_id="A:3", calligrapher="A", pool_type="dual", character="人", original_path="a3.png", original_md5="m3"),
        ]
        # Case 1: Singleton pool -> must raise RuntimeError with record_id.
        with self.assertRaises(RuntimeError) as ctx1:
            ds._pick_reference_index(0, [0])
        self.assertIn("A:0", str(ctx1.exception))

        # Case 2: Only same-character alternative -> must raise RuntimeError (NO silent fallback!).
        with self.assertRaises(RuntimeError) as ctx2:
            ds._pick_reference_index(0, [0, 1])
        self.assertIn("A:0", str(ctx2.exception))

        # Case 3: Different char but identical original_path/md5 -> must raise RuntimeError.
        with self.assertRaises(RuntimeError) as ctx3:
            ds._pick_reference_index(0, [0, 2])
        self.assertIn("A:0", str(ctx3.exception))

        # Case 4: Valid distinct char & distinct scan -> succeeds deterministically.
        picked = ds._pick_reference_index(0, [0, 1, 2, 3])
        self.assertEqual(picked, 3)

    def test_explicit_ref_index_and_ref_id_not_overridden(self):
        if not NO_LEAK_ROOT.exists():
            self.skipTest("no_leak_116 dataset not present")
        mask = MaskingGenerator((56, 28), 784, max_num_patches=392)
        ds = V7TrainDataset(
            NO_LEAK_ROOT,
            [NO_LEAK_ROOT / "train_json_dual_complete/train_dual.json"],
            NO_LEAK_ROOT / "dual_targets_complete",
            mask,
            no_self_pair=True,
            allow_jt_only_full=True,
            verify_sources=False,
        )
        # Pick a bottom record and two distinct legal references from its exact (author, pool_type).
        bottom_idx = 0
        bottom = ds.pairs[bottom_idx]
        pool = ds.pair_type_dict[(bottom["calligrapher"], bottom["pool_type"])]
        legal_refs = [
            i for i in pool if i != bottom_idx and ds.pairs[i]["character"] != bottom["character"]
        ]
        self.assertGreaterEqual(len(legal_refs), 2)
        r0, r1 = legal_refs[0], legal_refs[1]
        rid0, rid1 = ds.pairs[r0]["record_id"], ds.pairs[r1]["record_id"]

        # Verify Draw preserves explicit ref_index/ref_id across deepcopy & tuple round-trip.
        d0 = Draw(bottom_idx, "FULL", 111, 24, 19, ref_index=r0, ref_id=rid0)
        d0_rt = Draw(*tuple(copy.deepcopy(d0)))
        self.assertEqual(d0_rt, d0)
        self.assertEqual((d0_rt.ref_index, d0_rt.ref_id), (r0, rid0))

        # Different seeds MUST still use the exact pre-specified reference (no re-sampling!).
        s_a = ds[Draw(bottom_idx, "FULL", 111, 24, 19, ref_index=r0, ref_id=rid0)]
        s_b = ds[Draw(bottom_idx, "FULL", 999999, 24, 19, ref_index=r0, ref_id=rid0)]
        s_c = ds[Draw(bottom_idx, "FULL", 111, 24, 19, ref_id=rid1)]
        self.assertEqual(s_a["reference_id"], rid0)
        self.assertEqual(s_b["reference_id"], rid0)
        self.assertEqual(s_a["reference_path"], ds.pairs[r0]["target_path"])
        self.assertEqual(s_c["reference_id"], rid1)
        self.assertEqual(s_c["reference_path"], ds.pairs[r1]["target_path"])


class TestV9B2AndB2cSampling(unittest.TestCase):
    def test_b2_cross_author_grouping_and_b2c_decoupled_control(self):
        if not NO_LEAK_ROOT.exists():
            self.skipTest("no_leak_116 dataset not present")
        rows = _load_no_leak_cp_records()
        weights = pool_weights(rows)

        # Verify Appendix A exact combo counts (B1: 1,015; B0: 740).
        idx_b1 = build_cross_author_combos(rows, allow_jt_only_full=True)
        idx_b0 = build_cross_author_combos(rows, allow_jt_only_full=False)
        self.assertEqual(idx_b1["unordered_count"], 1015)
        self.assertEqual(idx_b0["unordered_count"], 740)

        common_kw = dict(
            seed=0,
            mode_cycle=tv7.MODE_CYCLES["full40"],
            microbatch_size=2,
            update_size=64,
            allow_jt_only_full=True,
            b2_group_fraction=0.25,
            source_ratios=(1.0, 0.0, 0.0, 0.0),
        )
        b2 = V9MultiSourceSampler(rows, weights, pair_mode="b2", **common_kw)
        b2c = V9MultiSourceSampler(rows, weights, pair_mode="b2c", **common_kw)

        total_full = 0
        total_grouped = 0
        for ep in range(3):
            sz = epoch_draw_count(ep, len(rows), 64)
            b2.begin(ep, sz)
            b2c.begin(ep, sz)

            # 1) B2 and B2c MUST have the EXACT same per-epoch multiset of (source, index, ref, mode, seed, group_id).
            key_fn = lambda d: (d.source, d.index, d.ref_index, d.ref_id, d.mode, d.task, d.seed, d.group_id)
            self.assertEqual(
                Counter(key_fn(d) for d in b2.plan),
                Counter(key_fn(d) for d in b2c.plan),
            )

            # 2) Verify every B2 group has 2 distinct authors, same target char, same ref char (!= target),
            #    same pool_type within each author, and both members in the SAME 64-sample update window.
            win_by_gid_b2 = {}
            for w_idx, w0 in enumerate(range(0, sz, 64)):
                win = b2.plan[w0 : w0 + 64]
                actual_bf_b2 = sum(
                    1 for d in win if d.mode in ("JT", "FULL") and rows[d.index]["has_bf"]
                )
                for d in win:
                    self.assertEqual(d.win_bf_active_count, actual_bf_b2)
                    if d.group_id is not None:
                        win_by_gid_b2.setdefault(d.group_id, []).append((w_idx, d))
            self.assertGreater(len(win_by_gid_b2), 0)
            for gid, members in win_by_gid_b2.items():
                self.assertEqual(len(members), 2)
                (wa, da), (wb, db) = members
                self.assertEqual(wa, wb, f"B2 group {gid} split across updates")
                ra, rb = rows[da.index], rows[db.index]
                ref_a, ref_b = rows[da.ref_index], rows[db.ref_index]
                self.assertNotEqual(ra["calligrapher"], rb["calligrapher"])
                self.assertEqual(ra["character"], rb["character"])
                self.assertEqual(ref_a["character"], ref_b["character"])
                self.assertNotEqual(ra["character"], ref_a["character"])
                self.assertEqual(ra["pool_type"], ref_a["pool_type"])
                self.assertEqual(rb["pool_type"], ref_b["pool_type"])

            # 3) Verify B2c recomputes exact win_bf_active_count per post-scatter window.
            for w0 in range(0, sz, 64):
                win_c = b2c.plan[w0 : w0 + 64]
                actual_bf_c = sum(
                    1 for d in win_c if d.mode in ("JT", "FULL") and rows[d.index]["has_bf"]
                )
                for d in win_c:
                    self.assertEqual(d.win_bf_active_count, actual_bf_c)

            b2.advance(sz)
            b2c.advance(sz)
            st_b2 = b2.statistics()["b2_group_stats"]
            st_b2c = b2c.statistics()["b2_group_stats"]
            self.assertAlmostEqual(st_b2["reunion_rate"], 1.0, places=6)
            self.assertAlmostEqual(st_b2c["reunion_rate"], 0.0, places=6)
            total_full += st_b2["grouped_draws"] + st_b2["regular_full_draws"]
            total_grouped += st_b2["grouped_draws"]

        self.assertAlmostEqual(total_grouped / total_full, 0.25, delta=0.01)

        # 4) Verify computer input glyphs are pixel-identical between the two members of a B2 pair.
        mask = MaskingGenerator((56, 28), 784, max_num_patches=392)
        cp_ds = V7TrainDataset(
            NO_LEAK_ROOT,
            [NO_LEAK_ROOT / "train_json_dual_complete/train_dual.json"],
            NO_LEAK_ROOT / "dual_targets_complete",
            mask,
            no_self_pair=True,
            allow_jt_only_full=True,
            verify_sources=False,
        )
        v9_cp = V9Dataset.from_cp_only(cp_ds)
        first_gid = next(d.group_id for d in b2.plan if d.group_id is not None)
        pair_draws = [d for d in b2.plan if d.group_id == first_gid]
        item_a, item_b = v9_cp[pair_draws[0]], v9_cp[pair_draws[1]]
        torch.testing.assert_close(item_a["image"], item_b["image"], rtol=0.0, atol=0.0)
        self.assertNotEqual(item_a["target_path"], item_b["target_path"])


class TestV9FourSourceQuotasStageSwitchAndDataset(unittest.TestCase):
    def _build_synthetic_v9_pkg(self, base_dir):
        base = Path(base_dir)
        pkg = base / "pkg"
        src_root = base / "src_root"
        font_root = base / "font_root"
        (pkg / "records").mkdir(parents=True)
        (pkg / "assets" / "bcss" / "images").mkdir(parents=True)
        (pkg / "assets" / "bcss" / "masks").mkdir(parents=True)
        (pkg / "assets" / "mmh" / "images").mkdir(parents=True)
        (pkg / "assets" / "mmh" / "masks").mkdir(parents=True)
        src_root.mkdir(parents=True)
        font_root.mkdir(parents=True)

        # 1) Computer source glyphs (448x448)
        chars = ["甲", "乙", "丙", "丁", "戊", "己"]
        for ci, ch in enumerate(chars):
            _make_glyph_png(
                src_root / f"{ch}.png",
                size=(448, 448),
                strokes=[(80 + ci * 10, 140 + ci * 10, 80, 360), (140, 360, 200, 240)],
            )

        # 2) FONT records (2 fonts x 4 chars; 64x48 non-square RGBA with transparency!)
        font_records = []
        for f_idx, fname in enumerate(("FontA", "FontB")):
            fdir = font_root / fname
            fdir.mkdir()
            for ci, ch in enumerate(chars[:4]):
                _make_glyph_png(
                    fdir / f"{ch}.png",
                    size=(64, 48),
                    rgba=True,
                    strokes=[
                        (8 + f_idx * 2, 16 + f_idx * 2, 10, 54),
                        (16, 40, 26 + ci * 2, 34 + ci * 2),
                    ],
                )
                font_records.append(
                    dict(
                        record_id=f"font:{fname}:{ch}",
                        source="font",
                        split="train",
                        character=ch,
                        style_id=fname,
                        src_path=f"src_root/{ch}.png",
                        target_path=f"font_root/{fname}/{ch}.png",
                        has_bf=False,
                        has_jt=False,
                        allowed_tasks=["FULL", "PATCH"],
                        ref_eligible=True,
                        target_eligible=True,
                    )
                )

        # 3) BCSS records (pre-aligned 448 + .npz masks including a thin 2px stroke + thick stroke)
        bcss_records = []
        for bi, ch in enumerate(chars[:3]):
            bid = f"0000{bi + 1:02d}"
            img_rel = f"assets/bcss/images/{bid}.png"
            msk_rel = f"assets/bcss/masks/{bid}.npz"
            # Two strokes + one thin 1px stroke
            s_thin = np.zeros((448, 448), dtype=bool)
            s_thin[60:61, 80:90] = True  # tiny thin line (coverage < 0.1 at d=0!)
            s1 = np.zeros((448, 448), dtype=bool)
            s1[100:140, 80:360] = True
            s2 = np.zeros((448, 448), dtype=bool)
            s2[140:370, 200:244] = True
            full_ink = s_thin | s1 | s2
            rgb = np.where(full_ink[..., None], 0, 255).astype(np.uint8)
            rgb = np.repeat(rgb, 3, axis=-1)
            Image.fromarray(rgb, mode="RGB").save(pkg / img_rel)
            np.savez_compressed(
                pkg / msk_rel,
                instances=np.stack([s_thin, s1, s2], axis=0),
                instance_is_stroke=np.array([True, True, False], dtype=bool),
            )
            bcss_records.append(
                dict(
                    record_id=f"bcss:{bid}",
                    source="bcss",
                    split="train",
                    character=ch,
                    style_id=None,
                    src_path=f"src_root:{ch}.png",
                    target_path=f"pkg_root:{img_rel}",
                    mask_ref={"npz_path": f"pkg_root:{msk_rel}", "num_instances": 3},
                    has_bf=False,
                    has_jt=False,
                    allowed_tasks=["STROKE"] if bi < 2 else ["REGION"],
                    ref_eligible=False,
                    target_eligible=True,
                )
            )

        # 4) MMH records (4 chars with 4 ordered strokes each)
        mmh_records = []
        for mi, ch in enumerate(chars[2:]):
            img_rel = f"assets/mmh/images/m{mi}.png"
            msk_rel = f"assets/mmh/masks/m{mi}.npz"
            strokes = []
            for k in range(4):
                sm = np.zeros((448, 448), dtype=bool)
                y0 = 70 + k * 75
                sm[y0 : y0 + 28, 80:360] = True
                strokes.append(sm)
            strokes_arr = np.stack(strokes, axis=0)
            full_ink = strokes_arr.any(axis=0)
            rgb = np.repeat(np.where(full_ink[..., None], 0, 255).astype(np.uint8), 3, axis=-1)
            Image.fromarray(rgb, mode="RGB").save(pkg / img_rel)
            np.savez_compressed(pkg / msk_rel, strokes=strokes_arr)
            mmh_records.append(
                dict(
                    record_id=f"mmh:{ch}",
                    source="mmh",
                    split="train",
                    character=ch,
                    style_id="mmh_arphic_kaiti",
                    src_path=f"src_root:{ch}.png",
                    target_path=f"pkg_root:{img_rel}",
                    mask_ref={"npz_path": f"pkg_root:{msk_rel}", "stroke_count": 4},
                    has_bf=False,
                    has_jt=False,
                    allowed_tasks=["STROKE"],
                    ref_eligible=True,
                    target_eligible=True,
                )
            )

        (pkg / "dataset.json").write_text(
            json.dumps({"version": "v9-unit-test", "seed": 20261212}), encoding="utf-8"
        )
        for name, recs in (("font", font_records), ("bcss", bcss_records), ("mmh", mmh_records)):
            (pkg / "records" / f"{name}.jsonl").write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + "\n",
                encoding="utf-8",
            )
        roots_cfg = {
            "schema": "fontify-v9-roots-v1",
            "roots": {"pkg_root": str(pkg), "src_root": str(src_root), "font_root": str(font_root)},
        }
        return pkg, roots_cfg, font_records, bcss_records, mmh_records

    def test_four_source_quotas_stage2_hard_stop_and_ep49_to_51_resume_parity(self):
        # Build synthetic CP pool (1040-scale budget, 40 synthetic records with 2 authors for fast 80-ep simulation).
        cp_rows = []
        for i in range(60):
            author = "Caoqb" if i < 30 else "Liugq"
            ch = f"字{i % 15}"
            pt = "dual" if i % 3 == 0 else ("bf_only" if i % 3 == 1 else "jt_only")
            cp_rows.append(
                dict(
                    record_id=f"{author}:{i:03d}",
                    calligrapher=author,
                    character=ch,
                    pool_type=pt,
                    has_bf=(pt != "jt_only"),
                    has_jt=(pt != "bf_only"),
                )
            )
        cp_weights = [1.0] * len(cp_rows)
        font_rows = [
            dict(record_id=f"font:F{f}:C{c}", style_id=f"F{f}", character=f"C{c}", ref_eligible=True, target_eligible=True)
            for f in range(4) for c in range(5)
        ]
        bcss_rows = [
            dict(record_id=f"bcss:{i:06d}", style_id=None, character=f"B{i % 6}", allowed_tasks=["STROKE" if i % 2 == 0 else "REGION"], target_eligible=True)
            for i in range(12)
        ]
        mmh_rows = [
            dict(record_id=f"mmh:M{i}", style_id="kai", character=f"M{i}", allowed_tasks=["STROKE"], ref_eligible=True, target_eligible=True)
            for i in range(20)
        ]

        # 1) Continuous 80-epoch run: ep00-49 50/35/5/10 -> ep50-79 85/10/5/0
        s_cont = V9MultiSourceSampler(
            cp_rows, cp_weights,
            font_records=font_rows, bcss_records=bcss_rows, mmh_records=mmh_rows,
            seed=2026,
            mode_cycle=tv7.MODE_CYCLES["full40"],
            microbatch_size=2,
            update_size=64,
            allow_jt_only_full=True,
            pair_mode="b2",
            b2_group_fraction=0.25,
            source_ratios="0.50,0.35,0.05,0.10",
            stage2_start_epoch=50,
            stage2_source_ratios="0.85,0.10,0.05,0.0",
        )
        # Also simulate M0 (no stage2) stopping at ep49 end, then forking M1 from M0's ep49 state!
        s_m0 = V9MultiSourceSampler(
            cp_rows, cp_weights,
            font_records=font_rows, bcss_records=bcss_rows, mmh_records=mmh_rows,
            seed=2026,
            mode_cycle=tv7.MODE_CYCLES["full40"],
            microbatch_size=2,
            update_size=64,
            allow_jt_only_full=True,
            pair_mode="b2",
            b2_group_fraction=0.25,
            source_ratios="0.50,0.35,0.05,0.10",
            stage2_start_epoch=-1,
        )

        total_updates_30 = 0
        total_updates_50 = 0
        total_updates_80 = 0
        st1_counts = Counter()
        st2_counts = Counter()
        st1_first10 = Counter()
        st1_first10_tasks = Counter()
        st2_first10 = Counter()
        st1_win_seen = 0
        st2_win_seen = 0
        cont_ep50_plan = None
        cont_ep51_plan = None
        ep49_state_cont = None
        ep49_state_m0 = None

        for ep in range(80):
            sz = epoch_draw_count(ep, 1040, 64)
            s_cont.begin(ep, sz)
            if ep <= 49:
                s_m0.begin(ep, sz)
                self.assertEqual(s_cont.plan, s_m0.plan)
                s_m0.advance(sz)
                if ep == 49:
                    ep49_state_m0 = s_m0.state_dict()

            n_win = sz // 64
            total_updates_80 += n_win
            if ep < 30:
                total_updates_30 += n_win
            if ep < 50:
                total_updates_50 += n_win

            for w0 in range(0, sz, 64):
                win = s_cont.plan[w0 : w0 + 64]
                # Exact window weight sum == 1.0 invariant (no double-counting!)
                w_sum = math.fsum(d.source_weight / d.win_source_mode_count for d in win)
                self.assertAlmostEqual(w_sum, 1.0, places=9)
                if ep < 50:
                    for d in win:
                        st1_counts[d.source] += 1
                    if st1_win_seen < 10:
                        for d in win:
                            st1_first10[d.source] += 1
                            st1_first10_tasks[f"{d.source}:{d.task}"] += 1
                    st1_win_seen += 1
                else:
                    for d in win:
                        st2_counts[d.source] += 1
                    if st2_win_seen < 10:
                        for d in win:
                            st2_first10[d.source] += 1
                    st2_win_seen += 1

            # Verify DDP sharding (world=2 and world=4) reconstructs exact plan.
            if ep in (0, 49, 50):
                for world in (2, 4):
                    shards = [s_cont.shard(r, world) for r in range(world)]
                    rebuilt = []
                    for step in range(len(shards[0]) // 2):
                        for sh in shards:
                            rebuilt.extend(sh[2 * step : 2 * step + 2])
                    self.assertEqual(rebuilt, s_cont.plan)

            if ep == 50:
                cont_ep50_plan = list(s_cont.plan)
            if ep == 51:
                cont_ep51_plan = list(s_cont.plan)
            s_cont.advance(sz)
            if ep == 49:
                ep49_state_cont = s_cont.state_dict()

        # Verify Spec §10 exact update counts (488 / 813 / 1,300).
        self.assertEqual(total_updates_30, 488)
        self.assertEqual(total_updates_50, 813)
        self.assertEqual(total_updates_80, 1300)

        # Verify Spec §8.1 exact per-10-update quotas!
        self.assertEqual(
            (st1_first10["cp"], st1_first10["font"], st1_first10["bcss"], st1_first10["mmh"]),
            (320, 224, 32, 64),
        )
        self.assertEqual(st1_first10_tasks["cp:BF"], 128)
        self.assertEqual(st1_first10_tasks["cp:JT"], 64)
        self.assertEqual(st1_first10_tasks["cp:FULL"], 128)
        self.assertEqual(st1_first10_tasks["font:FULL"], 112)
        self.assertEqual(st1_first10_tasks["font:PATCH"], 112)
        self.assertEqual(
            (st2_first10["cp"], st2_first10["font"], st2_first10["bcss"], st2_first10["mmh"]),
            (544, 64, 32, 0),
        )

        # Verify hard stop of MMH across ENTIRE Stage 2 (ZERO MMH draws in ep50-79!).
        self.assertEqual(st2_counts["mmh"], 0)
        tot_st2 = sum(st2_counts.values())
        self.assertAlmostEqual(st2_counts["cp"] / tot_st2, 0.85, delta=0.003)
        self.assertAlmostEqual(st2_counts["font"] / tot_st2, 0.10, delta=0.003)
        self.assertAlmostEqual(st2_counts["bcss"] / tot_st2, 0.05, delta=0.003)

        # Verify ep49->51 resumption (both direct resume AND M0->M1 fork) matches continuous run BIT-FOR-BIT!
        for saved_state, allow_fork in ((ep49_state_cont, False), (ep49_state_m0, True)):
            s_res = V9MultiSourceSampler(
                cp_rows, cp_weights,
                font_records=font_rows, bcss_records=bcss_rows, mmh_records=mmh_rows,
                seed=999999,  # different init seed proves RNG restored completely from state_dict
                mode_cycle=tv7.MODE_CYCLES["full40"],
                microbatch_size=2,
                update_size=64,
                allow_jt_only_full=True,
                pair_mode="b2",
                b2_group_fraction=0.25,
                source_ratios="0.50,0.35,0.05,0.10",
                stage2_start_epoch=50,
                stage2_source_ratios="0.85,0.10,0.05,0.0",
            )
            s_res.load_state_dict(saved_state, allow_stage2_fork=allow_fork)
            sz50 = epoch_draw_count(50, 1040, 64)
            s_res.begin(50, sz50)
            self.assertEqual(s_res.plan, cont_ep50_plan)
            s_res.advance(sz50)
            sz51 = epoch_draw_count(51, 1040, 64)
            s_res.begin(51, sz51)
            self.assertEqual(s_res.plan, cont_ep51_plan)

        # Verify legacy ModeSampler.begin(50, size) polish bug is fixed!
        ms = ModeSampler(cp_rows, cp_weights, seed=0, microbatch_size=2, update_size=64)
        ms.begin(50, 64)
        self.assertEqual(ms.epoch, 50)
        self.assertEqual(len(ms.plan), 64)

    def test_v9_dataset_loading_adapters_bcss_blank_ref_and_root_migration(self):
        with tempfile.TemporaryDirectory() as tmp:
            pkg, roots, font_recs, bcss_recs, mmh_recs = self._build_synthetic_v9_pkg(tmp)
            dummy_cp = SimpleNamespace(
                pairs=[], weights=[], image_size=448, patch_size=16,
                mask_coverage_threshold=0.1, pixel_masking=False, augment_all_modes=False,
            )
            ds = V9Dataset(dummy_cp, pkg_dir=pkg, roots=roots)

            # Reject hardcoded absolute paths in manifest references.
            with self.assertRaises(ValueError):
                resolve_v9_path("/Users/someone/hardcoded.png", ds.roots)

            # 1) FONT FULL & PATCH (from 64x48 RGBA transparent PNG -> white bg -> pad square -> 448 BICUBIC)
            d_ff = V9Draw("font", 0, "FULL", 42, 4, 0, ref_index=1, ref_id=font_recs[1]["record_id"], task="FULL", mask_kind="full", source_weight=0.175, source_share=0.35, win_source_mode_count=4)
            d_fp = V9Draw("font", 0, "PATCH", 42, 4, 0, ref_index=1, ref_id=font_recs[1]["record_id"], task="PATCH", mask_kind="patch", source_weight=0.175, source_share=0.35, win_source_mode_count=4)
            item_ff = ds[d_ff]
            item_fp = ds[d_fp]
            for it, mk in ((item_ff, "full"), (item_fp, "patch")):
                self.assertTrue(it["is_replay"])
                self.assertFalse(it["has_bf"])
                self.assertFalse(it["has_jt"])
                self.assertEqual(it["source"], "font")
                self.assertEqual(it["mask_kind"], mk)
                self.assertEqual(tuple(it["image"].shape), (3, 896, 448))
                self.assertEqual(tuple(it["target"].shape), (3, 896, 448))
                self.assertEqual(tuple(it["mask"].shape), (56, 28))
                self.assertFalse(it["mask"][:28].any())
            self.assertTrue(item_ff["mask"][28:].all())
            self.assertTrue(item_fp["mask"][28:].any() and not item_fp["mask"][28:].all())
            self.assertGreater(item_fp["hidden_ink_ratio"], 0.0)
            self.assertLess(item_fp["hidden_ink_ratio"], 1.0)

            # 2) BCSS STROKE & REGION: upper row is PURE WHITE (255 before norm) and upper mask is ALL False!
            white_norm = torch.tensor(
                [(1.0 - m) / s for m, s in zip((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))],
                dtype=torch.float32,
            ).view(3, 1, 1)
            d_bs = V9Draw("bcss", 0, "STROKE", 77, 2, 0, None, None, "STROKE", "stroke", 0.05, 0.05, 2)
            d_br = V9Draw("bcss", 2, "REGION", 88, 2, 0, None, None, "REGION", "region", 0.05, 0.05, 2)
            for d_b in (d_bs, d_br):
                it = ds[d_b]
                self.assertTrue(it["is_replay"] and not it["has_bf"] and not it["has_jt"])
                self.assertEqual(it["reference_id"], "")
                self.assertFalse(it["mask"][:28].any())
                self.assertTrue(it["mask"][28:].any() and not it["mask"][28:].all())
                torch.testing.assert_close(
                    it["image"][:, :448, :], white_norm.expand(3, 448, 448), rtol=1e-5, atol=1e-5
                )
                torch.testing.assert_close(
                    it["target"][:, :448, :], white_norm.expand(3, 448, 448), rtol=1e-5, atol=1e-5
                )
                self.assertGreater(it["hidden_ink_ratio"], 0.0)
                self.assertLess(it["hidden_ink_ratio"], 1.0)

            # 3) MMH STROKE
            d_mmh = V9Draw("mmh", 0, "STROKE", 99, 4, 0, 1, mmh_recs[1]["record_id"], "STROKE", "stroke", 0.10, 0.10, 4)
            it_mmh = ds[d_mmh]
            self.assertTrue(it_mmh["is_replay"] and not it_mmh["has_bf"] and not it_mmh["has_jt"])
            self.assertEqual(it_mmh["source"], "mmh")
            self.assertEqual(it_mmh["mask_kind"], "stroke")
            self.assertFalse(it_mmh["mask"][:28].any())
            self.assertTrue(it_mmh["mask"][28:].any() and not it_mmh["mask"][28:].all())
            self.assertGreater(it_mmh["hidden_ink_ratio"], 0.0)
            self.assertLess(it_mmh["hidden_ink_ratio"], 1.0)

            # 4) Migration portability: move roots to a completely different directory path & verify identical output!
            moved = Path(tmp) / "migrated_machine"
            shutil.copytree(Path(tmp) / "pkg", moved / "pkg")
            shutil.copytree(Path(tmp) / "src_root", moved / "src_root")
            shutil.copytree(Path(tmp) / "font_root", moved / "font_root")
            roots2 = {
                "pkg_root": str(moved / "pkg"),
                "src_root": str(moved / "src_root"),
                "font_root": str(moved / "font_root"),
            }
            ds2 = V9Dataset(dummy_cp, pkg_dir=moved / "pkg", roots=roots2)
            for draw in (d_ff, d_fp, d_bs, d_mmh):
                a, b = ds[draw], ds2[draw]
                torch.testing.assert_close(a["image"], b["image"], rtol=0.0, atol=0.0)
                torch.testing.assert_close(a["target"], b["target"], rtol=0.0, atol=0.0)
                self.assertTrue(torch.equal(a["mask"], b["mask"]))
                self.assertEqual(a["sample_key"], b["sample_key"])
                self.assertEqual(a["reference_id"], b["reference_id"])


class TestV9FourSourceLossRoutingAndGradEquivalence(unittest.TestCase):
    def test_full_batch_64_vs_16x4_microbatch_and_ddp_equivalence_plus_bcss_zero_upper_grad(self):
        # Build a realistic 64-sample 4-source window:
        #   CP (32): 12 BF, 6 JT (4 dual + 2 jt_only), 14 FULL (10 has_bf + 4 jt_only) => win_bf_active = 14
        #   FONT (22): 12 FULL, 10 PATCH
        #   BCSS (4): 2 STROKE, 2 REGION (blank upper row, upper mask all False)
        #   MMH (6): 6 STROKE
        specs = []
        p_cp, p_font, p_bcss, p_mmh = 32 / 64, 22 / 64, 4 / 64, 6 / 64
        for _ in range(12):
            specs.append(("cp", "BF", "bf_stage", False, True, p_cp * 0.4, p_cp, 12))
        for j in range(6):
            specs.append(("cp", "JT", "jt_comp", False, j < 4, p_cp * 0.2, p_cp, 6))
        for j in range(14):
            specs.append(("cp", "FULL", "full", False, j < 10, p_cp * 0.4, p_cp, 14))
        for _ in range(12):
            specs.append(("font", "FULL", "full", True, False, p_font * 0.5, p_font, 12))
        for _ in range(10):
            specs.append(("font", "PATCH", "patch", True, False, p_font * 0.5, p_font, 10))
        for _ in range(2):
            specs.append(("bcss", "STROKE", "stroke", True, False, p_bcss, p_bcss, 4))
        for _ in range(2):
            specs.append(("bcss", "REGION", "region", True, False, p_bcss, p_bcss, 4))
        for _ in range(6):
            specs.append(("mmh", "STROKE", "stroke", True, False, p_mmh, p_mmh, 6))
        self.assertEqual(len(specs), 64)
        self.assertAlmostEqual(sum(s[5] / s[7] for s in specs), 1.0, places=9)

        torch.manual_seed(123)
        # 64x32 stacked canvas (two 32x32 glyphs, patch_size=4 -> 16x8 patch grid) so PatchDiscriminator runs cleanly.
        # Use realistic ImageNet-normalized [0,1] RGB values so all 8 losses are realistic O(1) magnitudes.
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        im01 = torch.full((64, 3, 64, 32), 0.95)
        im01[:, :, 36:56, 8:24] = 0.1
        im = (im01 - mean) / std
        gt01 = torch.full((64, 3, 64, 32), 0.96)
        gt01[:, :, 36:56, 8:24] = 0.08
        gt = (gt01 - mean) / std
        base_x = gt + 0.15 * torch.randn(64, 3, 64, 32)
        mask = torch.zeros(64, 16, 8, dtype=torch.bool)
        for i, (src, mode, mk, rep, hb, sw, ss, wc) in enumerate(specs):
            if mode == "BF":
                mask[i, ::2, :] = True
            elif mode == "FULL":
                mask[i, 8:, :] = True
            else:
                mask[i, 10:14, 2:6] = True  # lower local mask; upper strictly False!
        valid = torch.ones_like(gt)

        def make_model():
            m = _LossProbeModel(patch_size=4)
            calls = [0]

            def teacher(p, t, labels):
                calls[0] += 1
                self.assertEqual(labels["has_bf"].tolist(), [True])
                h = t.shape[2] // 2
                bf = torch.ones((len(p), 1, h, t.shape[3]), dtype=torch.bool)
                z = torch.zeros_like(bf)
                return SimpleNamespace(bf=bf, bf_extra=z, bf_missing=z, bf_matched=bf)

            configure_v7(m, teacher)
            m.style_weight = 14.73
            m.edge_weight_final = 0.50
            m.bf_weight_final = 0.32
            m.bf_warmup_epochs = 0
            m.bf_warmup_duration = 0
            m.bf_min_support_pixels = 1
            m.skeleton_weight = 0.30
            m.skeleton_min_pixels = 1
            m.content_weight = 0.60
            m.tolerance_weight = 0.80
            m.adv_weight = 0.10
            m.adv_start_epoch = 0
            m.adv_ramp_epochs = 1
            torch.manual_seed(777)
            disc = PatchDiscriminator(width=8)
            # One train-mode pass initializes spectral_norm power-iteration buffers (as D warmup does).
            with torch.no_grad():
                disc.train()
                disc(torch.zeros(1, 1, 32, 32), torch.zeros(1, 1, 32, 32))
            attach_discriminator(m, disc)
            return m, calls

        def make_batch(idxs, world_size):
            sub = [specs[i] for i in idxs]
            return {
                "_image": im[idxs],
                "source": [s[0] for s in sub],
                "mode": [s[1] for s in sub],
                "mask_kind": [s[2] for s in sub],
                "is_replay": torch.tensor([s[3] for s in sub]),
                "has_bf": torch.tensor([s[4] for s in sub]),
                "source_weight": torch.tensor([s[5] for s in sub], dtype=torch.float32),
                "source_share": torch.tensor([s[6] for s in sub], dtype=torch.float32),
                "win_source_mode_count": torch.tensor([s[7] for s in sub], dtype=torch.long),
                "win_mode_count": torch.tensor([s[7] for s in sub], dtype=torch.long),
                "win_bf_active_count": torch.tensor([14] * len(sub), dtype=torch.long),
                "stroke_reference": {"k": torch.tensor(idxs)},
                "world_size": world_size,
            }

        # 1) Single full 64-sample forward/backward
        m_full, calls_full = make_model()
        pred_full = m_full.scale * base_x + m_full.bias
        b_all = make_batch(list(range(64)), world_size=1)
        # Also inspect per_sample_losses directly to verify external routing!
        ps = per_sample_losses(m_full, pred_full, gt, mask, valid, b_all, adv_active=True)
        rgb_ps, style_ps, edge_ps, bf_ps, bf_elig, _, skel_ps, content_ps, tol_ps, adv_ps, *_ = ps
        self.assertEqual(calls_full[0], 14)  # ONLY CP JT(4) + CP FULL(10) with has_bf=True!
        for i, (src, mode, mk, rep, hb, *_rest) in enumerate(specs):
            if rep:
                self.assertFalse(bf_elig[i])
                self.assertEqual(float(bf_ps[i].item()), 0.0)
                self.assertEqual(float(adv_ps[i].item()), 0.0)
                if mk in ("patch", "stroke", "region"):
                    self.assertEqual(float(skel_ps[i].item()), 0.0)
                    self.assertEqual(float(content_ps[i].item()), 0.0)
                    self.assertEqual(float(tol_ps[i].item()), 0.0)
                    self.assertGreater(float(rgb_ps[i].item()), 0.0)

        calls_full[0] = 0
        pred_full = m_full.scale * base_x + m_full.bias
        loss_full, _ = mixed_objective(m_full, pred_full, gt, mask, valid, epoch=10, batch=b_all)
        loss_full.backward()
        self.assertEqual(calls_full[0], 14)
        g_scale_full = m_full.scale.grad.detach().clone()
        g_bias_full = m_full.bias.grad.detach().clone()

        # 2) 16 accumulated microbatches of size 4 (world_size=1)
        m_acc, calls_acc = make_model()
        loss_acc = 0.0
        for mb_i in range(16):
            idxs = list(range(mb_i * 4, (mb_i + 1) * 4))
            pred_mb = m_acc.scale * base_x[idxs] + m_acc.bias
            l_mb, _ = mixed_objective(
                m_acc, pred_mb, gt[idxs], mask[idxs], valid[idxs], epoch=10,
                batch=make_batch(idxs, world_size=1),
            )
            l_mb.backward()
            loss_acc += float(l_mb.item())
        self.assertEqual(calls_acc[0], 14)
        self.assertAlmostEqual(loss_acc, float(loss_full.item()), delta=1e-5)
        torch.testing.assert_close(m_acc.scale.grad, g_scale_full, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(m_acc.bias.grad, g_bias_full, rtol=1e-5, atol=1e-5)

        # 3) 2 simulated DDP ranks x 8 microbatches of size 4 (world_size=2, all-reduce AVG)
        m_r0, _ = make_model()
        m_r1, _ = make_model()
        loss_ddp = 0.0
        for mb_i in range(16):
            idxs = list(range(mb_i * 4, (mb_i + 1) * 4))
            mr = m_r0 if mb_i % 2 == 0 else m_r1
            pred_mb = mr.scale * base_x[idxs] + mr.bias
            l_mb, _ = mixed_objective(
                mr, pred_mb, gt[idxs], mask[idxs], valid[idxs], epoch=10,
                batch=make_batch(idxs, world_size=2),
            )
            l_mb.backward()
            loss_ddp += float(l_mb.item()) / 2.0
        g_scale_ddp = 0.5 * (m_r0.scale.grad + m_r1.scale.grad)
        g_bias_ddp = 0.5 * (m_r0.bias.grad + m_r1.bias.grad)
        self.assertAlmostEqual(loss_ddp, float(loss_full.item()), delta=1e-5)
        torch.testing.assert_close(g_scale_ddp, g_scale_full, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(g_bias_ddp, g_bias_full, rtol=1e-5, atol=1e-5)

        # 4) Verify BCSS blank upper row has STRICTLY ZERO gradient and external sources never invoke teacher/disc!
        m_bcss, calls_bcss = make_model()
        bcss_idxs = [i for i, s in enumerate(specs) if s[0] == "bcss"]
        pred_bcss = (gt[bcss_idxs] + 0.3).detach().requires_grad_(True)
        loss_bcss, _ = mixed_objective(
            m_bcss, pred_bcss, gt[bcss_idxs], mask[bcss_idxs], valid[bcss_idxs],
            epoch=10, batch=make_batch(bcss_idxs, world_size=1),
        )
        (g_bcss,) = torch.autograd.grad(loss_bcss, pred_bcss)
        self.assertEqual(calls_bcss[0], 0)
        self.assertEqual(float(g_bcss[:, :, :32, :].abs().max().item()), 0.0)
        self.assertGreater(float(g_bcss[:, :, 32:, :].abs().max().item()), 0.0)

        # 5) Verify NO double-counting of source proportions: constant error across all 64 samples
        #    yields exact source shares (32/64, 22/64, 4/64, 6/64) summing to 1.0 * const_err.
        m_unit, _ = make_model()
        m_unit.style_weight = 0.0
        m_unit.edge_weight_final = 0.0
        m_unit.get_dynamic_loss_weights = lambda epoch: (0.0, 0.0)
        m_unit.bf_weight_final = 0.0
        m_unit.skeleton_weight = 0.0
        m_unit.content_weight = 0.0
        m_unit.tolerance_weight = 0.0
        m_unit.adv_weight = 0.0
        const_pred = gt + 0.5
        const_err = nn.functional.smooth_l1_loss(torch.tensor(0.5), torch.tensor(0.0), beta=0.01).item()
        for src_name, expected_share in (("cp", 32 / 64), ("font", 22 / 64), ("bcss", 4 / 64), ("mmh", 6 / 64)):
            s_idxs = [i for i, s in enumerate(specs) if s[0] == src_name]
            l_src, _ = mixed_objective(
                m_unit, const_pred[s_idxs], gt[s_idxs], mask[s_idxs], valid[s_idxs],
                epoch=10, batch=make_batch(s_idxs, world_size=1),
            )
            self.assertAlmostEqual(float(l_src.item()), expected_share * const_err, places=5)


class TestV9FreezeModesAndTrainerLifecycle(unittest.TestCase):
    def test_f1_f2_f2_low_f3_freeze_sets_lr_multipliers_and_frozen_hash_immutability(self):
        # Verify exact frozen/trainable parameter sets & effective LRs for F1/F2/F2-low/F3.
        base_lr = 1e-3
        layer_decay = 0.8

        for mode, late_mult in (("none", 1.0), ("f1", 1.0), ("f2", 1.0), ("f2", 0.1), ("f3", 1.0)):
            m = _MockViTBProgressive(dim=16, depth=12)
            m.discriminator.requires_grad_(False)
            m.vgg_loss.requires_grad_(False)

            audit = apply_freeze_mode(m, mode)
            trainable = set(audit["trainable_param_names"])
            frozen_enc = set(audit["frozen_encoder_param_names"])

            if mode == "none":
                self.assertEqual(len(frozen_enc), 0)
                self.assertIn("patch_embed.proj.weight", trainable)
                self.assertIn("blocks.0.1.weight", trainable)
                self.assertIn("progressive_decoder.0.weight", trainable)
            elif mode == "f1":
                self.assertIn("patch_embed.proj.weight", frozen_enc)
                for b in range(6):
                    self.assertIn(f"blocks.{b}.1.weight", frozen_enc)
                for b in range(6, 12):
                    self.assertIn(f"blocks.{b}.1.weight", trainable)
                for tok in ("pos_embed", "mask_token", "segment_token_x", "segment_token_y", "norm.weight"):
                    self.assertIn(tok, trainable)
                self.assertIn("progressive_decoder.0.weight", trainable)
            elif mode == "f2":
                self.assertIn("patch_embed.proj.weight", frozen_enc)
                for b in range(8):
                    self.assertIn(f"blocks.{b}.1.weight", frozen_enc)
                for b in range(8, 12):
                    self.assertIn(f"blocks.{b}.1.weight", trainable)
                for tok in ("pos_embed", "mask_token", "segment_token_x", "segment_token_y", "norm.weight"):
                    self.assertIn(tok, trainable)
                self.assertIn("progressive_decoder.0.weight", trainable)
            elif mode == "f3":
                self.assertIn("patch_embed.proj.weight", frozen_enc)
                for b in range(12):
                    self.assertIn(f"blocks.{b}.1.weight", frozen_enc)
                for tok in ("pos_embed", "mask_token", "segment_token_x", "segment_token_y", "norm.weight"):
                    self.assertIn(tok, frozen_enc)
                self.assertTrue(all(n.startswith("progressive_decoder.") for n in trainable))
                self.assertGreater(len(trainable), 0)

            opt = torch.optim.AdamW(
                param_groups_lrd(
                    m, weight_decay=0.1, no_weight_decay_list=m.no_weight_decay(),
                    layer_decay=layer_decay, late_blocks_lr_mult=late_mult,
                ),
                lr=base_lr,
            )
            groups = inspect_param_groups(m, opt, base_lr)
            lr_by_name = {
                pname: g["effective_lr"] for g in groups for pname in g["param_names"]
            }
            # Verify F2-low (blocks.8..11 = 0.1x of their original LRD value, decoder & tokens untouched!)
            if mode == "f2" and late_mult == 0.1:
                num_layers = 13
                for b in range(8, 12):
                    expected = base_lr * (layer_decay ** (num_layers - (b + 1))) * 0.1
                    self.assertAlmostEqual(lr_by_name[f"blocks.{b}.1.weight"], expected, places=10)
                self.assertAlmostEqual(lr_by_name["progressive_decoder.0.weight"], base_lr * 1.0, places=10)
                self.assertAlmostEqual(lr_by_name["norm.weight"], base_lr * 1.0, places=10)
                self.assertAlmostEqual(
                    lr_by_name["pos_embed"], base_lr * (layer_decay ** num_layers), places=10
                )

            # Simulate 5 optimizer updates and verify frozen parameter SHA-256 NEVER changes!
            frozen_names = audit["frozen_param_names"]
            init_frozen_sha = parameter_sha256(m, frozen_names)
            init_trainable_sha = parameter_sha256(m, audit["trainable_param_names"])
            for step in range(5):
                opt.zero_grad(set_to_none=True)
                x = torch.randn(2, 3, 16, 8)
                y = m.forward_taps_and_decode(x)
                loss = y.pow(2).mean()
                loss.backward()
                opt.step()
            self.assertEqual(parameter_sha256(m, frozen_names), init_frozen_sha)
            self.assertNotEqual(parameter_sha256(m, audit["trainable_param_names"]), init_trainable_sha)

    def test_trainer_cli_pause_snapshot_and_fork_resume_end_to_end(self):
        # Verify default CLI preserves exact legacy signature keys (no unexpected additions!).
        default_args = tv7.parser().parse_args([])
        self.assertEqual(default_args.freeze_mode, "none")
        self.assertEqual(default_args.pair_mode, "standard")
        self.assertFalse(default_args.allow_jt_only_full)
        self.assertEqual(default_args.stage2_start_epoch, -1)
        self.assertEqual(default_args.stop_after_epoch, -1)
        self.assertTrue(default_args.stage2_keep_augment)

        # Tiny end-to-end trainer test: run ep0 with --stop-after-epoch 0, verify snapshot + full state,
        # reject model-only snapshot in --resume-from, then fork ep1 into new dir with --stage2-lr-mult 0.5!
        class _NullDashboard:
            def __init__(self, d):
                self.dir = d
            def epoch(self, *a, **kw):
                pass
            def close(self):
                pass

        class _TinyDS(torch.utils.data.Dataset):
            def __init__(self, val=False):
                self.val = val
                self.image_size = 8
                self.patch_size = 4
                self.mask_coverage_threshold = 0.1
                self.pixel_masking = False
                self.augment_all_modes = False
                self.augment_bf = True
                self.bf_aug_scale_mult = 1.0
                self.pairs = [
                    dict(
                        record_id=f"r{i}",
                        calligrapher="A" if i % 2 == 0 else "B",
                        character=f"C{i % 8}",
                        pool_type="dual",
                        has_bf=True,
                        has_jt=True,
                    )
                    for i in range(116 if val else 64)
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
                g = torch.Generator().manual_seed(int(seed))
                tgt = torch.randn(3, 64, 32, generator=g)
                msk = torch.zeros(16, 8, dtype=torch.bool)
                msk[8:] = True
                return dict(
                    image=tgt * 0.5,
                    target=tgt,
                    mask=msk,
                    valid=torch.ones_like(tgt),
                    mode=mode,
                    win_mode_count=wm,
                    win_bf_active_count=wb,
                    sample_key=f"r{i}",
                    target_path=f"A/{i}.png",
                    reference_path="A/ref.png",
                    fixed_index=i,
                    has_bf=(i < 62 if self.val else True),
                    has_jt=(i >= 62 if self.val else True),
                    stroke_reference={"k": str(i)},
                )

        class _MiniTrainModel(_MockViTBProgressive):
            def __init__(self):
                super().__init__(dim=8, depth=12)
                self.vgg_loss = _DummyVGG()
                self.discriminator = nn.Identity()

            def get_dynamic_loss_weights(self, epoch):
                return 0.0, 0.50

            def forward_encoder(self, im, gt, mask):
                return self.forward_taps_and_decode(im)

            def forward_decoder(self, feat):
                return nn.functional.interpolate(feat, size=(64, 32), mode="bilinear", align_corners=False)

            def predict_full(self, im, gt, mask=None):
                return self.forward_decoder(self.forward_encoder(im, gt, mask))

            def forward(self, im, gt, mask, valid, epoch=0, no_gan=True, v7_batch=None):
                from util.v7_loss import single_forward
                return single_forward(self, im, gt, mask, valid, epoch, v7_batch)

        def make_mini(args=None, state=None):
            m = _MiniTrainModel()

            def teacher(p, t, b, capture=None):
                bf = torch.ones((len(p), 1, 32, 32), dtype=torch.bool)
                z = torch.zeros_like(bf)
                return SimpleNamespace(
                    bf=bf, bf_extra=z, bf_missing=z, bf_matched=bf,
                    bf_counts=torch.tensor([[1, 2]], dtype=torch.long),
                )

            m = configure_v7(m, teacher)
            m.bf_min_support_pixels = 1
            m.style_weight = 1.0
            m.bf_weight_final = 0.32
            if state is not None:
                m.load_state_dict(state, strict=True)
            return m

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            out_parent = tmp_p / "parent_run"
            out_child = tmp_p / "forked_run"
            args_parent = tv7.parser().parse_args(
                [
                    "--device", "cpu",
                    "--data-profile", "no_leak_116",
                    "--epochs", "4",
                    "--warmup-epochs", "1",
                    "--lr", "1e-3",
                    "--min-lr", "1e-5",
                    "--adv-weight", "0.1",
                    "--adv-start-epoch", "0",
                    "--adv-ramp-epochs", "1",
                    "--disc-accum", "2",
                    "--batch-size", "8",
                    "--effective-batch", "32",
                    "--workers", "0",
                    "--train-preview-count", "0",
                    "--no-val-cards",
                    "--freeze-mode", "f2",
                    "--late-blocks-lr-mult", "0.1",
                    "--snapshot-epochs", "0",
                    "--save-state-epochs", "0",
                    "--stop-after-epoch", "0",
                    "--output", str(out_parent),
                ]
            )
            with (
                patch.object(tv7, "check_inputs", return_value=(None, None, None, {"fixture": "v9"})),
                patch.object(tv7, "datasets", side_effect=lambda *a: (_TinyDS(False), _TinyDS(True))),
                patch.object(tv7, "generator", side_effect=make_mini),
                patch.object(tv7, "Dashboard", _NullDashboard),
            ):
                tv7.fit(args_parent, 0, 1, torch.device("cpu"))

            snap_path = out_parent / "checkpoint-epoch-000.pth"
            state_path = out_parent / "checkpoint-state-epoch-000.pth"
            self.assertTrue(snap_path.is_file())
            self.assertTrue(state_path.is_file())
            self.assertTrue((out_parent / "v9_exposure_log.jsonl").is_file())

            hp = json.loads((out_parent / "hparams.json").read_text(encoding="utf-8"))
            self.assertEqual(hp["freeze_audit"]["freeze_mode"], "f2")
            self.assertIsNotNone(hp["progressive_decoder_init_sha256"])
            self.assertIsNotNone(hp["frozen_params_init_sha256"])

            st = tv7.read_rgb_checkpoint(state_path)
            for k in (
                "model", "optimizer", "scaler", "discriminator", "disc_optimizer",
                "sampler", "progress", "cpu_rng", "py_rng", "np_rng",
            ):
                self.assertIn(k, st)
            self.assertEqual(st["epoch"], 0)
            self.assertEqual(st["progress"]["next_epoch"], 1)

            # Model-only snapshot MUST be rejected by --resume-from!
            args_bad = tv7.parser().parse_args(
                [
                    "--device", "cpu",
                    "--data-profile", "no_leak_116",
                    "--epochs", "4",
                    "--warmup-epochs", "1",
                    "--lr", "1e-3",
                    "--min-lr", "1e-5",
                    "--adv-weight", "0.1",
                    "--adv-start-epoch", "0",
                    "--adv-ramp-epochs", "1",
                    "--disc-accum", "2",
                    "--batch-size", "8",
                    "--effective-batch", "32",
                    "--workers", "0",
                    "--train-preview-count", "0",
                    "--no-val-cards",
                    "--freeze-mode", "f2",
                    "--late-blocks-lr-mult", "0.1",
                    "--resume-from", str(snap_path),
                    "--output", str(tmp_p / "bad_fork"),
                ]
            )
            with (
                patch.object(tv7, "check_inputs", return_value=(None, None, None, {"fixture": "v9"})),
                patch.object(tv7, "datasets", side_effect=lambda *a: (_TinyDS(False), _TinyDS(True))),
                patch.object(tv7, "generator", side_effect=make_mini),
                patch.object(tv7, "Dashboard", _NullDashboard),
                self.assertRaises(ValueError),
            ):
                tv7.fit(args_bad, 0, 1, torch.device("cpu"))

            # Valid fork from checkpoint-state-epoch-000.pth into NEW output dir with Stage 2 overrides!
            args_child = tv7.parser().parse_args(
                [
                    "--device", "cpu",
                    "--data-profile", "no_leak_116",
                    "--epochs", "4",
                    "--warmup-epochs", "1",
                    "--lr", "1e-3",
                    "--min-lr", "1e-5",
                    "--adv-weight", "0.1",
                    "--adv-start-epoch", "0",
                    "--adv-ramp-epochs", "1",
                    "--disc-accum", "2",
                    "--batch-size", "8",
                    "--effective-batch", "32",
                    "--workers", "0",
                    "--train-preview-count", "0",
                    "--no-val-cards",
                    "--freeze-mode", "f2",
                    "--late-blocks-lr-mult", "0.1",
                    "--stage2-start-epoch", "1",
                    "--stage2-bf-scale-mult", "0.5",
                    "--stage2-lr-mult", "0.5",
                    "--stage2-keep-augment",
                    "--snapshot-epochs", "1",
                    "--stop-after-epoch", "1",
                    "--resume-from", str(state_path),
                    "--output", str(out_child),
                ]
            )
            with (
                patch.object(tv7, "check_inputs", return_value=(None, None, None, {"fixture": "v9"})),
                patch.object(tv7, "datasets", side_effect=lambda *a: (_TinyDS(False), _TinyDS(True))),
                patch.object(tv7, "generator", side_effect=make_mini),
                patch.object(tv7, "Dashboard", _NullDashboard),
            ):
                tv7.fit(args_child, 0, 1, torch.device("cpu"))

            hp_child = json.loads((out_child / "hparams.json").read_text(encoding="utf-8"))
            self.assertEqual(hp_child["parent_state_sha256"], tv7.sha256_file(state_path))
            self.assertEqual(hp_child["forked_from_epoch"], 0)
            ep1 = json.loads((out_child / "epochs" / "epoch-001.json").read_text(encoding="utf-8"))
            self.assertEqual(ep1["stage"], 2)
            self.assertEqual(ep1["freeze_verified_sha256"], hp_child["frozen_params_init_sha256"])
            self.assertTrue((out_child / "checkpoint-epoch-001.pth").is_file())
            self.assertTrue((out_child / "checkpoint-state-epoch-001.pth").is_file())

    def test_default_cli_preserves_exact_84a07d3c_resume_signature(self):
        expected_sig = dict(
            fixture="test", version="runb-v7.7-full-budget-9", sampler_version=2,
            rgb_reduction="per_sample_uniform_window_mean", smooth_l1_beta=0.01,
            f2_extra_ink_weight=1., style_scope="masked_composite_canvas", style_weight=14.73,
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
        ckpt = dict(version=expected_sig["version"], signature=expected_sig, model={})
        args = tv7.parser().parse_args(["--resume", "--device", "cpu"])
        with (
            patch.object(tv7, "check_inputs", return_value=(None, None, None, {"fixture": "test"})),
            patch.object(tv7, "datasets", return_value=(None, None)),
            patch.object(tv7, "read_rgb_checkpoint", return_value=ckpt),
            patch.object(tv7, "generator", side_effect=StopIteration) as gen_mock,
            self.assertRaises(StopIteration),
        ):
            tv7.fit(args, 0, 1, torch.device("cpu"))
        gen_mock.assert_called_once_with(args, ckpt["model"])


class TestV9AuditFixes(unittest.TestCase):
    def test_set_frozen_modules_eval_disables_droppath_in_frozen_blocks_only(self):
        class _DropPathBlock(nn.Module):
            def __init__(self, dim=16):
                super().__init__()
                self.norm1 = nn.LayerNorm(dim)
                self.lin = nn.Linear(dim, dim)
                self.drop_path = nn.Dropout(p=0.5)

            def forward(self, x):
                return x + self.drop_path(self.lin(self.norm1(x)))

        class _DropViT(nn.Module):
            def __init__(self, dim=16, depth=12):
                super().__init__()
                self.patch_embed = nn.Conv2d(3, dim, 4, stride=4)
                self.blocks = nn.ModuleList([_DropPathBlock(dim) for _ in range(depth)])
                self.norm = nn.LayerNorm(dim)
                self.progressive_decoder = nn.Sequential(nn.Linear(dim, dim), nn.Dropout(p=0.5))

        for mode, expected_frozen_blocks in (
            ("none", set()),
            ("f1", set(range(6))),
            ("f2", set(range(8))),
            ("f3", set(range(12))),
        ):
            m = _DropViT()
            m.train()
            set_frozen_modules_eval(m, mode)
            for idx, blk in enumerate(m.blocks):
                want_train = idx not in expected_frozen_blocks
                self.assertEqual(blk.training, want_train, f"mode={mode} block={idx}")
                self.assertEqual(blk.drop_path.training, want_train, f"mode={mode} drop_path={idx}")
            self.assertEqual(m.patch_embed.training, mode == "none")
            self.assertEqual(m.norm.training, mode != "f3")
            self.assertTrue(m.progressive_decoder.training)

        # Deterministic forward on frozen block vs stochastic on unfrozen block under f2.
        m = _DropViT()
        m.train()
        set_frozen_modules_eval(m, "f2")
        x = torch.randn(4, 16)
        torch.manual_seed(1)
        y_frz_1 = m.blocks[3](x)
        torch.manual_seed(2)
        y_frz_2 = m.blocks[3](x)
        torch.testing.assert_close(y_frz_1, y_frz_2, rtol=0.0, atol=0.0)

        torch.manual_seed(1)
        y_unfrz_1 = m.blocks[9](x)
        torch.manual_seed(2)
        y_unfrz_2 = m.blocks[9](x)
        self.assertGreater(float((y_unfrz_1 - y_unfrz_2).abs().max().item()), 1e-4)

    def test_b1_balanced_full_author_quota_from_b0_preserves_yanzq_share_and_covers_jt_only(self):
        if not NO_LEAK_ROOT.exists():
            self.skipTest("no_leak_116 dataset not present")
        rows = _load_no_leak_cp_records()
        weights = pool_weights(rows)

        # Invalid combinations must raise ValueError.
        with self.assertRaises(ValueError):
            V9MultiSourceSampler(rows, weights, allow_jt_only_full=False, full_author_quota_from_b0=True)
        with self.assertRaises(ValueError):
            V9MultiSourceSampler(
                rows, weights, allow_jt_only_full=True, author_balance_power=1.0, full_author_quota_from_b0=True
            )

        b0_counts = Counter(r["calligrapher"] for r in rows if r["has_bf"])
        b0_total = sum(b0_counts.values())
        self.assertEqual(b0_total, 846)
        self.assertEqual(b0_counts["Yanzq"], 105)
        yanzq_jt_only_chars = {
            r["character"] for r in rows if r["calligrapher"] == "Yanzq" and not r["has_bf"]
        }
        self.assertGreater(len(yanzq_jt_only_chars), 100)

        s_bal = V9MultiSourceSampler(
            rows,
            weights,
            seed=0,
            mode_cycle=tv7.MODE_CYCLES["full40"],
            microbatch_size=2,
            update_size=64,
            allow_jt_only_full=True,
            full_author_quota_from_b0=True,
            author_balance_power=0.0,
        )
        s_b1 = V9MultiSourceSampler(
            rows,
            weights,
            seed=0,
            mode_cycle=tv7.MODE_CYCLES["full40"],
            microbatch_size=2,
            update_size=64,
            allow_jt_only_full=True,
            full_author_quota_from_b0=False,
            author_balance_power=0.0,
        )
        # BF & JT subpools must be 100% identical to B0/B1.
        self.assertEqual(s_bal.cp_subpools["BF"], s_b1.cp_subpools["BF"])
        self.assertEqual(s_bal.cp_subpools["JT_DUAL"], s_b1.cp_subpools["JT_DUAL"])
        self.assertEqual(s_bal.cp_subpools["JT_ONLY"], s_b1.cp_subpools["JT_ONLY"])

        bal_full_authors = Counter()
        b1_full_authors = Counter()
        bal_yanzq_full_chars = set()
        saved_ep9 = None
        ep10_cont = None

        for ep in range(25):
            sz = epoch_draw_count(ep, len(rows), 64)
            s_bal.begin(ep, sz)
            s_b1.begin(ep, sz)
            for d in s_bal.plan:
                if d.mode == "FULL":
                    r = rows[d.index]
                    bal_full_authors[r["calligrapher"]] += 1
                    if r["calligrapher"] == "Yanzq":
                        bal_yanzq_full_chars.add(r["character"])
            for d in s_b1.plan:
                if d.mode == "FULL":
                    b1_full_authors[rows[d.index]["calligrapher"]] += 1
            if ep == 10:
                ep10_cont = list(s_bal.plan)
            s_bal.advance(sz)
            s_b1.advance(sz)
            if ep == 9:
                saved_ep9 = s_bal.state_dict()

        tot_bal_full = sum(bal_full_authors.values())
        tot_b1_full = sum(b1_full_authors.values())
        yanzq_bal_share = bal_full_authors["Yanzq"] / tot_bal_full
        yanzq_b1_share = b1_full_authors["Yanzq"] / tot_b1_full
        # Yanzq FULL share matches B0 (105/846 ≈ 0.1241), NOT B1 (263/1040 ≈ 0.2529).
        self.assertAlmostEqual(yanzq_bal_share, 105 / 846, delta=0.002)
        self.assertAlmostEqual(yanzq_b1_share, 263 / 1040, delta=0.01)
        for author, cnt in b0_counts.items():
            self.assertAlmostEqual(bal_full_authors[author] / tot_bal_full, cnt / b0_total, delta=0.002)
        # All Yanzq new jt_only characters MUST be covered in FULL!
        self.assertTrue(yanzq_jt_only_chars.issubset(bal_yanzq_full_chars))

        # Verify state_dict/load_state_dict bit-exact resume at ep10.
        s_res = V9MultiSourceSampler(
            rows,
            weights,
            seed=999,
            mode_cycle=tv7.MODE_CYCLES["full40"],
            microbatch_size=2,
            update_size=64,
            allow_jt_only_full=True,
            full_author_quota_from_b0=True,
            author_balance_power=0.0,
        )
        s_res.load_state_dict(saved_ep9)
        s_res.begin(10, epoch_draw_count(10, len(rows), 64))
        self.assertEqual(s_res.plan, ep10_cont)

    def test_local_mask_safe_fallbacks_font_bcss_mmh_and_record_id_on_impossible(self):
        # 1) FONT ultra-sparse glyph: <128 ink inside 1 patch only, <180 anti-aliased ink in 2 patches.
        arr = np.full((448, 448, 3), 255, dtype=np.uint8)
        arr[200:208, 200:208] = 80    # dark core in patch (12, 12)
        arr[200:208, 216:224] = 160   # faint stroke in adjacent patch (12, 13)
        patches, st = make_font_patch_mask(Image.fromarray(arr, mode="RGB"), record_id="font:sparse_ok")
        self.assertEqual(st["fallback_used"], "relaxed_ink_threshold_180")
        self.assertEqual(int(patches.sum()), 1)
        self.assertTrue(bool(patches[12, 12]))
        self.assertFalse(bool(patches[12, 13]))

        # Totally blank FONT image raises RuntimeError naming record_id.
        blank = Image.new("RGB", (448, 448), (255, 255, 255))
        with self.assertRaises(RuntimeError) as ctx_f:
            make_font_patch_mask(blank, record_id="font:blank_err")
        self.assertIn("font:blank_err", str(ctx_f.exception))

        # 2) BCSS & MMH cov=0 fallback when strokes are ultra-thin (<0.1 coverage with dilation=0).
        dummy_cp = SimpleNamespace(
            pairs=[], weights=[], image_size=448, patch_size=16,
            mask_coverage_threshold=0.1, pixel_masking=False, augment_all_modes=False,
        )
        ds = V9Dataset(dummy_cp, dilations_px=(0,))
        glyph_ink = np.zeros((448, 448), dtype=bool)
        glyph_ink[100:104, 100:104] = True  # 16 px in patch (6, 6) -> 16/256 = 0.0625 < 0.1
        glyph_ink[200:204, 200:204] = True  # 16 px in patch (12, 12) -> 16/256 = 0.0625 < 0.1
        cands = np.zeros((2, 448, 448), dtype=bool)
        cands[0, 100:104, 100:104] = True
        cands[1, 200:204, 200:204] = True

        b_patches, b_st = ds._select_bcss_patch_mask(cands, glyph_ink, record_id="bcss:thin_ok")
        self.assertEqual(b_st["fallback_used"], "bcss_cov0_fallback")
        self.assertEqual(int(b_patches.sum()), 1)
        self.assertGreater(b_st["hidden_ink_px"], 0)
        self.assertGreater(b_st["visible_ink_px"], 0)

        m_patches, m_st = ds._select_mmh_stroke_mask(cands, glyph_ink, record_id="mmh:thin_ok")
        self.assertEqual(m_st["fallback_used"], "mmh_cov0_fallback")
        self.assertEqual(int(m_patches.sum()), 1)
        self.assertGreater(m_st["hidden_ink_px"], 0)
        self.assertGreater(m_st["visible_ink_px"], 0)

        # Impossible single-patch glyph still raises RuntimeError naming record_id.
        one_ink = np.zeros((448, 448), dtype=bool)
        one_ink[100:104, 100:104] = True
        with self.assertRaises(RuntimeError) as ctx_b:
            ds._select_bcss_patch_mask(cands[:1], one_ink, record_id="bcss:one_patch_err")
        self.assertIn("bcss:one_patch_err", str(ctx_b.exception))

    def test_guardrails_naive_random_cross_path_resume_no_orphan_dir_and_missing_character(self):
        # 1) MINOR-1: naive_random cannot combine with v9 multi-source / B2 / B1-balanced flags.
        for extra in (
            ["--source-ratios", "1,0,0,0"],
            ["--pair-mode", "b2"],
            ["--v9-dataset", "/tmp/fake_v9"],
            ["--allow-jt-only-full", "--full-author-quota-from-b0"],
        ):
            args = tv7.parser().parse_args(["--device", "cpu", "--sampler-mode", "naive_random", *extra])
            with self.assertRaises(ValueError):
                tv7.fit(args, 0, 1, torch.device("cpu"))

        # 2) MINOR-2a/b + Historical Bug (train.pairs without 'character'):
        #    - Missing/invalid --resume-from fails BEFORE creating --output (no orphan dir!)
        #    - Cross-path --v9-dataset with identical dataset.json build_id matches signature!
        class _NoCharDS:
            def __init__(self):
                self.pairs = [
                    dict(record_id="r0", calligrapher="A", pool_type="dual", has_bf=True, has_jt=True)
                ]
                self.weights = [1.0]
                self.image_size = 448
                self.patch_size = 16
                self.mask_coverage_threshold = 0.1
                self.pixel_masking = False
                self.augment_all_modes = False

            def __len__(self):
                return len(self.pairs)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            pkg_a = tmp_p / "machine_a" / "v9_0"
            pkg_b = tmp_p / "machine_b" / "nested" / "v9_0"
            for pkg in (pkg_a, pkg_b):
                (pkg / "records").mkdir(parents=True)
                (pkg / "dataset.json").write_text(
                    json.dumps({"version": "v9_0", "build_id": "deadbeef_build_123"}),
                    encoding="utf-8",
                )

            # Missing --resume-from must fail BEFORE out.mkdir -> no orphan directory!
            orphan_missing = tmp_p / "orphan_missing"
            args_missing = tv7.parser().parse_args(
                [
                    "--device", "cpu",
                    "--resume-from", str(tmp_p / "does_not_exist.pth"),
                    "--output", str(orphan_missing),
                ]
            )
            with (
                patch.object(tv7, "check_inputs", return_value=(None, None, None, {"fixture": "g"})),
                patch.object(tv7, "datasets", return_value=(_NoCharDS(), _NoCharDS())),
                self.assertRaises(FileNotFoundError),
            ):
                tv7.fit(args_missing, 0, 1, torch.device("cpu"))
            self.assertFalse(orphan_missing.exists())

            # Model-only snapshot must fail BEFORE out.mkdir -> no orphan directory!
            snap_only = tmp_p / "model_only.pth"
            torch.save({"version": tv7.VERSION, "model": {}, "signature": {}}, snap_only)
            orphan_snap = tmp_p / "orphan_snap"
            args_snap = tv7.parser().parse_args(
                ["--device", "cpu", "--resume-from", str(snap_only), "--output", str(orphan_snap)]
            )
            with (
                patch.object(tv7, "check_inputs", return_value=(None, None, None, {"fixture": "g"})),
                patch.object(tv7, "datasets", return_value=(_NoCharDS(), _NoCharDS())),
                self.assertRaises(ValueError),
            ):
                tv7.fit(args_snap, 0, 1, torch.device("cpu"))
            self.assertFalse(orphan_snap.exists())

            # Cross-path --v9-dataset build_id signature parity: capture signature from pkg_a, resume from pkg_b!
            state_from_a = tmp_p / "state_a.pth"
            args_probe = tv7.parser().parse_args(
                [
                    "--device", "cpu",
                    "--v9-dataset", str(pkg_a),
                    "--source-ratios", "1,0,0,0",
                    "--output", str(tmp_p / "probe_a"),
                ]
            )
            probe_ckpt = {
                "version": tv7.VERSION,
                "epoch": 0,
                "model": {},
                "optimizer": {},
                "sampler": {},
                "scaler": {},
                "progress": {},
                "shards": [{}],
            }
            class _TinyGen(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.p = nn.Parameter(torch.zeros(1))
                    self.blocks = nn.ModuleList()

                def no_weight_decay(self):
                    return set()

            with (
                patch.object(tv7, "check_inputs", return_value=(None, None, None, {"fixture": "g"})),
                patch.object(tv7, "datasets", return_value=(_NoCharDS(), _NoCharDS())),
                patch.object(tv7, "generator", return_value=_TinyGen()),
                patch.object(tv7, "V9MultiSourceSampler", side_effect=StopIteration),
                self.assertRaises(StopIteration),
            ):
                tv7.fit(args_probe, 0, 1, torch.device("cpu"))

            hp_a = json.loads((tmp_p / "probe_a" / "hparams.json").read_text(encoding="utf-8"))
            self.assertEqual(hp_a["v9_dataset"], "deadbeef_build_123")
            self.assertNotIn(str(pkg_a), hp_a["v9_dataset"])

            # Reconstruct exact signature dict from hp_a by excluding hparams-only metadata keys.
            hp_only = {
                "optimizer", "bf_mask_regions_per_glyph", "bf_short_glyph_policy",
                "jt_training_preview", "mode_cycle", "init_from", "betas", "weight_decay",
                "layer_decay", "clip_grad", "bf_extra_ink_weight", "bf_defect_ink_weight",
                "bf_overlap_policy", "data_commit", "freeze_audit", "param_groups_summary",
                "progressive_decoder_init_sha256", "frozen_params_init_sha256",
            }
            sig_a = {k: v for k, v in hp_a.items() if k not in hp_only}
            probe_ckpt["signature"] = sig_a
            torch.save(probe_ckpt, state_from_a)

            # Now resume from state_from_a using DIFFERENT directory path pkg_b (same build_id)!
            out_b = tmp_p / "out_b"
            args_b = tv7.parser().parse_args(
                [
                    "--device", "cpu",
                    "--v9-dataset", str(pkg_b),
                    "--source-ratios", "1,0,0,0",
                    "--resume-from", str(state_from_a),
                    "--output", str(out_b),
                ]
            )
            with (
                patch.object(tv7, "check_inputs", return_value=(None, None, None, {"fixture": "g"})),
                patch.object(tv7, "datasets", return_value=(_NoCharDS(), _NoCharDS())),
                patch.object(tv7, "generator", side_effect=StopIteration) as gen_b,
                self.assertRaises(StopIteration),
            ):
                tv7.fit(args_b, 0, 1, torch.device("cpu"))
            # Reached generator() -> signature validation SUCCEEDED across different paths!
            gen_b.assert_called_once()
            self.assertTrue(out_b.is_dir())

    def test_check_v9_data_check8_fail_closed_when_forward_requested_without_timm(self):
        from tools import check_v9_data as chk

        dummy_teacher = {"passed": True, "violations": [], "details": {}}
        with (
            patch.object(chk, "_run_frozen_teacher_zero_grad_check", return_value=dummy_teacher),
            patch.object(chk.importlib.util, "find_spec", return_value=None),
        ):
            res_req = chk.check_8_forward_and_teacher(
                None,
                Path("."),
                {},
                check_forward_model=True,
                ckpt_path=Path("fake.pth"),
                teacher_dir=Path("."),
                device=torch.device("cpu"),
            )
            self.assertEqual(res_req["status"], "FAIL_MISSING_TIMM")
            self.assertFalse(res_req["passed"])
            self.assertFalse(res_req["mandatory_local_ok"])
            self.assertTrue(res_req["violations"])

            res_no_req = chk.check_8_forward_and_teacher(
                None,
                Path("."),
                {},
                check_forward_model=False,
                ckpt_path=None,
                teacher_dir=Path("."),
                device=torch.device("cpu"),
            )
            self.assertEqual(res_no_req["status"], "deferred_to_gpu_env_missing_timm")
            self.assertIsNone(res_no_req["passed"])
            self.assertTrue(res_no_req["mandatory_local_ok"])
            self.assertEqual(res_no_req["violations"], [])


if __name__ == "__main__":
    unittest.main()
