"""CPU regression test suite for Fontify v9 Quality v3 (U1, D65/D50, V1-V3, L1, Stage-2 task switch, v3 metrics)."""

from __future__ import annotations

from collections import Counter
import copy
import json
import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.dual_dataset import DualDataset
from data.v7_dataset import BF_MASK_REGIONS, V7TrainDataset
from data.v7_sampler import Draw, epoch_draw_count
from data.v9_dataset import V9Dataset
from data.v9_sampler import V9Draw, V9MultiSourceSampler
import train_runb_v7 as tv7
from util.dual_targets import pool_weights
from util.masking_generator import MaskingGenerator
from util.pen_loss import STYLE_GEOMS, pixel_domain, vgg_style_per_sample
from util.runb_data import NO_LEAK_ROOT
from util.v7_loss import configure_v7, mixed_objective, per_sample_losses
from util.v7_preview import card
from util.v9_morphology import (
    enrich_v3_quality_row,
    evaluate_v3_screening,
    per_glyph_morphology,
    summarize_morphology,
    summarize_v3_quality,
)


def _no_leak_root() -> Path:
    return ROOT / NO_LEAK_ROOT


def _v9_pkg_root() -> Path:
    return ROOT / "fontdata_v9/v9_0"


def _r1_wave_root() -> Path:
    return ROOT / "codex_help/泛化实验/Wave4_B2c_R1_ep30"


class _ShapeRecordingVGG(nn.Module):
    """Differentiable mock VGG recording input spatial shapes and computing per-sample Gram-like L1."""

    def __init__(self):
        super().__init__()
        self.weights = [0.25, 0.25, 0.25, 0.25]
        self.seen_shapes: list[tuple[int, ...]] = []

    def vgg(self, x):
        return [x, nn.functional.avg_pool2d(x, 2), nn.functional.avg_pool2d(x, 4), nn.functional.avg_pool2d(x, 8)]

    def forward(self, pred, target, per_sample=False):
        self.seen_shapes.append(tuple(pred.shape))
        # Normalized Gram matrix L1 mirroring VGGPerceptualLoss.forward(per_sample=True).
        bs, ch, h, w = pred.shape
        fp = pred.view(bs, ch, h * w)
        ft = target.view(bs, ch, h * w)
        gp = fp.bmm(fp.transpose(1, 2)) / (ch * h * w)
        gt = ft.bmm(ft.transpose(1, 2)) / (ch * h * w)
        val = (gp - gt).abs().mean(dim=(1, 2))
        return val if per_sample else val.mean()


class _MiniLossModel(nn.Module):
    def __init__(self, patch_size=16, vgg=None):
        super().__init__()
        self.patch_size = patch_size
        self.discriminator = nn.Identity()
        self.vgg_loss = vgg if vgg is not None else _ShapeRecordingVGG()

    def get_dynamic_loss_weights(self, epoch):
        return 0.0, 0.50


class TestR1DefaultBackwardParity(unittest.TestCase):
    def test_r1_30_epoch_dry_run_matches_saved_exposure_log_exactly(self):
        data_root = _no_leak_root()
        pkg = _v9_pkg_root()
        prov = _r1_wave_root() / "train_provenance"
        exp_log_path = prov / "R1_s0_v9_exposure_log.jsonl"
        hparams_path = prov / "R1_s0_hparams.json"
        if not (data_root.exists() and pkg.exists() and exp_log_path.is_file()):
            self.skipTest("no_leak_116 / v9_0 / R1 provenance not present")

        r1_hp = json.loads(hparams_path.read_text(encoding="utf-8"))
        saved_logs = [
            json.loads(line) for line in exp_log_path.read_text(encoding="utf-8").splitlines() if line.strip()
        ]
        self.assertEqual(len(saved_logs), 30)

        cp_rows = json.loads((data_root / "train_json_dual_complete/train_dual.json").read_text(encoding="utf-8"))
        cp_weights = pool_weights(cp_rows)
        font_rows = [
            json.loads(line)
            for line in (pkg / "records/font.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

        sampler = V9MultiSourceSampler(
            cp_rows,
            cp_weights,
            font_records=font_rows,
            seed=int(r1_hp["seed"]),
            mode_cycle=tv7.MODE_CYCLES[r1_hp["mode_cycle_name"]],
            microbatch_size=int(r1_hp["batch_size"]),
            update_size=int(r1_hp["effective_batch"]),
            author_balance_power=float(r1_hp.get("author_balance_power", 0.0)),
            allow_jt_only_full=bool(r1_hp["allow_jt_only_full"]),
            pair_mode=str(r1_hp["pair_mode"]),
            b2_group_fraction=float(r1_hp["b2_group_fraction"]),
            source_ratios=r1_hp["source_ratios"],
            no_self_pair=bool(r1_hp["no_self_pair"]),
        )

        cum_updates = 0
        cum_by_src_task = Counter()
        cum_n_groups = 0
        cum_reunited = 0
        for ep in range(30):
            sz = epoch_draw_count(ep, int(r1_hp["epoch_target_draws"]), int(r1_hp["effective_batch"]))
            sampler.begin(ep, sz)
            sampler.advance(sz)
            st = sampler.statistics()
            ref = saved_logs[ep]
            self.assertEqual(st["epoch"], ref["epoch"])
            self.assertEqual(st["stage"], ref["stage"])
            self.assertEqual(st["total_draws"], ref["train_samples"])
            self.assertEqual(sz // int(r1_hp["effective_batch"]), ref["optimizer_updates"])
            self.assertEqual(st["modes"], ref["modes"])
            self.assertEqual(st["by_source"], ref["by_source"])
            self.assertEqual(st["by_source_task"], ref["by_source_task"])
            self.assertEqual(
                {k: v["uses"] for k, v in st["by_author"].items()},
                ref["by_author_uses"],
            )
            self.assertEqual(st["by_character_summary"], ref["by_character_summary"])
            self.assertEqual(st["b2_group_stats"], ref["b2_group_stats"])
            self.assertEqual(st["win_bf_active_summary"], ref["win_bf_active_summary"])
            cum_updates += sz // int(r1_hp["effective_batch"])
            cum_by_src_task.update(st["by_source_task"])
            cum_n_groups += st["b2_group_stats"]["n_groups"]
            cum_reunited += st["b2_group_stats"]["reunited_groups"]

        self.assertEqual(cum_updates, 488)
        self.assertEqual(
            [cum_by_src_task[k] for k in ("cp:BF", "cp:JT", "cp:FULL", "font:FULL", "font:PATCH")],
            [9370, 4684, 9370, 3904, 3904],
        )
        self.assertEqual((cum_n_groups, cum_reunited), (1171, 1171))


class TestU1AndDynamicBFMasking(unittest.TestCase):
    def setUp(self):
        self.data_root = _no_leak_root()
        if not self.data_root.exists():
            self.skipTest("no_leak_116 dataset not present")
        self.train_file = self.data_root / "train_json_dual_complete/train_dual.json"
        self.cache_dir = self.data_root / "dual_targets_complete"
        self.mask_gen = MaskingGenerator((56, 28), 784, max_num_patches=392)

    def _make_ds(self, **kw):
        return V7TrainDataset(
            self.data_root,
            [self.train_file],
            self.cache_dir,
            self.mask_gen,
            augment_bf=True,
            no_self_pair=True,
            allow_jt_only_full=True,
            verify_sources=False,
            **kw,
        )

    def test_u1_preserves_rng_and_lower_row_bit_exact_and_unmasks_top(self):
        ds_r1 = self._make_ds(bf_unmasked_top=False)
        ds_u1 = self._make_ds(bf_unmasked_top=True)

        bf_indices = [i for i, r in enumerate(ds_r1.pairs) if r["has_bf"]][:12]
        for k, idx in enumerate(bf_indices):
            d = Draw(idx, "BF", 1000 + k * 17)
            s_r1 = ds_r1[d]
            s_u1 = ds_u1[d]

            # Upper mask strictly False in U1, non-empty in R1.
            self.assertFalse(bool(s_u1["mask"][:28].any()))
            self.assertTrue(bool(s_r1["mask"][:28].any()))
            # Lower mask, image, target, reference_id, affine, lower BF IDs MUST match R1 bit-for-bit!
            self.assertTrue(torch.equal(s_u1["mask"][28:], s_r1["mask"][28:]))
            torch.testing.assert_close(s_u1["image"], s_r1["image"], rtol=0.0, atol=0.0)
            torch.testing.assert_close(s_u1["target"], s_r1["target"], rtol=0.0, atol=0.0)
            self.assertEqual(s_u1["reference_id"], s_r1["reference_id"])
            torch.testing.assert_close(s_u1["bf_affine_params"], s_r1["bf_affine_params"], rtol=0.0, atol=0.0)
            self.assertTrue(torch.equal(s_u1["bf_selected_ids"][1], s_r1["bf_selected_ids"][1]))
            self.assertEqual(int(s_u1["bf_selected_lengths"][1]), int(s_r1["bf_selected_lengths"][1]))
            # U1 preserves top_sampled_ids == R1's upper IDs while setting effective top IDs empty.
            self.assertEqual(int(s_u1["bf_top_sampled_length"]), int(s_r1["bf_selected_lengths"][0]))
            self.assertTrue(torch.equal(s_u1["bf_top_sampled_ids"], s_r1["bf_selected_ids"][0]))
            self.assertEqual(int(s_u1["bf_top_effective_length"]), 0)
            self.assertEqual(int(s_u1["bf_selected_lengths"][0]), 0)
            self.assertTrue(bool((s_u1["bf_selected_ids"][0] == -1).all()))
            # Real hidden_ink_ratio computed (not -1.0) and matches R1 identically.
            self.assertGreaterEqual(s_u1["hidden_ink_ratio"], 0.0)
            self.assertAlmostEqual(s_u1["hidden_ink_ratio"], s_r1["hidden_ink_ratio"], places=9)

        # JT and FULL modes MUST remain 100% identical between R1 and U1!
        jt_idx = next(i for i, r in enumerate(ds_r1.pairs) if r["has_jt"])
        for mode in ("JT", "FULL"):
            d = Draw(jt_idx, mode, 777)
            a, b = ds_r1[d], ds_u1[d]
            self.assertTrue(torch.equal(a["mask"], b["mask"]))
            torch.testing.assert_close(a["image"], b["image"], rtol=0.0, atol=0.0)
            torch.testing.assert_close(a["target"], b["target"], rtol=0.0, atol=0.0)
            self.assertGreaterEqual(a["hidden_ink_ratio"], 0.0)
            self.assertLessEqual(a["hidden_ink_ratio"], 1.0)

    def test_bf_loss_lower_only_keeps_upper_mask_but_zeroes_upper_grad_and_matches_u1_loss(self):
        m_u1 = _MiniLossModel(patch_size=16)
        m_lo = _MiniLossModel(patch_size=16)
        configure_v7(m_u1, None)
        configure_v7(m_lo, None)
        m_lo.bf_loss_lower_only = True
        m_u1.bf_weight_final = 0.0
        m_lo.bf_weight_final = 0.0

        torch.manual_seed(11)
        target = torch.randn(2, 3, 64, 32)
        pred_u1 = (target + 0.25 * torch.randn_like(target)).detach().requires_grad_(True)
        pred_lo = pred_u1.detach().clone().requires_grad_(True)
        valid = torch.ones_like(target)

        # Original BF mask has BOTH top and bottom masked patches; U1 has only bottom.
        mask_both = torch.zeros(2, 4, 2, dtype=torch.bool)
        mask_both[:, 0, 0] = True  # upper masked
        mask_both[:, 2, 1] = True  # lower masked
        mask_u1 = mask_both.clone()
        mask_u1[:, :2, :] = False

        batch = {
            "_image": target,
            "mode": ["BF", "BF"],
            "has_bf": torch.tensor([True, True]),
            "is_replay": torch.tensor([False, False]),
            "stroke_reference": {"k": [0, 1]},
        }
        loss_u1, _ = mixed_objective(m_u1, pred_u1, target, mask_u1, valid, epoch=10, batch=batch)
        loss_lo, _ = mixed_objective(m_lo, pred_lo, target, mask_both, valid, epoch=10, batch=batch)
        torch.testing.assert_close(loss_lo, loss_u1, rtol=1e-6, atol=1e-7)

        (g_u1,) = torch.autograd.grad(loss_u1, pred_u1)
        (g_lo,) = torch.autograd.grad(loss_lo, pred_lo)
        # Upper row gradient under --bf-loss-lower-only MUST be strictly 0.0!
        self.assertEqual(float(g_lo[:, :, :32, :].abs().max().item()), 0.0)
        self.assertGreater(float(g_lo[:, :, 32:, :].abs().max().item()), 0.0)
        torch.testing.assert_close(g_lo, g_u1, rtol=1e-6, atol=1e-7)

    def test_d65_upper_row_parity_no_truncation_real_hidden_ink_and_3seed_precheck(self):
        ds_r1 = self._make_ds(bf_mask_policy="fixed")
        ds_d65 = self._make_ds(bf_mask_policy="dynamic_ink", bf_target_ink_ratio=0.65)
        self.assertEqual(ds_d65.bf_id_capacity, 48)
        self.assertEqual(ds_r1.bf_id_capacity, 48)

        # Pick complex BF records (>=30 layers) and simple BF records (<=11 layers).
        audit_recs = ds_d65._cache_metadata["bf_coordinate_audit"]["records"]
        bf_indices = [i for i, r in enumerate(ds_d65.pairs) if r["has_bf"]]
        complex_idx = [
            i for i in bf_indices if len(audit_recs[ds_d65.pairs[i]["target_path"]]["annotation_ids"]) >= 30
        ][:10]
        simple_idx = [
            i for i in bf_indices if len(audit_recs[ds_d65.pairs[i]["target_path"]]["annotation_ids"]) <= 11
        ][:10]
        self.assertTrue(complex_idx and simple_idx)

        saw_gt11 = False
        for k, idx in enumerate(complex_idx + simple_idx):
            d = Draw(idx, "BF", 2026 + k * 31)
            s_r1 = ds_r1[d]
            s_65 = ds_d65[d]

            # Upper row, image, target, ref_id, affine MUST match R1 bit-for-bit!
            self.assertTrue(torch.equal(s_65["mask"][:28], s_r1["mask"][:28]))
            self.assertTrue(torch.equal(s_65["bf_selected_ids"][0], s_r1["bf_selected_ids"][0]))
            self.assertEqual(int(s_65["bf_selected_lengths"][0]), int(s_r1["bf_selected_lengths"][0]))
            torch.testing.assert_close(s_65["image"], s_r1["image"], rtol=0.0, atol=0.0)
            torch.testing.assert_close(s_65["target"], s_r1["target"], rtol=0.0, atol=0.0)
            self.assertEqual(s_65["reference_id"], s_r1["reference_id"])

            # Shape & non-truncation check.
            self.assertEqual(tuple(s_65["bf_selected_ids"].shape), (2, 48))
            bot_len = int(s_65["bf_selected_lengths"][1].item())
            bot_ids = s_65["bf_selected_ids"][1, :bot_len].tolist()
            self.assertEqual(len(bot_ids), len(set(bot_ids)))
            self.assertTrue(all(x >= 0 for x in bot_ids))
            self.assertTrue(bool((s_65["bf_selected_ids"][1, bot_len:] == -1).all()))
            if bot_len > BF_MASK_REGIONS:
                saw_gt11 = True
            # Real hidden_ink_ratio in (0, 1), never -1.0!
            self.assertGreater(s_65["hidden_ink_ratio"], 0.0)
            self.assertLess(s_65["hidden_ink_ratio"], 1.0)
            self.assertGreaterEqual(s_r1["hidden_ink_ratio"], 0.0)

        self.assertTrue(saw_gt11, "Expected complex glyphs in D65 to select >11 BF stages without truncation")

        # Verify V9Dataset preserves real hidden_ink_ratio (not -1) and matches bf_id_capacity across sources.
        v9_ds = V9Dataset.from_cp_only(ds_d65)
        self.assertEqual(v9_ds.bf_id_capacity, 48)
        v9_item = v9_ds[V9Draw("cp", complex_idx[0], "BF", 2026, 4, 0, task="BF", mask_kind="bf_stage")]
        self.assertGreater(v9_item["hidden_ink_ratio"], 0.0)
        self.assertLess(v9_item["hidden_ink_ratio"], 1.0)
        self.assertEqual(tuple(v9_item["bf_selected_ids"].shape), (2, 48))

        # Verify v7_preview.card works cleanly on dynamic >11 BF samples.
        gt_item = ds_d65[Draw(complex_idx[0], "BF", 2026)]
        batch = {k: ([v] if isinstance(v, (str, bool, int, float)) else v.unsqueeze(0) if torch.is_tensor(v) else [v]) for k, v in gt_item.items()}
        frame = card(batch, 0, batch["target"].clone(), None, 16, caption="D65 ")
        self.assertEqual(frame.ndim, 3)

        # Verify 3-seed precheck artifact meets §4.2 >=95% within ±10pp and 0 empty hidden/visible ink!
        precheck_path = ROOT / "codex_help/泛化实验/生成质量_v3/d65_precheck.json"
        if precheck_path.is_file():
            rep = json.loads(precheck_path.read_text(encoding="utf-8"))
            self.assertEqual(rep["seeds"], [0, 1, 2])
            self.assertEqual(rep["bf_records"], 846)
            self.assertTrue(rep["acceptance_checks"]["d65_eq_within_10pp_ge_95pct"])
            self.assertTrue(rep["acceptance_checks"]["d65_dw_within_10pp_ge_95pct"])
            self.assertTrue(rep["acceptance_checks"]["d65_eq_zero_empty_hidden_and_visible"])
            self.assertTrue(rep["acceptance_checks"]["d65_dw_zero_empty_hidden_and_visible"])

        # Verify UD composition (U1 + D65) keeps upper all-False and matches D65 lower mask bit-for-bit!
        ds_ud = self._make_ds(bf_unmasked_top=True, bf_mask_policy="dynamic_ink", bf_target_ink_ratio=0.65)
        d_ud = Draw(complex_idx[0], "BF", 2026)
        s_65 = ds_d65[d_ud]
        s_ud = ds_ud[d_ud]
        self.assertFalse(bool(s_ud["mask"][:28].any()))
        self.assertTrue(torch.equal(s_ud["mask"][28:], s_65["mask"][28:]))
        self.assertTrue(torch.equal(s_ud["bf_selected_ids"][1], s_65["bf_selected_ids"][1]))
        self.assertEqual(int(s_ud["bf_selected_lengths"][0]), 0)
        self.assertEqual(int(s_ud["bf_top_sampled_length"]), int(s_65["bf_selected_lengths"][0]))

        # Verify DualDataset itself supports bf_unmasked_top=True with lower-row parity.
        dual_r1 = DualDataset(
            self.data_root, [self.train_file], self.cache_dir, self.mask_gen,
            is_train=True, verify_sources=False, bf_unmasked_top=False,
        )
        dual_u1 = DualDataset(
            self.data_root, [self.train_file], self.cache_dir, self.mask_gen,
            is_train=True, verify_sources=False, bf_unmasked_top=True,
        )
        p_r1 = dual_r1.get_pair(complex_idx[0], augmentation_seed=55)
        p_u1 = dual_u1.get_pair(complex_idx[0], augmentation_seed=55)
        self.assertFalse(bool(p_u1["mask"][:28].any()))
        self.assertTrue(torch.equal(p_u1["mask"][28:], p_r1["mask"][28:]))
        torch.testing.assert_close(p_u1["image"], p_r1["image"], rtol=0.0, atol=0.0)

    def test_dynamic_bf_deterministic_retry_and_fallback_when_layer_covers_all_ink(self):
        # Construct minimal synthetic dataset object to test deterministic reshuffle retry when layer 0 covers 100%.
        ds = object.__new__(V7TrainDataset)
        ds.image_size = 448
        ds.patch_size = 16
        ds.mask_coverage_threshold = 0.1
        ds.bf_target_ink_ratio = 0.65

        # Ink occupies patches (5,5) and (5,6). Layer 0 covers BOTH (100% ink), layer 1 covers only (5,5) (50%).
        ink = np.zeros((448, 448), dtype=bool)
        ink[80:96, 80:96] = True
        ink[80:96, 96:112] = True
        layers = np.zeros((2, 448, 448), dtype=np.uint8)
        layers[0, 80:96, 80:112] = 1  # covers 100% ink
        layers[1, 80:96, 80:96] = 1   # covers 50% ink
        ds._load_bf_layers = lambda pair, with_ids=False: (layers, [101, 202]) if with_ids else layers

        # Sweep seeds so we exercise both attempt-0 direct hit and reshuffle_valid retry.
        reasons = set()
        for seed in range(20):
            reg, ids, retries, reason = ds._select_dynamic_bf_lower({}, ink, None, seed)
            self.assertEqual(ids, [202])
            reasons.add(reason)
        self.assertIn("none", reasons)
        self.assertIn("reshuffle_valid", reasons)


class TestStyleGeometriesAndL1Diagnostics(unittest.TestCase):
    def test_all_five_style_geoms_shapes_forward_backward_and_zero_unmasked_grad(self):
        expected_shapes = {
            "canvas_224": [(2, 3, 224, 224)],
            "canvas_448x224": [(2, 3, 448, 224)],
            "split_224": [(2, 3, 224, 224), (2, 3, 224, 224)],
            "lower_224": [(2, 3, 224, 224)],
            "lower_448": [(2, 3, 448, 448)],
        }

        torch.manual_seed(42)
        target = torch.randn(2, 3, 896, 448)
        base_pred = target + 0.2 * torch.randn_like(target)
        # Mask: sample 0 has BOTH top and bottom patches masked (BF); sample 1 has ONLY bottom masked (FULL/U1).
        mask = torch.zeros(2, 56, 28, dtype=torch.bool)
        mask[0, 4:10, 4:10] = True
        mask[0, 32:40, 8:16] = True
        mask[1, 28:, :] = True
        valid = torch.ones_like(target)
        area = pixel_domain(mask, target, 16)

        batch = {
            "_image": target,
            "mode": ["BF", "FULL"],
            "has_bf": torch.tensor([True, False]),
            "is_replay": torch.tensor([False, False]),
            "stroke_reference": {"k": [0, 1]},
        }

        split_vals = None
        lower224_vals = None
        for geom in STYLE_GEOMS:
            vgg = _ShapeRecordingVGG()
            m = _MiniLossModel(patch_size=16, vgg=vgg)
            configure_v7(m, None)
            m.style_geom = geom
            m.style_weight = 14.73
            m.edge_weight_final = 0.0
            m.get_dynamic_loss_weights = lambda ep: (0.0, 0.0)
            m.bf_weight_final = 0.0

            pred = base_pred.detach().clone().requires_grad_(True)
            rgb_ps, style_ps, *_ = per_sample_losses(m, pred, target, mask, valid, batch)
            self.assertEqual(vgg.seen_shapes, expected_shapes[geom], f"geom={geom}")
            self.assertTrue(torch.isfinite(style_ps).all())
            self.assertGreater(float(style_ps.sum().item()), 0.0)

            (g_style,) = torch.autograd.grad(style_ps.sum(), pred)
            self.assertTrue(torch.isfinite(g_style).all())
            # Unmasked pixels MUST have STRICTLY ZERO gradient under EVERY style geometry!
            self.assertEqual(float(g_style[~area.expand_as(g_style)].abs().max().item()), 0.0)
            # Sample 1 upper half is unmasked -> strictly zero grad; lower half -> non-zero grad!
            self.assertEqual(float(g_style[1, :, :448, :].abs().max().item()), 0.0)
            self.assertGreater(float(g_style[1, :, 448:, :].abs().max().item()), 0.0)
            # lower_224 and lower_448 never touch upper row even for BF sample 0!
            if geom in ("lower_224", "lower_448"):
                self.assertEqual(float(g_style[0, :, :448, :].abs().max().item()), 0.0)
            if geom == "split_224":
                split_vals = style_ps.detach().clone()
            if geom == "lower_224":
                lower224_vals = style_ps.detach().clone()

        # For sample 1 (unmasked upper row), split_224 MUST equal exact 0.5 * lower_224!
        torch.testing.assert_close(split_vals[1], 0.5 * lower224_vals[1], rtol=1e-6, atol=1e-7)

    def test_real_vgg19_all_style_geoms_and_validate_uses_style_geom(self):
        vgg_weight = ROOT / "vgg19/vgg19-dcbb9e9d.pth"
        if not vgg_weight.is_file():
            self.skipTest("vgg19 weights not present")
        from util.vgg_perceptual_loss import VGGPerceptualLoss

        vgg = VGGPerceptualLoss().to("cpu").eval()
        m = _MiniLossModel(patch_size=16, vgg=vgg)
        configure_v7(m, None)

        torch.manual_seed(7)
        target = torch.randn(1, 3, 256, 128)
        pred = (target + 0.1 * torch.randn_like(target)).detach().requires_grad_(True)
        # Verify canvas_224 matches raw direct interpolation bit-for-bit.
        p224 = nn.functional.interpolate(pred.float(), size=(224, 224), mode="bilinear", align_corners=False, antialias=True)
        t224 = nn.functional.interpolate(target.float(), size=(224, 224), mode="bilinear", align_corners=False, antialias=True)
        ref = vgg(p224, t224, per_sample=True)
        got = vgg_style_per_sample(m, pred, target, geom="canvas_224")
        torch.testing.assert_close(got, ref, rtol=0.0, atol=0.0)

        # Verify all 5 geometries run cleanly through real VGG19 with finite loss & grad.
        for geom in STYLE_GEOMS:
            p = pred.detach().clone().requires_grad_(True)
            val = vgg_style_per_sample(m, p, target, geom=geom)
            self.assertEqual(tuple(val.shape), (1,))
            self.assertTrue(torch.isfinite(val).all())
            val.sum().backward()
            self.assertTrue(torch.isfinite(p.grad).all())

        # Verify validate() in train_runb_v7 respects model.style_geom!
        rec_vgg = _ShapeRecordingVGG()
        raw = _MiniLossModel(patch_size=16, vgg=rec_vgg)

        def _dummy_teacher(p, t, b, capture=None):
            bf = torch.ones((len(p), 1, t.shape[2] // 2, t.shape[3]), dtype=torch.bool)
            z = torch.zeros_like(bf)
            return SimpleNamespace(bf=bf, bf_extra=z, bf_missing=z, bf_matched=bf, bf_counts=torch.tensor([[1, 2]]))

        configure_v7(raw, _dummy_teacher)
        raw.style_geom = "canvas_448x224"
        raw.bf_weight_final = 0.0
        raw.predict_full = lambda im, gt, mask=None: gt + 0.1
        tgt_b = torch.zeros(2, 3, 64, 32)
        msk_b = torch.zeros(2, 4, 2, dtype=torch.bool)
        msk_b[:, 2:, :] = True
        loader = [
            {
                "image": tgt_b,
                "target": tgt_b,
                "mask": msk_b,
                "valid": torch.ones_like(tgt_b),
                "has_bf": torch.tensor([True, False]),
                "has_jt": torch.tensor([False, True]),
                "fixed_index": torch.tensor([0, 1]),
                "target_path": ["a/b/c/CaoqbBF/x.png", "a/b/c/LiugqJT/y.png"],
                "reference_path": ["a/b/c/CaoqbBF/r.png", "a/b/c/LiugqJT/r.png"],
                "stroke_reference": {"k": [0, 1]},
            }
        ]
        tv7.validate(raw, loader, torch.device("cpu"), epoch=0, world=1, render_cards=False, expected_counts=(1, 1))
        self.assertEqual(rec_vgg.seen_shapes, [(2, 3, 448, 224)])


class TestStage2ModeCycleSwitchAndFork(unittest.TestCase):
    def _synthetic_pools(self):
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
        font_rows = [
            dict(record_id=f"font:F{f}:C{c}", style_id=f"F{f}", character=f"C{c}", ref_eligible=True, target_eligible=True)
            for f in range(4)
            for c in range(5)
        ]
        return cp_rows, [1.0] * len(cp_rows), font_rows

    def test_stage2_mode_cycle_ep00_49_identical_and_ep49_to_51_fork_parity(self):
        cp_rows, cp_weights, font_rows = self._synthetic_pools()
        common = dict(
            font_records=font_rows,
            seed=2026,
            mode_cycle=tv7.MODE_CYCLES["full40"],
            microbatch_size=2,
            update_size=64,
            allow_jt_only_full=True,
            pair_mode="b2",
            b2_group_fraction=0.25,
            source_ratios="0.75,0.25,0.0,0.0",
        )
        s_p0 = V9MultiSourceSampler(cp_rows, cp_weights, stage2_start_epoch=-1, **common)
        s_p1 = V9MultiSourceSampler(
            cp_rows,
            cp_weights,
            stage2_start_epoch=50,
            stage2_mode_cycle=tv7.MODE_CYCLES["bf60_jt20_full20"],
            **common,
        )
        # Base identity matches so ep49 fork is validated without bypassing signature checks; full identity differs!
        self.assertEqual(s_p0.base_identity, s_p1.base_identity)
        self.assertNotEqual(s_p0.identity, s_p1.identity)

        st1_cp_modes = Counter()
        st2_cp_modes = Counter()
        st2_b2_full = 0
        st2_b2_grouped = 0
        ep49_state_p0 = None
        ep49_state_p1 = None
        cont_ep50 = None
        cont_ep51 = None

        for ep in range(60):
            sz = epoch_draw_count(ep, 1040, 64)
            s_p1.begin(ep, sz)
            if ep <= 49:
                s_p0.begin(ep, sz)
                # ep00-49 MUST be bit-for-bit identical to P0!
                self.assertEqual(s_p1.plan, s_p0.plan)
                s_p0.advance(sz)
                if ep == 49:
                    ep49_state_p0 = s_p0.state_dict()
            for w0 in range(0, sz, 64):
                win = s_p1.plan[w0 : w0 + 64]
                # Exact window weight normalization == 1.0 across Stage 1 and Stage 2!
                self.assertAlmostEqual(
                    math.fsum(d.source_weight / d.win_source_mode_count for d in win), 1.0, places=9
                )
                actual_bf = sum(
                    1 for d in win if d.source == "cp" and d.mode in ("JT", "FULL") and cp_rows[d.index]["has_bf"]
                )
                for d in win:
                    self.assertEqual(d.win_bf_active_count, actual_bf)
                    if d.source == "cp":
                        if ep < 50:
                            st1_cp_modes[d.mode] += 1
                        else:
                            st2_cp_modes[d.mode] += 1
            if ep == 50:
                cont_ep50 = list(s_p1.plan)
            if ep == 51:
                cont_ep51 = list(s_p1.plan)
            s_p1.advance(sz)
            if ep == 49:
                ep49_state_p1 = s_p1.state_dict()
            if ep >= 50:
                b2_st = s_p1.statistics()["b2_group_stats"]
                self.assertAlmostEqual(b2_st["reunion_rate"], 1.0, places=6)
                st2_b2_grouped += b2_st["grouped_draws"]
                st2_b2_full += b2_st["grouped_draws"] + b2_st["regular_full_draws"]

        # Verify Stage-1 (40/20/40) and Stage-2 (60/20/20) CP mode shares and 25% B2 cross-author quota!
        tot1 = sum(st1_cp_modes.values())
        tot2 = sum(st2_cp_modes.values())
        self.assertAlmostEqual(st1_cp_modes["BF"] / tot1, 0.40, delta=0.005)
        self.assertAlmostEqual(st1_cp_modes["FULL"] / tot1, 0.40, delta=0.005)
        self.assertAlmostEqual(st2_cp_modes["BF"] / tot2, 0.60, delta=0.005)
        self.assertAlmostEqual(st2_cp_modes["JT"] / tot2, 0.20, delta=0.005)
        self.assertAlmostEqual(st2_cp_modes["FULL"] / tot2, 0.20, delta=0.005)
        self.assertAlmostEqual(st2_b2_grouped / st2_b2_full, 0.25, delta=0.015)

        # Direct resume AND P0->P1 fork from ep49 MUST match continuous ep50 & ep51 BIT-FOR-BIT!
        for state, allow_fork in ((ep49_state_p1, False), (ep49_state_p0, True)):
            s_fork = V9MultiSourceSampler(
                cp_rows,
                cp_weights,
                stage2_start_epoch=50,
                stage2_mode_cycle=tv7.MODE_CYCLES["bf60_jt20_full20"],
                **{**common, "seed": 99999},
            )
            s_fork.load_state_dict(state, allow_stage2_fork=allow_fork)
            sz50 = epoch_draw_count(50, 1040, 64)
            s_fork.begin(50, sz50)
            self.assertEqual(s_fork.plan, cont_ep50)
            s_fork.advance(sz50)
            sz51 = epoch_draw_count(51, 1040, 64)
            s_fork.begin(51, sz51)
            self.assertEqual(s_fork.plan, cont_ep51)

    def test_cli_validation_and_trainer_l1_and_stage2_mode_cycle_logging(self):
        # Verify CLI defaults preserve legacy values and reject invalid combinations.
        d = tv7.parser().parse_args([])
        self.assertFalse(d.bf_unmasked_top)
        self.assertFalse(d.bf_loss_lower_only)
        self.assertEqual(d.bf_mask_policy, "fixed")
        self.assertAlmostEqual(d.bf_target_ink_ratio, 0.65)
        self.assertEqual(d.style_geom, "canvas_224")
        self.assertIsNone(d.stage2_mode_cycle)

        with self.assertRaises(ValueError):
            tv7.fit(
                tv7.parser().parse_args(["--device", "cpu", "--bf-unmasked-top", "--bf-loss-lower-only"]),
                0, 1, torch.device("cpu"),
            )
        with self.assertRaises(ValueError):
            tv7.fit(
                tv7.parser().parse_args(["--device", "cpu", "--stage2-mode-cycle", "bf60_jt20_full20"]),
                0, 1, torch.device("cpu"),
            )

        # Tiny end-to-end trainer run verifying L1 (--bf-missing-k 2.0), --style-geom, --stage2-mode-cycle,
        # and bf_mask_stats.jsonl + local_bf_diagnostics + signature validation!
        class _NullDash:
            def __init__(self, _d): pass
            def epoch(self, *a, **kw): pass
            def close(self): pass

        class _TinyDS(torch.utils.data.Dataset):
            def __init__(self, val=False):
                self.val = val
                self.image_size = 32
                self.patch_size = 16
                self.mask_coverage_threshold = 0.1
                self.pixel_masking = False
                self.augment_all_modes = False
                self.augment_bf = True
                self.bf_aug_scale_mult = 1.0
                self.bf_id_capacity = 48
                self.pairs = [
                    dict(
                        record_id=f"r{i}",
                        calligrapher="Caoqb" if i < (58 if val else 32) else "Liugq",
                        character=f"C{i % 8}",
                        pool_type="dual",
                        has_bf=True,
                        has_jt=True,
                    )
                    for i in range(116 if val else 64)
                ]
                self.weights = [1.0] * len(self.pairs)

            def __len__(self): return len(self.pairs)

            def __getitem__(self, key):
                if self.val:
                    i, mode, seed, wm, wb = key, "FULL", key, 0, 0
                else:
                    i, mode, seed = key[:3]
                    wm = int(key[3]) if len(key) >= 4 else 0
                    wb = int(key[4]) if len(key) >= 5 else 0
                g = torch.Generator().manual_seed(int(seed))
                tgt = torch.randn(3, 64, 32, generator=g)
                msk = torch.zeros(4, 2, dtype=torch.bool)
                if mode == "BF":
                    msk[0, 0] = True
                    msk[2, 1] = True
                else:
                    msk[2:] = True
                au = self.pairs[i]["calligrapher"]
                bf_ids = torch.full((2, 48), -1, dtype=torch.long)
                bf_lens = torch.zeros(2, dtype=torch.long)
                bf_avail = torch.tensor([15, 22], dtype=torch.long) if mode == "BF" else torch.zeros(2, dtype=torch.long)
                if mode == "BF":
                    bf_ids[0, :5] = torch.arange(5)
                    bf_ids[1, :14] = torch.arange(14)
                    bf_lens[:] = torch.tensor([5, 14])
                return dict(
                    image=tgt * 0.5,
                    target=tgt,
                    mask=msk,
                    valid=torch.ones_like(tgt),
                    mode=mode,
                    win_mode_count=wm,
                    win_bf_active_count=wb,
                    sample_key=f"r{i}",
                    calligrapher=au,
                    target_path=f"font/train/new/{au}BF/images/{i}.png",
                    reference_path=f"font/train/new/{au}BF/images/ref.png",
                    fixed_index=i,
                    has_bf=(i < 62 if self.val else True),
                    has_jt=(i >= 62 if self.val else True),
                    bf_selected_ids=bf_ids,
                    bf_selected_lengths=bf_lens,
                    bf_top_sampled_ids=bf_ids[0].clone(),
                    bf_top_sampled_length=int(bf_lens[0]),
                    bf_top_effective_ids=bf_ids[0].clone(),
                    bf_top_effective_length=int(bf_lens[0]),
                    bf_available=bf_avail,
                    bf_mask_retry_count=0,
                    bf_target_ink_ratio=0.65 if mode == "BF" else -1.0,
                    masked_patch_ratio=0.5,
                    hidden_ink_ratio=0.64 if mode == "BF" else 1.0,
                    mask_fallback="none",
                    stroke_reference={"k": str(i)},
                )

        class _TinyModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.patch_size = 16
                self.decoder_type = "progressive"
                self.blocks = nn.ModuleList()
                self.conv = nn.Conv2d(3, 3, 1)
                self.vgg_loss = _ShapeRecordingVGG()
                self.discriminator = nn.Identity()

            def no_weight_decay(self): return set()
            def get_dynamic_loss_weights(self, ep): return 0.0, 0.5
            def forward_encoder(self, im, gt, mask): return self.conv(im)
            def forward_decoder(self, x): return x
            def predict_full(self, im, gt, mask=None): return self.conv(im)
            def forward(self, im, gt, mask, valid, epoch=0, no_gan=True, v7_batch=None):
                from util.v7_loss import single_forward
                return single_forward(self, im, gt, mask, valid, epoch, v7_batch)

        def make_m(args, state=None):
            m = _TinyModel()
            def teacher(p, t, b, capture=None):
                bf = torch.ones((len(p), 1, 32, 32), dtype=torch.bool)
                ex = torch.zeros_like(bf); ex[:, :, :8, :8] = True
                ms = torch.zeros_like(bf); ms[:, :, 8:20, 8:20] = True
                return SimpleNamespace(
                    bf=bf, bf_extra=ex, bf_missing=ms, bf_matched=bf,
                    bf_counts=torch.tensor([[3, 5]], dtype=torch.long),
                )
            m = configure_v7(m, teacher)
            m.bf_warmup_epochs = m.bf_warmup_duration = 0
            m.bf_min_support_pixels = 1
            m.bf_missing_defect_weight = float(args.bf_missing_k)
            m.style_geom = str(args.style_geom)
            if state is not None:
                m.load_state_dict(state, strict=True)
            return m

        with tempfile.TemporaryDirectory() as tmp:
            p_out = Path(tmp) / "l1_parent"
            c_out = Path(tmp) / "p1_fork"
            args_p = tv7.parser().parse_args([
                "--device", "cpu", "--data-profile", "no_leak_116",
                "--mode-cycle", "full40", "--bf-missing-k", "2.0",
                "--style-geom", "canvas_448x224",
                "--epochs", "3", "--batch-size", "8", "--effective-batch", "32",
                "--workers", "0", "--train-preview-count", "0", "--no-val-cards",
                "--pair-mode", "b2", "--b2-group-fraction", "0.25", "--allow-jt-only-full",
                "--save-state-epochs", "0", "--stop-after-epoch", "0",
                "--output", str(p_out),
            ])
            with (
                patch.object(tv7, "check_inputs", return_value=(None, None, None, {"fixture": "q3"})),
                patch.object(tv7, "datasets", side_effect=lambda *a: (_TinyDS(False), _TinyDS(True))),
                patch.object(tv7, "generator", side_effect=make_m),
                patch.object(tv7, "Dashboard", _NullDash),
            ):
                tv7.fit(args_p, 0, 1, torch.device("cpu"))

            hp = json.loads((p_out / "hparams.json").read_text(encoding="utf-8"))
            self.assertAlmostEqual(hp["bf_missing_defect_weight"], 2.0)
            self.assertEqual(hp["style_geom"], "canvas_448x224")
            bf_log = [json.loads(l) for l in (p_out / "bf_mask_stats.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(bf_log), 1)
            self.assertGreater(bf_log[0]["local_bf_diagnostics"]["overall"]["missing_domain_px_total"], 0)
            self.assertGreater(bf_log[0]["local_bf_diagnostics"]["overall"]["extra_domain_px_total"], 0)
            self.assertIn("Caoqb", bf_log[0]["local_bf_diagnostics"]["by_author"])
            self.assertIn("21-35", bf_log[0]["bf_mask_stats"]["by_stage_bucket"])

            # Fork into stage2 with --stage2-mode-cycle bf60_jt20_full20!
            args_c = tv7.parser().parse_args([
                "--device", "cpu", "--data-profile", "no_leak_116",
                "--mode-cycle", "full40", "--bf-missing-k", "2.0",
                "--style-geom", "canvas_448x224",
                "--stage2-start-epoch", "1", "--stage2-mode-cycle", "bf60_jt20_full20",
                "--epochs", "3", "--batch-size", "8", "--effective-batch", "32",
                "--workers", "0", "--train-preview-count", "0", "--no-val-cards",
                "--pair-mode", "b2", "--b2-group-fraction", "0.25", "--allow-jt-only-full",
                "--resume-from", str(p_out / "checkpoint-state-epoch-000.pth"),
                "--stop-after-epoch", "1", "--output", str(c_out),
            ])
            with (
                patch.object(tv7, "check_inputs", return_value=(None, None, None, {"fixture": "q3"})),
                patch.object(tv7, "datasets", side_effect=lambda *a: (_TinyDS(False), _TinyDS(True))),
                patch.object(tv7, "generator", side_effect=make_m),
                patch.object(tv7, "Dashboard", _NullDash),
            ):
                tv7.fit(args_c, 0, 1, torch.device("cpu"))
            ep1 = json.loads((c_out / "epochs/epoch-001.json").read_text(encoding="utf-8"))
            self.assertEqual(ep1["stage"], 2)
            # Base signature mismatch (e.g. changing style_geom) MUST be rejected!
            args_bad = tv7.parser().parse_args([
                "--device", "cpu", "--data-profile", "no_leak_116",
                "--mode-cycle", "full40", "--bf-missing-k", "2.0",
                "--style-geom", "lower_224",
                "--stage2-start-epoch", "1", "--stage2-mode-cycle", "bf60_jt20_full20",
                "--epochs", "3", "--batch-size", "8", "--effective-batch", "32",
                "--workers", "0", "--train-preview-count", "0", "--no-val-cards",
                "--pair-mode", "b2", "--b2-group-fraction", "0.25", "--allow-jt-only-full",
                "--resume-from", str(p_out / "checkpoint-state-epoch-000.pth"),
                "--output", str(Path(tmp) / "bad_sig"),
            ])
            with (
                patch.object(tv7, "check_inputs", return_value=(None, None, None, {"fixture": "q3"})),
                patch.object(tv7, "datasets", side_effect=lambda *a: (_TinyDS(False), _TinyDS(True))),
                self.assertRaises(ValueError),
            ):
                tv7.fit(args_bad, 0, 1, torch.device("cpu"))

            # Retroactive stage2 fork (checkpoint already at ep1 -> next_epoch=2 > stage2_start=1) MUST be rejected!
            args_retro = tv7.parser().parse_args([
                "--device", "cpu", "--data-profile", "no_leak_116",
                "--mode-cycle", "full40", "--bf-missing-k", "2.0",
                "--style-geom", "canvas_448x224",
                "--stage2-start-epoch", "1", "--stage2-mode-cycle", "bf50_jt20_full30",
                "--epochs", "3", "--batch-size", "8", "--effective-batch", "32",
                "--workers", "0", "--train-preview-count", "0", "--no-val-cards",
                "--pair-mode", "b2", "--b2-group-fraction", "0.25", "--allow-jt-only-full",
                "--resume-from", str(c_out / "checkpoint-state-epoch-001.pth"),
                "--output", str(Path(tmp) / "bad_retro"),
            ])
            with (
                patch.object(tv7, "check_inputs", return_value=(None, None, None, {"fixture": "q3"})),
                patch.object(tv7, "datasets", side_effect=lambda *a: (_TinyDS(False), _TinyDS(True))),
                self.assertRaises(ValueError),
            ):
                tv7.fit(args_retro, 0, 1, torch.device("cpu"))


class TestV3QualityMetricsAndScreening(unittest.TestCase):
    def test_r1_ep29_recomputation_aligns_appendix_numbers_exactly(self):
        morph_path = _r1_wave_root() / "diag_d1_d3_morph/R1_ep29_morph_per_sample.json"
        if not morph_path.is_file():
            self.skipTest("R1_ep29_morph_per_sample.json not present")
        rows = json.loads(morph_path.read_text(encoding="utf-8"))["val"]
        self.assertEqual(len(rows), 116)

        q = summarize_v3_quality(rows, author_key="author")
        all116 = q["all_116"]
        m9 = q["macro_9"]

        # Exact alignment with v3 appendix expectations!
        self.assertEqual(all116["short_count"], 105)
        self.assertEqual(all116["wide_count"], 104)
        self.assertEqual(all116["short_and_wide_count"], 95)
        self.assertAlmostEqual(round(all116["gen_thin_pct"], 4), 0.4251, places=4)
        self.assertAlmostEqual(round(all116["gt_thin_pct"], 4), 2.9314, places=4)
        self.assertEqual(m9["n_authors"], 9)

        # Manual cross-check of the three primary errors on all-116.
        exp_err_skel = float(np.mean([abs(r["skel_len_ratio"] - 1.0) for r in rows]))
        exp_err_diam = float(np.mean([abs(r["diam_median_ratio"] - 1.0) for r in rows]))
        exp_err_thin = float(
            np.mean([abs(r["gen_diam_bin_fracs"]["w0_8"] - r["gt_diam_bin_fracs"]["w0_8"]) for r in rows])
        )
        self.assertAlmostEqual(all116["err_skel_len"], exp_err_skel, places=9)
        self.assertAlmostEqual(all116["err_diam_med"], exp_err_diam, places=9)
        self.assertAlmostEqual(all116["err_thin_frac"], exp_err_thin, places=9)

        # Check gt_thin_pos_recall_2px matches fine_stroke_lt8_recall and valid denominators are exact.
        valid_thin = [r["fine_stroke_lt8_recall"] for r in rows if r.get("fine_stroke_lt8_recall") is not None]
        self.assertEqual(all116["n_valid_gt_thin"], len(valid_thin))
        self.assertEqual(all116["n_no_gt_thin"], 116 - len(valid_thin))
        self.assertAlmostEqual(all116["gt_thin_pos_recall_2px"], float(np.mean(valid_thin)), places=9)

        # summarize_morphology includes quality_v3 while remaining JSON-strict (no NaN/Inf).
        msum = summarize_morphology(rows, author_key="author")
        self.assertIn("quality_v3", msum)
        json.dumps(msum, allow_nan=False)

    def test_v3_screening_thresholds_pass_and_fail_cases(self):
        morph_path = _r1_wave_root() / "diag_d1_d3_morph/R1_ep29_morph_per_sample.json"
        if not morph_path.is_file():
            self.skipTest("R1_ep29_morph_per_sample.json not present")
        base_rows = [enrich_v3_quality_row(r) for r in json.loads(morph_path.read_text(encoding="utf-8"))["val"]]

        # Case 1: Identical baseline -> 0 errors improved -> quality_auto_screen fails, structure floor passes.
        s_same = evaluate_v3_screening(base_rows, base_rows)
        self.assertTrue(s_same["structure_floor"]["passed"])
        self.assertFalse(s_same["quality_auto_screen"]["passed"])
        self.assertFalse(s_same["overall_quality_candidate_pass"])

        # Case 2: Improve 2 of 3 primary errors by 10% (err_skel_len & err_diam_med), keep 3rd within +2% -> PASS!
        cand_good = copy.deepcopy(base_rows)
        for r in cand_good:
            r["skel_len_ratio"] = 1.0 + 0.90 * (r["skel_len_ratio"] - 1.0)
            r["diam_median_ratio"] = 1.0 + 0.90 * (r["diam_median_ratio"] - 1.0)
            r["err_skel_len"] = abs(r["skel_len_ratio"] - 1.0)
            r["err_diam_med"] = abs(r["diam_median_ratio"] - 1.0)
        s_good = evaluate_v3_screening(cand_good, base_rows)
        self.assertTrue(s_good["structure_floor"]["passed"])
        self.assertTrue(s_good["quality_auto_screen"]["passed"])
        self.assertEqual(s_good["quality_auto_screen"]["n_improved_5pct"], 2)
        self.assertTrue(s_good["overall_quality_candidate_pass"])
        json.dumps(s_good, allow_nan=False)

        # Case 3: Same 2 errors improved, but blank failure increases by 1 -> FAILS quality_auto_screen!
        cand_blank = copy.deepcopy(cand_good)
        cand_blank[0]["is_blank"] = True
        s_blank = evaluate_v3_screening(cand_blank, base_rows)
        self.assertFalse(s_blank["quality_auto_screen"]["blank_failures"]["passed"])
        self.assertFalse(s_blank["quality_auto_screen"]["passed"])
        self.assertFalse(s_blank["overall_quality_candidate_pass"])

        # Case 4: Same 2 errors improved, but Macro-9 iou_shift16 drops by 0.008 (> 0.005) -> FAILS structure floor!
        cand_drop = copy.deepcopy(cand_good)
        for r in cand_drop:
            r["iou_shift16"] = max(0.0, r["iou_shift16"] - 0.008)
        s_drop = evaluate_v3_screening(cand_drop, base_rows)
        self.assertFalse(s_drop["structure_floor"]["passed"])
        self.assertFalse(s_drop["overall_quality_candidate_pass"])


if __name__ == "__main__":
    unittest.main()
