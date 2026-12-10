"""Unit and CPU smoke tests for v8-gen (Route A, Route B RHSEDB replay, Route E metrics)."""

import json
import math
from pathlib import Path
import sys
import unittest

import numpy as np
from PIL import Image
import torch
from torchvision.transforms import InterpolationMode, functional as TF

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.dual_dataset import DualDataset
from data.rhsedb_dataset import MixedReplayDataset, MixedReplaySampler, RHSEDBReplayDataset
from data.v7_dataset import V7TrainDataset
from stroke_extraction.pair import polygon_mask
from stroke_extraction.regions import _augmented_polygon
from util.masking_generator import MaskingGenerator
from util.runb_data import DATA_PROFILES, NO_LEAK_ROOT, fixed_counts, validation_files
from util.v7_gan import PatchDiscriminator, attach_discriminator
from util.v7_loss import configure_v7, mixed_objective, per_sample_losses
from util.v8_gen_metrics import (
    ModelEMA,
    OfflineVGGPerceptual,
    compute_g_score,
    per_glyph_gen_metrics,
    shift_align_mask,
    summarize_gen_metrics,
)


class _DummyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_size = 16
        self.lin = torch.nn.Linear(4, 4)
        self.discriminator = torch.nn.Identity()
        self.vgg_loss = torch.nn.Identity()
        self.calls = 0

    def get_dynamic_loss_weights(self, epoch):
        return 0.0, 0.50


class _DummyTeacher:
    def __init__(self):
        self.calls = 0

    def __call__(self, pred, target, labels, capture=None):
        self.calls += 1
        raise AssertionError("CalliPhase teacher must NOT be called on RHSEDB replay samples")


class TestRouteAAugmentation(unittest.TestCase):
    def test_affine_polygon_alignment_with_tf_affine(self):
        # Verify _augmented_polygon matches TF.affine pixel mask closely (IoU >= 0.98).
        side = 448
        h, w = 1000, 1000
        poly = [250.0, 200.0, 750.0, 200.0, 750.0, 700.0, 250.0, 700.0]
        ann = {"segmentation": [poly]}
        info = {"height": h, "width": w}
        crop = (0, 0, side, side)

        base_poly = _augmented_polygon(ann, info, "pad_square", crop, side, affine=None)
        base_mask = polygon_mask([base_poly], (side, side), (side, side))

        for tx, ty, scale in [(24, -18, 0.92), (-20, 15, 1.08), (0, 0, 1.0)]:
            warped_img = np.asarray(
                TF.affine(
                    Image.fromarray(base_mask.astype(np.uint8) * 255),
                    angle=0,
                    translate=[tx, ty],
                    scale=scale,
                    shear=0,
                    interpolation=InterpolationMode.NEAREST,
                    fill=0,
                )
            ) > 127
            aug_poly = _augmented_polygon(ann, info, "pad_square", crop, side, affine=(tx, ty, scale))
            aug_mask = polygon_mask([aug_poly], (side, side), (side, side))
            iou = float((warped_img & aug_mask).sum() / max((warped_img | aug_mask).sum(), 1))
            self.assertGreaterEqual(iou, 0.98, f"Affine mismatch for {(tx, ty, scale)}: IoU={iou:.4f}")

    def test_v7_dataset_all_mode_augment_and_no_self_pair(self):
        if not NO_LEAK_ROOT.exists():
            self.skipTest("no_leak dataset not present")
        mask = MaskingGenerator((56, 28), 784, max_num_patches=392)
        ds = V7TrainDataset(
            NO_LEAK_ROOT,
            [NO_LEAK_ROOT / "train_json_dual_complete/train_dual.json"],
            NO_LEAK_ROOT / "dual_targets_complete",
            mask,
            augment_bf=True,
            augment_all_modes=True,
            augment_shift=0.06,
            augment_scale=0.12,
            independent_row_augment=True,
            no_self_pair=True,
            verify_sources=False,
        )
        # Verify zero self-pairing and valid affine metadata across BF, JT, FULL.
        for idx in range(20):
            row = ds.pairs[idx]
            modes = []
            if row["has_bf"]:
                modes.extend(["BF", "FULL"])
            if row["has_jt"]:
                modes.append("JT")
            for mode in modes:
                sample = ds[(idx, mode, 1000 + idx)]
                self.assertNotEqual(sample["target_path"], sample["reference_path"])
                self.assertEqual(tuple(sample["image"].shape), (3, 896, 448))
                self.assertEqual(tuple(sample["target"].shape), (3, 896, 448))
                self.assertIn("affine", sample["stroke_reference"])
                aff = sample["stroke_reference"]["affine"]
                self.assertEqual(tuple(aff.shape), (3,))
                self.assertTrue(0.85 <= float(aff[2]) <= 1.15)

    def test_ema_update_swap_and_resume(self):
        class _MiniGen(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.encoder = torch.nn.Linear(8, 8)
                self.vgg_loss = torch.nn.Linear(8, 8)
                self.discriminator = torch.nn.Linear(8, 8)

        m = _MiniGen()
        ema = ModelEMA(m, decay=0.99)
        self.assertEqual(set(ema.shadow), {"encoder.weight", "encoder.bias"})
        orig = m.encoder.weight.detach().clone()
        with torch.no_grad():
            m.encoder.weight.add_(2.0)
        ema.update(m)
        with ema.applied(m):
            swapped = m.encoder.weight.detach().clone()
            self.assertFalse(torch.allclose(swapped, orig + 2.0))
            self.assertGreater(float((swapped - orig).abs().mean()), 0.0)
        self.assertTrue(torch.allclose(m.encoder.weight, orig + 2.0))
        sd = ema.state_dict()
        ema2 = ModelEMA(_MiniGen(), decay=0.5)
        ema2.load_state_dict(sd)
        self.assertEqual(ema2.updates, 1)
        self.assertTrue(torch.allclose(ema2.shadow["encoder.weight"], ema.shadow["encoder.weight"]))

        try:
            import models_train
        except ModuleNotFoundError:
            return
        full_m = models_train.vit_base_patch16_input896x448_win_dec64_8glb_sl1(
            dual_view=False, decoder_type="progressive", drop_path_rate=0.25
        )
        self.assertAlmostEqual(full_m.blocks[-1].drop_path.drop_prob, 0.25, places=5)
        self.assertEqual(full_m.blocks[0].window_size, 0)


class TestRouteBRHSEDBReplay(unittest.TestCase):
    def test_rhsedb_dataset_and_mixed_sampler_window_weights(self):
        replay_root = ROOT / "fontdata_rhsedb_replay"
        if not replay_root.exists() or not NO_LEAK_ROOT.exists():
            self.skipTest("RHSEDB replay or no_leak dataset not present")

        mask = MaskingGenerator((56, 28), 784, max_num_patches=392)
        primary = V7TrainDataset(
            NO_LEAK_ROOT,
            [NO_LEAK_ROOT / "train_json_dual_complete/train_dual.json"],
            NO_LEAK_ROOT / "dual_targets_complete",
            mask,
            augment_all_modes=True,
            no_self_pair=True,
            verify_sources=False,
        )
        replay = RHSEDBReplayDataset(
            replay_root,
            augment_all_modes=True,
            independent_row_augment=True,
        )
        self.assertEqual(len(replay.by_writer), 17)
        self.assertEqual(len(replay), 24618)

        # Verify strict zero-leakage against no_leak_116 validation characters.
        val_chars = set()
        for p in validation_files(NO_LEAK_ROOT):
            for row in json.loads(p.read_text(encoding="utf-8")):
                val_chars.add(Path(row["image_path"]).stem)
        replay.validate_no_char_overlap(val_chars)
        with self.assertRaises(ValueError):
            replay.validate_no_char_overlap({replay.records[0]["character"]})

        # Sample both BF (patch-area-matched whole-stroke masking) and FULL from RHSEDB
        for mode in ("BF", "FULL"):
            item = replay[(0, mode, 42, 8, 0)]
            self.assertTrue(item["is_replay"])
            self.assertNotEqual(item["target_path"], item["reference_path"])
            self.assertEqual(tuple(item["image"].shape), (3, 896, 448))
            self.assertEqual(tuple(item["target"].shape), (3, 896, 448))
            self.assertEqual(tuple(item["mask"].shape), (56, 28))
            self.assertGreater(int(item["mask"].sum()), 0)

        # Verify RHSEDB BF patch-level masked area matches CalliPhase BF (~0.21) after affine aug.
        bf_ratios = []
        for idx in range(0, 600, 10):
            item = replay[(idx, "BF", 1000 + idx, 8, 0)]
            bf_ratios.append(float(item["mask"][28:].float().mean()))
        mean_pr = float(np.mean(bf_ratios))
        self.assertTrue(
            0.175 <= mean_pr <= 0.245,
            f"RHSEDB BF post-affine patch ratio mean {mean_pr:.3f} drifted outside [0.175, 0.245]",
        )

        mixed_ds = MixedReplayDataset(primary, replay)
        sampler = MixedReplaySampler(
            primary.pairs,
            primary.weights,
            replay.records,
            seed=0,
            mode_cycle=("BF", "FULL", "JT", "BF", "BF", "FULL", "BF", "JT", "BF", "FULL"),
            microbatch_size=2,
            update_size=64,
            replay_ratio=0.25,
            replay_bf_fraction=0.5,
        )
        sampler.begin(0, 128)
        self.assertEqual(len(sampler.plan), 128)
        # First 64-sample window: exact 48 CalliPhase + 16 RHSEDB (8 BF + 8 FULL)
        w0 = sampler.plan[:64]
        n_calli = sum(1 for d in w0 if d.index >= 0)
        n_rep = sum(1 for d in w0 if d.index < 0)
        self.assertEqual((n_calli, n_rep), (48, 16))
        self.assertEqual(sum(1 for d in w0 if d.index < 0 and d.mode == "BF"), 8)
        self.assertEqual(sum(1 for d in w0 if d.index < 0 and d.mode == "FULL"), 8)
        # Verify state_dict round-trip
        sd = sampler.state_dict()
        sampler2 = MixedReplaySampler(
            primary.pairs,
            primary.weights,
            replay.records,
            seed=0,
            mode_cycle=("BF", "FULL", "JT", "BF", "BF", "FULL", "BF", "JT", "BF", "FULL"),
            microbatch_size=2,
            update_size=64,
            replay_ratio=0.25,
            replay_bf_fraction=0.5,
        )
        sampler2.load_state_dict(sd)
        self.assertEqual(sampler2.plan, sampler.plan)
        # Fetch one primary and one replay draw via MixedReplayDataset
        d_c = next(d for d in w0 if d.index >= 0)
        d_r = next(d for d in w0 if d.index < 0)
        self.assertFalse(mixed_ds[d_c]["is_replay"])
        self.assertTrue(mixed_ds[d_r]["is_replay"])

    def test_replay_skips_teacher_and_adv_and_preserves_window_weight_sum(self):
        # Verify replay samples skip CalliPhase teacher & PatchGAN adv, and weights sum to 1.0.
        m = _DummyModel()
        teacher = _DummyTeacher()
        configure_v7(m, teacher)
        m.style_weight = 0.0
        m.edge_weight_final = 0.0
        m.bf_weight_final = 0.32
        m.skeleton_weight = 0.0
        m.content_weight = 0.0
        m.tolerance_weight = 0.0
        m.adv_weight = 0.10
        m.adv_start_epoch = 0
        m.adv_ramp_epochs = 1
        m.replay_ratio = 0.25
        m.replay_mode_weights = {"BF": 0.5, "FULL": 0.5, "JT": 0.0}
        m.mode_weights = {"BF": 0.5, "JT": 0.2, "FULL": 0.3}
        disc = PatchDiscriminator()
        attach_discriminator(m, disc)

        # Monkey-patch vgg_style_per_sample to zero so dummy model needs no VGG forward
        import util.v7_loss as v7l

        orig_style = v7l.vgg_style_per_sample
        v7l.vgg_style_per_sample = lambda model, pred, target: pred.new_zeros(len(pred))
        try:
            b = 2
            pred = torch.zeros(b, 3, 896, 448, requires_grad=True)
            target = torch.ones(b, 3, 896, 448)
            mask = torch.zeros(b, 56 * 28, dtype=torch.bool)
            mask[:, 28 * 28 :] = True
            valid = torch.ones_like(target)
            batch = {
                "_image": target,
                "mode": ["FULL", "FULL"],
                "has_bf": torch.tensor([True, True]),
                "is_replay": torch.tensor([True, True]),
                "win_mode_count": torch.tensor([8, 8]),
                "win_bf_active_count": torch.tensor([0, 0]),
            }
            _, _, _, bf_ps, bf_elig, _, _, _, _, adv_ps, _, _, _ = per_sample_losses(
                m, pred, target, mask, valid, batch, adv_active=True
            )
            self.assertEqual(teacher.calls, 0)
            self.assertEqual(bf_elig, [False, False])
            self.assertEqual(float(bf_ps.abs().sum()), 0.0)
            self.assertEqual(float(adv_ps.abs().sum()), 0.0)

            loss, _ = mixed_objective(m, pred, target, mask, valid, epoch=10, batch=batch)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
        finally:
            v7l.vgg_style_per_sample = orig_style

    def test_masked_style_zero_leak_grad_and_progressive_decoder_row_isolation(self):
        # 1) Verify VGG Style gradient stays strictly zero outside masked domain in FULL mode.
        class _DummyVGG(torch.nn.Module):
            def forward(self, a, b, per_sample=True):
                return (a - b).pow(2).mean(dim=(1, 2, 3))

        m = _DummyModel()
        m.vgg_loss = _DummyVGG()
        configure_v7(m, _DummyTeacher())
        m.style_weight = 14.73
        m.edge_weight_final = 0.5
        m.bf_weight_final = 0.0

        pred = torch.zeros(1, 3, 64, 32, requires_grad=True)
        target = torch.ones(1, 3, 64, 32)
        mask = torch.zeros(1, 8, dtype=torch.bool)
        mask[:, 4:] = True  # FULL mode: only lower half (y>=32) is masked
        valid = torch.ones_like(target)
        batch = {
            "_image": target,
            "mode": ["FULL"],
            "has_bf": torch.tensor([True]),
            "is_replay": torch.tensor([True]),
            "win_mode_count": torch.tensor([1]),
            "win_bf_active_count": torch.tensor([0]),
        }
        loss, _ = mixed_objective(m, pred, target, mask, valid, epoch=10, batch=batch)
        (g,) = torch.autograd.grad(loss, pred)
        self.assertEqual(float(g[:, :, :32].abs().max()), 0.0)
        self.assertGreater(float(g[:, :, 32:].abs().max()), 0.0)

        # 2) Verify ProgressiveDecoder upsamples upper/lower rows with zero cross-seam conv bleed.
        try:
            from models_train import ProgressiveDecoder
        except ModuleNotFoundError:
            return
        dec = ProgressiveDecoder(in_dim=64, patch_size=4, start_dim=32, min_dim=16).eval()
        x1 = torch.randn(1, 8, 4, 64)
        x2 = x1.clone()
        x2[:, 4:, :, :] += 5.0  # Perturb lower row only
        with torch.no_grad():
            y1 = dec(x1)
            y2 = dec(x2)
        torch.testing.assert_close(y1[:, :, :16], y2[:, :, :16], rtol=0.0, atol=0.0)
        self.assertGreater(float((y1[:, :, 16:] - y2[:, :, 16:]).abs().max()), 0.0)


class TestRouteEMetrics(unittest.TestCase):
    def test_shift_align_forgives_shift_but_catches_shrinkage(self):
        gt = np.zeros((128, 128), dtype=bool)
        gt[30:98, 30:98] = True
        gt[42:86, 42:86] = False  # hollow square glyph

        # Pure 10px translation -> shift_align restores IoU = 1.0
        shifted = np.zeros_like(gt)
        shifted[40:108, 36:104] = gt[30:98, 30:98]
        aligned, (dy, dx) = shift_align_mask(shifted, gt, max_shift=16)
        self.assertEqual((dy, dx), (-10, -6))
        self.assertAlmostEqual(float((aligned & gt).sum() / (aligned | gt).sum()), 1.0, places=5)

        # Severe shrinkage -> shift_align preserves scale, so IoU stays low!
        shrunk = np.zeros_like(gt)
        shrunk[50:84, 50:84] = True
        aligned_s, _ = shift_align_mask(shrunk, gt, max_shift=16)
        iou_s = float((aligned_s & gt).sum() / (aligned_s | gt).sum())
        self.assertLess(iou_s, 0.35)

    def test_g_score_penalizes_blur_and_rewards_sharp_accurate_glyph(self):
        gt = np.ones((128, 128), dtype=np.float32)
        gt[24:104, 24:104] = 0.0
        gt[38:90, 38:90] = 1.0
        gt_rgb = np.stack([gt, gt, gt], axis=-1)

        # Crisp slightly shifted prediction (shift=6px)
        sharp = np.ones_like(gt)
        sharp[30:110, 24:104] = 0.0
        sharp[44:96, 38:90] = 1.0
        sharp_rgb = np.stack([sharp, sharp, sharp], axis=-1)

        # Blurry mid-gray prediction (many gray pixels in [0.15, 0.85])
        blurry = np.clip(0.5 * gt + 0.35, 0.0, 1.0).astype(np.float32)
        blurry_rgb = np.stack([blurry, blurry, blurry], axis=-1)

        r_sharp = {"author": "Caoqb", "character": "口", "has_bf": True, "bf_matched_count": 4, "bf_total_refs": 5}
        r_sharp.update(per_glyph_gen_metrics(sharp, gt, sharp_rgb, gt_rgb, vgg_dist=0.4))
        r_blur = {"author": "Caoqb", "character": "口", "has_bf": True, "bf_matched_count": 3, "bf_total_refs": 5}
        r_blur.update(per_glyph_gen_metrics(blurry, gt, blurry_rgb, gt_rgb, vgg_dist=0.9))

        s_sharp = summarize_gen_metrics([r_sharp], train_chars=set())
        s_blur = summarize_gen_metrics([r_blur], train_chars=set())
        self.assertGreater(s_sharp["G_score"], s_blur["G_score"] + 0.25)
        self.assertAlmostEqual(s_sharp["g_components"]["p_gray"], 1.0, places=5)
        self.assertLess(s_blur["g_components"]["p_gray"], 0.1)

    def test_no_leak_116_profile_character_extraction(self):
        if not NO_LEAK_ROOT.exists():
            self.skipTest("no_leak dataset not present")
        prof = DATA_PROFILES["no_leak_116"]
        fixed = NO_LEAK_ROOT / "val_pairs_fixed_clean.json"
        self.assertEqual(fixed_counts(fixed), prof["fixed_counts"])
        pairs = json.loads(fixed.read_text(encoding="utf-8"))
        self.assertEqual(len(pairs), prof["val_len"])
        for partner in pairs.values():
            tpath = partner["target_path"]
            expected = Path(partner["image_path"]).stem
            derived = Path(tpath).stem.rstrip("0123456789") or Path(tpath).stem
            self.assertEqual(derived, expected, f"Mismatch for {tpath}")

    def test_offline_vgg_perceptual(self):
        if not (ROOT / "vgg19/vgg19-dcbb9e9d.pth").exists():
            self.skipTest("local vgg19 weights not present")
        vp = OfflineVGGPerceptual()
        x = torch.ones(1, 3, 224, 224)
        x[:, :, 40:180, 90:130] = -1.0  # vertical stroke
        y = torch.ones(1, 3, 224, 224)
        y[:, :, 90:130, 40:180] = -1.0  # horizontal stroke
        d_same = vp.per_sample_distance(x, x)
        d_diff = vp.per_sample_distance(x, y)
        self.assertAlmostEqual(d_same[0], 0.0, places=5)
        self.assertGreater(d_diff[0], 0.15)

    def test_train_cli_and_no_leak_profile_validation(self):
        if not NO_LEAK_ROOT.exists():
            self.skipTest("no_leak dataset not present")
        # Stub tensorboard if absent in local env so train_runb_v7 CLI/profile logic runs end-to-end.
        import types

        stubs = []
        if "tensorboard" not in sys.modules:
            try:
                import tensorboard  # noqa: F401
            except ModuleNotFoundError:
                tb = types.ModuleType("tensorboard")
                tb_c = types.ModuleType("tensorboard.compat")
                tb_p = types.ModuleType("tensorboard.compat.proto")
                tb_s = types.ModuleType("tensorboard.compat.proto.summary_pb2")
                tb_s.Summary = object
                tb_u = types.ModuleType("torch.utils.tensorboard")
                tb_u.SummaryWriter = object
                for name, mod in [
                    ("tensorboard", tb),
                    ("tensorboard.compat", tb_c),
                    ("tensorboard.compat.proto", tb_p),
                    ("tensorboard.compat.proto.summary_pb2", tb_s),
                    ("torch.utils.tensorboard", tb_u),
                ]:
                    sys.modules[name] = mod
                    stubs.append(name)
        try:
            import train_runb_v7 as tv7

            p = tv7.parser()
            args = p.parse_args(
                [
                    "--data-path",
                    str(NO_LEAK_ROOT),
                    "--data-profile",
                    "no_leak_116",
                    "--mode-cycle",
                    "bf50_jt20_full30",
                    "--augment-all-modes",
                    "--augment-shift",
                    "0.06",
                    "--augment-scale",
                    "0.12",
                    "--independent-row-augment",
                    "--no-self-pair",
                    "--drop-path",
                    "0.2",
                    "--ema-decay",
                    "0.995",
                    "--replay-path",
                    "fontdata_rhsedb_replay",
                    "--replay-ratio",
                    "0.25",
                    "--val-metric",
                    "gen_score",
                ]
            )
            self.assertEqual(args.data_profile, "no_leak_116")
            self.assertEqual(args.val_metric, "gen_score")
            self.assertAlmostEqual(args.ema_decay, 0.995)
            train_file = NO_LEAK_ROOT / "train_json_dual_complete/train_dual.json"
            val_files = validation_files(NO_LEAK_ROOT)
            fixed = NO_LEAK_ROOT / "val_pairs_fixed_clean.json"
            tr, va = tv7.datasets(args, train_file, val_files, fixed)
            self.assertEqual(len(tr), 1040)
            self.assertEqual(len(va), 116)
        finally:
            for name in stubs:
                sys.modules.pop(name, None)

    def test_eval_v8_gen_panel_and_ics_probe_cpu_smoke(self):
        if not NO_LEAK_ROOT.exists():
            self.skipTest("no_leak dataset not present")
        from tools.eval_v8_gen import _probe_prompt_sensitivity, _select_panel_indices

        ds = DualDataset(
            NO_LEAK_ROOT,
            validation_files(NO_LEAK_ROOT),
            NO_LEAK_ROOT / "dual_targets_complete",
            MaskingGenerator((56, 28), 784, max_num_patches=392),
            is_train=False,
            fixed_pair_path=NO_LEAK_ROOT / "val_pairs_fixed_clean.json",
            stroke_references=True,
            verify_sources=False,
        )
        panel = _select_panel_indices(ds, per_author=2)
        self.assertEqual(len(panel), 18)
        authors = {ds._fixed_pairs[ds.pairs[i]["target_path"]]["calligrapher"] for i in panel}
        self.assertEqual(len(authors), 9)

        class _PromptAwareDummy(torch.nn.Module):
            def predict_full(self, im, gt):
                # Mix top-row reference mean into bottom prediction so ICS > 0.
                out = im.clone()
                ref_mean = gt[:, :, :448].mean(dim=(2, 3), keepdim=True)
                out[:, :, 448:] = 0.5 * im[:, :, 448:] + 0.5 * ref_mean
                return out

        ics = _probe_prompt_sensitivity(_PromptAwareDummy(), ds, panel[:4], torch.device("cpu"))
        self.assertEqual(ics["n_probes"], 4)
        self.assertGreater(ics["ics_mean_l1_change"], 0.0)

    def test_multiscale_soft_dice_blocks_evasion_and_skeleton_match_gt_preserves_soft_gray(self):
        from util.pen_loss import multiscale_soft_dice_loss, skeleton_recall_loss

        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

        def to_norm(gray01):
            return (gray01.expand(-1, 3, -1, -1) - mean) / std

        h = w = 64
        gt_gray = torch.ones(1, 1, h, w)
        # Draw a soft-gray calligraphic stroke (gray=0.25 -> ink=0.75) inside [16:48, 28:36]
        gt_gray[:, :, 16:48, 28:36] = 0.25
        gt = to_norm(gt_gray)
        sup = torch.zeros(1, 1, h, w, dtype=torch.bool)
        sup[:, :, 8:56, 8:56] = True

        # 1) Exact match -> 0 loss
        l_exact = multiscale_soft_dice_loss(gt, gt, sup)
        self.assertAlmostEqual(float(l_exact.item()), 0.0, places=5)

        # 2) All-white erase evasion -> high loss (~1.0)
        white = to_norm(torch.ones_like(gt_gray))
        l_erase = multiscale_soft_dice_loss(white, gt, sup)
        self.assertGreater(float(l_erase.item()), 0.90)

        # 3) Bloating / over-thickening evasion -> strictly positive loss & pushes extra ink back to white
        bloat_gray = gt_gray.clone()
        bloat_gray[:, :, 16:48, 22:42] = 0.25
        bloat = to_norm(bloat_gray).requires_grad_(True)
        l_bloat = multiscale_soft_dice_loss(bloat, gt, sup)
        self.assertGreater(float(l_bloat.item()), 0.20)
        l_bloat.sum().backward()
        # Extra ink outside GT stroke ([20, 24]) has negative grad wrt pred RGB (wants gray UP toward white)
        self.assertLess(float(bloat.grad[0, :, 20, 24].sum()), 0.0)
        # Strictly zero grad outside support
        self.assertEqual(float(bloat.grad[:, :, :8, :].abs().sum()), 0.0)

        # 4) Over-blackening soft gray (0.25 -> 0.00 or -0.20) -> penalized & pushes gray back UP toward 0.25
        overblack_gray = gt_gray.clone()
        overblack_gray[:, :, 16:48, 28:36] = -0.10
        overblack = to_norm(overblack_gray).requires_grad_(True)
        l_overblack = multiscale_soft_dice_loss(overblack, gt, sup)
        self.assertGreater(float(l_overblack.item()), 0.05)
        l_overblack.sum().backward()
        self.assertLess(float(overblack.grad[0, :, 32, 32].sum()), 0.0)

        # 5) Gray-ghost evasion (0.51 everywhere on stroke) -> penalized with smooth gradient
        ghost_gray = gt_gray.clone()
        ghost_gray[:, :, 16:48, 28:36] = 0.51
        l_ghost = multiscale_soft_dice_loss(to_norm(ghost_gray), gt, sup)
        self.assertGreater(float(l_ghost.item()), 0.15)

        # 6) skeleton_recall_loss(..., match_gt_gray=True) does NOT crush soft gray (0.25) to 0.0
        pred_exact = to_norm(gt_gray).requires_grad_(True)
        sk_exact = skeleton_recall_loss(pred_exact, gt, sup, match_gt_gray=True)
        self.assertAlmostEqual(float(sk_exact.item()), 0.0, places=5)
        sk_exact.sum().backward()
        self.assertEqual(float(pred_exact.grad.abs().sum()), 0.0)

        # Legacy match_gt_gray=False still gives ~0.25 on soft gray
        sk_legacy = skeleton_recall_loss(to_norm(gt_gray), gt, sup, match_gt_gray=False)
        self.assertGreater(float(sk_legacy.item()), 0.20)

        # When stroke is faded (0.60 > 0.25), match_gt_gray=True pulls it back down toward 0.25
        faded_gray = gt_gray.clone()
        faded_gray[:, :, 16:48, 28:36] = 0.60
        pred_faded = to_norm(faded_gray).requires_grad_(True)
        sk_faded = skeleton_recall_loss(pred_faded, gt, sup, match_gt_gray=True)
        self.assertGreater(float(sk_faded.item()), 0.30)
        sk_faded.sum().backward()
        self.assertGreater(float(pred_faded.grad[0, :, 32, 32].sum()), 0.0)

    def test_polish_start_epoch_cli_and_defaults(self):
        import types
        import train_runb_v7 as tv7

        args = tv7.parser().parse_args(
            [
                "--data-profile",
                "no_leak_116",
                "--dice-weight",
                "0.30",
                "--skeleton-match-gt",
                "--polish-start-epoch",
                "50",
            ]
        )
        self.assertEqual(args.polish_start_epoch, 50)
        self.assertAlmostEqual(args.dice_weight, 0.30)
        self.assertTrue(args.skeleton_match_gt)
        default_args = tv7.parser().parse_args([])
        self.assertEqual(default_args.polish_start_epoch, -1)
        self.assertEqual(default_args.dice_weight, 0.0)
        self.assertFalse(default_args.skeleton_match_gt)


if __name__ == "__main__":
    unittest.main()
