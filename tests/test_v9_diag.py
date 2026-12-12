"""Unit tests for Fontify v9 offline morphology, stratified bootstrap, and D1-D3 / 36-panel / blind tools."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.dual_dataset import MEAN, STD
from tools.eval_v9_diag import (
    build_36_panel_manifest,
    build_d1_manifest,
    build_d3_manifest,
    export_panel_and_blind,
    infer_decoder_type,
    load_d2_jsonl,
    load_glyph_rgb_448,
    make_blank_white_glyph_448,
    pil_to_norm_tensor,
    resolve_logical_path,
    run_d1_eval,
    run_d2_eval,
    score_d1_quad,
    score_d3_target,
    summarize_d1_rows,
    summarize_d2_rows,
)
from util.checkpoint import read_rgb_checkpoint
from util.runb_data import NO_LEAK_ROOT
from util.v9_morphology import (
    compute_jt_component_metrics,
    per_glyph_morphology,
    stratified_paired_bootstrap,
    summarize_morphology,
)


class _MockEchoModel(torch.nn.Module):
    """Lightweight dummy model mirroring lower computer glyph (optionally perturbed by top ref)."""

    def __init__(self, shift_px: int = 0):
        super().__init__()
        self.shift_px = int(shift_px)

    def predict_full(self, imgs: torch.Tensor, tgts: torch.Tensor) -> torch.Tensor:
        out = imgs.clone()
        # Slightly modulate lower half by upper ref mean so ref swaps yield deterministic differences.
        ref_mean = tgts[:, :, :448].mean(dim=(1, 2, 3), keepdim=True)
        lower = out[:, :, 448:]
        if self.shift_px != 0:
            lower = torch.roll(lower, shifts=self.shift_px, dims=-1)
        out[:, :, 448:] = lower + 0.05 * ref_mean
        return out


class TestV9Morphology(unittest.TestCase):
    def test_geometry_spread_endpoints_blobs_and_fine_strokes(self):
        # 448x448 canvas with one thick horizontal bar (width 20px) + one thin vertical bar (width 4px)
        gt = np.ones((448, 448), dtype=np.float32)
        gt[100:120, 80:320] = 0.0  # thick bar: 20 x 240 = 4800 px
        gt[180:340, 200:204] = 0.0  # fine stroke: 160 x 4 = 640 px (< 8px diameter)

        # Identical prediction + one 3x3=9px isolated noise blob + a 10x10 mid_gray=0.5 patch
        pred = gt.copy()
        pred[20:23, 20:23] = 0.0  # 9 px (< 16 px isolated blob)
        pred[400:410, 400:410] = 0.5  # 100 mid-gray pixels (>= 0.5 -> background, in [0.15, 0.85])

        m = per_glyph_morphology(pred, gt, require_448=True)
        self.assertFalse(m["is_blank"])
        self.assertEqual(m["gt_ink_area"], 4800 + 640)
        self.assertEqual(m["ink_area"], 4800 + 640 + 9)
        self.assertAlmostEqual(m["est_stroke_width"], m["ink_area"] / m["skel_len"], places=6)
        self.assertAlmostEqual(m["mid_gray"], 100.0 / (448 * 448), places=6)
        self.assertEqual(m["gt_blob_count"], 2)
        self.assertEqual(m["gen_blob_count"], 3)
        self.assertEqual(m["blob_count_diff"], 1)
        self.assertEqual(m["gt_isolated_blobs"], 0)
        self.assertEqual(m["gen_isolated_blobs"], 1)
        self.assertEqual(m["gt_skel_components"], 2)
        self.assertGreater(m["gt_endpoint_count"], 0)
        self.assertAlmostEqual(m["gt_endpoint_cov4"], 1.0, places=6)
        self.assertGreater(m["fine_stroke_lt8_total"], 100)
        self.assertAlmostEqual(m["fine_stroke_lt8_recall"], 1.0, places=6)
        self.assertGreater(m["spread_std_x"], 0.0)
        self.assertGreater(m["spread_std_y"], 0.0)
        self.assertEqual(m["gt_bbox_w"], 320 - 80)
        self.assertEqual(m["gt_bbox_h"], 340 - 100)

        # Erase the thin vertical stroke and break the thick bar -> fine recall drops to 0, skel components increase
        pred_broken = np.ones((448, 448), dtype=np.float32)
        pred_broken[100:120, 80:190] = 0.0
        pred_broken[100:120, 210:320] = 0.0
        mb = per_glyph_morphology(pred_broken, gt, require_448=True)
        self.assertAlmostEqual(mb["fine_stroke_lt8_recall"], 0.0, places=6)
        self.assertLess(mb["gt_endpoint_cov4"], 1.0)
        self.assertEqual(mb["gen_skel_components"], 2)
        self.assertLess(mb["skel_len_ratio"], 1.0)

    def test_blank_generation_flagged_and_preserved_in_summary(self):
        gt = np.ones((448, 448), dtype=np.float32)
        gt[150:170, 120:300] = 0.0
        gt[200:300, 150:154] = 0.0  # fine stroke < 8px
        blank = np.ones((448, 448), dtype=np.float32)

        m_blank = per_glyph_morphology(blank, gt, require_448=True)
        self.assertTrue(m_blank["is_blank"])
        self.assertEqual(m_blank["ink_area"], 0)
        self.assertEqual(m_blank["skel_len"], 0)
        self.assertEqual(m_blank["bbox_w"], 0)
        self.assertEqual(m_blank["bbox_h"], 0)
        self.assertEqual(m_blank["est_stroke_width"], 0.0)
        self.assertEqual(m_blank["gt_endpoint_cov4"], 0.0)
        self.assertEqual(m_blank["fine_stroke_lt8_recall"], 0.0)
        self.assertEqual(m_blank["ink_area_ratio"], 0.0)
        # Ensure strict JSON serialization (no NaN / Inf)
        json.dumps(m_blank, allow_nan=False)

        m_good = per_glyph_morphology(gt, gt, require_448=True)
        rows = [
            {"index": 0, "author": "Caoqb", "character": "七", **m_good},
            {"index": 1, "author": "Caoqb", "character": "二", **m_blank},
        ]
        summary = summarize_morphology(rows)
        self.assertEqual(summary["overall"]["n"], 2)
        self.assertEqual(summary["overall"]["n_blank"], 1)
        self.assertAlmostEqual(summary["overall"]["blank_rate"], 0.5)
        self.assertAlmostEqual(summary["overall"]["metrics"]["ink_area_ratio"]["mean"], 0.5)
        self.assertAlmostEqual(summary["overall"]["metrics"]["ink_area_ratio"]["median"], 0.5)
        self.assertEqual(summary["overall"]["metrics"]["ink_area_ratio"]["worst_samples"][0]["index"], 1)

    def test_jt_component_metrics_centroid_gap_and_truncation(self):
        gt = np.zeros((448, 448), dtype=bool)
        # Left part inside [100:220, 80:160], right part inside [100:220, 240:340]
        gt[120:200, 100:140] = True
        gt[120:200, 260:300] = True
        # Add a stroke crossing the bottom edge of region 0 to trigger truncation warning
        gt[200:230, 115:125] = True

        regions = np.zeros((2, 448, 448), dtype=np.uint8)
        regions[0, 100:220, 80:160] = 1
        regions[1, 100:220, 240:340] = 1

        # Shift right component +10px to the right in pred
        pred = np.zeros((448, 448), dtype=bool)
        pred[120:200, 100:140] = True
        pred[200:230, 115:125] = True
        pred[120:200, 270:310] = True

        jt = compute_jt_component_metrics(pred, gt, regions, jt_classes=[0, 1])
        self.assertEqual(jt["n_valid_parts"], 2)
        self.assertEqual(jt["n_missing_parts"], 0)
        self.assertTrue(jt["requires_full_glyph_review"])
        self.assertTrue(jt["any_boundary_truncated"])
        self.assertAlmostEqual(jt["parts"][0]["centroid_dist_px"], 0.0, places=5)
        self.assertAlmostEqual(jt["parts"][1]["centroid_dist_px"], 10.0, places=5)
        self.assertAlmostEqual(jt["inter_part_gap_diff_px"], 10.0, places=5)


class TestStratifiedPairedBootstrap(unittest.TestCase):
    def test_determinism_and_interval_bounds(self):
        rng = np.random.default_rng(123)
        authors = [f"author_{i}" for i in range(9)]
        # Match realistic uneven author counts summing to 116
        counts = [10, 10, 15, 9, 10, 6, 29, 10, 17]
        self.assertEqual(sum(counts), 116)

        rows_a, rows_b = [], []
        uid = 0
        for au, cnt in zip(authors, counts):
            for _ in range(cnt):
                base_val = float(rng.uniform(0.30, 0.50))
                delta = float(0.05 + rng.normal(0.0, 0.015))
                tp = f"{au}/scan_{uid:03d}.png"
                rows_b.append({"author": au, "target_path": tp, "iou_shift16": base_val})
                rows_a.append({"author": au, "target_path": tp, "iou_shift16": base_val + delta})
                uid += 1

        r1 = stratified_paired_bootstrap(rows_a, rows_b, "iou_shift16", n_resamples=10000, seed=20261212)
        r2 = stratified_paired_bootstrap(rows_a, rows_b, "iou_shift16", n_resamples=10000, seed=20261212)
        self.assertEqual(r1, r2)
        self.assertEqual(r1["n_strata"], 9)
        self.assertEqual(r1["n_units"], 116)
        self.assertEqual(r1["n_resamples"], 10000)
        self.assertLessEqual(r1["ci_low"], r1["point_estimate"])
        self.assertLessEqual(r1["point_estimate"], r1["ci_high"])
        self.assertGreater(r1["ci_low"], 0.0)
        self.assertTrue(r1["excludes_zero"])
        self.assertLess(r1["p_one_sided_a_gt_b"], 0.001)
        self.assertLess(r1["p_two_sided"], 0.001)

        # Identical models -> exact zero point estimate and zero-width CI
        r0 = stratified_paired_bootstrap(rows_b, rows_b, "iou_shift16", n_resamples=1000, seed=20261212)
        self.assertEqual(r0["point_estimate"], 0.0)
        self.assertEqual(r0["ci95"], [0.0, 0.0])
        self.assertFalse(r0["excludes_zero"])

        # Mismatched units raise ValueError
        bad_a = list(rows_a[:-1])
        with self.assertRaises(ValueError):
            stratified_paired_bootstrap(bad_a, rows_b, "iou_shift16", n_resamples=100, seed=0)


class TestRealNoLeakManifests(unittest.TestCase):
    def setUp(self):
        self.data_root = ROOT / NO_LEAK_ROOT
        if not self.data_root.exists():
            self.skipTest("fontdata_runb_reviewed_no_leak not present")

    def test_d1_manifest_exact_counts_and_record_id_order(self):
        manifest = build_d1_manifest(self.data_root, verify_hashes=True)
        counts = manifest["counts"]
        self.assertEqual(counts["n_chars"], 8)
        self.assertEqual(counts["n_author_pairs"], 10)
        self.assertEqual(counts["n_swaps"], 111)
        self.assertEqual(counts["n_main_generations"], 222)
        self.assertEqual(manifest["target_chars"], ["七", "二", "慈", "有", "朝", "棠", "秀", "若"])

        expected_pairs = [
            ("七", "Caoqb", "Dongqc", 7),
            ("二", "Longmen", "Sushi", 7),
            ("二", "Longmen", "Zhangqb", 9),
            ("二", "Sushi", "Zhangqb", 6),
            ("慈", "Dongqc", "Liugq", 13),
            ("有", "Liugq", "Zhaomf", 15),
            ("朝", "Ouyx", "Zhaomf", 13),
            ("棠", "Sushi", "Zhangqb", 6),
            ("秀", "Longmen", "Yanzq", 19),
            ("若", "Caoqb", "Yanzq", 16),
        ]
        got_pairs = [
            (p["target_char"], p["author_a"], p["author_b"], p["n_shared_refs"])
            for p in manifest["author_pairs"]
        ]
        self.assertEqual(got_pairs, expected_pairs)

        # Verify first-by-record_id policy against train_dual.json
        train_rows = json.loads(
            (self.data_root / "train_json_dual_complete/train_dual.json").read_text(encoding="utf-8")
        )
        by_ac: dict[tuple[str, str], list[str]] = {}
        for r in train_rows:
            by_ac.setdefault((r["calligrapher"], r["character"]), []).append(r["record_id"])
        for sw in manifest["swaps"]:
            self.assertEqual(sw["ref_record_id_a"], min(by_ac[(sw["author_a"], sw["ref_char"])]))
            self.assertEqual(sw["ref_record_id_b"], min(by_ac[(sw["author_b"], sw["ref_char"])]))
            self.assertIsNotNone(sw["alt_ref_char"])
            self.assertNotEqual(sw["alt_ref_char"], sw["ref_char"])

    def test_d3_manifest_exact_55_equals_47_plus_8(self):
        manifest = build_d3_manifest(self.data_root, verify_hashes=True)
        self.assertEqual(manifest["counts"], {"total": 55, "bf_seen_47": 47, "jt_only_new_8": 8})
        jt8_chars = {t["character"] for t in manifest["targets"] if t["subgroup"] == "jt_only_new_8"}
        self.assertEqual(jt8_chars, {"彼", "表", "麗", "座", "碑", "并", "含", "則"})
        for t in manifest["targets"]:
            self.assertNotIn(t["correct_author"], t["other_author_scans"])
            self.assertGreaterEqual(len(t["other_author_scans"]), 1)
            for scans in t["other_author_scans"].values():
                ids = [s["record_id"] for s in scans]
                self.assertEqual(ids, sorted(ids))

    def test_panel_36_manifest_exact_18_plus_18_unique(self):
        manifest = build_36_panel_manifest(self.data_root, verify_hashes=True)
        self.assertEqual(manifest["counts"]["n_route_e"], 18)
        self.assertEqual(manifest["counts"]["n_complexity"], 18)
        self.assertEqual(manifest["counts"]["n_total"], 36)

        items = manifest["items"]
        self.assertEqual(len(items), 36)
        self.assertEqual(len({x["val_index"] for x in items}), 36)
        self.assertEqual(len({x["target_gt_path"] for x in items}), 36)

        re_items = [x for x in items if x["panel_group"] == "route_e_18"]
        cx_items = [x for x in items if x["panel_group"] == "complexity_18"]
        self.assertEqual(len(re_items), 18)
        self.assertEqual(len(cx_items), 18)
        self.assertEqual(len({x["author"] for x in re_items}), 9)
        self.assertEqual(sum(1 for x in re_items if x["has_bf"]), 9)
        self.assertEqual(sum(1 for x in re_items if x["has_jt"]), 9)

        cx_cats = {x["category"] for x in cx_items}
        self.assertEqual(cx_cats, {"lishu", "dense", "sparse", "left_right", "long_pie_na"})
        for x in cx_items:
            if x["category"] == "lishu":
                self.assertEqual(x["author"], "Caoqb")


class TestD1D2D3ScoringAndPipelines(unittest.TestCase):
    def test_d1_bidirectional_hit_and_tie_logic(self):
        # Strictly closer to own GT on both sides -> bidirectional hit
        q_hit = score_d1_quad(0.80, 0.20, 0.25, 0.75)
        self.assertTrue(q_hit["bidirectional_hit"])
        self.assertFalse(q_hit["has_tie"])

        # Tie on A side -> NOT a hit, flagged as tie
        q_tie_a = score_d1_quad(0.50, 0.50, 0.20, 0.80)
        self.assertFalse(q_tie_a["bidirectional_hit"])
        self.assertTrue(q_tie_a["has_tie"])
        self.assertTrue(q_tie_a["tie_a"])
        self.assertFalse(q_tie_a["tie_b"])

        # Tie on B side -> NOT a hit, flagged as tie
        q_tie_b = score_d1_quad(0.80, 0.20, 0.40, 0.40)
        self.assertFalse(q_tie_b["bidirectional_hit"])
        self.assertTrue(q_tie_b["has_tie"])
        self.assertFalse(q_tie_b["tie_a"])
        self.assertTrue(q_tie_b["tie_b"])

        # One-sided hit -> NOT bidirectional, no tie
        q_one = score_d1_quad(0.80, 0.20, 0.70, 0.30)
        self.assertFalse(q_one["bidirectional_hit"])
        self.assertFalse(q_one["has_tie"])
        self.assertTrue(q_one["hit_a"])
        self.assertFalse(q_one["hit_b"])

        # Equal-weight aggregation across pairs with unequal swap counts
        rows = [
            {
                "pair_key": "c1:A_vs_B",
                "target_char": "c1",
                "a_is_blank": False,
                "b_is_blank": False,
                "change_l1": 0.1,
                "change_mask_diff": 0.2,
                "iou_shift16": q_hit,
                "iou@0.5": q_hit,
            },
            {
                "pair_key": "c2:C_vs_D",
                "target_char": "c2",
                "a_is_blank": False,
                "b_is_blank": False,
                "change_l1": 0.1,
                "change_mask_diff": 0.2,
                "iou_shift16": q_tie_a,
                "iou@0.5": q_tie_a,
            },
            {
                "pair_key": "c2:C_vs_D",
                "target_char": "c2",
                "a_is_blank": False,
                "b_is_blank": False,
                "change_l1": 0.1,
                "change_mask_diff": 0.2,
                "iou_shift16": q_one,
                "iou@0.5": q_one,
            },
        ]
        summary = summarize_d1_rows(rows)
        # Pair 1 has hit_rate=1.0, Pair 2 has hit_rate=0.0 -> macro=0.5, micro=1/3
        self.assertAlmostEqual(summary["iou_shift16"]["macro10"]["bidirectional_hit_rate"], 0.5)
        self.assertAlmostEqual(summary["iou_shift16"]["micro111"]["bidirectional_hit_rate"], 1.0 / 3.0)
        self.assertAlmostEqual(summary["iou_shift16"]["macro10"]["tie_rate"], 0.25)

    def test_d1_blank_ref_is_white255_before_normalization(self):
        white = make_blank_white_glyph_448()
        self.assertEqual(white.size, (448, 448))
        self.assertEqual(int(np.asarray(white).min()), 255)
        t = pil_to_norm_tensor(white)
        for c in range(3):
            expected = (1.0 - MEAN[c]) / STD[c]
            self.assertTrue(torch.allclose(t[c], torch.full((448, 448), expected), atol=1e-5))

    def test_d2_alpha_pad_bicubic_roots_and_font_equal_weight(self):
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            font_dir = td / "fonts" / "FontA"
            src_dir = td / "src"
            font_dir.mkdir(parents=True)
            src_dir.mkdir(parents=True)

            # Non-square RGBA 64x48 with transparent background and opaque black square inside
            rgba = np.zeros((48, 64, 4), dtype=np.uint8)
            rgba[12:36, 20:44, :3] = 0
            rgba[12:36, 20:44, 3] = 255
            p_rgba = font_dir / "甲.png"
            Image.fromarray(rgba, mode="RGBA").save(p_rgba)
            Image.fromarray(rgba, mode="RGBA").save(font_dir / "乙.png")
            Image.fromarray(rgba[:, :, :3], mode="RGB").save(src_dir / "甲.png")
            Image.fromarray(rgba[:, :, :3], mode="RGB").save(src_dir / "乙.png")

            loaded = load_glyph_rgb_448(p_rgba, is_cp_target=False)
            self.assertEqual(loaded.size, (448, 448))
            arr = np.asarray(loaded)
            # Transparent corner must composite to pure white 255, center to dark ink
            self.assertEqual(tuple(arr[0, 0]), (255, 255, 255))
            self.assertLess(int(arr[224, 224].mean()), 64)

            roots = {"font_root": str(td / "fonts"), "src_root": str(src_dir)}
            self.assertEqual(resolve_logical_path("font_root:FontA/甲.png", roots), p_rgba)
            self.assertEqual(resolve_logical_path("${font_root}/FontA/甲.png", roots), p_rgba)
            self.assertEqual(
                resolve_logical_path({"root": "font_root", "relpath": "FontA/甲.png"}, roots), p_rgba
            )

            jsonl_p = td / "d2.jsonl"
            # Test exact A2 schema (target_character/ref_character/target_path/ref_path/target_src_path/ref_src_path)
            jsonl_p.write_text(
                json.dumps(
                    {
                        "pair_id": "d2_us256:0000",
                        "split": "d2_unseen_style",
                        "font_id": "font_0001",
                        "font_folder": "FontA",
                        "target_character": "乙",
                        "target_path": "font_root:FontA/乙.png",
                        "target_src_path": "src_root:乙.png",
                        "ref_character": "甲",
                        "ref_path": "font_root:FontA/甲.png",
                        "ref_src_path": "src_root:甲.png",
                    },
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )
            # Also verify nested {"roots": {...}} config loader matches v9_paths.build_roots_example()
            from tools.eval_v9_diag import _load_roots
            roots_file = td / "roots.json"
            roots_file.write_text(json.dumps({"schema": "fontify-v9-roots-v1", "roots": roots}), encoding="utf-8")
            loaded_roots = _load_roots(roots_file, [])
            self.assertEqual(loaded_roots, roots)

            recs = load_d2_jsonl(jsonl_p, loaded_roots)
            self.assertEqual(len(recs), 1)
            self.assertEqual(recs[0]["target_char"], "乙")
            self.assertEqual(recs[0]["ref_char"], "甲")
            self.assertEqual(Path(recs[0]["ref_src_path"]), src_dir / "甲.png")

            # Equal weight across fonts with unequal pair counts (FontA: 1 pair @ 1.0, FontB: 3 pairs @ 0.2)
            fake_rows = [
                {"font_id": "FontA", "is_blank": False, "iou@0.5": 1.0, "iou_shift16": 1.0, "skel_cov4": 1.0, "sk_missing4": 0.0, "bF@2": 1.0, "bF@2_shift16": 1.0, "mid_gray": 0.0, "inkR": 1.0},
                {"font_id": "FontB", "is_blank": False, "iou@0.5": 0.2, "iou_shift16": 0.2, "skel_cov4": 0.2, "sk_missing4": 0.8, "bF@2": 0.2, "bF@2_shift16": 0.2, "mid_gray": 0.0, "inkR": 1.0},
                {"font_id": "FontB", "is_blank": False, "iou@0.5": 0.2, "iou_shift16": 0.2, "skel_cov4": 0.2, "sk_missing4": 0.8, "bF@2": 0.2, "bF@2_shift16": 0.2, "mid_gray": 0.0, "inkR": 1.0},
                {"font_id": "FontB", "is_blank": False, "iou@0.5": 0.2, "iou_shift16": 0.2, "skel_cov4": 0.2, "sk_missing4": 0.8, "bF@2": 0.2, "bF@2_shift16": 0.2, "mid_gray": 0.0, "inkR": 1.0},
            ]
            d2_sum = summarize_d2_rows(fake_rows, decoder_type="linear", split_name="unseen_style_256")
            self.assertEqual(d2_sum["decoder_type"], "linear")
            self.assertEqual(d2_sum["n_fonts"], 2)
            self.assertAlmostEqual(d2_sum["macro_font"]["iou_shift16"], 0.6)
            self.assertAlmostEqual(d2_sum["micro"]["iou_shift16"], 0.4)

            # Smoke run_d2_eval with mock model
            model = _MockEchoModel()
            s_sum, s_rows, s_tiles = run_d2_eval(
                model, {"decoder_type": "progressive"}, recs, "unseen_style_256", torch.device("cpu"), bs=2
            )
            self.assertEqual(s_sum["n_pairs"], 1)
            self.assertEqual(len(s_rows), 1)
            self.assertIn("d2_us256:0000", s_tiles)

    def test_d3_multi_scan_average_before_equal_author_weight(self):
        gen = np.ones((448, 448), dtype=np.float32)
        gen[100:200, 100:200] = 0.0  # 100x100 square

        correct_gt = gen.copy()  # IoU = 1.0

        # Author OtherA has 3 scans all with IoU=0.0 (disjoint), Author OtherB has 1 scan with IoU=1.0 (same)
        disjoint = np.ones((448, 448), dtype=np.float32)
        disjoint[300:400, 300:400] = 0.0
        other_gts = {
            "OtherA": [disjoint, disjoint, disjoint],
            "OtherB": [gen.copy()],
        }
        sc = score_d3_target(gen, "CorrectAu", correct_gt, other_gts)
        # Equal weight across OtherA (0.0) and OtherB (1.0) -> mean_sim_others = 0.5 (NOT 0.25!)
        self.assertAlmostEqual(sc["iou@0.5"]["mean_sim_others"], 0.5, places=6)
        self.assertAlmostEqual(sc["iou@0.5"]["correct_advantage"], 0.5, places=6)
        # sim_correct == max_sim_others == 1.0 -> tie, not counted as hit
        self.assertFalse(sc["iou@0.5"]["closest_is_correct"])
        self.assertTrue(sc["iou@0.5"]["closest_is_tie"])
        self.assertEqual(sc["iou@0.5"]["closest_author"], "TIE")

    def test_decoder_type_inference(self):
        self.assertEqual(
            infer_decoder_type({"model": {"progressive_decoder.proj.0.weight": torch.zeros(1)}, "args": {"decoder_type": "progressive"}}),
            "progressive",
        )
        self.assertEqual(
            infer_decoder_type({"model": {"decoder_embed.weight": torch.zeros(1)}, "args": {}}),
            "linear",
        )
        with self.assertRaises(ValueError):
            infer_decoder_type({"model": {"decoder_embed.weight": torch.zeros(1)}, "args": {"decoder_type": "progressive"}})

        ep14 = ROOT / "models/vit_base_font/checkpoint-14.pth"
        if ep14.exists():
            self.assertEqual(infer_decoder_type(read_rgb_checkpoint(ep14)), "linear")

    def test_mock_end_to_end_d1_and_blind_panel_export(self):
        data_root = ROOT / NO_LEAK_ROOT
        if not data_root.exists():
            self.skipTest("fontdata_runb_reviewed_no_leak not present")

        # 1) Small D1 run on 2 swaps with all 3 sensitivity controls
        full_d1 = build_d1_manifest(data_root, verify_hashes=True)
        mini_d1 = {**full_d1, "swaps": full_d1["swaps"][:2]}
        d1_out = run_d1_eval(_MockEchoModel(), mini_d1, data_root, torch.device("cpu"), bs=2, run_controls=True)
        self.assertEqual(len(d1_out["per_swap"]), 2)
        self.assertIn("same_author_swap", d1_out["controls"])
        self.assertIn("blank_ref_gt_white255_before_norm", d1_out["controls"])
        self.assertIn("mismatched_ref_src", d1_out["controls"])

        # 2) Export 36-glyph overview panel, dual blind panels (no-GT & with-GT), blind_key.json, worst failures
        manifest_36 = build_36_panel_manifest(data_root, verify_hashes=True)
        fake_rgb_a = np.full((448, 448, 3), 0.9, dtype=np.float32)
        fake_rgb_a[100:300, 100:300] = 0.1
        fake_rgb_b = np.full((448, 448, 3), 0.9, dtype=np.float32)
        fake_rgb_b[120:320, 120:320] = 0.1

        preds_a = {it["val_index"]: fake_rgb_a for it in manifest_36["items"]}
        preds_b = {it["val_index"]: fake_rgb_b for it in manifest_36["items"]}
        metas = {
            "mA": {"path": "/tmp/a.pth", "sha256": "a" * 64, "decoder_type": "progressive", "epoch": 30},
            "mB": {"path": "/tmp/b.pth", "sha256": "b" * 64, "decoder_type": "linear", "epoch": 14},
        }
        morph_rows = {
            "mA": [
                {
                    "index": it["val_index"],
                    "author": it["author"],
                    "character": it["character"],
                    "target_path": it["target_gt_path"],
                    "target_src_path": it["target_src_path"],
                    "reference_target_path": it["ref_gt_path"],
                    "is_blank": False,
                    "iou_shift16": 0.4 + 0.001 * i,
                    "iou@0.5": 0.3 + 0.001 * i,
                    "sk_missing4": 0.2,
                }
                for i, it in enumerate(manifest_36["items"])
            ]
        }

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            arts = export_panel_and_blind(
                out_dir,
                manifest_36,
                data_root,
                {"mA": preds_a, "mB": preds_b},
                metas,
                make_panel=True,
                make_blind=True,
                seed=20261212,
                cell_size=64,
                worst_k=4,
                morph_rows_by_model=morph_rows,
            )
            self.assertTrue(Path(arts["panel_36_overview"]).exists())
            no_gt_p = Path(arts["blind"]["no_gt_sheet"])
            with_gt_p = Path(arts["blind"]["with_gt_sheet"])
            self.assertTrue(no_gt_p.exists())
            self.assertTrue(with_gt_p.exists())
            # With-GT sheet must be exactly 1 column (cell_size + pad = 68px) wider than No-GT sheet
            with Image.open(no_gt_p) as im1, Image.open(with_gt_p) as im2:
                self.assertEqual(im2.width - im1.width, 64 + 4)
                self.assertEqual(im1.height, im2.height)

            bkey = json.loads(Path(arts["blind"]["blind_key"]).read_text(encoding="utf-8"))
            self.assertEqual(bkey["n_items"], 36)
            self.assertEqual(len(bkey["entries"]), 36)
            # Both swapped and unswapped items should appear across 36 random coin flips
            self.assertGreater(bkey["n_swapped"], 0)
            self.assertLess(bkey["n_swapped"], 36)
            self.assertEqual(len(list((out_dir / "blind_cards_no_gt").glob("*.png"))), 36)
            self.assertEqual(len(list((out_dir / "blind_cards_with_gt").glob("*.png"))), 36)
            self.assertTrue((out_dir / "worst_failures_mA.png").exists())


if __name__ == "__main__":
    unittest.main()
