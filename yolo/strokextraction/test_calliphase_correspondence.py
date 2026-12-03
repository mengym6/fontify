"""Deterministic tests for candidate attribution on a translated glyph."""

import json
import unittest

import numpy as np
from pycocotools import mask as coco

from calliphase_correspondence import missing_residuals, reconcile_registered_ink, review_missing_stages
from calliphase_io import SIZE, export_result


def rectangle(x0, y0, x1, y1):
    mask = np.zeros((SIZE, SIZE), dtype=bool)
    mask[y0:y1, x0:x1] = True
    return mask


class RegisteredInkTest(unittest.TestCase):
    def setUp(self):
        y, x = np.indices((SIZE, SIZE))
        self.grid = np.stack([x + 12, y + 6], axis=-1).astype(np.float32)
        self.gt = rectangle(30, 34, 50, 37)
        self.gen = rectangle(42, 40, 62, 43)
        self.observed = rectangle(42, 40, 52, 43)
        self.candidate = self.gen & ~self.observed

    def reconcile(self, refs, anchors, masks, presence, candidates, polygons=None):
        sample = dict(refs=refs, anchors=np.stack(anchors), gt=np.logical_or.reduce(anchors),
                      gen=self.gen | np.logical_or.reduce(candidates), wh=[SIZE, SIZE])
        extras = [dict(gt_region_id=None, status="extra", target_mask=m) for m in candidates]
        original_masks = np.stack(masks)
        updated, remaining, registered = reconcile_registered_ink(
            sample, self.grid, original_masks, presence, extras, polygons or {})
        np.testing.assert_array_equal(original_masks, np.stack(masks))
        destinations = [v["target_mask"] for v in remaining + registered]
        self.assertTrue(all(m.any() for m in destinations))
        for m in destinations:
            self.assertEqual(sum(bool((m & c).any()) for c in candidates), 1)
        # Every candidate pixel is returned exactly once, including tiny residuals.
        np.testing.assert_array_equal(np.sum(destinations, axis=0), np.sum(candidates, axis=0))
        return updated, remaining, registered

    def test_shifted_ink_returns_to_the_correct_bf_id(self):
        refs = [dict(level="BF", id="other-horizontal"), dict(level="BF", id="middle-horizontal")]
        unrelated = rectangle(30, 15, 50, 18)
        result, extras, owners = self.reconcile(
            refs, [unrelated, self.gt], [np.roll(unrelated, (6, 12), axis=(0, 1)), self.observed],
            [0.99, 0.99], [self.candidate])
        self.assertEqual(extras, [])
        self.assertEqual([(v["gt_region_id"], v["level"]) for v in owners], [("middle-horizontal", "BF")])
        np.testing.assert_array_equal(result[1], self.gen)
        np.testing.assert_array_equal(owners[0]["target_mask"], self.candidate)

    def test_jt_only_evidence_exports_ink_with_the_component_id(self):
        refs = [dict(level="JT", id="left")]
        polygon = [[35, 32], [68, 32], [68, 51], [35, 51]]
        result, extras, owners = self.reconcile(
            refs, [self.gt], [np.zeros_like(self.gt)], [None], [self.candidate], {"left": polygon})
        self.assertEqual(extras, [])
        self.assertFalse(result.any())
        self.assertEqual([(v["level"], v["gt_region_id"]) for v in owners], [("JT", "left")])
        by_ref = [dict(level="JT", status="matched", gt_region_id="left", target_polygons=[polygon])]
        encoded = export_result(dict(by_ref=by_ref, extras=extras, registered_regions=owners), [SIZE, SIZE])
        json.dumps(encoded, allow_nan=False)
        self.assertEqual(encoded["by_ref"], by_ref)
        np.testing.assert_array_equal(coco.decode(encoded["registered_regions"][0]["target_mask"]),
                                      self.candidate)

    def test_competing_or_missing_bf_has_no_forced_owner(self):
        scenarios = [(["first", "second"], [0.99, 0.99]), (["missing"], [0.01])]
        for ids, presence in scenarios:
            with self.subTest(ids=ids):
                refs = [dict(level="BF", id=k) for k in ids]
                original = [self.observed] * len(ids)
                result, extras, owners = self.reconcile(
                    refs, [self.gt] * len(ids), original, presence, [self.candidate])
                np.testing.assert_array_equal(result, np.stack(original))
                self.assertEqual(extras, [])
                self.assertEqual([(v["status"], v["gt_region_id"]) for v in owners],
                                 [("unresolved", None)])

    def test_attached_tip_and_independent_extra_are_preserved(self):
        # The 2 px evidence radius reaches x=63. The last two pixels are genuine residual ink.
        tip = rectangle(62, 41, 66, 42)
        independent = rectangle(110, 100, 115, 103)
        result, extras, owners = self.reconcile(
            [dict(level="BF", id="middle-horizontal")], [self.gt], [self.observed], [0.99],
            [self.candidate | tip, independent])
        tail = rectangle(64, 41, 66, 42)
        np.testing.assert_array_equal(np.logical_or.reduce([e["target_mask"] for e in extras]),
                                      tail | independent)
        self.assertFalse((result[0] & (tail | independent)).any())
        self.assertEqual(owners[0]["gt_region_id"], "middle-horizontal")


class MissingInkTest(unittest.TestCase):
    def setUp(self):
        y, x = np.indices((SIZE, SIZE))
        self.grid = np.stack([x + 10, y], axis=-1).astype(np.float32)
        self.gt = rectangle(20, 30, 60, 33)
        self.gen = rectangle(30, 30, 70, 33)
        self.sample = dict(gt=self.gt, gen=self.gen, refs=[{"id": "A"}], bf_indices=[0], anchors=[self.gt])
        self.candidate = dict(target_mask=self.gt)

    def remaining(self, observed, status="matched"):
        by_ref = [dict(gt_region_id="A", status=status, target_mask=observed)]
        return [mask for _, mask in missing_residuals(self.sample, self.grid, by_ref, [self.candidate])]

    def test_intact_translated_stroke_is_not_missing(self):
        self.assertEqual(self.remaining(self.gen), [])
        self.assertTrue(self.gt.any())

    def test_neighbour_ink_cannot_explain_an_absent_reference(self):
        for observed, status in [(None, "missing"), (rectangle(90, 30, 110, 33), "matched")]:
            with self.subTest(status=status):
                [mask] = self.remaining(observed, status)
                np.testing.assert_array_equal(mask, self.gt)

    def test_unsupported_gap_stays_in_gt_coordinates(self):
        self.gen[:, 60:68] = False
        [mask] = self.remaining(self.gen)
        np.testing.assert_array_equal(mask, rectangle(52, 30, 56, 33))

    def test_unknown_grid_cannot_clear_a_candidate(self):
        self.grid[self.gt] = np.nan
        [mask] = self.remaining(self.gen)
        np.testing.assert_array_equal(mask, self.gt)

    def test_warp_onto_an_existing_neighbour_cannot_erase_a_true_gap(self):
        # Both strokes exist in GT; in GEN only the right-hand one survives.
        lost = rectangle(20, 30, 25, 33)
        neighbour = rectangle(30, 30, 35, 33)
        self.sample.update(gt=lost | neighbour, gen=neighbour, refs=[], bf_indices=[], anchors=[])
        [(_, mask)] = missing_residuals(self.sample, self.grid, [], [dict(target_mask=lost)])
        np.testing.assert_array_equal(mask, lost)

    def test_tolerance_alone_does_not_prove_that_a_thin_gap_is_visible(self):
        line = rectangle(20, 30, 45, 31)
        neighbouring = rectangle(30, 31, 55, 32)
        self.sample.update(gt=line, gen=neighbouring, refs=[], bf_indices=[], anchors=[])
        [(_, mask)] = missing_residuals(self.sample, self.grid, [], [dict(target_mask=line)])
        np.testing.assert_array_equal(mask, line)


class MissingStageReviewTest(unittest.TestCase):
    def setUp(self):
        self.ink = rectangle(30, 50, 50, 53)
        self.rival = rectangle(30, 60, 50, 63)
        self.sample = dict(gen=self.ink | self.rival, wh=[448, 448], bf_indices=[0, 1],
                           anchors=[self.ink, self.rival])
        self.priors = np.stack([self.ink, self.rival]).astype(np.float32)
        self.raw = np.stack([self.ink, self.rival])
        self.items = [dict(gt_region_id="upper", status="missing", presence_probability=0.001,
                           expected_polygon=[[30, 50], [50, 50], [50, 53]], target_mask=None),
                      dict(gt_region_id="lower", status="matched", target_mask=self.rival)]

    def test_restores_same_id_and_keeps_original_head_probability(self):
        review_missing_stages(self.sample, self.priors, self.raw, self.items, [])
        item = self.items[0]
        self.assertEqual((item["gt_region_id"], item["status"], item["presence_probability"]),
                         ("upper", "matched", 0.001))
        self.assertEqual(item["presence_review"]["head_status"], "missing")
        self.assertNotIn("expected_polygon", item)
        np.testing.assert_array_equal(item["target_mask"], self.ink)

    def test_does_not_consume_even_one_final_extra_pixel(self):
        extra = rectangle(49, 52, 60, 54)
        snapshot = extra.copy()
        review_missing_stages(self.sample, self.priors, self.raw, self.items, [dict(target_mask=extra)])
        self.assertEqual(self.items[0]["status"], "missing")
        np.testing.assert_array_equal(extra, snapshot)

    def test_interleaved_jt_and_unknown_bf_keep_their_identity(self):
        jt = dict(gt_region_id="component", status="missing")
        unknown = dict(gt_region_id="unqueryable", status="unknown")
        items = [jt, self.items[0], unknown]
        sample = dict(self.sample, bf_indices=[1, 2], anchors=[self.ink, self.ink, self.rival])
        raw = np.stack([self.ink, self.ink, self.rival])
        review_missing_stages(sample, self.priors, raw, items, [])
        self.assertEqual(items[1]["status"], "matched")
        self.assertEqual(jt, {"gt_region_id": "component", "status": "missing"})
        self.assertEqual(unknown, {"gt_region_id": "unqueryable", "status": "unknown"})

    def test_empty_wrong_invisible_or_ambiguous_mask_stays_rejected(self):
        for mode in ("empty", "wrong", "invisible", "tie"):
            with self.subTest(mode=mode):
                raw, priors, sample = self.raw.copy(), self.priors.copy(), dict(self.sample)
                if mode == "empty":
                    raw[0] = False
                elif mode == "wrong":
                    raw[0] = self.rival
                elif mode == "invisible":
                    sample["gen"] = self.rival
                else:
                    priors[1] = priors[0]
                review_missing_stages(sample, priors, raw, self.items, [])
                self.assertEqual(self.items[0]["status"], "missing")
                self.assertIsNone(self.items[0]["target_mask"])


if __name__ == "__main__":
    unittest.main()
