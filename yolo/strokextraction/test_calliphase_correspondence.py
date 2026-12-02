"""Deterministic tests for candidate attribution on a translated glyph."""

import json
import unittest

import numpy as np
from pycocotools import mask as coco

from calliphase_correspondence import reconcile_registered_ink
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


if __name__ == "__main__":
    unittest.main()
