"""Local geometry and frozen-output contract for the v3 stage relocalizer."""

import unittest
from unittest.mock import patch

import numpy as np
import torch

from calliphase_v3 import ROI, RecoveryPipeline, aligned_patch, sample_grid, window


class FrozenExample:
    device = "cpu"

    def __init__(self):
        self.ink = np.zeros((256, 256), bool)
        self.ink[100:109, 95:115] = True
        self.priors = self.ink[None].astype(np.float32)
        self.frozen = dict(
            prediction_version="v2.2", by_ref=[dict(gt_region_id="A", level="BF", status="missing",
                                                    target_mask=None, expected_polygon=[], presence_probability=0.001)],
            registered_regions=[], extras=[], missing_segments=[dict(status="missing_segment")],
        )
        self.sample = dict(bf_indices=[0], gen=self.ink, wh=[448, 448], anchors=[self.ink])

    def stage(self, index):
        assert index == -1

    def predict_with_features(self, *args, **kwargs):
        return self.frozen, self.priors, None


class RelocalizerTest(unittest.TestCase):
    def setUp(self):
        self.base = FrozenExample()
        self.pipe = RecoveryPipeline(self.base)

    def predict(self, confidence=12):
        box = window(self.base.priors[0])
        y0, y1, x0, x1 = box
        import cv2
        mask = cv2.resize(self.base.ink[y0:y1, x0:x1].astype(np.float32), (ROI, ROI))
        logits = torch.from_numpy(mask * 20 - 10)[None, None]
        with patch.object(self.pipe, "_queries", return_value=(logits, torch.tensor([float(confidence)]))):
            return self.pipe.predict(self.base.sample, include_local_missing=True)

    def test_recovered_stage_is_a_new_record_with_original_id(self):
        r = self.predict()
        self.assertEqual(r["prediction_version"], "v3")
        self.assertEqual(r["by_ref"][0]["status"], "matched")
        self.assertEqual(r["by_ref"][0]["gt_region_id"], "A")
        self.assertEqual(self.base.frozen["by_ref"][0]["status"], "missing")
        np.testing.assert_array_equal(r["by_ref"][0]["target_mask"], self.base.ink)
        for field in ("registered_regions", "extras", "missing_segments"):
            self.assertIs(r[field], self.base.frozen[field])

    def test_reserved_extra_and_low_confidence_block_recovery(self):
        self.assertEqual(self.predict(-12)["by_ref"][0]["status"], "missing")
        extra = np.zeros_like(self.base.ink)
        extra[103, 100] = True
        self.base.frozen["extras"].append({"target_mask": extra})
        self.assertEqual(self.predict()["by_ref"][0]["status"], "missing")

    def test_tied_reference_and_already_matched_query(self):
        self.base.priors = np.repeat(self.base.priors, 2, axis=0)
        self.assertEqual(self.predict()["by_ref"][0]["status"], "missing")
        self.base.frozen["by_ref"][0]["status"] = "matched"
        with patch.object(self.pipe, "_queries", side_effect=AssertionError):
            self.assertEqual(self.pipe.predict(self.base.sample)["by_ref"][0]["status"], "matched")

    def test_sampling_grid_is_aligned_at_canvas_and_feature_resolution(self):
        box = (32, 96, 48, 112)
        coordinate = torch.arange(256, dtype=torch.float32)[None, None, None, :].expand(1, 1, 256, 256)
        grid = sample_grid([box], "cpu")
        expected = coordinate[:, :, 32:96, 48:112]
        torch.testing.assert_close(aligned_patch(coordinate, grid), expected)
        low = torch.nn.functional.avg_pool2d(coordinate, 4)
        torch.testing.assert_close(aligned_patch(low, grid), expected)


if __name__ == "__main__":
    unittest.main()
