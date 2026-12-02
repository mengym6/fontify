"""Extract ordered complete-stroke masks with the three upstream checkpoints."""

import argparse
import os
from pathlib import Path
import sys

import numpy as np

INFERENCE_KEYS = ("target_image", "reference_single_image", "stroke_label")
SIZE = 256


class StrokeExtraction:
    def __init__(self, upstream, weights, device="cpu"):
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        import torch

        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        sys.path.insert(0, str(upstream.resolve()))
        from extraction_stroke_application_for_single_character_ import ExtractStroke

        self.model = ExtractStroke(
            sdnet_path=weights / "sdnet_model.pth",
            segnet_path=weights / "model.pth",
            extractnet_path=weights / "model_extract.pth",
            device=device,
        )

    def predict(self, target_image, reference_single_image, stroke_label):
        target = np.asarray(target_image)
        reference = np.asarray(reference_single_image)
        labels = np.asarray(stroke_label)
        if target.shape == (SIZE, SIZE):
            target = target[None]
        if target.shape != (1, SIZE, SIZE) or labels.ndim != 1:
            raise ValueError("Expected target (1,256,256) and reference stroke classes (N,)")
        if reference.shape != (len(labels), SIZE, SIZE):
            raise ValueError("Reference masks and classes must have the same ordered stroke count")
        if not np.isfinite(target).all() or np.any((target < 0) | (target > 1)):
            raise ValueError("Target background is 0 and foreground is 1")
        if not np.issubdtype(labels.dtype, np.integer) or np.any((labels < 0) | (labels >= 24)):
            raise ValueError("Stroke classes must be integer IDs 0 through 23")
        if not labels.size:
            return reference.astype(bool)
        reference = reference > 0.5
        if not reference.any(axis=(1, 2)).all():
            raise ValueError("Reference stroke masks must be nonempty")
        color, centroids = self.model.get_reference_data(reference, labels)
        result = self.model.get_extract_strokes({
            "target_image": target,
            "reference_single_image": reference,
            "reference_color_image": color,
            "reference_single_centroid": centroids,
            "stroke_label": labels,
        })
        if result.shape != reference.shape:
            raise RuntimeError("Model did not return exactly one mask per reference ID")
        return result > 0


def add_model_args(parser):
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--device", default="cpu")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_args(parser)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    model = StrokeExtraction(args.upstream, args.weights, args.device)
    with np.load(args.input) as sample:
        inputs = [sample[k] for k in INFERENCE_KEYS]
        ids = sample["stroke_id"] if "stroke_id" in sample else np.arange(len(inputs[2]))
    if ids.shape != inputs[2].shape or len(np.unique(ids)) != len(ids):
        raise ValueError("Optional stroke_id must contain one unique ID per stroke class entry")
    result = model.predict(*inputs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, stroke_id=ids, stroke_mask=result)


if __name__ == "__main__":
    main()
