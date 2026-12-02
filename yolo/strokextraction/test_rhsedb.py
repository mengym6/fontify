"""Evaluate the three trained stages on the official RHSEDB test split."""

import argparse
import csv
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from infer import INFERENCE_KEYS, StrokeExtraction, add_model_args


def scores(prediction, truth):
    prediction = prediction.reshape(len(prediction), -1)
    truth = truth.reshape(len(truth), -1)
    intersection = np.array([np.count_nonzero(mask & truth, axis=1) for mask in prediction])
    unions = prediction.sum(axis=1)[:, None] + truth.sum(axis=1)[None, :] - intersection
    overlap = np.divide(intersection, unions, out=np.zeros_like(intersection, dtype=float),
                        where=unions != 0)
    return overlap.diagonal(), overlap[np.arange(len(prediction)), intersection.argmax(axis=1)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_args(parser)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0, help="0 uses all test samples")
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("limit must be nonnegative")
    model = StrokeExtraction(args.upstream, args.weights, args.device)
    args.output.mkdir(parents=True, exist_ok=False)
    rows = []
    checked_no_leakage = False
    x, y = np.eye(2, dtype=bool)
    fixed, matched = scores(np.array([y, x]), np.array([x, y]))
    assert np.array_equal(fixed, [0, 0]) and np.array_equal(matched, [1, 1])
    with ZipFile(args.archive) as archive:
        paths = sorted(name for name in archive.namelist()
                       if name.startswith("RHSEDB/test/") and name.endswith(".npz"))
        if args.limit:
            paths = paths[:args.limit]
        else:
            assert len(paths) == 2808
        for i, path in enumerate(paths, 1):
            raw = archive.read(path)
            with np.load(BytesIO(raw)) as input_sample:
                inputs = [input_sample[k] for k in INFERENCE_KEYS]
                char = str(input_sample["name"])
            prediction = model.predict(*inputs)
            with np.load(BytesIO(raw)) as test_labels:
                truth = test_labels["target_single_image"].astype(bool)
            fixed, best = scores(prediction, truth)
            rows.append({
                "sample": path, "character": char, "strokes": len(truth),
                "empty": int(np.count_nonzero(~prediction.any(axis=(1, 2)))),
                "fixed_id_miou": float(fixed.mean()), "ignore_id_miou": float(best.mean()),
            })
            if path.endswith(("/0.npz", "/1613.npz", "/2726.npz")):
                stroke_id = np.arange(len(prediction))
                if path.endswith("/2726.npz"):
                    stroke_id = np.array([17, 42, 67, 92])
                    assert len(prediction) == len(stroke_id) and char == "王"
                clean = args.output / f"{Path(path).stem}_input.npz"
                np.savez_compressed(clean, stroke_id=stroke_id, **dict(zip(INFERENCE_KEYS, inputs)))
                with np.load(clean) as sanitized:
                    reproduced = model.predict(*(sanitized[k] for k in INFERENCE_KEYS))
                if not np.array_equal(prediction, reproduced):
                    raise AssertionError(f"Sanitized input gave different masks for {path}")
                checked_no_leakage = True
                np.savez_compressed(args.output / f"{Path(path).stem}_output.npz", stroke_id=stroke_id,
                                    stroke_mask=prediction, fixed_id_iou=fixed, target_mask=truth)
            if i % 200 == 0:
                print(f"Evaluated {i}/{len(paths)} samples", flush=True)
    with (args.output / "test_per_glyph.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    metrics = {
        "glyphs": len(rows), "characters": len({row["character"] for row in rows}),
        "strokes": sum(row["strokes"] for row in rows), "empty": sum(row["empty"] for row in rows),
        "fixed_id_miou": float(np.mean([r["fixed_id_miou"] for r in rows])),
        "ignore_id_miou": float(np.mean([r["ignore_id_miou"] for r in rows])),
        "sanitized_input_masks_equal": checked_no_leakage,
        "swap_id_check": {"fixed_id_iou": 0, "ignore_id_iou": 1},
        "official_test_split_complete": len(rows) == 2808,
    }
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()
