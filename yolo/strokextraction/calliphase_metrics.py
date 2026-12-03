"""Fixed-ID localization and one-to-one GEN-only mask evaluation at IoU 0.5."""

from collections import defaultdict
import random

import numpy as np
from scipy.optimize import linear_sum_assignment

from calliphase_io import annotation_polygons, extra_target_masks, mask_iou, polygon_mask, target_ink


def fixed_monitor(test, count, seed):
    pools = defaultdict(list)
    for r in test:
        if r["domain"] == "synthetic_gen":
            pools[r["provenance"]["recipe"]].append(r)
    randomizer = random.Random(seed)
    for pool in pools.values():
        randomizer.shuffle(pool)
    chosen = []
    while len(chosen) < count and any(pools.values()):
        for key in sorted(pools):
            if pools[key] and len(chosen) < count:
                chosen.append(pools[key].pop())
    return chosen


def accumulate(stats, sample, expected, pred):
    by_id = {v["gt_region_id"]: v for v in expected["by_ref"]}
    for ref, anchor, value in zip(sample["refs"], sample["anchors"], pred["by_ref"]):
        key = ref["level"]
        target = by_id[ref["id"]]
        if not target["state_valid"] or expected["coverage"][key] == "absent":
            continue
        missing = target["status"] == "missing"
        rejected = value["status"] == "missing"
        matched = value["status"] == "matched"
        stats[f"{key}/missing_truth"] += int(missing)
        stats[f"{key}/missing_pred"] += int(rejected)
        stats[f"{key}/missing_tp"] += int(missing and rejected)
        if not missing and not target["box_valid"]:
            continue
        geometry = "polygon" if key == "JT" else "mask"
        region = None
        overlap = 0.0
        if not missing:
            if key == "JT":
                wh = sample["wh"]
                region = polygon_mask(annotation_polygons(target), wh, wh)
                anchor = polygon_mask([ref["polygon"]], wh, wh)
                if matched:
                    overlap = mask_iou(polygon_mask(value["target_polygons"], wh, wh), region)
            else:
                region = target_ink(sample, target)
                if matched:
                    overlap = mask_iou(value["target_mask"], region)
            if not region.any():
                continue
        stats[f"{key}/matched_truth"] += int(not missing)
        stats[f"{key}/matched_pred"] += int(matched)
        stats[f"{key}/matched_tp"] += int(overlap >= 0.5)
        if "v3_review" in value:
            stats["v3/restored_present"] += int(not missing)
            stats["v3/restored_iou50"] += int(overlap >= 0.5)
            stats["v3/true_missing_reopened"] += int(missing)
        stats[f"{key}/sum_{geometry}_iou"] += overlap
        if missing:
            continue
        copy_iou = mask_iou(anchor, region)
        stats[f"{key}/sum_copy_iou"] += copy_iou
        if copy_iou < 0.90:
            stats[f"{key}/sum_changed_copy_iou"] += copy_iou
            stats[f"{key}/sum_changed_model_iou"] += overlap
            stats[f"{key}/changed_{geometry}_truth"] += 1
            stats[f"{key}/changed_{geometry}_tp"] += int(overlap >= 0.5)
    for item in pred.get("registered_regions", []):
        level = item["level"]
        prefix = "registration/" + (level or "unresolved")
        patch = item["target_mask"]
        pixels = int(patch.sum())
        stats[prefix + "_pixels"] += pixels
        if level is None or expected["coverage"][level] == "absent":
            continue
        label = by_id[item["gt_region_id"]]
        if not label["state_valid"]:
            continue
        if label["status"] == "missing":
            stats[prefix + "_verified_pixels"] += pixels
        elif label["status"] == "matched" and label["box_valid"]:
            truth_mask = (target_ink(sample, label) if level == "BF" else
                          polygon_mask(annotation_polygons(label), sample["wh"]))
            if truth_mask.any():
                stats[prefix + "_verified_pixels"] += pixels
                stats[prefix + "_correct_id_pixels"] += int(np.count_nonzero(patch & truth_mask))
    truth = extra_target_masks(sample, expected)
    guesses = [e["target_mask"] for e in pred["extras"]]
    tp = 0
    if truth and guesses:
        overlaps = np.asarray([[mask_iou(b, q) for q in guesses] for b in truth])
        # Prioritize the number of valid matches before breaking ties by overlap.
        a, b = linear_sum_assignment(-(overlaps + (overlaps >= 0.5) * (1 + min(overlaps.shape))))
        tp = int(np.sum(overlaps[a, b] >= 0.5))
    stats["extra/truth"] += len(truth)
    stats["extra/tp"] += tp
    if expected["extra_negatives"] != "ignore_unverified":
        stats["extra/verified_pred"] += len(guesses)
        stats["extra/verified_tp"] += tp


def metrics(stats):
    out = {k: int(v) for k, v in stats.items() if "/sum_" not in k}

    def ratio(tag, num, den):
        if stats[den]:
            out[tag] = stats[num] / stats[den]

    for group in ("BF", "JT"):
        for label in ("matched", "missing"):
            base = f"{group}/{label}_"
            ratio(base + "precision", base + "tp", base + "pred")
            ratio(base + "recall", base + "tp", base + "truth")
        geom = "polygon" if group == "JT" else "mask"
        ratio(
            f"{group}/changed_{geom}_recall",
            f"{group}/changed_{geom}_tp",
            f"{group}/changed_{geom}_truth",
        )
        ratio(f"{group}/mean_{geom}_iou", f"{group}/sum_{geom}_iou", f"{group}/matched_truth")
        ratio(f"{group}/copy_GT_mean_{geom}_iou", f"{group}/sum_copy_iou", f"{group}/matched_truth")
        for name in ("copy", "model"):
            ratio(
                f"{group}/changed_{geom}_{name}_mean_iou",
                f"{group}/sum_changed_{name}_iou",
                f"{group}/changed_{geom}_truth",
            )
    ratio("extra/recall", "extra/tp", "extra/truth")
    ratio("extra/precision", "extra/verified_tp", "extra/verified_pred")
    for level in ("BF", "JT"):
        prefix = "registration/" + level
        ratio(prefix + "_same_id_coverage", prefix + "_correct_id_pixels", prefix + "_verified_pixels")
    return out
