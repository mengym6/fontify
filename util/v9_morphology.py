"""Offline morphology metrics, JT component checks, and stratified paired bootstrap for Fontify v9.

All binary geometry metrics are computed on 448x448 native canvases where foreground ink is
normalized gray < 0.5 (uint8 < 128) and mid_gray is the fraction of pixels in [0.15, 0.85].
Blank/missing generations are never dropped: they are flagged with ``is_blank=True`` and
recorded as zero/failure values so cohort summaries stay honest.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize

WIDTH_BINS: tuple[tuple[float, float], ...] = (
    (0.0, 8.0),
    (8.0, 14.0),
    (14.0, 20.0),
    (20.0, 30.0),
    (30.0, 999.0),
)
_NEIGHBOR8_KERNEL = np.array(
    [[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8
)
_CONN8 = np.ones((3, 3), dtype=np.int8)


def to_gray01(img: np.ndarray) -> np.ndarray:
    """Convert uint8/float grayscale or RGB image array into float32 gray in [0, 1]."""
    arr = np.asarray(img)
    if arr.ndim == 3:
        if arr.shape[2] == 1:
            arr = arr[:, :, 0]
        elif arr.shape[2] >= 3:
            arr = arr.astype(np.float32)
            if np.issubdtype(np.asarray(img).dtype, np.integer) or arr.max() > 1.0 + 1e-6:
                arr = arr / 255.0
            arr = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
            return np.clip(arr, 0.0, 1.0).astype(np.float32)
        else:
            raise ValueError(f"Unsupported image channels: {arr.shape}")
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D grayscale or 3D RGB image, got shape {arr.shape}")
    if np.issubdtype(arr.dtype, np.integer):
        return np.clip(arr.astype(np.float32) / 255.0, 0.0, 1.0)
    arr_f = arr.astype(np.float32)
    if arr_f.size and float(arr_f.max()) > 1.0 + 1e-6:
        arr_f = arr_f / 255.0
    return np.clip(arr_f, 0.0, 1.0)


def _safe_ratio(num: float, den: float) -> float | None:
    if den <= 0:
        return None
    return float(num / den)


def _diameter_stats(diams: np.ndarray) -> dict[str, Any]:
    if diams.size == 0:
        bins = {f"w{int(lo)}_{int(hi)}": 0 for lo, hi in WIDTH_BINS}
        fracs = {f"w{int(lo)}_{int(hi)}": 0.0 for lo, hi in WIDTH_BINS}
        return {
            "mean": 0.0,
            "median": 0.0,
            "p10": 0.0,
            "p25": 0.0,
            "p75": 0.0,
            "p90": 0.0,
            "bin_counts": bins,
            "bin_fracs": fracs,
        }
    q10, q25, q50, q75, q90 = np.percentile(diams, [10, 25, 50, 75, 90])
    total = float(diams.size)
    bins: dict[str, int] = {}
    fracs: dict[str, float] = {}
    for lo, hi in WIDTH_BINS:
        key = f"w{int(lo)}_{int(hi)}"
        cnt = int(((diams >= lo) & (diams < hi)).sum())
        bins[key] = cnt
        fracs[key] = float(cnt / total)
    return {
        "mean": float(diams.mean()),
        "median": float(q50),
        "p10": float(q10),
        "p25": float(q25),
        "p75": float(q75),
        "p90": float(q90),
        "bin_counts": bins,
        "bin_fracs": fracs,
    }


def _mask_geometry(mask: np.ndarray, *, isolated_blob_max_area: int = 16) -> dict[str, Any]:
    """Compute single-glyph binary geometry, skeleton, endpoints, blobs, and local diameters."""
    mask = np.asarray(mask, dtype=bool)
    ink_area = int(mask.sum())
    if ink_area == 0:
        empty_skel = np.zeros_like(mask, dtype=bool)
        return {
            "ink_area": 0,
            "spread_std_x": 0.0,
            "spread_std_y": 0.0,
            "centroid_x": None,
            "centroid_y": None,
            "bbox": None,
            "bbox_w": 0,
            "bbox_h": 0,
            "skel": empty_skel,
            "skel_len": 0,
            "est_stroke_width": 0.0,
            "blob_count": 0,
            "isolated_blobs": 0,
            "skel_components": 0,
            "endpoints": empty_skel,
            "endpoint_count": 0,
            "skel_diameters": np.empty(0, dtype=np.float32),
            "diam_stats": _diameter_stats(np.empty(0, dtype=np.float32)),
        }

    ys, xs = np.nonzero(mask)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    spread_std_x = float(np.std(xs.astype(np.float64)))
    spread_std_y = float(np.std(ys.astype(np.float64)))

    skel = skeletonize(mask).astype(bool)
    skel_len = int(skel.sum())
    est_stroke_width = float(ink_area / skel_len) if skel_len > 0 else 0.0

    labeled, blob_count = ndi.label(mask, structure=_CONN8)
    areas = np.bincount(labeled.ravel())[1:]
    isolated_blobs = int((areas < isolated_blob_max_area).sum())

    _, skel_components = ndi.label(skel, structure=_CONN8)

    nbr = ndi.convolve(skel.astype(np.uint8), _NEIGHBOR8_KERNEL, mode="constant", cval=0)
    endpoints = skel & (nbr == 1)
    endpoint_count = int(endpoints.sum())

    edt_inside = ndi.distance_transform_edt(mask)
    skel_diameters = (2.0 * edt_inside[skel]).astype(np.float32)

    return {
        "ink_area": ink_area,
        "spread_std_x": spread_std_x,
        "spread_std_y": spread_std_y,
        "centroid_x": float(xs.mean()),
        "centroid_y": float(ys.mean()),
        "bbox": (y0, y1, x0, x1),
        "bbox_w": int(x1 - x0),
        "bbox_h": int(y1 - y0),
        "skel": skel,
        "skel_len": skel_len,
        "est_stroke_width": est_stroke_width,
        "blob_count": int(blob_count),
        "isolated_blobs": isolated_blobs,
        "skel_components": int(skel_components),
        "endpoints": endpoints,
        "endpoint_count": endpoint_count,
        "skel_diameters": skel_diameters,
        "diam_stats": _diameter_stats(skel_diameters),
    }


def _touches_boundary_outside(full_mask: np.ndarray, bbox: tuple[int, int, int, int]) -> bool:
    """Detect whether strokes in full_mask cross the fixed JT region bounding box."""
    y0, y1, x0, x1 = bbox
    h, w = full_mask.shape
    if y0 > 0 and bool((full_mask[y0, x0:x1] & full_mask[y0 - 1, x0:x1]).any()):
        return True
    if y1 < h and bool((full_mask[y1 - 1, x0:x1] & full_mask[y1, x0:x1]).any()):
        return True
    if x0 > 0 and bool((full_mask[y0:y1, x0] & full_mask[y0:y1, x0 - 1]).any()):
        return True
    if x1 < w and bool((full_mask[y0:y1, x1 - 1] & full_mask[y0:y1, x1]).any()):
        return True
    return False


def _bbox_gap(box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]) -> tuple[int, int]:
    ay0, ay1, ax0, ax1 = box_a
    by0, by1, bx0, bx1 = box_b
    gap_x = max(0, max(bx0 - ax1, ax0 - bx1))
    gap_y = max(0, max(by0 - ay1, ay0 - by1))
    return int(gap_x), int(gap_y)


def compute_jt_component_metrics(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    jt_regions: np.ndarray,
    jt_classes: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Compute supplementary JT component-region ink width/height, centroid shift, and inter-part gap.

    Always attaches full-glyph review flags because region boxes can clip strokes crossing
    component boundaries; region metrics must never be used alone to claim component recovery.
    """
    pred_mask = np.asarray(pred_mask, dtype=bool)
    gt_mask = np.asarray(gt_mask, dtype=bool)
    regions = np.asarray(jt_regions) > 0
    if regions.ndim == 2:
        regions = regions[None]

    parts: list[dict[str, Any]] = []
    gt_part_masks: list[np.ndarray] = []
    gen_part_masks: list[np.ndarray] = []
    gt_part_boxes: list[tuple[int, int, int, int]] = []
    gen_part_boxes: list[tuple[int, int, int, int] | None] = []

    for slot in range(regions.shape[0]):
        cls_id = int(jt_classes[slot]) if jt_classes is not None and slot < len(jt_classes) else slot
        if jt_classes is not None and cls_id < 0:
            continue
        reg = regions[slot]
        if not reg.any():
            continue
        ry, rx = np.nonzero(reg)
        bbox = (int(ry.min()), int(ry.max()) + 1, int(rx.min()), int(rx.max()) + 1)
        y0, y1, x0, x1 = bbox

        box_mask = np.zeros_like(gt_mask, dtype=bool)
        box_mask[y0:y1, x0:x1] = True
        gt_in = gt_mask & box_mask
        if not gt_in.any():
            continue
        gen_in = pred_mask & box_mask

        gty, gtx = np.nonzero(gt_in)
        gt_w = int(gtx.max() - gtx.min() + 1)
        gt_h = int(gty.max() - gty.min() + 1)
        gt_cx, gt_cy = float(gtx.mean()), float(gty.mean())
        gt_ink_box = (int(gty.min()), int(gty.max()) + 1, int(gtx.min()), int(gtx.max()) + 1)

        gt_trunc = _touches_boundary_outside(gt_mask, bbox)
        gen_trunc = _touches_boundary_outside(pred_mask, bbox) if gen_in.any() else False

        if gen_in.any():
            py, px = np.nonzero(gen_in)
            gen_w = int(px.max() - px.min() + 1)
            gen_h = int(py.max() - py.min() + 1)
            gen_cx, gen_cy = float(px.mean()), float(py.mean())
            centroid_dist = float(math.hypot(gen_cx - gt_cx, gen_cy - gt_cy))
            gen_ink_box: tuple[int, int, int, int] | None = (
                int(py.min()),
                int(py.max()) + 1,
                int(px.min()),
                int(px.max()) + 1,
            )
            part_missing = False
        else:
            gen_w, gen_h = 0, 0
            centroid_dist = None
            gen_ink_box = None
            part_missing = True

        parts.append(
            {
                "slot": int(slot),
                "class_id": cls_id,
                "region_bbox": list(bbox),
                "gt_w": gt_w,
                "gt_h": gt_h,
                "gen_w": gen_w,
                "gen_h": gen_h,
                "w_ratio": _safe_ratio(gen_w, gt_w),
                "h_ratio": _safe_ratio(gen_h, gt_h),
                "centroid_dist_px": centroid_dist,
                "part_missing": part_missing,
                "gt_boundary_truncated": gt_trunc,
                "gen_boundary_truncated": gen_trunc,
                "requires_full_glyph_review": True,
            }
        )
        gt_part_masks.append(gt_in)
        gen_part_masks.append(gen_in)
        gt_part_boxes.append(gt_ink_box)
        gen_part_boxes.append(gen_ink_box)

    pair_gaps: list[dict[str, Any]] = []
    for i in range(len(parts)):
        edt_gt_i = ndi.distance_transform_edt(~gt_part_masks[i])
        edt_gen_i = ndi.distance_transform_edt(~gen_part_masks[i]) if gen_part_masks[i].any() else None
        for j in range(i + 1, len(parts)):
            gt_min_dist = float(edt_gt_i[gt_part_masks[j]].min())
            gt_gx, gt_gy = _bbox_gap(gt_part_boxes[i], gt_part_boxes[j])
            gt_box_gap = float(math.hypot(gt_gx, gt_gy))
            if edt_gen_i is not None and gen_part_masks[j].any() and gen_part_boxes[i] and gen_part_boxes[j]:
                gen_min_dist = float(edt_gen_i[gen_part_masks[j]].min())
                gen_gx, gen_gy = _bbox_gap(gen_part_boxes[i], gen_part_boxes[j])
                gen_box_gap = float(math.hypot(gen_gx, gen_gy))
                gap_diff = float(gen_min_dist - gt_min_dist)
                box_gap_diff = float(gen_box_gap - gt_box_gap)
            else:
                gen_min_dist = None
                gen_box_gap = None
                gap_diff = None
                box_gap_diff = None
            pair_gaps.append(
                {
                    "slot_a": parts[i]["slot"],
                    "slot_b": parts[j]["slot"],
                    "gt_min_gap_px": gt_min_dist,
                    "gen_min_gap_px": gen_min_dist,
                    "min_gap_diff_px": gap_diff,
                    "gt_bbox_gap_px": gt_box_gap,
                    "gen_bbox_gap_px": gen_box_gap,
                    "bbox_gap_diff_px": box_gap_diff,
                }
            )

    dists = [p["centroid_dist_px"] for p in parts if p["centroid_dist_px"] is not None]
    w_ratios = [p["w_ratio"] for p in parts if p["w_ratio"] is not None]
    h_ratios = [p["h_ratio"] for p in parts if p["h_ratio"] is not None]
    gap_diffs = [g["min_gap_diff_px"] for g in pair_gaps if g["min_gap_diff_px"] is not None]
    gt_gaps = [g["gt_min_gap_px"] for g in pair_gaps]
    gen_gaps = [g["gen_min_gap_px"] for g in pair_gaps if g["gen_min_gap_px"] is not None]
    any_truncated = any(p["gt_boundary_truncated"] or p["gen_boundary_truncated"] for p in parts)
    n_missing = sum(1 for p in parts if p["part_missing"])

    return {
        "n_valid_parts": len(parts),
        "n_missing_parts": n_missing,
        "mean_centroid_dist_px": float(np.mean(dists)) if dists else None,
        "max_centroid_dist_px": float(np.max(dists)) if dists else None,
        "mean_w_ratio": float(np.mean(w_ratios)) if w_ratios else None,
        "mean_h_ratio": float(np.mean(h_ratios)) if h_ratios else None,
        "inter_part_gap_gt_px": float(np.mean(gt_gaps)) if gt_gaps else None,
        "inter_part_gap_gen_px": float(np.mean(gen_gaps)) if gen_gaps else None,
        "inter_part_gap_diff_px": float(np.mean(gap_diffs)) if gap_diffs else None,
        "any_boundary_truncated": any_truncated,
        "requires_full_glyph_review": True,
        "review_note": "region_only_diagnostic_requires_full_glyph_review",
        "parts": parts,
        "pair_gaps": pair_gaps,
    }


def per_glyph_morphology(
    pred_gray: np.ndarray,
    gt_gray: np.ndarray,
    *,
    jt_regions: np.ndarray | None = None,
    jt_classes: Sequence[int] | None = None,
    endpoint_radius: float = 4.0,
    fine_width_thresh: float = 8.0,
    fine_recall_radius: float = 2.0,
    isolated_blob_max_area: int = 16,
    require_448: bool = False,
) -> dict[str, Any]:
    """Compute offline v9 morphology metrics for a single (pred, gt) glyph pair."""
    pg = to_gray01(pred_gray)
    gg = to_gray01(gt_gray)
    if pg.shape != gg.shape:
        raise ValueError(f"pred and gt shapes differ: {pg.shape} vs {gg.shape}")
    if require_448 and pg.shape != (448, 448):
        raise ValueError(f"v9 morphology requires 448x448 canvas, got {pg.shape}")

    pred_mask = pg < 0.5
    gt_mask = gg < 0.5
    is_blank = not bool(pred_mask.any())
    mid_gray = float(((pg >= 0.15) & (pg <= 0.85)).mean())

    gen = _mask_geometry(pred_mask, isolated_blob_max_area=isolated_blob_max_area)
    gt = _mask_geometry(gt_mask, isolated_blob_max_area=isolated_blob_max_area)

    if pred_mask.any():
        dist_to_pred = ndi.distance_transform_edt(~pred_mask)
    else:
        dist_to_pred = np.full(pred_mask.shape, 999.0, dtype=np.float32)

    gt_ep = gt["endpoints"]
    gt_ep_cnt = gt["endpoint_count"]
    if gt_ep_cnt > 0:
        gt_ep_hit4 = int((dist_to_pred[gt_ep] <= endpoint_radius).sum())
        gt_ep_cov4: float | None = float(gt_ep_hit4 / gt_ep_cnt)
    else:
        gt_ep_hit4 = 0
        gt_ep_cov4 = None

    gt_skel = gt["skel"]
    gt_diams = gt["skel_diameters"]
    fine_sel = gt_diams < fine_width_thresh
    fine_total = int(fine_sel.sum())
    if fine_total > 0:
        gt_skel_dist = dist_to_pred[gt_skel]
        fine_hit = int((gt_skel_dist[fine_sel] <= fine_recall_radius).sum())
        fine_recall: float | None = float(fine_hit / fine_total)
    else:
        fine_hit = 0
        fine_recall = None

    row: dict[str, Any] = {
        "canvas_shape": [int(pg.shape[0]), int(pg.shape[1])],
        "is_blank": is_blank,
        "mid_gray": mid_gray,
        # Spread, bbox, ink area, skeleton length, estimated stroke width
        "spread_std_x": gen["spread_std_x"],
        "gt_spread_std_x": gt["spread_std_x"],
        "spread_std_x_ratio": _safe_ratio(gen["spread_std_x"], gt["spread_std_x"]),
        "spread_std_x_diff": float(gen["spread_std_x"] - gt["spread_std_x"]),
        "spread_std_y": gen["spread_std_y"],
        "gt_spread_std_y": gt["spread_std_y"],
        "spread_std_y_ratio": _safe_ratio(gen["spread_std_y"], gt["spread_std_y"]),
        "spread_std_y_diff": float(gen["spread_std_y"] - gt["spread_std_y"]),
        "bbox_w": gen["bbox_w"],
        "gt_bbox_w": gt["bbox_w"],
        "bbox_w_ratio": _safe_ratio(gen["bbox_w"], gt["bbox_w"]),
        "bbox_w_diff": int(gen["bbox_w"] - gt["bbox_w"]),
        "bbox_h": gen["bbox_h"],
        "gt_bbox_h": gt["bbox_h"],
        "bbox_h_ratio": _safe_ratio(gen["bbox_h"], gt["bbox_h"]),
        "bbox_h_diff": int(gen["bbox_h"] - gt["bbox_h"]),
        "ink_area": gen["ink_area"],
        "gt_ink_area": gt["ink_area"],
        "ink_area_ratio": _safe_ratio(gen["ink_area"], gt["ink_area"]),
        "ink_area_diff": int(gen["ink_area"] - gt["ink_area"]),
        "skel_len": gen["skel_len"],
        "gt_skel_len": gt["skel_len"],
        "skel_len_ratio": _safe_ratio(gen["skel_len"], gt["skel_len"]),
        "skel_len_diff": int(gen["skel_len"] - gt["skel_len"]),
        "est_stroke_width": gen["est_stroke_width"],
        "gt_est_stroke_width": gt["est_stroke_width"],
        "est_stroke_width_ratio": _safe_ratio(gen["est_stroke_width"], gt["est_stroke_width"]),
        "est_stroke_width_diff": float(gen["est_stroke_width"] - gt["est_stroke_width"]),
        # Endpoints, breaks, spurs/isolated noise
        "gt_endpoint_count": gt_ep_cnt,
        "gt_endpoint_hit4": gt_ep_hit4,
        "gt_endpoint_cov4": gt_ep_cov4,
        "gen_endpoint_count": gen["endpoint_count"],
        "endpoint_count_diff": int(gen["endpoint_count"] - gt_ep_cnt),
        "gen_blob_count": gen["blob_count"],
        "gt_blob_count": gt["blob_count"],
        "blob_count_diff": int(gen["blob_count"] - gt["blob_count"]),
        "gen_isolated_blobs": gen["isolated_blobs"],
        "gt_isolated_blobs": gt["isolated_blobs"],
        "isolated_blobs_diff": int(gen["isolated_blobs"] - gt["isolated_blobs"]),
        "gen_skel_components": gen["skel_components"],
        "gt_skel_components": gt["skel_components"],
        "skel_components_diff": int(gen["skel_components"] - gt["skel_components"]),
        # Local diameter distribution and fine stroke (<8px) recall
        "fine_stroke_lt8_total": fine_total,
        "fine_stroke_lt8_hit": fine_hit,
        "fine_stroke_lt8_recall": fine_recall,
        "gen_diam_mean": gen["diam_stats"]["mean"],
        "gen_diam_median": gen["diam_stats"]["median"],
        "gen_diam_p10": gen["diam_stats"]["p10"],
        "gen_diam_p90": gen["diam_stats"]["p90"],
        "gt_diam_mean": gt["diam_stats"]["mean"],
        "gt_diam_median": gt["diam_stats"]["median"],
        "diam_median_ratio": _safe_ratio(gen["diam_stats"]["median"], gt["diam_stats"]["median"]),
        "gen_diam_bin_fracs": gen["diam_stats"]["bin_fracs"],
        "gt_diam_bin_fracs": gt["diam_stats"]["bin_fracs"],
    }

    if jt_regions is not None:
        row["jt_components"] = compute_jt_component_metrics(
            pred_mask, gt_mask, jt_regions, jt_classes=jt_classes
        )
    else:
        row["jt_components"] = None

    return row


# (metric_key, worst_direction) where:
# "low" -> smallest is worst; "high" -> largest is worst; "ratio1" -> largest |v - 1| is worst;
# "abs0" -> largest |v| is worst.
SUMMARY_METRICS: tuple[tuple[str, str], ...] = (
    ("spread_std_x_ratio", "ratio1"),
    ("spread_std_y_ratio", "ratio1"),
    ("spread_std_x_diff", "abs0"),
    ("spread_std_y_diff", "abs0"),
    ("bbox_w_ratio", "ratio1"),
    ("bbox_h_ratio", "ratio1"),
    ("bbox_w_diff", "abs0"),
    ("bbox_h_diff", "abs0"),
    ("ink_area_ratio", "ratio1"),
    ("ink_area_diff", "abs0"),
    ("skel_len_ratio", "ratio1"),
    ("skel_len_diff", "abs0"),
    ("est_stroke_width_ratio", "ratio1"),
    ("est_stroke_width_diff", "abs0"),
    ("gt_endpoint_cov4", "low"),
    ("fine_stroke_lt8_recall", "low"),
    ("gen_blob_count", "high"),
    ("blob_count_diff", "abs0"),
    ("gen_isolated_blobs", "high"),
    ("gen_skel_components", "high"),
    ("skel_components_diff", "abs0"),
    ("mid_gray", "high"),
    ("diam_median_ratio", "ratio1"),
)


def _worst_key(val: float, direction: str) -> float:
    if direction == "low":
        return -val
    if direction == "high":
        return val
    if direction == "ratio1":
        return abs(val - 1.0)
    if direction == "abs0":
        return abs(val)
    raise ValueError(f"Unknown direction: {direction}")


def _row_label(row: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k in ("index", "author", "character", "target_path", "sample_id", "is_blank"):
        if k in row:
            out[k] = row[k]
    return out


def _aggregate_morph_cohort(rows: Sequence[Mapping[str, Any]], *, worst_k: int = 5) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n": 0, "n_blank": 0, "blank_rate": 0.0, "metrics": {}}
    blanks = [_row_label(r) for r in rows if r.get("is_blank")]
    metrics: dict[str, Any] = {}
    for key, direction in SUMMARY_METRICS:
        valid = [(float(r[key]), r) for r in rows if r.get(key) is not None]
        if not valid:
            metrics[key] = None
            continue
        vals = np.array([v for v, _ in valid], dtype=np.float64)
        ranked = sorted(valid, key=lambda pair: _worst_key(pair[0], direction), reverse=True)
        worst = [
            {**_row_label(r), "value": float(v)}
            for v, r in ranked[:worst_k]
        ]
        metrics[key] = {
            "n": len(valid),
            "mean": float(vals.mean()),
            "median": float(np.median(vals)),
            "std": float(vals.std()),
            "min": float(vals.min()),
            "max": float(vals.max()),
            "worst_value": float(ranked[0][0]),
            "worst_samples": worst,
        }

    # Micro-pooled endpoint coverage and fine-stroke recall across all valid GT pixels/endpoints.
    ep_tot = sum(int(r.get("gt_endpoint_count", 0)) for r in rows)
    ep_hit = sum(int(r.get("gt_endpoint_hit4", 0)) for r in rows)
    fine_tot = sum(int(r.get("fine_stroke_lt8_total", 0)) for r in rows)
    fine_hit = sum(int(r.get("fine_stroke_lt8_hit", 0)) for r in rows)

    jt_rows = [r["jt_components"] for r in rows if r.get("jt_components")]
    jt_summary = None
    if jt_rows:
        c_dists = [j["mean_centroid_dist_px"] for j in jt_rows if j.get("mean_centroid_dist_px") is not None]
        g_diffs = [j["inter_part_gap_diff_px"] for j in jt_rows if j.get("inter_part_gap_diff_px") is not None]
        w_rats = [j["mean_w_ratio"] for j in jt_rows if j.get("mean_w_ratio") is not None]
        h_rats = [j["mean_h_ratio"] for j in jt_rows if j.get("mean_h_ratio") is not None]
        jt_summary = {
            "n_jt_samples": len(jt_rows),
            "total_valid_parts": sum(int(j["n_valid_parts"]) for j in jt_rows),
            "total_missing_parts": sum(int(j["n_missing_parts"]) for j in jt_rows),
            "mean_centroid_dist_px": float(np.mean(c_dists)) if c_dists else None,
            "median_centroid_dist_px": float(np.median(c_dists)) if c_dists else None,
            "mean_w_ratio": float(np.mean(w_rats)) if w_rats else None,
            "mean_h_ratio": float(np.mean(h_rats)) if h_rats else None,
            "mean_inter_part_gap_diff_px": float(np.mean(g_diffs)) if g_diffs else None,
            "n_boundary_truncated_samples": sum(1 for j in jt_rows if j.get("any_boundary_truncated")),
            "requires_full_glyph_review": True,
        }

    return {
        "n": n,
        "n_blank": len(blanks),
        "blank_rate": float(len(blanks) / n),
        "blank_samples": blanks,
        "pooled_gt_endpoint_cov4": float(ep_hit / ep_tot) if ep_tot > 0 else None,
        "pooled_fine_stroke_lt8_recall": float(fine_hit / fine_tot) if fine_tot > 0 else None,
        "metrics": metrics,
        "jt_components": jt_summary,
    }


def summarize_morphology(
    rows: Sequence[Mapping[str, Any]],
    *,
    author_key: str = "author",
    worst_k: int = 5,
) -> dict[str, Any]:
    """Summarize offline morphology metrics overall, per-author, and Macro-author equal weight."""
    overall = _aggregate_morph_cohort(rows, worst_k=worst_k)
    groups: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for r in rows:
        groups[str(r.get(author_key, "unknown"))].append(r)
    by_author = {
        a: _aggregate_morph_cohort(rs, worst_k=worst_k) for a, rs in sorted(groups.items())
    }

    macro: dict[str, Any] = {"n_authors": len(by_author)}
    for key, _ in SUMMARY_METRICS:
        means = [
            a["metrics"][key]["mean"]
            for a in by_author.values()
            if a["metrics"].get(key) is not None
        ]
        medians = [
            a["metrics"][key]["median"]
            for a in by_author.values()
            if a["metrics"].get(key) is not None
        ]
        macro[key] = (
            {
                "macro_mean": float(np.mean(means)),
                "macro_median_of_medians": float(np.median(medians)),
            }
            if means
            else None
        )
    macro["blank_rate"] = (
        float(np.mean([a["blank_rate"] for a in by_author.values()])) if by_author else 0.0
    )
    return {
        "overall": overall,
        "macro_author": macro,
        "by_author": by_author,
    }


def _group_by_stratum_and_unit(
    rows: Sequence[Mapping[str, Any]],
    metric_key: str,
    *,
    strata_key: str,
    unit_key: str,
) -> dict[str, dict[str, float]]:
    """Aggregate per-sample records to (stratum -> unit_id -> mean metric value)."""
    buckets: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for idx, row in enumerate(rows):
        if metric_key not in row or row[metric_key] is None:
            raise ValueError(f"Missing metric '{metric_key}' in sample {idx}")
        val = float(row[metric_key])
        if not math.isfinite(val):
            raise ValueError(f"Non-finite metric '{metric_key}' in sample {idx}: {val}")
        stratum = str(row[strata_key])
        unit = str(row.get(unit_key, row.get("original_path", row.get("sample_id", idx))))
        buckets[stratum][unit].append(val)
    return {
        s: {u: float(np.mean(vs)) for u, vs in sorted(units.items())}
        for s, units in sorted(buckets.items())
    }


def stratified_paired_bootstrap(
    per_sample_a: Sequence[Mapping[str, Any]],
    per_sample_b: Sequence[Mapping[str, Any]],
    metric_key: str,
    n_resamples: int = 10000,
    seed: int = 20261212,
    *,
    strata_key: str = "author",
    unit_key: str = "target_path",
    ci: float = 0.95,
) -> dict[str, Any]:
    """Stratified paired bootstrap over target scans, computing macro-stratum mean difference (A - B).

    Within each stratum (calligrapher), target-scan units are resampled with replacement using
    identical paired indices for model A and model B. Each resample computes the equal-weight
    macro average across strata (e.g. 9 calligraphers) of ``metric(A) - metric(B)``.
    """
    if n_resamples < 1:
        raise ValueError("n_resamples must be >= 1")
    if not (0.0 < ci < 1.0):
        raise ValueError("ci must be in (0, 1)")

    ga = _group_by_stratum_and_unit(per_sample_a, metric_key, strata_key=strata_key, unit_key=unit_key)
    gb = _group_by_stratum_and_unit(per_sample_b, metric_key, strata_key=strata_key, unit_key=unit_key)
    if set(ga) != set(gb):
        raise ValueError(f"Strata mismatch between A and B: {sorted(ga)} vs {sorted(gb)}")
    if not ga:
        raise ValueError("Empty input for stratified_paired_bootstrap")

    strata = sorted(ga)
    rng = np.random.default_rng(int(seed))

    stratum_means_a: list[float] = []
    stratum_means_b: list[float] = []
    strata_counts: dict[str, int] = {}
    boot_sum = np.zeros(n_resamples, dtype=np.float64)

    for s in strata:
        if set(ga[s]) != set(gb[s]):
            raise ValueError(f"Paired unit mismatch in stratum '{s}'")
        units = sorted(ga[s])
        n_u = len(units)
        strata_counts[s] = n_u
        vals_a = np.array([ga[s][u] for u in units], dtype=np.float64)
        vals_b = np.array([gb[s][u] for u in units], dtype=np.float64)
        diffs = vals_a - vals_b
        stratum_means_a.append(float(vals_a.mean()))
        stratum_means_b.append(float(vals_b.mean()))

        idx = rng.integers(0, n_u, size=(n_resamples, n_u))
        boot_sum += diffs[idx].mean(axis=1)

    boot_diffs = boot_sum / float(len(strata))
    mean_a = float(np.mean(stratum_means_a))
    mean_b = float(np.mean(stratum_means_b))
    point_est = float(mean_a - mean_b)

    alpha = 1.0 - ci
    lo, hi = np.percentile(boot_diffs, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    p_gt0 = float(np.mean(boot_diffs <= 0.0))
    p_lt0 = float(np.mean(boot_diffs >= 0.0))
    p_two = float(min(1.0, 2.0 * min(p_gt0, p_lt0)))

    return {
        "metric": metric_key,
        "definition": "macro_stratum_mean(A) - macro_stratum_mean(B)",
        "n_strata": len(strata),
        "n_units": int(sum(strata_counts.values())),
        "strata_counts": strata_counts,
        "n_resamples": int(n_resamples),
        "seed": int(seed),
        "ci_level": float(ci),
        "mean_a": mean_a,
        "mean_b": mean_b,
        "point_estimate": point_est,
        "ci_low": float(lo),
        "ci_high": float(hi),
        "ci95": [float(lo), float(hi)],
        "boot_mean": float(boot_diffs.mean()),
        "boot_std": float(boot_diffs.std(ddof=1)) if n_resamples > 1 else 0.0,
        "prob_a_gt_b": float(np.mean(boot_diffs > 0.0)),
        "prob_a_lt_b": float(np.mean(boot_diffs < 0.0)),
        "p_one_sided_a_gt_b": p_gt0,
        "p_one_sided_a_lt_b": p_lt0,
        "p_two_sided": p_two,
        "excludes_zero": bool(lo > 0.0 or hi < 0.0),
    }
