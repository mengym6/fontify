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

    skel_len_ratio = _safe_ratio(gen["skel_len"], gt["skel_len"])
    diam_median_ratio = _safe_ratio(gen["diam_stats"]["median"], gt["diam_stats"]["median"])
    gen_thin_frac = float(gen["diam_stats"]["bin_fracs"]["w0_8"])
    gt_thin_frac = float(gt["diam_stats"]["bin_fracs"]["w0_8"])
    err_skel_len = abs(skel_len_ratio - 1.0) if skel_len_ratio is not None else None
    err_diam_med = abs(diam_median_ratio - 1.0) if diam_median_ratio is not None else None
    err_thin_frac = float(abs(gen_thin_frac - gt_thin_frac))
    is_short = bool(skel_len_ratio is not None and skel_len_ratio < 1.0)
    is_wide = bool(diam_median_ratio is not None and diam_median_ratio > 1.0)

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
        "skel_len_ratio": skel_len_ratio,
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
        "gt_thin_pos_recall_2px": fine_recall,
        "gen_thin_frac": gen_thin_frac,
        "gt_thin_frac": gt_thin_frac,
        "err_skel_len": err_skel_len,
        "err_diam_med": err_diam_med,
        "err_thin_frac": err_thin_frac,
        "is_short": is_short,
        "is_wide": is_wide,
        "is_short_and_wide": bool(is_short and is_wide),
        "gen_diam_mean": gen["diam_stats"]["mean"],
        "gen_diam_median": gen["diam_stats"]["median"],
        "gen_diam_p10": gen["diam_stats"]["p10"],
        "gen_diam_p90": gen["diam_stats"]["p90"],
        "gt_diam_mean": gt["diam_stats"]["mean"],
        "gt_diam_median": gt["diam_stats"]["median"],
        "diam_median_ratio": diam_median_ratio,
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
    ("err_skel_len", "high"),
    ("err_diam_med", "high"),
    ("err_thin_frac", "high"),
    ("gen_thin_frac", "low"),
    ("gt_thin_frac", "low"),
    ("gt_thin_pos_recall_2px", "low"),
)


V3_PRIMARY_ERRORS: tuple[str, ...] = ("err_skel_len", "err_diam_med", "err_thin_frac")

V3_SCREENING_THRESHOLDS: dict[str, float] = {
    "macro9_iou_raw_min_delta": -0.005,
    "macro9_iou_shift16_min_delta": -0.005,
    "macro9_sk_missing4_max_delta": 0.01,
    "stratum_61_iou_shift16_min_delta": -0.010,
    "stratum_55_iou_shift16_min_delta": -0.010,
    "d1_bi_hit_min_delta": -0.03,
    "d3_adv_min_delta": -0.010,
    "d2_unseen_content_min_delta": -0.010,
    "d2_unseen_style_min_delta": -0.010,
    "primary_err_improve_rel": -0.05,
    "primary_err_max_worsen_rel": 0.05,
    "gt_thin_pos_recall_min_delta": -0.01,
    "gt_endpoint_cov4_min_delta": -0.01,
    "structure_independent_iou_shift16_min_delta": 0.010,
}


def enrich_v3_quality_row(row: Mapping[str, Any]) -> dict[str, Any]:
    """Return a copy of a per-sample morphology dict populated with v3 primary error fields.

    Works identically on freshly evaluated rows and legacy R1/B0/B2 `*_morph_per_sample.json`.
    """
    out = dict(row)
    skel_r = out.get("skel_len_ratio")
    diam_r = out.get("diam_median_ratio")
    gen_thin = out.get("gen_thin_frac")
    if gen_thin is None and isinstance(out.get("gen_diam_bin_fracs"), Mapping):
        gen_thin = out["gen_diam_bin_fracs"].get("w0_8")
    gt_thin = out.get("gt_thin_frac")
    if gt_thin is None and isinstance(out.get("gt_diam_bin_fracs"), Mapping):
        gt_thin = out["gt_diam_bin_fracs"].get("w0_8")
    gen_thin_f = float(gen_thin) if gen_thin is not None else None
    gt_thin_f = float(gt_thin) if gt_thin is not None else None

    out["gen_thin_frac"] = gen_thin_f
    out["gt_thin_frac"] = gt_thin_f
    out["err_skel_len"] = abs(float(skel_r) - 1.0) if skel_r is not None else None
    out["err_diam_med"] = abs(float(diam_r) - 1.0) if diam_r is not None else None
    out["err_thin_frac"] = (
        abs(gen_thin_f - gt_thin_f)
        if (gen_thin_f is not None and gt_thin_f is not None)
        else None
    )
    out["gt_thin_pos_recall_2px"] = out.get(
        "gt_thin_pos_recall_2px", out.get("fine_stroke_lt8_recall")
    )
    is_short = bool(skel_r is not None and float(skel_r) < 1.0)
    is_wide = bool(diam_r is not None and float(diam_r) > 1.0)
    out["is_short"] = is_short
    out["is_wide"] = is_wide
    out["is_short_and_wide"] = bool(is_short and is_wide)
    return out


def _summarize_v3_cohort(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n": 0, "n_blank": 0, "blank_rate": 0.0}
    scalar_keys = (
        "err_skel_len",
        "err_diam_med",
        "err_thin_frac",
        "skel_len_ratio",
        "diam_median_ratio",
        "ink_area_ratio",
        "est_stroke_width_ratio",
        "gen_thin_frac",
        "gt_thin_frac",
        "gt_thin_pos_recall_2px",
        "gt_endpoint_cov4",
    )
    means: dict[str, float | None] = {}
    valid_denoms: dict[str, int] = {}
    for k in scalar_keys:
        vals = [float(r[k]) for r in rows if r.get(k) is not None]
        valid_denoms[k] = len(vals)
        means[k] = float(np.mean(vals)) if vals else None

    n_blank = sum(1 for r in rows if r.get("is_blank"))
    n_no_ep = sum(
        1 for r in rows if int(r.get("gt_endpoint_count", 0)) <= 0 or r.get("gt_endpoint_cov4") is None
    )
    n_no_thin = sum(
        1
        for r in rows
        if int(r.get("fine_stroke_lt8_total", 0)) <= 0 or r.get("gt_thin_pos_recall_2px") is None
    )
    short_cnt = sum(1 for r in rows if r.get("is_short"))
    wide_cnt = sum(1 for r in rows if r.get("is_wide"))
    both_cnt = sum(1 for r in rows if r.get("is_short_and_wide"))

    ep_tot = sum(int(r.get("gt_endpoint_count", 0)) for r in rows)
    ep_hit = sum(int(r.get("gt_endpoint_hit4", 0)) for r in rows)
    fine_tot = sum(int(r.get("fine_stroke_lt8_total", 0)) for r in rows)
    fine_hit = sum(int(r.get("fine_stroke_lt8_hit", 0)) for r in rows)

    return {
        "n": n,
        "n_blank": n_blank,
        "blank_rate": float(n_blank / n),
        "n_no_gt_endpoints": n_no_ep,
        "n_valid_gt_endpoints": n - n_no_ep,
        "n_no_gt_thin": n_no_thin,
        "n_valid_gt_thin": n - n_no_thin,
        "valid_denominators": valid_denoms,
        "short_count": short_cnt,
        "wide_count": wide_cnt,
        "short_and_wide_count": both_cnt,
        "short_and_wide_rate": float(both_cnt / n),
        **means,
        "gen_thin_pct": (100.0 * means["gen_thin_frac"]) if means["gen_thin_frac"] is not None else None,
        "gt_thin_pct": (100.0 * means["gt_thin_frac"]) if means["gt_thin_frac"] is not None else None,
        "pooled_gt_endpoint_cov4": float(ep_hit / ep_tot) if ep_tot > 0 else None,
        "pooled_gt_thin_pos_recall_2px": float(fine_hit / fine_tot) if fine_tot > 0 else None,
    }


def summarize_v3_quality(
    rows: Sequence[Mapping[str, Any]],
    *,
    author_key: str = "author",
) -> dict[str, Any]:
    """Compute v3 §7.1 quality summary across all-116, Macro-9 authors, and per-author."""
    enriched = [enrich_v3_quality_row(r) for r in rows]
    all_cohort = _summarize_v3_cohort(enriched)
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in enriched:
        groups[str(r.get(author_key, "unknown"))].append(r)
    by_author = {a: _summarize_v3_cohort(rs) for a, rs in sorted(groups.items())}

    macro_keys = (
        "err_skel_len",
        "err_diam_med",
        "err_thin_frac",
        "skel_len_ratio",
        "diam_median_ratio",
        "ink_area_ratio",
        "est_stroke_width_ratio",
        "gen_thin_frac",
        "gt_thin_frac",
        "gt_thin_pos_recall_2px",
        "gt_endpoint_cov4",
        "blank_rate",
        "short_and_wide_rate",
    )
    macro9: dict[str, Any] = {
        "n_authors": len(by_author),
        "n_blank_total": all_cohort["n_blank"],
        "short_count_total": all_cohort["short_count"],
        "wide_count_total": all_cohort["wide_count"],
        "short_and_wide_count_total": all_cohort["short_and_wide_count"],
    }
    for k in macro_keys:
        vals = [a[k] for a in by_author.values() if a.get(k) is not None]
        macro9[k] = float(np.mean(vals)) if vals else None
    macro9["gen_thin_pct"] = (
        100.0 * macro9["gen_thin_frac"] if macro9.get("gen_thin_frac") is not None else None
    )
    macro9["gt_thin_pct"] = (
        100.0 * macro9["gt_thin_frac"] if macro9.get("gt_thin_frac") is not None else None
    )
    return {
        "macro_9": macro9,
        "all_116": all_cohort,
        "by_author": by_author,
    }


def _extract_struct_metrics(
    rows: Sequence[Mapping[str, Any]],
    route_e: Mapping[str, Any] | None,
    *,
    author_key: str = "author",
) -> dict[str, float | None]:
    out: dict[str, float | None] = {
        "macro9_iou_raw": None,
        "macro9_iou_shift16": None,
        "macro9_sk_missing4": None,
        "stratum_61_iou_shift16": None,
        "stratum_55_iou_shift16": None,
    }
    if route_e is not None:
        m9 = route_e.get("macro9") or {}
        out["macro9_iou_raw"] = m9.get("iou@0.5")
        out["macro9_iou_shift16"] = m9.get("iou_shift16")
        out["macro9_sk_missing4"] = m9.get("sk_missing4")
        strata = route_e.get("strata") or {}
        if isinstance(strata.get("unseen_global_char"), Mapping):
            out["stratum_61_iou_shift16"] = strata["unseen_global_char"].get("iou_shift16")
        if isinstance(strata.get("cross_author_char"), Mapping):
            out["stratum_55_iou_shift16"] = strata["cross_author_char"].get("iou_shift16")
        return out

    # Fallback: derive directly from per-sample rows (e.g. R1_ep29_morph_per_sample.json).
    by_au: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for r in rows:
        by_au[str(r.get(author_key, "unknown"))].append(r)
    for src_key, dst_key in (
        ("iou@0.5", "macro9_iou_raw"),
        ("iou_shift16", "macro9_iou_shift16"),
        ("sk_missing4", "macro9_sk_missing4"),
    ):
        au_means = [
            float(np.mean([float(r[src_key]) for r in rs if r.get(src_key) is not None]))
            for rs in by_au.values()
            if any(r.get(src_key) is not None for r in rs)
        ]
        out[dst_key] = float(np.mean(au_means)) if au_means else None
    s61 = [
        float(r["iou_shift16"])
        for r in rows
        if r.get("char_stratum") == "unseen_global_61" and r.get("iou_shift16") is not None
    ]
    s55 = [
        float(r["iou_shift16"])
        for r in rows
        if r.get("char_stratum") in ("cross_author_bf_seen_47", "cross_author_jt_only_8")
        and r.get("iou_shift16") is not None
    ]
    out["stratum_61_iou_shift16"] = float(np.mean(s61)) if s61 else None
    out["stratum_55_iou_shift16"] = float(np.mean(s55)) if s55 else None
    return out


def evaluate_v3_screening(
    cand_rows: Sequence[Mapping[str, Any]],
    base_rows: Sequence[Mapping[str, Any]],
    *,
    cand_route_e: Mapping[str, Any] | None = None,
    base_route_e: Mapping[str, Any] | None = None,
    cand_d1: Mapping[str, Any] | None = None,
    base_d1: Mapping[str, Any] | None = None,
    cand_d2: Mapping[str, Any] | None = None,
    base_d2: Mapping[str, Any] | None = None,
    cand_d3: Mapping[str, Any] | None = None,
    base_d3: Mapping[str, Any] | None = None,
    author_key: str = "author",
) -> dict[str, Any]:
    """Evaluate candidate vs direct baseline against v3 §7.2 pre-registered screening thresholds."""
    th = V3_SCREENING_THRESHOLDS
    cq = summarize_v3_quality(cand_rows, author_key=author_key)
    bq = summarize_v3_quality(base_rows, author_key=author_key)
    cm9, bm9 = cq["macro_9"], bq["macro_9"]
    call, ball = cq["all_116"], bq["all_116"]

    # 1) Structure floor
    cs = _extract_struct_metrics(cand_rows, cand_route_e, author_key=author_key)
    bs = _extract_struct_metrics(base_rows, base_route_e, author_key=author_key)
    struct_checks: dict[str, Any] = {}
    for key, thr_key, mode in (
        ("macro9_iou_raw", "macro9_iou_raw_min_delta", "min"),
        ("macro9_iou_shift16", "macro9_iou_shift16_min_delta", "min"),
        ("macro9_sk_missing4", "macro9_sk_missing4_max_delta", "max"),
        ("stratum_61_iou_shift16", "stratum_61_iou_shift16_min_delta", "min"),
        ("stratum_55_iou_shift16", "stratum_55_iou_shift16_min_delta", "min"),
    ):
        cv, bv = cs.get(key), bs.get(key)
        if cv is None or bv is None:
            struct_checks[key] = {"cand": cv, "base": bv, "delta": None, "passed": None}
        else:
            delta = float(cv - bv)
            ok = (delta >= th[thr_key]) if mode == "min" else (delta <= th[thr_key])
            struct_checks[key] = {
                "cand": float(cv),
                "base": float(bv),
                "delta": delta,
                "threshold": th[thr_key],
                "passed": bool(ok),
            }
    eval_struct = [v["passed"] for v in struct_checks.values() if v["passed"] is not None]
    struct_passed = all(eval_struct) if eval_struct else None

    # 2) Reference & general transfer guard (D1 / D3 / D2)
    def _d1_bi_hit(d1: Mapping[str, Any] | None) -> float | None:
        if not d1:
            return None
        s = d1.get("summary", d1)
        m = ((s.get("iou_shift16") or {}).get("macro10") or {}).get("bidirectional_hit_rate")
        return float(m) if m is not None else None

    def _d3_adv(d3: Mapping[str, Any] | None) -> float | None:
        if not d3:
            return None
        s = d3.get("summary", d3)
        all55 = (s.get("all_55") or {}).get("iou_shift16") or {}
        adv = (all55.get("overall") or {}).get("correct_advantage")
        return float(adv) if adv is not None else None

    def _d2_split(d2: Mapping[str, Any] | None, split_name: str) -> float | None:
        if not d2:
            return None
        splits = d2.get("splits", d2)
        sp = splits.get(split_name) or {}
        val = (sp.get("macro_font") or {}).get("iou_shift16")
        return float(val) if val is not None else None

    guard_specs = (
        ("d1_bidirectional_hit_rate", _d1_bi_hit(cand_d1), _d1_bi_hit(base_d1), th["d1_bi_hit_min_delta"]),
        ("d3_correct_advantage", _d3_adv(cand_d3), _d3_adv(base_d3), th["d3_adv_min_delta"]),
        ("d2_unseen_content_256", _d2_split(cand_d2, "unseen_content_256"), _d2_split(base_d2, "unseen_content_256"), th["d2_unseen_content_min_delta"]),
        ("d2_unseen_style_256", _d2_split(cand_d2, "unseen_style_256"), _d2_split(base_d2, "unseen_style_256"), th["d2_unseen_style_min_delta"]),
    )
    guard_checks: dict[str, Any] = {}
    for gname, cv, bv, min_d in guard_specs:
        if cv is None or bv is None:
            guard_checks[gname] = {"cand": cv, "base": bv, "delta": None, "passed": None}
        else:
            delta = float(cv - bv)
            guard_checks[gname] = {
                "cand": cv,
                "base": bv,
                "delta": delta,
                "threshold": min_d,
                "passed": bool(delta >= min_d),
            }
    eval_guard = [v["passed"] for v in guard_checks.values() if v["passed"] is not None]
    guard_passed = all(eval_guard) if eval_guard else None

    # 3) Quality auto-screen on Macro-9 three primary errors + recall/endpoint/blank guards
    err_details: dict[str, Any] = {}
    n_improved_5pct = 0
    worsened_rels: list[float] = []
    all_errs_present = True
    for ek in V3_PRIMARY_ERRORS:
        cv, bv = cm9.get(ek), bm9.get(ek)
        if cv is None or bv is None:
            all_errs_present = False
            err_details[ek] = {"cand": cv, "base": bv, "delta": None, "rel_change": None, "improved_5pct": False}
            continue
        delta = float(cv - bv)
        if bv > 0.0:
            rel = float(delta / bv)
            base_zero = False
        else:
            rel = 0.0 if cv <= 0.0 else 1.0
            base_zero = True
        imp = bool(rel <= th["primary_err_improve_rel"])
        if imp:
            n_improved_5pct += 1
        worsened_rels.append(rel)
        err_details[ek] = {
            "cand": float(cv),
            "base": float(bv),
            "delta": delta,
            "rel_change": rel,
            "base_zero": base_zero,
            "improved_5pct": imp,
            "all_116_cand": call.get(ek),
            "all_116_base": ball.get(ek),
        }
    max_worsened_rel = float(max(worsened_rels)) if worsened_rels else None
    primary_errors_passed = bool(
        all_errs_present
        and n_improved_5pct >= 2
        and max_worsened_rel is not None
        and max_worsened_rel <= th["primary_err_max_worsen_rel"]
    )

    thin_c, thin_b = cm9.get("gt_thin_pos_recall_2px"), bm9.get("gt_thin_pos_recall_2px")
    thin_delta = float(thin_c - thin_b) if (thin_c is not None and thin_b is not None) else None
    thin_ok = (thin_delta >= th["gt_thin_pos_recall_min_delta"]) if thin_delta is not None else True

    ep_c, ep_b = cm9.get("gt_endpoint_cov4"), bm9.get("gt_endpoint_cov4")
    ep_delta = float(ep_c - ep_b) if (ep_c is not None and ep_b is not None) else None
    ep_ok = (ep_delta >= th["gt_endpoint_cov4_min_delta"]) if ep_delta is not None else True

    blank_ok = int(call["n_blank"]) <= int(ball["n_blank"])
    quality_auto_passed = bool(primary_errors_passed and thin_ok and ep_ok and blank_ok)

    # 4) Independent structure gain & 5) Independent style gain
    delta_s16 = struct_checks["macro9_iou_shift16"].get("delta")
    struct_ind_passed = bool(
        struct_passed is True
        and (guard_passed is not False)
        and delta_s16 is not None
        and delta_s16 >= th["structure_independent_iou_shift16_min_delta"]
    )
    d1_delta = guard_checks["d1_bidirectional_hit_rate"].get("delta")
    d3_delta = guard_checks["d3_correct_advantage"].get("delta")
    style_ind_passed = bool(
        struct_passed is True
        and d1_delta is not None
        and d3_delta is not None
        and d1_delta > 0.0
        and d3_delta > 0.0
    )

    overall_quality_pass = bool(
        (struct_passed is not False) and (guard_passed is not False) and quality_auto_passed
    )
    return {
        "schema": "fontify-v9-quality-v3-screening-v1",
        "thresholds": dict(th),
        "structure_floor": {"passed": struct_passed, "checks": struct_checks},
        "reference_and_transfer_guard": {
            "passed": guard_passed,
            "evaluated_checks": len(eval_guard),
            "checks": guard_checks,
        },
        "quality_auto_screen": {
            "passed": quality_auto_passed,
            "primary_errors_passed": primary_errors_passed,
            "n_improved_5pct": n_improved_5pct,
            "max_worsened_rel": max_worsened_rel,
            "errors": err_details,
            "gt_thin_pos_recall_2px": {"cand": thin_c, "base": thin_b, "delta": thin_delta, "passed": bool(thin_ok)},
            "gt_endpoint_cov4": {"cand": ep_c, "base": ep_b, "delta": ep_delta, "passed": bool(ep_ok)},
            "blank_failures": {"cand": int(call["n_blank"]), "base": int(ball["n_blank"]), "passed": blank_ok},
            "short_and_wide_count": {
                "cand": int(call["short_and_wide_count"]),
                "base": int(ball["short_and_wide_count"]),
                "delta": int(call["short_and_wide_count"]) - int(ball["short_and_wide_count"]),
            },
        },
        "structure_independent_gain": {
            "passed": struct_ind_passed,
            "delta_macro9_iou_shift16": delta_s16,
        },
        "style_independent_gain": {
            "passed": style_ind_passed,
            "delta_d1_bi_hit": d1_delta,
            "delta_d3_adv": d3_delta,
        },
        "overall_quality_candidate_pass": overall_quality_pass,
        "cand_quality_v3": {"macro_9": cm9, "all_116": call},
        "base_quality_v3": {"macro_9": bm9, "all_116": ball},
        "note": "auto_metrics_only_requires_36_glyph_blind_review",
    }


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
    enriched = [enrich_v3_quality_row(r) for r in rows]
    overall = _aggregate_morph_cohort(enriched, worst_k=worst_k)
    groups: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for r in enriched:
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
    quality_v3 = summarize_v3_quality(enriched, author_key=author_key)
    return {
        "overall": overall,
        "macro_author": macro,
        "by_author": by_author,
        "quality_v3": quality_v3,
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
