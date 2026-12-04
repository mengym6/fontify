"""CalliPhase v9 image inputs, region targets and three-state output geometry."""


import cv2
import numpy as np

SIZE = 256
STROKE_IDS = {
    "点": 0,
    "横": 1,
    "竖": 2,
    "撇": 3,
    "提": 4,
    "横折": 5,
    "横钩": 6,
    "横折钩": 7,
    "竖弯钩": 8,
    "捺": 16,
    "斜钩": 17,
    "弯钩": 18,
    "卧钩": 18,
    "竖钩": 19,
    "竖折": 20,
    "撇折": 21,
    "竖提": 23,
}
EXTRA_PROMPT = 15


def polygon_mask(polygons, wh, raster_wh=(SIZE, SIZE)):
    mask = np.zeros((raster_wh[1], raster_wh[0]), np.uint8)
    for polygon in polygons:
        if len(polygon) >= 3:
            # OpenCV fixed point coordinates preserve subpixel locations.
            xy = (np.asarray(polygon) * np.asarray(raster_wh) / np.asarray(wh) - 0.5) * 16
            cv2.fillPoly(mask, [np.rint(xy).astype(np.int32)], 1, shift=4)
    return mask


def mask_iou(a, b):
    union = np.count_nonzero(a | b)
    return np.count_nonzero(a & b) / union if union else 0.0


def novel_ink(sample):
    """Independent target-side proposals, comparing all GT ink, including unlabeled areas."""
    gt = (sample["gt"] > 0.5).astype(np.uint8)
    gen = (sample["gen"] > 0.5).astype(np.uint8)
    # Align coherent shifts between the two canvases before extracting local additions.
    warp = np.eye(2, 3, dtype=np.float32)
    try:
        quality, affine = cv2.findTransformECC(
            gen.astype(np.float32),
            gt.astype(np.float32),
            warp,
            cv2.MOTION_AFFINE,
            (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 35, 1e-4),
        )
        if quality >= 0.65 and np.max(np.abs(affine[:, :2] - np.eye(2))) < 0.22:
            gt = cv2.warpAffine(gt, affine, (SIZE, SIZE), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
    except cv2.error:
        pass
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    residual = gen & (1 - cv2.dilate(gt, kernel))
    n, components, stats, _ = cv2.connectedComponentsWithStats(residual, 8)
    return [(components == i).astype(np.uint8) for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= 5]


def decode_jt(sample, ref, polygon, anchor):
    # Only presence uses ink evidence. Coordinates are supplied by the learned registration field.
    area = polygon_mask([polygon], sample["wh"])
    has_component = (area & (sample["gen"] > 0.5)).sum() >= max(2, 0.035 * anchor.sum())
    item = dict(
        gt_region_id=ref["id"],
        level="JT",
        class_id=ref["class_id"],
        status="matched" if has_component else "missing",
        target_polygons=[polygon] if has_component else [],
    )
    if has_component:
        xy = np.array(polygon, np.float32)
        gt = np.array(ref["polygon"], np.float32)
        moments = [cv2.moments(path) for path in (gt, xy)]
        if all(m["m00"] > 0 for m in moments):
            centers = [np.array([m["m10"], m["m01"]]) / m["m00"] for m in moments]
            item["center_shift_xy"] = (centers[1] - centers[0]).tolist()
    else:
        item["expected_polygon"] = ref["polygon"]
    return item


def matched_ink_geometry(mask, anchor, wh):
    item = {"target_mask": mask}
    y, x = np.nonzero(mask)
    gy, gx = np.nonzero(anchor)
    if len(gx) and len(x):
        item["center_shift_xy"] = [
            float((x.mean() - gx.mean()) * wh[0] / SIZE),
            float((y.mean() - gy.mean()) * wh[1] / SIZE),
        ]
    return item


def decode(sample, masks, proposals, extra_masks, jt_polygons, presence=None):
    result = []
    explained = np.zeros((SIZE, SIZE), bool)
    for i, (ref, anchor, mask) in enumerate(zip(sample["refs"], sample["anchors"], masks)):
        if ref["level"] == "JT":
            result.append(decode_jt(sample, ref, jt_polygons[ref["id"]], anchor))
            continue
        mask = np.asarray(mask, dtype=bool)
        ink = mask & (sample["gen"] > 0.5)
        if presence is None:
            found = ink.sum() >= max(2, 0.035 * anchor.sum())
        else:
            found = presence[i] is not None and presence[i] >= 0.5
        item = dict(
            gt_region_id=ref["id"],
            level=ref["level"],
            class_id=ref["class_id"],
            status="matched" if found else "missing",
            target_mask=None,
        )
        if presence is not None:
            item["presence_probability"] = presence[i]
            if presence[i] is None:
                item["status"] = "unknown"
        if found:
            item.update(matched_ink_geometry(mask, anchor, sample["wh"]))
            if ref["level"] == "BF":
                explained |= ink
        else:
            item["expected_polygon"] = ref["polygon"]
        result.append(item)
    extras = []
    for proposal, mask in zip(proposals, extra_masks):
        area = int(proposal.sum())
        mask = np.asarray(mask, dtype=bool)
        if (proposal & mask).sum() >= max(2, 0.15 * area) and (
            proposal & ~explained
        ).sum() >= 0.30 * area:
            extras.append(
                dict(
                    gt_region_id=None,
                    status="extra",
                    target_mask=mask,
                )
            )
    return {"by_ref": result, "extras": extras}
