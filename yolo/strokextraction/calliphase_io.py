"""CalliPhase v9 image inputs, region targets and three-state output geometry."""

import json
from pathlib import Path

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


def rows(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def image_ink(path, size):
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if gray is None or tuple(gray.shape[::-1]) != tuple(size):
        raise ValueError(f"Missing image or unexpected dimensions: {path}")
    return 1 - cv2.resize(gray, (SIZE, SIZE), interpolation=cv2.INTER_AREA).astype(np.float32) / 255


def polygon_mask(polygons, wh, raster_wh=(SIZE, SIZE)):
    mask = np.zeros((raster_wh[1], raster_wh[0]), np.uint8)
    for polygon in polygons:
        if len(polygon) >= 3:
            # OpenCV fixed point coordinates preserve subpixel locations.
            xy = (np.asarray(polygon) * np.asarray(raster_wh) / np.asarray(wh) - 0.5) * 16
            cv2.fillPoly(mask, [np.rint(xy).astype(np.int32)], 1, shift=4)
    return mask


def annotation_polygons(label):
    polys = label.get("target_polygons") or [label.get("target_polygon") or []]
    if not any(len(poly) >= 3 for poly in polys):
        raise ValueError("Valid region supervision requires a target polygon")
    return polys


def annotation_mask(label, wh):
    return polygon_mask(annotation_polygons(label), wh)


def target_ink(sample, label):
    if "target_ink_rle" in label:
        from pycocotools import mask as coco_mask

        return coco_mask.decode(label["target_ink_rle"]).astype(np.uint8)
    return annotation_mask(label, sample["wh"]) & (sample["gen"] > 0.5)


def inputs(root, fields):
    gt = image_ink(root / fields["gt_image"], fields["gt_size_wh"])
    gen = image_ink(root / fields["target_image"], fields["target_size_wh"])
    refs = fields["ref_regions"]
    regions, anchors, bf_indices, bf_types = [], [], [], []
    for ref in refs:
        region = polygon_mask([ref["polygon"]], fields["gt_size_wh"])
        anchor = region & (gt > 0.5)
        regions.append(region)
        anchors.append(anchor)
        if ref["level"] == "BF" and anchor.any():
            bf_indices.append(len(anchors) - 1)
            bf_types.append(STROKE_IDS[ref["stroke_type"]])
    shape = (-1, SIZE, SIZE)
    return dict(
        gt=gt,
        gen=gen,
        refs=refs,
        wh=fields["target_size_wh"],
        regions=np.array(regions, np.uint8).reshape(shape),
        anchors=np.array(anchors, np.uint8).reshape(shape),
        bf_indices=np.asarray(bf_indices, dtype=np.int64),
        bf_types=np.asarray(bf_types, dtype=np.int64),
    )


def supervision(sample, labels):
    by_id = {v["gt_region_id"]: v for v in labels["by_ref"]}
    masks, valid = [], []
    for ref, anchor in zip(sample["refs"], sample["anchors"]):
        v = by_id[ref["id"]]
        ok = (
            ref["level"] == "BF"
            and labels["coverage"]["BF"] != "absent"
            and v["state_valid"]
            and (v["status"] == "missing" or v["box_valid"])
        )
        mask = np.zeros((SIZE, SIZE), np.uint8)
        if ok and v["status"] == "matched":
            mask = target_ink(sample, v)
            ok = bool(mask.any())
        valid.append(ok and bool(anchor.any()))
        masks.append(mask)
    return np.array(masks, np.uint8).reshape(-1, SIZE, SIZE), np.array(valid, bool)


def mask_iou(a, b):
    union = np.count_nonzero(a | b)
    return np.count_nonzero(a & b) / union if union else 0.0


def extra_target_masks(sample, labels):
    masks = []
    for item in labels["extras"]:
        if not (item["state_valid"] and item["box_valid"]):
            continue
        region = target_ink(sample, item)
        if labels["extra_negatives"] == "full_canvas_for_tracked_visible_insertions":
            # Synthetic insertions carry padded rectangular ROIs; their isolated added ink
            # is directly observable against the same-canvas GT. This uses labels only here.
            region &= sample["gt"] <= 0.5
        if not region.any():
            raise ValueError(f"Empty extra target at model resolution: {item['target_id']}")
        masks.append(region)
    return masks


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


def export_result(result, wh):
    """Lossless native masks (COCO column-major RLE) and contour rings on the input canvas."""
    from pycocotools import mask as coco_mask

    def export(item):
        record = dict(item)
        if record.get("level") == "JT" and "target_mask" not in record:
            return record
        mask = record.pop("target_mask")
        record.update(target_mask=None, target_polygons=[], target_polygon_parents=[])
        if mask is None:
            return record
        encoded = coco_mask.encode(np.asfortranarray(mask, dtype=np.uint8))
        record["target_mask"] = dict(size=encoded["size"], counts=encoded["counts"].decode("ascii"))
        if not np.any(mask):
            # A positive state can have an empty predicted mask and zero localization IoU.
            return record
        # Trace at double resolution to give isolated pixels a polygon with four corners.
        doubled = cv2.resize(mask.astype(np.uint8), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
        contours, tree = cv2.findContours(doubled, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        for contour, node in zip(contours, tree[0]):
            vertices = np.rint((contour[:, 0] + 0.5) / 2) * np.asarray(wh) / SIZE
            record["target_polygons"].append(vertices.tolist())
            record["target_polygon_parents"].append(int(node[3]))
        if item["status"] == "missing_segment":
            for field in ("mask", "polygons", "polygon_parents"):
                record["expected_" + field] = record.pop("target_" + field)
        return record

    return {
        **result,
        "target_size_wh": list(wh),
        "by_ref": [export(item) for item in result["by_ref"]],
        "extras": [export(item) for item in result["extras"]],
        **({"registered_regions": [export(v) for v in result["registered_regions"]]}
           if "registered_regions" in result else {}),
        **(
            {"missing_segments": [export(v) for v in result["missing_segments"]]}
            if "missing_segments" in result
            else {}
        ),
    }


def preview(sample, result, truth=None):
    from PIL import Image, ImageDraw

    columns = (
        ["GT ink masks", "GEN labels", "GEN prediction"]
        if truth is not None
        else ["GT ink masks", "GEN prediction"]
    )
    head = 20
    canvas = Image.new("RGB", (SIZE * len(columns), 2 * (SIZE + head)), "white")
    pred_by_id = {v["gt_region_id"]: v for v in result["by_ref"]}
    ref_numbers = {ref["id"]: i for i, ref in enumerate(sample["refs"], start=1)}
    true_by_id = {v["gt_region_id"]: v for v in truth["by_ref"]} if truth else {}
    true_extras = extra_target_masks(sample, truth) if truth else []

    for row, level in enumerate(("BF", "JT")):
        for col, title in enumerate(columns):
            if level == "JT" and col == 0:
                title = "GT polygons"
            gray = sample["gt"] if col == 0 else sample["gen"]
            canvas_rgb = cv2.cvtColor(((1 - gray) * 255).astype(np.uint8), cv2.COLOR_GRAY2RGB)
            captions = []

            def outline(mask, color, label=None, dashed=False):
                if mask is None or not mask.any():
                    return
                binary = mask.astype(np.uint8)
                contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
                if dashed:
                    for contour in contours:
                        for k in range(0, len(contour), 10):
                            cv2.polylines(canvas_rgb, [contour[k : k + 6]], False, color, 1)
                else:
                    selected = (binary > 0) & (level != "JT")
                    canvas_rgb[selected] = (canvas_rgb[selected] * 0.78 + np.array(color) * 0.22).astype(
                        np.uint8
                    )
                    cv2.drawContours(canvas_rgb, contours, -1, color, 1)
                if label is not None:
                    point = max(contours, key=lambda c: len(c))[0, 0]
                    captions.append((tuple(map(int, point)), str(label), color))

            for i, ref in enumerate(sample["refs"]):
                if ref["level"] != level:
                    continue
                if col == 0:
                    region = sample["regions"][i] if level == "JT" else sample["anchors"][i]
                    outline(region, (40, 86, 166), i + 1)
                    continue
                annotated = title == "GEN labels"
                item = (true_by_id if annotated else pred_by_id)[ref["id"]]
                if item["status"] == "missing":
                    outline(sample["regions"][i], (216, 113, 0), i + 1, dashed=True)
                elif item["status"] == "matched":
                    if annotated and not item["box_valid"]:
                        continue
                    if level == "JT":
                        polygons = annotation_polygons(item) if annotated else item["target_polygons"]
                        mask = polygon_mask(polygons, sample["wh"])
                    else:
                        mask = target_ink(sample, item) if annotated else item["target_mask"]
                    outline(mask, (22, 120, 70), i + 1)
            if col and level == "BF":
                extras = (
                    true_extras
                    if title == "GEN labels"
                    else [v["target_mask"] for v in result["extras"]]
                )
                for mask in extras:
                    outline(mask, (220, 23, 71))
            if title == "GEN prediction":
                for part in result.get("registered_regions", []):
                    if level == "JT" and part["level"] == "JT":
                        outline(part["target_mask"], (54, 110, 186), ref_numbers[part["gt_region_id"]])
                    elif level == "BF" and part["status"] == "unresolved":
                        outline(part["target_mask"], (100, 100, 100), "?", dashed=True)
            if col == 0 and level == "BF":
                for segment in result.get("missing_segments", []):
                    outline(segment["target_mask"], (195, 75, 0), dashed=True)
            image = Image.fromarray(canvas_rgb)
            draw = ImageDraw.Draw(image)
            for xy, text, color in captions:
                draw.text(xy, text, fill=color, stroke_width=1, stroke_fill="white")
            y = row * (SIZE + head)
            canvas.paste(image, (col * SIZE, y + head))
            ImageDraw.Draw(canvas).text((col * SIZE + 4, y + 3), f"{level} | {title}", fill="black")
    return canvas
