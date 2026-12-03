"""CalliPhase baseline pair geometry and inference (calliphase_v9_bf_jt)."""

import cv2
import numpy as np
import torch
from torch.nn import functional as F
from .networks.inference import ExtractStroke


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
            item["target_mask"] = mask
            y, x = np.nonzero(mask)
            gy, gx = np.nonzero(anchor)
            if len(gx) and len(x):
                item["center_shift_xy"] = [
                    float((x.mean() - gx.mean()) * sample["wh"][0] / SIZE),
                    float((y.mean() - gy.mean()) * sample["wh"][1] / SIZE),
                ]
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


class PairPipeline:
    def __init__(self, weights, device):
        self.device = torch.device(device)
        self.net = ExtractStroke(weights / "sdnet_model.pth", weights / "model.pth",
                                 weights / "model_extract.pth", self.device)

    def tensor(self, x):
        return torch.as_tensor(x, device=self.device, dtype=torch.float32)

    def reference(self, s):
        indices = s["bf_indices"]
        anchors = s["anchors"][indices]
        color, native_centers = self.net.get_reference_data(anchors, s["bf_types"])
        # Neutral GT ink supplies whole-character context. BF colors have priority wherever
        # a phase is annotated, irrespective of any overlapping JT polygon or its input order.
        uncolored = ~anchors.any(axis=0)
        color[:, uncolored] = s["gt"][uncolored]
        centers = np.full((len(s["refs"]), 2), 127.5)
        centers[indices] = native_centers[: len(indices)]
        return color, centers

    def jt_polygons(self, s, grid):
        """Map GT boundary points to GEN via SDNet's GT-indexed sampling grid."""
        polygons = {}
        wh = np.asarray(s["wh"], dtype=np.float32)
        axis = torch.linspace(-1, 1, SIZE, device=grid.device, dtype=grid.dtype)
        yy, xx = torch.meshgrid(axis, axis, indexing="ij")
        offsets = (grid - torch.stack((xx, yy), dim=-1)).permute(0, 3, 1, 2)
        for ref in s["refs"]:
            if ref["level"] != "JT":
                continue
            xy = np.asarray(ref["polygon"], dtype=np.float32)
            points = []
            for start, end in zip(xy, np.roll(xy, -1, axis=0)):
                steps = max(1, int(np.ceil(np.linalg.norm((end - start) * SIZE / wh) / 8)))
                points.extend(start + np.arange(steps)[:, None] / steps * (end - start))
            points = np.asarray(points, dtype=np.float32)
            coords = (self.tensor(points / wh * SIZE - 0.5) / (SIZE - 1) * 2 - 1)[None, None]
            displacement = F.grid_sample(offsets, coords, align_corners=True, padding_mode="border")
            delta = displacement[0, :, 0].T.detach().cpu().numpy() * ((SIZE - 1) / 2) * wh / SIZE
            polygons[ref["id"]] = np.clip(points + delta, 0, wh).tolist()
        return polygons

    @torch.no_grad()
    def registration_grid(self, s):
        color, centers = self.reference(s)
        _, _, grid = self.net.sd_net.get_two_registration_field(
            self.tensor(color)[None], self.tensor(s["gen"])[None, None]
        )
        return grid, centers

    @torch.no_grad()
    def priors(self, s, field=None):
        grid, centers = self.registration_grid(s) if field is None else field
        warped = []
        for i in s["bf_indices"]:
            mask, center = s["anchors"][i], centers[i]
            anchor = self.tensor(mask)[None, None]
            try:
                warp = self.net.sd_net.get_linear_estimation(
                    anchor, grid, self.tensor(center), inverse=True
                )
                moved = F.grid_sample(anchor, warp, align_corners=False)[0, 0]
                warped.append(moved.cpu().numpy())
            except np.linalg.LinAlgError:
                # A singular local fit has no inverse; retain that reference prior.
                warped.append(mask)
        return np.asarray(warped, np.float32).reshape(-1, SIZE, SIZE)

    def seg_inputs(self, s, masks, ids):
        color = self.net._ExtractStroke__get_color_image(masks, ids)
        gen_rgb = self.tensor(s["gen"])[None, None].repeat(1, 3, 1, 1)
        return gen_rgb, color

    @torch.no_grad()
    def extraction_inputs(self, s, warped, proposals, *, extras_only=False):
        """Run normal and extra queries in separate native seven-group contexts."""
        batches = []
        if not extras_only and len(warped):
            batches.append((warped, s["bf_types"]))
        if proposals:
            batches.append((np.asarray(proposals), np.full(len(proposals), EXTRA_PROMPT, np.int64)))
        packed, cuts = [], []
        for masks, ids in batches:
            rgb, color = self.seg_inputs(s, masks, ids)
            logits, features = self.net.seg_net(rgb, color)
            batch_inputs, windows = self.crop_queries(masks, ids, rgb, logits, features)
            packed.append(batch_inputs)
            cuts.extend(windows)
        return (tuple(torch.cat(v) for v in zip(*packed)) if packed else None), cuts

    def crop_queries(self, masks, ids, rgb, logits, features):
        groups = self.net.get_seg_image(masks, ids)
        target, prompt, seg, prior, feat, windows = self.net._ExtractStroke__get_training_data_of_ExtarctNet(
            self.tensor(masks), torch.as_tensor(ids, device=self.device),
            logits, self.tensor(groups)[None], rgb, features,
        )
        return (prompt, prior, seg, target, feat), windows

    @torch.no_grad()
    def missing_segments(self, s):
        """Query GT-only ink by reversing the images; results live on the GT canvas."""
        reverse = dict(
            s,
            gt=s["gen"],
            gen=s["gt"],
            refs=[],
            regions=s["regions"][:0],
            anchors=s["anchors"][:0],
            bf_indices=s["bf_indices"][:0],
            bf_types=s["bf_types"][:0],
        )
        result = self.predict(reverse)["extras"]
        for item in result:
            item["status"] = "missing_segment"
            mask = item["target_mask"]
            item["gt_region_ids"] = [
                s["refs"][i]["id"]
                for i in s["bf_indices"]
                if (mask & s["anchors"][i]).sum() >= 0.25 * mask.sum()
            ]
        return result

    @torch.no_grad()
    def predict(self, s, warped=None, *, include_extras=True):
        # Forward every ordinary reference through the public reproduced method verbatim.
        indices = s["bf_indices"]
        masks = np.zeros_like(s["anchors"], dtype=bool)
        if len(indices):
            color, centers = self.reference(s)
            masks[indices] = self.net.get_extract_strokes(
                {
                    "reference_single_image": s["anchors"][indices],
                    "stroke_label": s["bf_types"],
                    "reference_color_image": color,
                    "reference_single_centroid": centers[indices],
                    "target_image": s["gen"][None],
                }
            )
        field = None
        polygons = {}
        if any(ref["level"] == "JT" for ref in s["refs"]):
            field = self.registration_grid(s)
            polygons = self.jt_polygons(s, field[0])
        proposals = novel_ink(s) if include_extras else []
        extra_masks = []
        if proposals:
            if warped is None:
                warped = self.priors(s, field)
            packed, cuts = self.extraction_inputs(s, warped, proposals, extras_only=True)
            logits = torch.cat(
                [self.net.extract_net(*(x[n : n + 8] for x in packed)) for n in range(0, len(cuts), 8)]
            )
            extra_masks = self.net._ExtractStroke__to_original_stroke(logits.sigmoid() > 0.5, cuts)
        return decode(s, masks, proposals, extra_masks, polygons)
