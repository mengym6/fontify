"""Extract domains on the augmented lower glyph. Only the teacher sees detached pixels."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch

from data.dual_dataset import MEAN, STD
from util.calli_labels import BF_CLASSES, JT_CLASSES, normalize_category
from util.dual_targets import InstanceRenderer, render_segmentation
from . import frozen_pipeline
from .pair import SIZE, STROKE_IDS, polygon_mask


@dataclass
class Domains:
    bf: torch.Tensor
    gen_parts: torch.Tensor
    gt_parts: torch.Tensor
    matched: torch.Tensor
    bf_gt: torch.Tensor  # Fixed annotation support for evaluation.
    bf_counts: torch.Tensor  # [matched BF references, all BF references] per glyph.
    bf_extra: torch.Tensor | None = None  # GEN extra-ink support, 448 canvas.
    bf_missing: torch.Tensor | None = None  # GT missing stages + residual fragments.
    bf_matched: torch.Tensor | None = None  # Exact matched GEN support for optional cards.


def _boundary(segmentation, height, width):
    """Native floating COCO vertices. Join disjoint rings by retraced bridges."""
    if isinstance(segmentation, dict):
        mask = render_segmentation(segmentation, height, width)
        rings, _ = cv2.findContours(
            mask.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
        )
        rings = [
            ring[:, 0].astype(np.float64) + 0.5 for ring in rings if len(ring) >= 3
        ]
        rings.sort(
            key=lambda ring: abs(cv2.contourArea(ring.astype(np.float32))), reverse=True
        )
    else:
        paths = segmentation
        if paths and isinstance(paths[0], (int, float)):
            paths = [paths]
        rings = [np.asarray(path, dtype=np.float64).reshape(-1, 2) for path in paths]
    if not rings or any(len(ring) < 3 for ring in rings):
        raise ValueError("Empty or malformed Calli region boundary")
    outline = rings[0]
    for ring in rings[1:]:
        distance = ((outline[:, None] - ring[None]) ** 2).sum(2)
        i, j = np.unravel_index(distance.argmin(), distance.shape)
        outline = np.concatenate(
            (outline[: i + 1], ring[j:], ring[: j + 1], outline[i:])
        )
    return outline


def _augmented_polygon(annotation, info, geometry, crop, side, affine=None):
    h, w = info["height"], info["width"]
    points = _boundary(annotation["segmentation"], h, w)
    if geometry == "pad_square":
        n = max(w, h)
        points = (points + [(n - w) // 2, (n - h) // 2]) * (side / n)
    elif geometry == "direct_resize":
        points = points * [side / w, side / h]
    else:
        raise ValueError(f"Unknown Calli geometry {geometry}")
    top, left, height, width = crop
    points = (points - [left, top]) * [side / width, side / height]
    if affine is not None:
        tx, ty, scale = float(affine[0]), float(affine[1]), float(affine[2])
        if tx != 0.0 or ty != 0.0 or scale != 1.0:
            center = side * 0.5
            points = (points - center) * scale + center + np.array([tx, ty], dtype=np.float64)
    return points.tolist()


def _ink(image):
    # Undo the normalization of the live Fontify tensor before taking grayscale.
    rgb = image.detach().float()
    rgb = (
        rgb * rgb.new_tensor(STD)[:, None, None] + rgb.new_tensor(MEAN)[:, None, None]
    ).clamp(0, 1)
    gray = (rgb * rgb.new_tensor((0.299, 0.587, 0.114))[:, None, None]).sum(0)
    return np.ascontiguousarray((1 - gray).cpu().numpy())


class FrozenStrokeRegions:
    """Separate per-rank inference object, excluded from Fontify optimizer and checkpoints."""

    def __init__(self, weights, data_root, *, capture_matched=False, bf_only=False):
        self.bf_only = bf_only
        self.capture_matched = capture_matched
        self.weights = Path(weights)
        self.annotations = InstanceRenderer(data_root)
        self.pipeline = None

    def _references(self, meta, index, side):
        crop = meta["crop"][index].tolist()
        geometry = meta["geometry"][index]
        affine_batch = meta.get("affine")
        affine = affine_batch[index].tolist() if affine_batch is not None else None
        slots = {} if getattr(self, "bf_only", False) else {
            int(key): i
            for i, key in enumerate(meta["jt_ids"][index].tolist())
            if key >= 0
        }
        refs = []
        for level in (("BF",) if getattr(self, "bf_only", False) else ("BF", "JT")):
            source = meta[level + "_annotation"][index]
            if not source:
                continue
            images, by_image, categories = self.annotations._index(source)
            info = images[Path(meta[level + "_image"][index]).name]
            for ann in sorted(by_image.get(info["id"], []), key=lambda a: a["id"]):
                key = ann["id"]
                name = normalize_category(categories[ann["category_id"]])
                if name == "text" or (level == "JT" and key not in slots):
                    continue
                ref = {
                    "id": f"{level}:{key}",
                    "level": level,
                    "polygon": _augmented_polygon(ann, info, geometry, crop, side, affine=affine),
                }
                if level == "BF":
                    stroke, phase = name.split("-")
                    ref.update(
                        stroke_type=stroke, phase=phase, class_id=BF_CLASSES.index(name)
                    )
                else:
                    ref.update(slot=slots[key], class_id=JT_CLASSES.index(name))
                refs.append(ref)
        return refs

    def _ensure_pipeline(self, device):
        if self.pipeline is None or self.pipeline.device != device:
            # Loading the frozen nets must not advance the generator's dropout RNG.
            with torch.random.fork_rng(devices=[]):
                self.pipeline = frozen_pipeline(self.weights, device)

    @torch.no_grad()
    def predict_references(self, prediction, target, refs, has_bf):
        """Run the frozen teacher on one lower glyph using explicit references."""
        self._ensure_pipeline(prediction.device)
        side = target.shape[-1]
        joint_missing = getattr(self.pipeline, "joint_missing", False)
        with torch.autocast(device_type=prediction.device.type, enabled=False):
            original = _ink(target)
            generated = _ink(prediction)
            gt = cv2.resize(original, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
            gen = cv2.resize(generated, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
            wh = (side, side)
            regions = np.array(
                [polygon_mask([r["polygon"]], wh) for r in refs], dtype=np.uint8
            ).reshape(-1, SIZE, SIZE)
            anchors = regions & (gt > 0.5)
            indices = [
                j
                for j, r in enumerate(refs)
                if r["level"] == "BF" and anchors[j].any()
            ]
            sample = dict(
                gt=gt,
                gen=gen,
                refs=refs,
                wh=wh,
                regions=regions,
                anchors=anchors,
                bf_indices=np.asarray(indices, dtype=np.int64),
                bf_types=np.asarray(
                    [STROKE_IDS[refs[j]["stroke_type"]] for j in indices],
                    dtype=np.int64,
                ),
            )
            if joint_missing:
                result = self.pipeline.predict(
                    sample, include_extras=has_bf, include_local_missing=has_bf,
                    include_registration=has_bf,
                )
            else:
                result = self.pipeline.predict(sample, include_extras=has_bf)
            return sample, result

    @torch.no_grad()
    def __call__(self, prediction, target, labels, *, capture=None):
        device = prediction.device
        batch, _, height, side = prediction.shape
        if height != 2 * side or side != 448:
            raise ValueError("StrokeExtraction requires the 896 x 448 Run B canvas")
        meta = labels["stroke_reference"]
        if getattr(self, "bf_only", False):
            k = 0  # The BF-only path does not allocate or transfer four unused 448x448 JT planes.
        else:
            k = (labels["instance_valid"] if "instance_valid" in labels else meta["jt_ids"]).shape[1]
        bf = np.zeros((batch, 1, side, side), dtype=bool)
        bf_matched = np.zeros_like(bf) if getattr(self, "capture_matched", False) else None
        bf_gt = np.zeros_like(bf)
        bf_extra = np.zeros_like(bf)
        bf_missing = np.zeros_like(bf)
        bf_counts = np.zeros((batch, 2), dtype=np.int64)
        gen_parts = np.zeros((batch, k, side, side), dtype=np.uint8)
        gt_parts = np.zeros_like(gen_parts)
        matched = np.zeros((batch, k), dtype=bool)
        with torch.autocast(device_type=device.type, enabled=False):
            for i in range(batch):
                has_bf = bool(labels["has_bf"][i])
                if getattr(self, "bf_only", False) and not has_bf:
                    continue
                refs = self._references(meta, i, side)
                if not has_bf:
                    refs = [r for r in refs if r["level"] != "BF"]
                sample, result = self.predict_references(prediction[i, :, side:], target[i, :, side:], refs, has_bf)
                joint_missing = getattr(self.pipeline, "joint_missing", False)
                wh = sample["wh"]
                if capture is not None:
                    capture.append((sample, result))
                by_id = {item["gt_region_id"]: item for item in result["by_ref"]}
                gen_ink = np.zeros((SIZE, SIZE), dtype=bool)
                for r in refs:
                    item = by_id[r["id"]]
                    expected = polygon_mask([r["polygon"]], wh, wh)
                    if r["level"] == "BF":
                        bf_gt[i, 0] |= expected.astype(bool)
                        bf_counts[i, 1] += 1
                        if item["status"] == "matched":
                            bf_counts[i, 0] += 1
                            gen_ink |= item["target_mask"]
                        elif item["status"] == "missing":
                            bf_missing[i, 0] |= expected.astype(bool)
                    else:
                        slot = r["slot"]
                        gt_parts[i, slot] = expected
                        if item["status"] == "matched":
                            matched[i, slot] = True
                            gen_parts[i, slot] = polygon_mask(
                                item["target_polygons"], wh, wh
                            )
                if not has_bf:
                    continue
                bf[i, 0] = bf_gt[i, 0]
                fragments = (result["missing_segments"] if joint_missing
                             else self.pipeline.missing_segments(sample))
                missing = np.zeros_like(gen_ink)
                for item in fragments:
                    missing |= item["target_mask"]
                if joint_missing and missing.any() and gen_ink.any():
                    # The field gives each GT pixel's position in GEN. Pull back
                    # matched BF coverage so the residual stays in GT RGB coordinates.
                    covered = cv2.remap(
                        gen_ink.astype(np.uint8),
                        np.ascontiguousarray(result["gt_to_gen_xy"], dtype=np.float32),
                        None, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT,
                    ).astype(bool)
                    missing &= ~covered
                bf_missing[i, 0] |= cv2.resize(
                    missing.astype(np.uint8), wh, interpolation=cv2.INTER_NEAREST
                ).astype(bool)
                extra = np.zeros_like(gen_ink)
                for item in result["extras"]:
                    extra |= item["target_mask"]
                bf_extra[i, 0] = cv2.resize(
                    extra.astype(np.uint8), wh, interpolation=cv2.INTER_NEAREST
                ).astype(bool)
                if bf_matched is not None:
                    bf_matched[i, 0] = cv2.resize(gen_ink.astype(np.uint8), wh, interpolation=cv2.INTER_NEAREST)
                gen_ink |= missing | extra
                bf[i, 0] |= cv2.resize(
                    gen_ink.astype(np.uint8), wh, interpolation=cv2.INTER_NEAREST
                ).astype(bool)

        return Domains(
            torch.from_numpy(bf).to(device),
            torch.from_numpy(gen_parts).to(device, torch.bool),
            torch.from_numpy(gt_parts).to(device, torch.bool),
            torch.from_numpy(matched).to(device),
            torch.from_numpy(bf_gt).to(device),
            torch.from_numpy(bf_counts).to(device),
            torch.from_numpy(bf_extra).to(device),
            torch.from_numpy(bf_missing).to(device),
            torch.from_numpy(bf_matched).to(device) if bf_matched is not None else None,
        )
