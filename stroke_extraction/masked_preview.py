"""Inference for a JT training preview, in the original lower-glyph coordinates."""

import cv2
import numpy as np
import torch

from .pair import SIZE, STROKE_IDS, polygon_mask
from .regions import _boundary, _ink


def resize_mask(mask, size):
    return cv2.resize(mask.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST).astype(bool)


def _outline(mask):
    # The registration model accepts one path per source ID. Its actual query
    # mask/anchor and the GT overlay use the exact raster, including any holes.
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    rings = []
    for c in sorted(contours, key=cv2.contourArea, reverse=True):
        q = c[:, 0].astype(float) + 0.5
        if len(q) < 3:
            q = np.concatenate((q - [0.24, 0.24], (q + [0.24, 0.24])[::-1], q[:1] + [-0.24, 0.24]))
        rings.append(q.reshape(-1).tolist())
    return _boundary(rings, *mask.shape).tolist()


@torch.no_grad()
def recognize_masked_bf(teacher, gen, gt, support, refs):
    """Feed only in-mask pixels and clipped GT references to the frozen v3 teacher.

    GEN and GT are normalized native [3,448,448] tensors for the same lower
    glyph. `support` is the expanded actual patch mask intersected with valid.
    JT annotations define the caller's mask and are never recognition queries.
    """
    if gen.shape != gt.shape or tuple(gt.shape) != (3, 448, 448):
        raise ValueError("expected one native 448-square RGB glyph pair")
    scope = np.asarray(support, dtype=bool)
    if scope.shape != (448, 448) or not scope.any():
        raise ValueError("empty or invalid JT preview support")
    small = resize_mask(scope, (SIZE, SIZE))

    def ink(x):
        # Restrict before area interpolation AND at the inference resolution.
        # Modifying a visible stroke outside the removed patches cannot change
        # registration, queried anchors, predicted masks or anomaly proposals.
        native = np.where(scope, _ink(x), 0.0)
        return np.where(
            small, cv2.resize(native, (SIZE, SIZE), interpolation=cv2.INTER_AREA), 0.0
        ).astype(np.float32)

    with torch.autocast(device_type=gen.device.type, enabled=False):
        original, generated = ink(gt), ink(gen)
        kept, native_regions, regions = [], [], []
        for ref in refs:
            if ref["level"] != "BF":
                continue
            native = polygon_mask([ref["polygon"]], (448, 448), (448, 448)).astype(bool) & scope
            mask = resize_mask(native, (SIZE, SIZE)) & small
            if not (mask & (original > 0.5)).any():
                continue
            kept.append(dict(ref, polygon=_outline(native)))
            native_regions.append(native)
            regions.append(mask)
        regions = np.asarray(regions, dtype=np.uint8).reshape(-1, SIZE, SIZE)
        indices = [j for j, r in enumerate(kept) if r["level"] == "BF"]
        sample = dict(
            gt=original,
            gen=generated,
            wh=(448, 448),
            refs=kept,
            regions=regions,
            anchors=regions & (original > 0.5),
            bf_indices=np.asarray(indices, dtype=np.int64),
            bf_types=np.asarray(
                [STROKE_IDS[kept[j]["stroke_type"]] for j in indices], dtype=np.int64
            ),
            native_regions=native_regions,
        )
        if not indices:
            return sample, {"by_ref": [], "extras": [], "missing_segments": []}
        teacher._ensure_pipeline(gen.device)
        result = teacher.pipeline.predict(
            sample, include_extras=True, include_local_missing=True, include_registration=True
        )
    result = dict(result)
    by_id = {r["id"]: r for r in kept}
    rows = []
    for item in result["by_ref"]:
        ref = by_id[item["gt_region_id"]]
        row = dict(item)
        if row["status"] == "matched":
            mask = np.asarray(row["target_mask"], dtype=bool) & small
            row["target_mask"] = mask
            seen = (mask & (generated > 0.5)).any()
            if not seen:
                row.update(status="missing", expected_polygon=ref["polygon"])
                row.pop("center_shift_xy", None)
        rows.append(row)
    result["by_ref"] = rows
    for field in ("extras", "missing_segments"):
        clipped = []
        for item in result.get(field, ()):
            mask = np.asarray(item["target_mask"], dtype=bool) & small
            if mask.any():
                clipped.append(dict(item, target_mask=mask))
        result[field] = clipped
    return sample, result
