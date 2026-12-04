"""Reconcile extra-ink candidates with registered reference ink on the GEN canvas."""

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .calliphase_io import mask_iou, matched_ink_geometry, polygon_mask


MAX_DISTANCE_PX = 2.0
MIN_CANDIDATE_SUPPORT = 0.80
NO_OWNER = -1
AMBIGUOUS = -2


def review_missing_stages(sample, warped, raw_masks, by_ref, extras):
    """Recheck a rejected BF against its own prior after extra attribution is final."""
    indices = sample["bf_indices"]
    rejected = [(k, i) for k, i in enumerate(indices) if by_ref[i]["status"] == "missing"]
    if not rejected:
        return
    priors = warped > 0.5
    visible = sample["gen"] > 0.5
    reserved = np.zeros_like(visible)
    for extra in extras:
        reserved |= extra["target_mask"]

    for k, i in rejected:
        mask = raw_masks[i]
        area = np.count_nonzero(mask)
        if not area or (mask & reserved).any():
            continue
        ink_fraction = np.count_nonzero(mask & visible) / area
        if ink_fraction < 0.80:
            continue
        own = mask_iou(mask, priors[k])
        if own < 0.50:
            continue
        rival = max((mask_iou(mask, prior) for j, prior in enumerate(priors) if j != k), default=0.0)
        if own <= rival:
            continue
        item = by_ref[i]
        item.pop("expected_polygon", None)
        item.update(matched_ink_geometry(mask, sample["anchors"][i], sample["wh"]))
        item.update(status="matched", presence_review={
            "head_status": "missing", "ink_fraction": float(ink_fraction),
            "own_prior_iou": float(own), "best_other_prior_iou": float(rival),
        })


def _near_registered_ink(grid_xy, ink, candidate_xy):
    """Query distances to the projected pixel centers, before any raster rounding."""
    points = grid_xy[ink]
    points = points[np.isfinite(points).all(axis=1)]
    if not len(points):
        return np.zeros(len(candidate_xy), dtype=bool)
    distances, _ = cKDTree(points).query(candidate_xy)
    return distances <= MAX_DISTANCE_PX


def _vote(owners, supported, ref_index):
    previous = owners[supported]
    owners[supported] = np.where(previous == NO_OWNER, ref_index, AMBIGUOUS)


def _components(mask):
    count, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    for label in range(1, count):
        yield labels == label


def _near_gen_ink(ink, mapped_xy):
    """Look for observed GEN ink near the forward-mapped GT pixel centers."""
    y, x = np.nonzero(ink)
    supported = np.zeros(len(mapped_xy), dtype=bool)
    inside = (np.isfinite(mapped_xy).all(axis=1) & (mapped_xy >= 0).all(axis=1)
              & (mapped_xy <= [ink.shape[1] - 1, ink.shape[0] - 1]).all(axis=1))
    if len(x) and inside.any():
        distances, _ = cKDTree(np.column_stack((x, y))).query(mapped_xy[inside])
        supported[inside] = distances <= MAX_DISTANCE_PX
    return supported


def missing_residuals(sample, grid_xy, by_ref, candidates):
    """Yield (raw candidate, retained GT mask) using the forward GT→GEN field."""
    if not candidates:
        return
    yy, xx = np.nonzero(np.logical_or.reduce([v["target_mask"] for v in candidates]))
    mapped = grid_xy[yy, xx]
    visible = sample["gen"] > 0.5
    global_support = _near_gen_ink(visible, mapped)
    owners = np.zeros(len(xx), dtype=np.int32)
    same_id = np.zeros(len(xx), dtype=bool)
    observed = {q["gt_region_id"]: q for q in by_ref}
    for i in sample["bf_indices"]:
        inside = sample["anchors"][i][yy, xx].astype(bool)
        if not inside.any():
            continue
        owners[inside] += 1
        ref = observed[sample["refs"][i]["id"]]
        if ref["status"] == "matched" and ref["target_mask"] is not None:
            same_id[inside] |= _near_gen_ink(visible & ref["target_mask"], mapped[inside])
    support = np.zeros_like(visible)
    support[yy, xx] = global_support & ((owners == 0) | ((owners == 1) & same_id))
    # The tolerance also reaches across thin, genuine gaps. Only remove a candidate
    # if a majority of its mapped centers actually land on visible GEN ink.
    center_ink = np.zeros_like(visible)
    usable = support[yy, xx]
    gx, gy = np.rint(mapped[usable]).astype(np.intp).T
    center_ink[yy[usable], xx[usable]] = visible[gy, gx]
    # A local erasure can bend the field onto an already existing neighbour.
    # For an actually emptied location, seek independent evidence of ink gained
    # near its mapped destination before accepting displacement as an explanation.
    emptied = (sample["gt"] > 0.5) & ~visible
    gained = visible & (sample["gt"] <= 0.5)
    moved_to_new_ink = np.zeros_like(visible)
    moved_to_new_ink[yy[usable], xx[usable]] = _near_gen_ink(gained, mapped[usable])
    for item in candidates:
        original = item["target_mask"]
        area = np.count_nonzero(original)
        if (np.count_nonzero(original & support) < MIN_CANDIDATE_SUPPORT * area
                or np.count_nonzero(original & center_ink) * 2 <= area
                or ((original & emptied).any() and not (original & moved_to_new_ink).any())):
            yield item, original
            continue
        for patch in _components(original & ~support):
            if patch.sum() >= 5:  # Same minimum observable component size as the reverse head.
                yield item, patch


def reconcile_registered_ink(sample, grid_xy, masks, presence, extras, jt_polygons):
    """Return BF masks, residual extras and attributed/ambiguous registered ink.

    grid_xy[y, x] gives the GEN position of a GT pixel center in network pixels.
    jt_polygons contains matched JT boundaries in the original image coordinates.
    Each reconsidered candidate is partitioned on its actual GEN pixels.
    """
    updated = masks.copy()
    if not extras or grid_xy is None:
        return updated, list(extras), []

    candidates = np.logical_or.reduce([e["target_mask"] for e in extras])
    y, x = np.nonzero(candidates)
    if not len(y):
        return updated, list(extras), []
    xy = np.column_stack((x, y))
    supported = np.zeros_like(candidates)
    supported[y, x] = _near_registered_ink(grid_xy, sample["gt"] > 0.5, xy)

    reconsider = []
    for extra in extras:
        mask = np.asarray(extra["target_mask"], dtype=bool)
        area = int(mask.sum())
        covered = np.count_nonzero(supported & mask)
        reconsider.append(area > 0 and covered >= MIN_CANDIDATE_SUPPORT * area)
    if not any(reconsider):
        return updated, list(extras), []

    # Keep the semantic evidence independent of assignments made below.
    y, x = np.nonzero(supported)
    xy = np.column_stack((x, y))
    bf_owner = np.full(len(xy), NO_OWNER, dtype=np.int32)
    observed_owner = bf_owner.copy()
    jt_owner = bf_owner.copy()
    contact = {}
    visible = sample["gen"] > 0.5
    kernel = np.ones((3, 3), dtype=np.uint8)
    for i, ref in enumerate(sample["refs"]):
        near = _near_registered_ink(grid_xy, sample["anchors"][i].astype(bool), xy)
        if ref["level"] == "BF":
            _vote(bf_owner, near, i)
            if presence[i] is not None and presence[i] >= 0.5:
                observed = np.asarray(masks[i], dtype=bool) & visible
                _vote(observed_owner, observed[y, x], i)
                if observed.any():
                    contact[i] = cv2.dilate(observed.astype(np.uint8), kernel).astype(bool)
        elif ref["level"] == "JT" and ref["id"] in jt_polygons:
            footprint = polygon_mask([jt_polygons[ref["id"]]], sample["wh"],
                                     raster_wh=(visible.shape[1], visible.shape[0]))
            _vote(jt_owner, near & (footprint[y, x] > 0), i)

    bf_map = np.full(visible.shape, NO_OWNER, dtype=np.int32)
    jt_map = bf_map.copy()
    agrees = (observed_owner == NO_OWNER) | (observed_owner == bf_owner)
    bf_map[y, x] = np.where(agrees, bf_owner, AMBIGUOUS)
    jt_map[y, x] = jt_owner
    remaining_extras, registered = [], []
    for index, (extra, eligible) in enumerate(zip(extras, reconsider)):
        if not eligible:
            remaining_extras.append(extra)
            continue
        original = np.asarray(extra["target_mask"], dtype=bool)
        pending = original & supported
        for i in np.unique(bf_map[pending]):
            if i not in contact:
                continue
            # Each recovered patch needs an observed same-ID seed. A previous repair
            # cannot act as the seed for a second candidate or a disconnected island.
            for patch in _components(pending & (bf_map == i)):
                if np.any(patch & contact[i]):
                    updated[i] |= patch
                    registered.append(dict(
                        status="registered", level="BF", gt_region_id=sample["refs"][i]["id"],
                        source_extra_index=index, target_mask=patch,
                    ))
                    pending &= ~patch
        # A JT match identifies the component only; preserve its existing polygon.
        for i in np.unique(jt_map[pending]):
            if i >= 0:
                patch = pending & (jt_map == i)
                registered.append(dict(
                    status="registered", level="JT", gt_region_id=sample["refs"][i]["id"],
                    source_extra_index=index, target_mask=patch,
                ))
                pending &= ~patch
        if pending.any():
            registered.append(dict(status="unresolved", level=None, gt_region_id=None,
                                   source_extra_index=index, target_mask=pending))
        for patch in _components(original & ~supported):
            remaining_extras.append(dict(extra, target_mask=patch, source_extra_index=index))
    return updated, remaining_extras, registered
