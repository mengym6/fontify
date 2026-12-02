"""Reconcile extra-ink candidates with registered reference ink on the GEN canvas."""

import cv2
import numpy as np
from scipy.spatial import cKDTree

from calliphase_io import polygon_mask


MAX_DISTANCE_PX = 2.0
MIN_CANDIDATE_SUPPORT = 0.80
NO_OWNER = -1
AMBIGUOUS = -2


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
