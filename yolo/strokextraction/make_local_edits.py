"""Generate connected ink additions and partial erasures on CalliPhase glyph pairs."""

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from pycocotools import mask as coco
from scipy.spatial import cKDTree

from calliphase_io import SIZE, polygon_mask, rows, target_ink

ADDITIONS = ("attached_spur", "shifted_neighbor", "neighbor_bridge")
REMOVALS = ("partial_gap", "phase_trim")
RECIPES = ADDITIONS + REMOVALS


def encode(mask):
    value = coco.encode(np.asfortranarray(mask, dtype=np.uint8))
    return {"size": value["size"], "counts": value["counts"].decode("ascii")}


def stroke_curve(shape, start, end, width, rng):
    alpha = np.zeros(shape, np.uint8)
    dx, dy = end - start
    length = np.hypot(dx, dy)
    control = (start + end) / 2 + rng.uniform(-0.16, 0.16) * np.array([-dy, dx])
    for t in np.linspace(0, 1, max(10, int(2 * length))):
        center = (1 - t) ** 2 * start + 2 * (1 - t) * t * control + t * t * end
        radius = max(1.0, width * (1 - 0.58 * t))
        cv2.circle(
            alpha,
            tuple(np.rint(center * 16).astype(int)),
            round(radius * 16),
            255,
            -1,
            cv2.LINE_AA,
            shift=4,
        )
    return alpha


def add_ink(gray, recipe, rng):
    ink = (gray < 128).astype(np.uint8)
    _, components, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    bounds = cv2.morphologyEx(ink, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    pts = np.column_stack(np.nonzero(bounds & ink))[:, ::-1].copy()
    if len(pts) < 4:
        return None
    tree = cKDTree(pts)
    for _ in range(70):
        start = pts[rng.integers(len(pts))]
        a = components[start[1], start[0]]
        if stats[a, cv2.CC_STAT_AREA] < 75:
            continue
        width = rng.uniform(2.5, 6.5)
        layer = None
        if recipe == "attached_spur":
            phi = rng.uniform(0, 2 * np.pi)
            end = start + rng.uniform(17, 46) * np.array([np.cos(phi), np.sin(phi)])
            layer = stroke_curve(gray.shape, start, end, width, rng)
            intended = {int(a)}
        else:
            near = pts[tree.query_ball_point(start, 42)]
            near = near[(components[near[:, 1], near[:, 0]] != a)]
            if not len(near):
                continue
            ds = np.linalg.norm(near - start, axis=1)
            end = near[ds.argmin()]
            if not 10 <= ds.min() <= 42:
                continue
            b = components[end[1], end[0]]
            if stats[b, cv2.CC_STAT_AREA] < 65:
                continue
            intended = {int(a), int(b)} if recipe == "neighbor_bridge" else {int(b)}
            if recipe == "neighbor_bridge":
                layer = stroke_curve(gray.shape, start, end, width, rng)
            else:
                # Duplicate a real fragment of A at the edge of nearby B. Keep A present.
                patch = np.zeros_like(gray)
                cv2.circle(patch, tuple(start), int(rng.integers(12, 25)), 255, -1)
                patch = np.where((components == a) & (patch > 0), 255 - gray, 0).astype(np.uint8)
                delta = end - start + rng.integers(-3, 4, size=2)
                layer = cv2.warpAffine(
                    patch, np.float32([[1, 0, delta[0]], [0, 1, delta[1]]]), gray.shape[::-1]
                )
        out = np.minimum(gray, np.uint8(255 - layer.astype(float) * rng.uniform(0.86, 1.0)))
        added = (out < 128) & (ink == 0)
        if not 55 <= added.sum() <= 1450 or not (layer[ink > 0] > 128).any():
            continue
        # Check topology after compositing. A spur touches exactly one original ink
        # component; a bridge joins the two intended components across a genuine gap.
        n, cc, st, _ = cv2.connectedComponentsWithStats(added.astype(np.uint8), 8)
        if n < 2 or st[1:, 4].max() < 0.90 * added.sum():
            continue
        main = cc == (1 + st[1:, 4].argmax())
        attached = set(
            np.unique(components[cv2.dilate(main.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0])
        ) - {0}
        if attached != intended:
            continue
        return out, {
            "source_component": int(a),
            "touched_components": sorted(map(int, attached)),
            "origin_xy": start.tolist(),
            "end_xy": end.tolist(),
        }
    return None


def remove_ink(gray, pair, recipe, rng):
    ink = gray < 128
    _, components, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), 8)
    refs = [
        r
        for r in pair["inputs"]["ref_regions"]
        if r["level"] == "BF" and (recipe == "partial_gap" or r["phase"] in ("起笔", "收笔"))
    ]
    for j in rng.permutation(len(refs))[:40]:
        ref = refs[j]
        region = polygon_mask([ref["polygon"]], gray.shape[::-1], gray.shape[::-1]).astype(bool)
        yy, xx = np.nonzero(region & ink)
        if len(yy) < 65:
            continue
        i = rng.integers(len(xx))
        xy = (int(xx[i]), int(yy[i]))
        k = components[xy[1], xy[0]]
        part = region & (components == k)
        area = int(part.sum())
        if area < 55 or stats[k, 4] < 1.55 * area:
            continue
        if recipe == "phase_trim" and rng.random() < 0.55:
            # Remove one terminal BF phase of a longer connected stroke/glyph.
            erase = cv2.dilate(part.astype(np.uint8), np.ones((5, 5), np.uint8))
            mode = "terminal_phase"
        else:
            erase = np.zeros_like(gray)
            rad = rng.uniform(0.34, 0.66) * np.sqrt(area)
            cv2.ellipse(
                erase,
                xy,
                (max(3, round(rad)), max(3, round(rad * rng.uniform(0.28, 0.65)))),
                rng.uniform(0, 180),
                0,
                360,
                1,
                -1,
            )
            mode = "local_notch" if recipe == "partial_gap" else "terminal_clip"
        erase &= cv2.dilate((components == k).astype(np.uint8), np.ones((3, 3), np.uint8))
        taken = int((part & (erase > 0)).sum())
        if taken < 48 or taken > 0.53 * stats[k, 4]:
            continue
        if mode != "terminal_phase" and not 0.14 <= taken / area <= 0.68:
            continue
        out = gray.copy()
        # A one-pixel feather preserves antialiasing at the cut.
        alpha = cv2.GaussianBlur(erase.astype(np.float32), (3, 3), 0.52)
        bg = float(np.percentile(gray, 90))
        out[:] = np.rint(gray * (1 - alpha) + bg * alpha).astype(np.uint8)
        if mode == "terminal_phase" and (part & (out < 128)).any():
            continue
        return out, dict(
            ref_id=ref["id"], mode=mode, prior_phase_pixels=area, removed_phase_pixels=taken
        )
    return None


def instance(mask, pixel_mask, id_):
    y, x = np.nonzero(mask)
    box = [int(x.min()), int(y.min()), int(x.max() + 1), int(y.max() + 1)]
    x0, y0, x1, y1 = box
    return dict(
        target_id=id_,
        gt_region_id=None,
        status="extra",
        unit="stroke_segment",
        stroke_type=None,
        state_valid=True,
        box_valid=True,
        target_box=box,
        target_polygon=[[x0, y0], [x1, y0], [x1, y1], [x0, y1]],
        target_ink_rle=encode(pixel_mask),
    )


def make_pair(root, dest, parent, recipe, rng):
    gray = cv2.imread(str(root / parent["inputs"]["target_image"]), 0)
    result = add_ink(gray, recipe, rng) if recipe in ADDITIONS else remove_ink(gray, parent, recipe, rng)
    if result is None:
        return []
    edited, edit = result

    def h(img):
        return cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_AREA) < 127.5

    old, new = h(gray), h(edited)
    gt = cv2.imread(str(root / parent["inputs"]["gt_image"]), 0)
    positive = (new & ~old) if recipe in ADDITIONS else (~new & old & h(gt))
    if positive.sum() < 12:
        return []
    native = (
        (edited < 128) & (gray >= 128)
        if recipe in ADDITIONS
        else (gray < 128) & (edited >= 128) & (gt < 128)
    )
    if not native.any():
        return []
    row = copy.deepcopy(parent)
    rid = f"{parent['pair_id']}-{recipe}"
    row["pair_id"] = rid
    path = Path("edits") / (rid + ".png")
    ok, png = cv2.imencode(".png", edited)
    if not ok:
        raise ValueError(path)
    field = row["inputs"]
    field["target_image"] = str(path)
    lab = row["supervision"]
    lab["extras"] = []
    byid = {a["id"]: a for a in field["ref_regions"]}
    for v in lab["by_ref"]:
        if not (v["status"] == "matched" and v["box_valid"] and v["state_valid"]):
            continue
        if byid[v["gt_region_id"]]["level"] != "BF":
            continue
        prior = target_ink(dict(wh=field["target_size_wh"], gen=old), v)
        retained = prior & new
        if prior.any() and not retained.any():
            v.update(
                status="missing",
                target_box=None,
                target_polygon=None,
                expected_box=byid[v["gt_region_id"]]["box"],
                box_valid=False,
            )
            v.pop("target_polygons", None)
        elif (
            recipe in ADDITIONS
            and (target_ink(dict(wh=field["target_size_wh"], gen=new), v) & ~old).any()
        ):
            v["target_ink_rle"] = encode(retained)
    item = instance(native, positive, rid + ":1")
    if recipe in ADDITIONS:
        lab["extras"] = [item]
    else:
        lab["missing_segments"] = [dict(item, gt_region_id=edit["ref_id"], status="missing_segment")]
    lab["extra_negatives"] = "full_canvas_known"
    row["provenance"] = dict(
        row["provenance"],
        recipe=recipe,
        parent_pair_id=parent["pair_id"],
        target_sha256=hashlib.sha256(png.tobytes()).hexdigest(),
        local_edit=edit,
    )
    (dest / path).write_bytes(png.tobytes())
    return [row]


def reverse_pair(row):
    # This training view presents the erased glyph as reference and asks for local
    # additions on GT. At inference the same view is available without any labels.
    x = copy.deepcopy(row)
    x["pair_id"] += "-reverse"
    f = x["inputs"]
    f["gt_image"], f["target_image"] = f["target_image"], f["gt_image"]
    f["ref_regions"] = []
    lab = x["supervision"]
    lab["coverage"] = {"BF": "absent", "JT": "absent"}
    lab["by_ref"] = []
    lab["extras"] = [dict(e, gt_region_id=None, status="extra") for e in lab.pop("missing_segments")]
    x["provenance"]["recipe"] = "reverse_local_loss"
    x["provenance"].pop("target_sha256", None)
    return x


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--source", type=Path, required=True)
    arg.add_argument("--out", type=Path, required=True)
    arg.add_argument("--per-recipe", type=int, default=128)
    arg.add_argument("--challenge-count", type=int, default=20)
    a = arg.parse_args()
    source = a.source.resolve()
    out = a.out.resolve()
    if out.exists():
        raise FileExistsError(out)
    rng = np.random.default_rng(20261202)
    cv2.setNumThreads(1)
    with TemporaryDirectory(dir=out.parent, prefix=".local-edits-") as tmp:
        dest = Path(tmp) / out.name
        dest.mkdir()
        (dest / "edits").mkdir()
        for name in ("images", "test.jsonl", "classes.json", "sources.jsonl"):
            (dest / name).symlink_to(os.path.relpath(source / name, out))
        for split, limit in [("train", a.per_recipe), ("test", a.challenge_count)]:
            originals = rows(source / (split + ".jsonl"))
            fresh = []
            for recipe in RECIPES:
                allowed = (
                    ["appearance"]
                    if recipe in REMOVALS
                    else ["appearance", "component_warp", "phase_shape", "phase_shift"]
                )
                pool = [
                    r
                    for r in originals
                    if r["domain"] == "synthetic_gen"
                    and r["provenance"]["recipe"] in allowed
                    and any(v["level"] == "BF" for v in r["inputs"]["ref_regions"])
                ]
                used = set()
                for i in rng.permutation(len(pool)):
                    row = pool[i]
                    if row["source_id"] in used:
                        continue
                    one = make_pair(source, dest, row, recipe, rng)
                    if one:
                        used.add(row["source_id"])
                        fresh.extend(one)
                    if len(used) == limit:
                        break
                if len(used) < limit:
                    raise RuntimeError(f"{split} {recipe}: only {len(used)}/{limit}")
            if split == "train":
                fresh += [reverse_pair(r) for r in fresh if r["provenance"]["recipe"] in REMOVALS]
                for category in sorted({r["provenance"]["recipe"] for r in originals}):
                    pool = [r for r in originals if r["provenance"]["recipe"] == category]
                    fresh.extend(pool[i] for i in rng.permutation(len(pool))[:40])
            rng.shuffle(fresh)
            fname = "train.jsonl" if split == "train" else "challenge.jsonl"
            with (dest / fname).open("w") as stream:
                for r in fresh:
                    stream.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
            print(fname, len(fresh), flush=True)
        dest.rename(out)


if __name__ == "__main__":
    main()
