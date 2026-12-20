"""Four-source unified dataset loader (CP / FONT / BCSS / MMH) with logical root mapping
and A5 local mask dilation & patch projection."""

import json
from pathlib import Path
import random
import re

import cv2
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from data.dual_dataset import fixed_augmentation_seed
from data.v7_dataset import BF_MASK_REGIONS, _normalize, background_pixel_mask
from data.v7_sampler import Draw
from data.v9_sampler import TASK_TO_MASK_KIND, V9Draw

DEFAULT_PATCH_BUDGET_RANGE = (0.163, 0.258)
DEFAULT_PATCH_BUDGET_MEDIAN = 0.205
DEFAULT_DILATIONS_PX = (0, 4, 8)
DEFAULT_INK_THRESHOLD = 128

_ALIAS_BRACKET_RE = re.compile(r"^(?:\$\{([A-Za-z0-9_]+)\}|<([A-Za-z0-9_]+)>)[/\\](.+)$")


def load_v9_roots(roots_spec=None, *, pkg_root=None):
    """Parse `--v9-roots` (None, dict, JSON file path, or inline JSON string) into alias->Path."""
    mapping = {}
    if roots_spec is not None:
        if isinstance(roots_spec, dict):
            raw = dict(roots_spec)
        elif isinstance(roots_spec, Path):
            raw = json.loads(roots_spec.read_text(encoding="utf-8"))
        elif isinstance(roots_spec, str):
            text = roots_spec.strip()
            if text.startswith("{"):
                raw = json.loads(text)
            else:
                raw = json.loads(Path(text).read_text(encoding="utf-8"))
        else:
            raise TypeError(f"Unsupported roots_spec type: {type(roots_spec)}")
        if not isinstance(raw, dict):
            raise ValueError("v9 roots JSON must decode to a dict of alias -> directory path")
        if isinstance(raw.get("roots"), dict):
            raw = raw["roots"]
        for k, v in raw.items():
            if v is not None:
                mapping[str(k)] = Path(v)
    if pkg_root is not None and "pkg_root" not in mapping:
        mapping["pkg_root"] = Path(pkg_root)
    return mapping


def resolve_v9_path(ref, roots, *, default_alias="pkg_root"):
    """Resolve a manifest path reference using logical root aliases (no hardcoded abs paths)."""
    if ref is None:
        return None
    if isinstance(ref, dict):
        if "npz_path" in ref:
            return resolve_v9_path(ref["npz_path"], roots, default_alias=default_alias)
        alias = ref.get("root") or ref.get("alias") or default_alias
        rel = ref.get("rel") if "rel" in ref else ref.get("path")
        if not rel or not isinstance(rel, str):
            raise ValueError(f"Malformed dict path reference: {ref!r}")
        if Path(rel).is_absolute():
            raise ValueError(f"Absolute path not permitted inside v9 manifest reference: {ref!r}")
        if alias not in roots:
            raise KeyError(f"Unmapped logical root alias {alias!r}; available={sorted(roots)}")
        return roots[alias] / rel

    if not isinstance(ref, str) or not ref.strip():
        raise ValueError(f"Invalid v9 path reference: {ref!r}")
    ref = ref.strip()
    if ref.startswith("/") or (len(ref) >= 2 and ref[1] == ":" and ref[0].isalpha() and ref[0] not in roots):
        raise ValueError(f"Hardcoded absolute path not permitted in v9 manifest: {ref!r}")

    # Format 1: "alias://rel/path"
    if "://" in ref:
        alias, rel = ref.split("://", 1)
        if alias not in roots:
            raise KeyError(f"Unmapped logical root alias {alias!r}; available={sorted(roots)}")
        return roots[alias] / rel.lstrip("/")

    # Format 2: "${alias}/rel/path" or "<alias>/rel/path"
    m = _ALIAS_BRACKET_RE.match(ref)
    if m:
        alias = m.group(1) or m.group(2)
        rel = m.group(3)
        if alias not in roots:
            raise KeyError(f"Unmapped logical root alias {alias!r}; available={sorted(roots)}")
        return roots[alias] / rel

    # Format 3: "alias:rel/path" (when alias is a known root key)
    if ":" in ref:
        alias, rel = ref.split(":", 1)
        if alias in roots:
            return roots[alias] / rel.lstrip("/")

    # Format 4: "alias/rel/path" (leading segment is a known root key)
    head, sep, tail = ref.partition("/")
    if sep and head in roots:
        return roots[head] / tail

    # Format 5: package-relative path (e.g. "assets/bcss/images/000091.png")
    if default_alias not in roots:
        raise KeyError(f"Default root alias {default_alias!r} missing from roots={sorted(roots)}")
    return roots[default_alias] / ref


def load_rgb_white_bg_pad_bicubic(path, size=448):
    """A2 compliant adapter: alpha-composite on white, pad to square (no crop), BICUBIC resize."""
    with Image.open(path) as im:
        if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
            rgba = im.convert("RGBA")
            bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            im = Image.alpha_composite(bg, rgba).convert("RGB")
        else:
            im = im.convert("RGB")
    w, h = im.size
    if w != h:
        side = max(w, h)
        square = Image.new("RGB", (side, side), (255, 255, 255))
        square.paste(im, ((side - w) // 2, (side - h) // 2))
        im = square
    if im.size != (size, size):
        im = im.resize((size, size), Image.Resampling.BICUBIC)
    return im


def _blank_white_pil(size=448):
    return Image.new("RGB", (size, size), (255, 255, 255))


def _dilate_bool(mask_bool, radius):
    if radius <= 0:
        return mask_bool
    ksize = 2 * int(radius) + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    return cv2.dilate(mask_bool.astype(np.uint8), kernel) > 0


def project_mask_to_patches_a5(
    union_mask,
    glyph_ink,
    *,
    patch_size=16,
    coverage_threshold=0.1,
    dilations=DEFAULT_DILATIONS_PX,
    target_patch_ratio=DEFAULT_PATCH_BUDGET_MEDIAN,
):
    """Project a 448x448 binary stroke/region union to a 28x28 patch mask per A5.

    Tries dilations in `dilations` (default [0, 4, 8] px), maps 16x16 blocks with coverage
    > `coverage_threshold` to True, rejects candidates that wipe out the selected thin stroke
    or leave zero visible/hidden glyph ink, and chooses the valid candidate closest to
    `target_patch_ratio`. Returns `(patches_2d, stats)` or `None` if all dilations fail.
    """
    h, w = union_mask.shape
    if h != w or h % patch_size != 0:
        raise ValueError(f"Expected square mask divisible by {patch_size}, got {union_mask.shape}")
    grid = h // patch_size
    total_ink = int(glyph_ink.sum())
    if total_ink <= 0 or not union_mask.any():
        return None

    best = None
    best_dist = float("inf")
    for d in dilations:
        dil = _dilate_bool(union_mask, int(d))
        cov = dil.reshape(grid, patch_size, grid, patch_size).mean(axis=(1, 3))
        patches = cov > coverage_threshold
        if not patches.any() or patches.all():
            continue
        patch_px = np.repeat(np.repeat(patches, patch_size, axis=0), patch_size, axis=1)
        orig_covered = int((union_mask & patch_px).sum())
        if orig_covered <= 0:
            continue
        hidden_ink = int((glyph_ink & patch_px).sum())
        visible_ink = int((glyph_ink & ~patch_px).sum())
        if hidden_ink <= 0 or visible_ink <= 0:
            continue
        patch_ratio = float(patches.mean())
        dist = abs(patch_ratio - float(target_patch_ratio))
        if dist < best_dist:
            best_dist = dist
            best = (
                patches.astype(bool),
                dict(
                    dilation_px=int(d),
                    masked_patch_ratio=patch_ratio,
                    hidden_ink_ratio=hidden_ink / total_ink,
                    visible_ink_ratio=visible_ink / total_ink,
                    hidden_ink_px=hidden_ink,
                    visible_ink_px=visible_ink,
                    fallback_used="none",
                ),
            )
    return best


def _fallback_minimal_ink_patch_subset(glyph_ink, *, patch_size=16, target_patch_ratio=DEFAULT_PATCH_BUDGET_MEDIAN):
    """Last-resort deterministic split over foreground ink patches when >=2 ink patches exist."""
    h, w = glyph_ink.shape
    grid = h // patch_size
    total_ink = int(glyph_ink.sum())
    if total_ink <= 0:
        return None
    ink_patches = glyph_ink.reshape(grid, patch_size, grid, patch_size).any(axis=(1, 3))
    coords = np.argwhere(ink_patches)
    n_ink_p = int(coords.shape[0])
    if n_ink_p < 2:
        return None
    anchor_idx = random.randrange(n_ink_p)
    ay, ax = int(coords[anchor_idx, 0]), int(coords[anchor_idx, 1])
    order = sorted(
        range(n_ink_p),
        key=lambda j: (
            (int(coords[j, 0]) - ay) ** 2 + (int(coords[j, 1]) - ax) ** 2,
            int(coords[j, 0]),
            int(coords[j, 1]),
        ),
    )
    k = max(1, min(n_ink_p - 1, int(round(float(target_patch_ratio) * grid * grid))))
    patches = np.zeros((grid, grid), dtype=bool)
    for j in order[:k]:
        patches[int(coords[j, 0]), int(coords[j, 1])] = True
    if not patches.any() or patches.all():
        return None
    patch_px = np.repeat(np.repeat(patches, patch_size, axis=0), patch_size, axis=1)
    hidden_ink = int((glyph_ink & patch_px).sum())
    visible_ink = int((glyph_ink & ~patch_px).sum())
    if hidden_ink <= 0 or visible_ink <= 0:
        return None
    return (
        patches,
        dict(
            dilation_px=0,
            masked_patch_ratio=float(patches.mean()),
            hidden_ink_ratio=hidden_ink / total_ink,
            visible_ink_ratio=visible_ink / total_ink,
            hidden_ink_px=hidden_ink,
            visible_ink_px=visible_ink,
            fallback_used="minimal_ink_patch_subset",
        ),
    )


def make_font_patch_mask(
    target_pil,
    *,
    patch_size=16,
    target_ratio_range=DEFAULT_PATCH_BUDGET_RANGE,
    ink_threshold=DEFAULT_INK_THRESHOLD,
    record_id="",
):
    """Generate 1-3 contiguous rectangles on the lower 28x28 grid for FONT PATCH.

    Guarantees at least one ink pixel is hidden and at least one ink pixel stays visible,
    while matching CP training BF masked patch ratio (median ~20.5%). For ultra-sparse glyphs
    whose <128 pixels occupy <2 patches, deterministically relaxes the anti-aliased ink
    threshold (180 -> 220 -> 245) while ensuring dark core ink is masked.
    """
    gray = np.asarray(target_pil.convert("L"))
    h, w = gray.shape
    grid = h // patch_size
    glyph_ink = gray < ink_threshold
    total_ink = int(glyph_ink.sum())
    ink_patches = glyph_ink.reshape(grid, patch_size, grid, patch_size).any(axis=(1, 3))
    ys, xs = np.nonzero(ink_patches)

    if total_ink <= 0 or ys.size < 2:
        for thr in (180, 220, 245):
            if thr <= ink_threshold:
                continue
            relaxed_ink = gray < thr
            tot_r = int(relaxed_ink.sum())
            if tot_r <= 0:
                continue
            r_patches = relaxed_ink.reshape(grid, patch_size, grid, patch_size).any(axis=(1, 3))
            rys, rxs = np.nonzero(r_patches)
            if rys.size < 2:
                continue
            patches = np.zeros((grid, grid), dtype=bool)
            if total_ink > 0 and 0 < ys.size < rys.size:
                patches[ink_patches] = True
            else:
                patches[int(rys[0]), int(rxs[0])] = True
            if not patches.any() or patches.all():
                continue
            patch_px = np.repeat(np.repeat(patches, patch_size, axis=0), patch_size, axis=1)
            hid_r = int((relaxed_ink & patch_px).sum())
            vis_r = int((relaxed_ink & ~patch_px).sum())
            if hid_r > 0 and vis_r > 0:
                return patches, dict(
                    masked_patch_ratio=float(patches.mean()),
                    hidden_ink_ratio=hid_r / tot_r,
                    visible_ink_ratio=vis_r / tot_r,
                    fallback_used=f"relaxed_ink_threshold_{thr}",
                    ink_threshold_used=int(thr),
                )
        raise RuntimeError(
            f"FONT target glyph has <2 ink patches even after fallback "
            f"(record_id={record_id}, ink_{ink_threshold}={total_ink}, patches={int(ys.size)})"
        )

    lo, hi = target_ratio_range
    target_n = max(1, min(grid * grid - 1, int(round(random.uniform(lo, hi) * grid * grid))))

    def check_valid(patches):
        if not patches.any() or patches.all():
            return None
        patch_px = np.repeat(np.repeat(patches, patch_size, axis=0), patch_size, axis=1)
        hid = int((glyph_ink & patch_px).sum())
        vis = int((glyph_ink & ~patch_px).sum())
        if hid > 0 and vis > 0:
            return hid, vis
        return None

    best_mask = None
    best_stats = None
    best_err = float("inf")
    n_ink_p = ys.size
    for _ in range(48):
        patches = np.zeros((grid, grid), dtype=bool)
        n_rects = random.choice((1, 1, 2, 2, 3))
        per_rect = max(1, target_n // n_rects)
        for _r in range(n_rects):
            anchor = random.randrange(n_ink_p)
            cy, cx = int(ys[anchor]), int(xs[anchor])
            aspect = random.uniform(0.45, 2.2)
            rh = max(1, min(grid, int(round((per_rect * aspect) ** 0.5))))
            rw = max(1, min(grid, int(round(per_rect / max(rh, 1)))))
            y0 = max(0, min(grid - rh, cy - random.randint(0, rh - 1)))
            x0 = max(0, min(grid - rw, cx - random.randint(0, rw - 1)))
            patches[y0 : y0 + rh, x0 : x0 + rw] = True
            if int(patches.sum()) >= target_n:
                break
        res = check_valid(patches)
        if res is None:
            continue
        hid, vis = res
        err = abs(int(patches.sum()) - target_n)
        if err < best_err:
            best_err = err
            best_mask = patches
            best_stats = dict(
                masked_patch_ratio=float(patches.mean()),
                hidden_ink_ratio=hid / total_ink,
                visible_ink_ratio=vis / total_ink,
                fallback_used="none",
            )
            if err <= max(8, int(0.03 * grid * grid)):
                break

    if best_mask is not None:
        return best_mask, best_stats

    # Deterministic contiguous fallback: split ink patch bbox in half along longer axis.
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    patches = np.zeros((grid, grid), dtype=bool)
    if (y1 - y0) >= (x1 - x0) and (y1 - y0) >= 2:
        patches[y0 : y0 + (y1 - y0) // 2, x0:x1] = True
    elif (x1 - x0) >= 2:
        patches[y0:y1, x0 : x0 + (x1 - x0) // 2] = True
    else:
        patches[int(ys[0]), int(xs[0])] = True
    res = check_valid(patches)
    if res is not None:
        hid, vis = res
        return patches, dict(
            masked_patch_ratio=float(patches.mean()),
            hidden_ink_ratio=hid / total_ink,
            visible_ink_ratio=vis / total_ink,
            fallback_used="bbox_split",
        )
    # Single ink patch fallback (guaranteed valid because ys.size >= 2).
    patches = np.zeros((grid, grid), dtype=bool)
    patches[int(ys[0]), int(xs[0])] = True
    res = check_valid(patches)
    if res is None:
        raise RuntimeError(
            f"Failed to construct valid contiguous PATCH mask with visible & hidden ink (record_id={record_id})"
        )
    hid, vis = res
    return patches, dict(
        masked_patch_ratio=float(patches.mean()),
        hidden_ink_ratio=hid / total_ink,
        visible_ink_ratio=vis / total_ink,
        fallback_used="single_ink_patch",
    )


def _to_bool_3d(arr, size):
    arr = np.asarray(arr)
    if arr.ndim == 2:
        arr = arr[None, :, :]
    if arr.ndim != 3:
        raise ValueError(f"Expected 2D or 3D mask array, got shape {arr.shape}")
    if arr.dtype == bool:
        out = arr
    elif np.issubdtype(arr.dtype, np.integer) and int(arr.max(initial=0)) > 1:
        out = arr >= DEFAULT_INK_THRESHOLD
    else:
        out = arr > 0
    if out.shape[1:] != (size, size):
        resized = [
            cv2.resize(layer.astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST) > 0
            for layer in out
        ]
        out = np.stack(resized, axis=0) if resized else np.zeros((0, size, size), dtype=bool)
    return out


def _load_npz_candidates(npz_path, *, task=None, size=448):
    """Load candidate binary masks `(K, size, size)` from a BCSS or MMH `.npz` file."""
    task_l = str(task or "").lower()
    with np.load(npz_path, allow_pickle=False) as data:
        keys = list(data.files)
        if task_l == "stroke" and "stroke_masks" in data:
            return _to_bool_3d(data["stroke_masks"], size)
        if task_l == "region" and "region_masks" in data:
            return _to_bool_3d(data["region_masks"], size)
        if "instances" in data:
            arr = _to_bool_3d(data["instances"], size)
            flag_key = next((k for k in ("instance_is_stroke", "is_stroke") if k in data), None)
            if flag_key is not None and task_l in ("stroke", "region"):
                flags = [bool(x) for x in data[flag_key].tolist()]
                want = task_l == "stroke"
                sel = [i for i, f in enumerate(flags) if f == want]
                if sel:
                    return arr[sel]
            return arr
        if "masks" in data:
            arr = _to_bool_3d(data["masks"], size)
            kind_key = next((k for k in ("mask_kinds", "kinds") if k in data), None)
            if kind_key is not None and task_l in ("stroke", "region"):
                kinds = [str(x).lower() for x in data[kind_key].tolist()]
                sel = [i for i, k in enumerate(kinds) if k == task_l]
                if sel:
                    return arr[sel]
            if "is_stroke" in data and task_l in ("stroke", "region"):
                flags = [bool(x) for x in data["is_stroke"].tolist()]
                want = task_l == "stroke"
                sel = [i for i, f in enumerate(flags) if f == want]
                if sel:
                    return arr[sel]
            return arr
        for key in ("strokes", "channels", "layers", "arr_0"):
            if key in data:
                return _to_bool_3d(data[key], size)
        # Fallback: stacked single-stroke keys sorted naturally.
        layers = [data[k] for k in sorted(keys) if np.asarray(data[k]).ndim == 2]
        if layers:
            return _to_bool_3d(np.stack(layers, axis=0), size)
    raise ValueError(f"No usable mask arrays found in {npz_path} (keys={keys})")


def _read_jsonl(path):
    rows = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


class V9Dataset(Dataset):
    """Unified four-source dataset (CP / FONT / BCSS / MMH) with logical root resolution."""

    def __init__(
        self,
        cp_dataset,
        *,
        pkg_dir=None,
        roots=None,
        font_records=None,
        bcss_records=None,
        mmh_records=None,
        image_size=448,
        patch_size=16,
        mask_coverage_threshold=0.1,
        patch_budget_range=DEFAULT_PATCH_BUDGET_RANGE,
        dilations_px=DEFAULT_DILATIONS_PX,
        ink_threshold=DEFAULT_INK_THRESHOLD,
        pixel_masking=False,
    ):
        self.cp_dataset = cp_dataset
        self.pkg_dir = Path(pkg_dir) if pkg_dir is not None else None
        self.roots = load_v9_roots(roots, pkg_root=self.pkg_dir)
        self.image_size = int(image_size)
        self.patch_size = int(patch_size)
        self.mask_coverage_threshold = float(mask_coverage_threshold)
        self.patch_budget_range = tuple(float(x) for x in patch_budget_range)
        self.dilations_px = tuple(int(d) for d in dilations_px)
        self.ink_threshold = int(ink_threshold)
        self.pixel_masking = bool(pixel_masking)
        self.dataset_meta = {}

        if self.pkg_dir is not None:
            meta_path = self.pkg_dir / "dataset.json"
            if meta_path.is_file():
                self.dataset_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            rec_dir = self.pkg_dir / "records"
            if font_records is None and (rec_dir / "font.jsonl").is_file():
                font_records = _read_jsonl(rec_dir / "font.jsonl")
            if bcss_records is None and (rec_dir / "bcss.jsonl").is_file():
                bcss_records = _read_jsonl(rec_dir / "bcss.jsonl")
            if mmh_records is None and (rec_dir / "mmh.jsonl").is_file():
                mmh_records = _read_jsonl(rec_dir / "mmh.jsonl")

        self.font_records = list(font_records or [])
        self.bcss_records = list(bcss_records or [])
        self.mmh_records = list(mmh_records or [])

        self._font_id_to_idx = {r["record_id"]: i for i, r in enumerate(self.font_records)}
        self._mmh_id_to_idx = {r["record_id"]: i for i, r in enumerate(self.mmh_records)}
        self.pairs = cp_dataset.pairs
        self.weights = cp_dataset.weights
        self._cp_has_affine_key = bool(getattr(cp_dataset, "augment_all_modes", False))
        self.bf_id_capacity = max(
            BF_MASK_REGIONS,
            int(getattr(cp_dataset, "bf_id_capacity", getattr(cp_dataset, "bf_max_regions", BF_MASK_REGIONS))),
        )

    def _empty_bf_meta(self, calligrapher=""):
        cap = self.bf_id_capacity
        return dict(
            bf_selected_ids=torch.full((2, cap), -1, dtype=torch.long),
            bf_selected_lengths=torch.zeros(2, dtype=torch.long),
            bf_top_sampled_ids=torch.full((cap,), -1, dtype=torch.long),
            bf_top_sampled_length=0,
            bf_top_effective_ids=torch.full((cap,), -1, dtype=torch.long),
            bf_top_effective_length=0,
            bf_available=torch.zeros(2, dtype=torch.long),
            bf_mask_retry_count=0,
            bf_target_ink_ratio=-1.0,
            bf_focus_triggered=False,
            bf_focus_hit=False,
            bf_focus_tag="",
            bf_focus_fallback="none",
            bf_affine_params=torch.tensor((0.0, 0.0, 1.0), dtype=torch.float32),
            calligrapher=str(calligrapher),
        )

    @classmethod
    def from_cp_only(cls, cp_dataset):
        return cls(
            cp_dataset,
            image_size=cp_dataset.image_size,
            patch_size=cp_dataset.patch_size,
            mask_coverage_threshold=cp_dataset.mask_coverage_threshold,
            pixel_masking=cp_dataset.pixel_masking,
        )

    def __len__(self):
        return len(self.cp_dataset)

    def _empty_stroke_ref(self):
        ref = {
            "BF_image": "",
            "BF_annotation": "",
            "JT_image": "",
            "JT_annotation": "",
            "jt_ids": torch.full((4,), -1, dtype=torch.long),
            "geometry": "pad_square",
            "crop": torch.tensor((0, 0, self.image_size, self.image_size), dtype=torch.long),
        }
        if self._cp_has_affine_key or getattr(self.cp_dataset, "augment_all_modes", False):
            ref["affine"] = torch.tensor((0.0, 0.0, 1.0), dtype=torch.float32)
        return ref

    def _wrap_lower_mask(self, lower_patches, lower_target_pil):
        grid = self.image_size // self.patch_size
        if self.pixel_masking:
            lower_px = np.repeat(
                np.repeat(lower_patches.astype(bool), self.patch_size, axis=0),
                self.patch_size,
                axis=1,
            )
            mask = np.zeros((2 * self.image_size, self.image_size), dtype=bool)
            mask[self.image_size :] = lower_px | background_pixel_mask(lower_target_pil)
            return mask
        mask = np.zeros((2 * grid, grid), dtype=bool)
        mask[grid:] = lower_patches.astype(bool)
        return mask

    def _get_cp(self, draw):
        cp_draw = Draw(
            int(draw.index),
            draw.mode,
            int(draw.seed),
            int(draw.win_mode_count),
            int(draw.win_bf_active_count),
            draw.ref_index,
            draw.ref_id,
        )
        item = self.cp_dataset[cp_draw]
        task = draw.task or draw.mode
        mask_kind = draw.mask_kind or TASK_TO_MASK_KIND[task]
        lower_mask = item["mask"][item["mask"].shape[0] // 2 :]
        item["source"] = "cp"
        item["task"] = task
        item["mask_kind"] = mask_kind
        item["is_replay"] = False
        item["source_weight"] = float(draw.source_weight)
        item["source_share"] = float(draw.source_share)
        item["win_source_mode_count"] = int(draw.win_source_mode_count or draw.win_mode_count)
        item["group_id"] = draw.group_id or ""
        item["draw_id"] = draw.draw_id or ""
        if "masked_patch_ratio" not in item:
            item["masked_patch_ratio"] = float(lower_mask.float().mean().item())
        if "hidden_ink_ratio" not in item or float(item["hidden_ink_ratio"]) < 0.0:
            if task == "FULL":
                item["hidden_ink_ratio"] = 1.0
            else:
                tgt_l = item["target"][:, item["target"].shape[1] // 2 :]
                mean = tgt_l.new_tensor((0.485, 0.456, 0.406))[:, None, None]
                std = tgt_l.new_tensor((0.229, 0.224, 0.225))[:, None, None]
                rgb = (tgt_l.float() * std + mean).clamp(0.0, 1.0)
                gray = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
                ink = gray < 0.5
                tot = int(ink.sum().item())
                if tot > 0:
                    lm = lower_mask.bool()
                    if lm.shape != ink.shape:
                        lm = lm.repeat_interleave(self.patch_size, dim=0).repeat_interleave(
                            self.patch_size, dim=1
                        )
                    item["hidden_ink_ratio"] = float((ink & lm).sum().item() / tot)
                else:
                    item["hidden_ink_ratio"] = 0.0
        item.setdefault("mask_fallback", "none")
        for k, v in self._empty_bf_meta(item.get("calligrapher", "")).items():
            item.setdefault(k, v)
        return item

    def _resolve_ext_ref_idx(self, draw, records, id_map, bottom_idx, *, same_style=False):
        if draw.ref_index is not None:
            ref_idx = int(draw.ref_index)
            if draw.ref_id is not None and records[ref_idx]["record_id"] != draw.ref_id:
                raise ValueError(
                    f"Conflicting ref_index={ref_idx} and ref_id={draw.ref_id} in {draw.source}"
                )
            return ref_idx
        if draw.ref_id is not None:
            return id_map[draw.ref_id]
        bottom = records[bottom_idx]
        cands = [
            i
            for i, r in enumerate(records)
            if i != bottom_idx
            and r.get("ref_eligible", True)
            and r.get("character") != bottom.get("character")
            and (not same_style or r.get("style_id") == bottom.get("style_id"))
        ]
        if not cands:
            raise RuntimeError(f"No distinct-char reference for {bottom['record_id']}")
        return random.choice(cands)

    def _get_font(self, draw):
        task = (draw.task or draw.mode).upper()
        if task not in ("FULL", "PATCH"):
            raise ValueError(f"Unsupported FONT task: {task}")
        bottom_idx = int(draw.index)
        bottom = self.font_records[bottom_idx]
        with fixed_augmentation_seed(int(draw.seed)):
            ref_idx = self._resolve_ext_ref_idx(
                draw, self.font_records, self._font_id_to_idx, bottom_idx, same_style=True
            )
            top = self.font_records[ref_idx]
            if top.get("character") == bottom.get("character") or top.get("style_id") != bottom.get("style_id"):
                raise RuntimeError(
                    f"Invalid FONT pair: top={top['record_id']} bottom={bottom['record_id']}"
                )
            top_src = load_rgb_white_bg_pad_bicubic(
                resolve_v9_path(top["src_path"], self.roots, default_alias="src_root"),
                self.image_size,
            )
            bot_src = load_rgb_white_bg_pad_bicubic(
                resolve_v9_path(bottom["src_path"], self.roots, default_alias="src_root"),
                self.image_size,
            )
            top_tgt = load_rgb_white_bg_pad_bicubic(
                resolve_v9_path(top["target_path"], self.roots, default_alias="font_root"),
                self.image_size,
            )
            bot_tgt = load_rgb_white_bg_pad_bicubic(
                resolve_v9_path(bottom["target_path"], self.roots, default_alias="font_root"),
                self.image_size,
            )
            grid = self.image_size // self.patch_size
            if task == "FULL":
                lower_patches = np.ones((grid, grid), dtype=bool)
                masked_ratio = 1.0
                hidden_ink_ratio = 1.0
                mask_fallback = "none"
            else:
                lower_patches, pstats = make_font_patch_mask(
                    bot_tgt,
                    patch_size=self.patch_size,
                    target_ratio_range=self.patch_budget_range,
                    ink_threshold=self.ink_threshold,
                    record_id=bottom["record_id"],
                )
                masked_ratio = pstats["masked_patch_ratio"]
                hidden_ink_ratio = pstats["hidden_ink_ratio"]
                mask_fallback = str(pstats.get("fallback_used", "none"))
            mask = self._wrap_lower_mask(lower_patches, bot_tgt)
            image_t = torch.cat([_normalize(top_src), _normalize(bot_src)], dim=1)
            target_t = torch.cat([_normalize(top_tgt), _normalize(bot_tgt)], dim=1)
            return dict(
                image=image_t,
                target=target_t,
                mask=torch.from_numpy(mask),
                valid=torch.ones_like(target_t),
                mode=task,
                source="font",
                task=task,
                mask_kind="full" if task == "FULL" else "patch",
                is_replay=True,
                has_bf=False,
                has_jt=False,
                win_mode_count=int(draw.win_mode_count),
                win_bf_active_count=int(draw.win_bf_active_count),
                source_weight=float(draw.source_weight),
                source_share=float(draw.source_share),
                win_source_mode_count=int(draw.win_source_mode_count or draw.win_mode_count),
                group_id=draw.group_id or "",
                draw_id=draw.draw_id or "",
                sample_key=bottom["record_id"],
                reference_id=top["record_id"],
                target_path=str(bottom["target_path"]),
                reference_path=str(top["target_path"]),
                **self._empty_bf_meta(),
                component_id=-1,
                component="",
                stroke_reference=self._empty_stroke_ref(),
                masked_patch_ratio=float(masked_ratio),
                hidden_ink_ratio=float(hidden_ink_ratio),
                mask_fallback=mask_fallback,
            )

    def _select_bcss_patch_mask(
        self,
        candidates,
        glyph_ink,
        *,
        explicit_ids=(),
        record_id="",
        all_candidates_loader=None,
    ):
        k = int(candidates.shape[0])
        if k <= 0:
            raise RuntimeError(f"BCSS record has zero candidate masks: {record_id}")
        target_ratio = random.uniform(*self.patch_budget_range)
        if explicit_ids:
            union = candidates[list(explicit_ids)].any(axis=0)
            res = project_mask_to_patches_a5(
                union,
                glyph_ink,
                patch_size=self.patch_size,
                coverage_threshold=self.mask_coverage_threshold,
                dilations=self.dilations_px,
                target_patch_ratio=target_ratio,
            )
            if res is not None:
                return res
            res = project_mask_to_patches_a5(
                union,
                glyph_ink,
                patch_size=self.patch_size,
                coverage_threshold=0.0,
                dilations=self.dilations_px,
                target_patch_ratio=0.0,
            )
            if res is not None:
                res[1]["fallback_used"] = "explicit_cov0_fallback"
                return res
            raise RuntimeError(
                f"Explicit BCSS mask_ids={explicit_ids} produced invalid/empty mask for {record_id}"
            )

        # Pass 1 & 2 (normal A5): single candidate then 2-candidate union at coverage_threshold (0.1).
        order = list(range(k))
        random.shuffle(order)
        for idx in order:
            res = project_mask_to_patches_a5(
                candidates[idx],
                glyph_ink,
                patch_size=self.patch_size,
                coverage_threshold=self.mask_coverage_threshold,
                dilations=self.dilations_px,
                target_patch_ratio=target_ratio,
            )
            if res is not None:
                return res
        if k >= 2:
            for a_pos in range(k):
                for b_pos in range(a_pos + 1, k):
                    union = candidates[order[a_pos]] | candidates[order[b_pos]]
                    res = project_mask_to_patches_a5(
                        union,
                        glyph_ink,
                        patch_size=self.patch_size,
                        coverage_threshold=self.mask_coverage_threshold,
                        dilations=self.dilations_px,
                        target_patch_ratio=target_ratio,
                    )
                    if res is not None:
                        return res

        # Pass 3: try all candidate masks in the same record .npz at coverage_threshold (0.1).
        pool = candidates
        if all_candidates_loader is not None:
            all_cands = all_candidates_loader()
            if all_cands is not None and int(all_cands.shape[0]) > k:
                pool = all_cands
                for idx in range(int(pool.shape[0])):
                    res = project_mask_to_patches_a5(
                        pool[idx],
                        glyph_ink,
                        patch_size=self.patch_size,
                        coverage_threshold=self.mask_coverage_threshold,
                        dilations=self.dilations_px,
                        target_patch_ratio=target_ratio,
                    )
                    if res is not None:
                        res[1]["fallback_used"] = "bcss_all_candidates_cov01"
                        return res

        # Pass 4: coverage_threshold=0.0 across all candidates (single, then 2-union) -> minimal valid non-full set.
        best_cov0 = None
        m = int(pool.shape[0])
        for idx in range(m):
            res = project_mask_to_patches_a5(
                pool[idx],
                glyph_ink,
                patch_size=self.patch_size,
                coverage_threshold=0.0,
                dilations=self.dilations_px,
                target_patch_ratio=0.0,
            )
            if res is not None and (
                best_cov0 is None
                or res[1]["masked_patch_ratio"] < best_cov0[1]["masked_patch_ratio"]
            ):
                best_cov0 = res
        if best_cov0 is None and m >= 2:
            for a_pos in range(m):
                for b_pos in range(a_pos + 1, m):
                    res = project_mask_to_patches_a5(
                        pool[a_pos] | pool[b_pos],
                        glyph_ink,
                        patch_size=self.patch_size,
                        coverage_threshold=0.0,
                        dilations=self.dilations_px,
                        target_patch_ratio=0.0,
                    )
                    if res is not None and (
                        best_cov0 is None
                        or res[1]["masked_patch_ratio"] < best_cov0[1]["masked_patch_ratio"]
                    ):
                        best_cov0 = res
        if best_cov0 is not None:
            best_cov0[1]["fallback_used"] = "bcss_cov0_fallback"
            return best_cov0

        # Pass 5: minimal ink-patch subset split if glyph has >=2 ink patches.
        fb = _fallback_minimal_ink_patch_subset(
            glyph_ink, patch_size=self.patch_size, target_patch_ratio=target_ratio
        )
        if fb is not None:
            return fb

        raise RuntimeError(
            f"All {m} BCSS candidate masks failed A5 projection and fallbacks (record_id={record_id})"
        )

    def _get_bcss(self, draw):
        task = (draw.task or draw.mode).upper()
        if task not in ("STROKE", "REGION"):
            raise ValueError(f"Unsupported BCSS task: {task}")
        bottom = self.bcss_records[int(draw.index)]
        with fixed_augmentation_seed(int(draw.seed)):
            bot_src = load_rgb_white_bg_pad_bicubic(
                resolve_v9_path(bottom["src_path"], self.roots, default_alias="src_root"),
                self.image_size,
            )
            bot_tgt = load_rgb_white_bg_pad_bicubic(
                resolve_v9_path(bottom["target_path"], self.roots, default_alias="pkg_root"),
                self.image_size,
            )
            # Fixed blank white upper reference (255 before normalization), upper mask all False.
            top_src = _blank_white_pil(self.image_size)
            top_tgt = _blank_white_pil(self.image_size)

            mask_path = resolve_v9_path(bottom["mask_ref"], self.roots, default_alias="pkg_root")
            candidates = _load_npz_candidates(mask_path, task=task, size=self.image_size)
            glyph_ink = np.asarray(bot_tgt.convert("L")) < self.ink_threshold
            lower_patches, pstats = self._select_bcss_patch_mask(
                candidates,
                glyph_ink,
                explicit_ids=draw.mask_ids,
                record_id=bottom["record_id"],
                all_candidates_loader=lambda: _load_npz_candidates(
                    mask_path, task=None, size=self.image_size
                ),
            )
            mask = self._wrap_lower_mask(lower_patches, bot_tgt)
            # Explicitly assert upper row mask is strictly all False for BCSS blank reference.
            assert not mask[: mask.shape[0] // 2].any(), "BCSS upper mask must stay all False"
            image_t = torch.cat([_normalize(top_src), _normalize(bot_src)], dim=1)
            target_t = torch.cat([_normalize(top_tgt), _normalize(bot_tgt)], dim=1)
            return dict(
                image=image_t,
                target=target_t,
                mask=torch.from_numpy(mask),
                valid=torch.ones_like(target_t),
                mode=task,
                source="bcss",
                task=task,
                mask_kind=task.lower(),
                is_replay=True,
                has_bf=False,
                has_jt=False,
                win_mode_count=int(draw.win_mode_count),
                win_bf_active_count=int(draw.win_bf_active_count),
                source_weight=float(draw.source_weight),
                source_share=float(draw.source_share),
                win_source_mode_count=int(draw.win_source_mode_count or draw.win_mode_count),
                group_id=draw.group_id or "",
                draw_id=draw.draw_id or "",
                sample_key=bottom["record_id"],
                reference_id="",
                target_path=str(bottom["target_path"]),
                reference_path="bcss/blank_ref.png",
                **self._empty_bf_meta(),
                component_id=-1,
                component="",
                stroke_reference=self._empty_stroke_ref(),
                masked_patch_ratio=float(pstats["masked_patch_ratio"]),
                hidden_ink_ratio=float(pstats["hidden_ink_ratio"]),
                mask_fallback=str(pstats.get("fallback_used", "none")),
            )

    def _select_mmh_stroke_mask(self, strokes, glyph_ink, *, explicit_ids=(), record_id=""):
        n = int(strokes.shape[0])
        if n < 2:
            raise RuntimeError(f"MMH target requires >=2 strokes for local completion: {record_id}")
        target_ratio = random.uniform(*self.patch_budget_range)
        if explicit_ids:
            union = strokes[list(explicit_ids)].any(axis=0)
            res = project_mask_to_patches_a5(
                union,
                glyph_ink,
                patch_size=self.patch_size,
                coverage_threshold=self.mask_coverage_threshold,
                dilations=self.dilations_px,
                target_patch_ratio=target_ratio,
            )
            if res is not None:
                return res
            res = project_mask_to_patches_a5(
                union,
                glyph_ink,
                patch_size=self.patch_size,
                coverage_threshold=0.0,
                dilations=self.dilations_px,
                target_patch_ratio=0.0,
            )
            if res is not None:
                res[1]["fallback_used"] = "explicit_cov0_fallback"
                return res
            raise RuntimeError(
                f"Explicit MMH mask_ids={explicit_ids} produced invalid/empty mask for {record_id}"
            )

        # Pass 1 (normal A5): select 1..k strokes in original stroke order matching CP BF patch area budget.
        starts = list(range(n))
        random.shuffle(starts)
        max_span = max(1, min(n - 1, int(round(n * 0.6))))
        best = None
        best_dist = float("inf")
        for start in starts:
            union = np.zeros_like(strokes[0], dtype=bool)
            for span in range(1, min(max_span, n - start) + 1):
                union = union | strokes[start + span - 1]
                res = project_mask_to_patches_a5(
                    union,
                    glyph_ink,
                    patch_size=self.patch_size,
                    coverage_threshold=self.mask_coverage_threshold,
                    dilations=self.dilations_px,
                    target_patch_ratio=target_ratio,
                )
                if res is None:
                    continue
                patches, pstats = res
                dist = abs(pstats["masked_patch_ratio"] - target_ratio)
                if dist < best_dist:
                    best_dist = dist
                    best = (patches, pstats)
                if pstats["masked_patch_ratio"] >= target_ratio:
                    break
            if best is not None and best_dist <= 0.04:
                break
        if best is not None:
            return best

        # Pass 2: exhaustive contiguous spans up to n-1 at coverage_threshold (0.1).
        for start in range(n):
            union = np.zeros_like(strokes[0], dtype=bool)
            for span in range(1, min(n - 1, n - start) + 1):
                union = union | strokes[start + span - 1]
                res = project_mask_to_patches_a5(
                    union,
                    glyph_ink,
                    patch_size=self.patch_size,
                    coverage_threshold=self.mask_coverage_threshold,
                    dilations=self.dilations_px,
                    target_patch_ratio=target_ratio,
                )
                if res is not None:
                    res[1]["fallback_used"] = "mmh_exhaustive_cov01"
                    return res

        # Pass 3: coverage_threshold=0.0 across single strokes & spans -> minimal valid non-full set.
        best_cov0 = None
        for idx in range(n):
            res = project_mask_to_patches_a5(
                strokes[idx],
                glyph_ink,
                patch_size=self.patch_size,
                coverage_threshold=0.0,
                dilations=self.dilations_px,
                target_patch_ratio=0.0,
            )
            if res is not None and (
                best_cov0 is None
                or res[1]["masked_patch_ratio"] < best_cov0[1]["masked_patch_ratio"]
            ):
                best_cov0 = res
        if best_cov0 is None:
            for start in range(n):
                union = np.zeros_like(strokes[0], dtype=bool)
                for span in range(1, min(n - 1, n - start) + 1):
                    union = union | strokes[start + span - 1]
                    res = project_mask_to_patches_a5(
                        union,
                        glyph_ink,
                        patch_size=self.patch_size,
                        coverage_threshold=0.0,
                        dilations=self.dilations_px,
                        target_patch_ratio=0.0,
                    )
                    if res is not None and (
                        best_cov0 is None
                        or res[1]["masked_patch_ratio"] < best_cov0[1]["masked_patch_ratio"]
                    ):
                        best_cov0 = res
        if best_cov0 is not None:
            best_cov0[1]["fallback_used"] = "mmh_cov0_fallback"
            return best_cov0

        # Pass 4: minimal ink-patch subset split if glyph has >=2 ink patches.
        fb = _fallback_minimal_ink_patch_subset(
            glyph_ink, patch_size=self.patch_size, target_patch_ratio=target_ratio
        )
        if fb is not None:
            return fb

        raise RuntimeError(
            f"No valid stroke-order local mask found for MMH record {record_id} (n_strokes={n})"
        )

    def _get_mmh(self, draw):
        bottom_idx = int(draw.index)
        bottom = self.mmh_records[bottom_idx]
        with fixed_augmentation_seed(int(draw.seed)):
            ref_idx = self._resolve_ext_ref_idx(
                draw, self.mmh_records, self._mmh_id_to_idx, bottom_idx, same_style=False
            )
            top = self.mmh_records[ref_idx]
            if top.get("character") == bottom.get("character"):
                raise RuntimeError(
                    f"Invalid MMH same-character pair: top={top['record_id']} bottom={bottom['record_id']}"
                )
            top_src = load_rgb_white_bg_pad_bicubic(
                resolve_v9_path(top["src_path"], self.roots, default_alias="src_root"),
                self.image_size,
            )
            bot_src = load_rgb_white_bg_pad_bicubic(
                resolve_v9_path(bottom["src_path"], self.roots, default_alias="src_root"),
                self.image_size,
            )
            top_tgt = load_rgb_white_bg_pad_bicubic(
                resolve_v9_path(top["target_path"], self.roots, default_alias="pkg_root"),
                self.image_size,
            )
            bot_tgt = load_rgb_white_bg_pad_bicubic(
                resolve_v9_path(bottom["target_path"], self.roots, default_alias="pkg_root"),
                self.image_size,
            )
            mask_path = resolve_v9_path(bottom["mask_ref"], self.roots, default_alias="pkg_root")
            strokes = _load_npz_candidates(mask_path, task="stroke", size=self.image_size)
            glyph_ink = np.asarray(bot_tgt.convert("L")) < self.ink_threshold
            lower_patches, pstats = self._select_mmh_stroke_mask(
                strokes,
                glyph_ink,
                explicit_ids=draw.mask_ids,
                record_id=bottom["record_id"],
            )
            mask = self._wrap_lower_mask(lower_patches, bot_tgt)
            image_t = torch.cat([_normalize(top_src), _normalize(bot_src)], dim=1)
            target_t = torch.cat([_normalize(top_tgt), _normalize(bot_tgt)], dim=1)
            return dict(
                image=image_t,
                target=target_t,
                mask=torch.from_numpy(mask),
                valid=torch.ones_like(target_t),
                mode="STROKE",
                source="mmh",
                task="STROKE",
                mask_kind="stroke",
                is_replay=True,
                has_bf=False,
                has_jt=False,
                win_mode_count=int(draw.win_mode_count),
                win_bf_active_count=int(draw.win_bf_active_count),
                source_weight=float(draw.source_weight),
                source_share=float(draw.source_share),
                win_source_mode_count=int(draw.win_source_mode_count or draw.win_mode_count),
                group_id=draw.group_id or "",
                draw_id=draw.draw_id or "",
                sample_key=bottom["record_id"],
                reference_id=top["record_id"],
                target_path=str(bottom["target_path"]),
                reference_path=str(top["target_path"]),
                **self._empty_bf_meta(),
                component_id=-1,
                component="",
                stroke_reference=self._empty_stroke_ref(),
                masked_patch_ratio=float(pstats["masked_patch_ratio"]),
                hidden_ink_ratio=float(pstats["hidden_ink_ratio"]),
                mask_fallback=str(pstats.get("fallback_used", "none")),
            )

    def __getitem__(self, draw):
        if isinstance(draw, V9Draw):
            src = draw.source
        elif hasattr(draw, "source"):
            src = draw.source
        else:
            # Backward compatibility if a legacy CP Draw/tuple is passed directly.
            return self.cp_dataset[draw]
        if src == "cp":
            return self._get_cp(draw)
        if src == "font":
            return self._get_font(draw)
        if src == "bcss":
            return self._get_bcss(draw)
        if src == "mmh":
            return self._get_mmh(draw)
        raise ValueError(f"Unknown v9 source: {src!r}")
