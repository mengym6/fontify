"""RHSEDB 17-writer replay dataset and window-balanced mixed sampler for Route B."""

from collections import Counter, defaultdict
from copy import deepcopy
import io
import json
from pathlib import Path
import random
import zipfile

import cv2
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from data.dual_dataset import fixed_augmentation_seed
from data.v7_dataset import (
    BF_MASK_REGIONS,
    _normalize,
    affine_row,
    background_pixel_mask,
)
from data.v7_sampler import Draw, ModeSampler, quotas

# Calibrated to CalliPhase BF (11-region) patch-level masked area on no_leak_116:
# CalliPhase BF empirical patch ratio: mean=0.214, median=0.209, IQR=[0.163, 0.258],
# patch_ink_ratio=0.649, COCO poly_area/ink_area=1.59. Mask-only dilation (target untouched)
# matches CalliPhase polygon margin so RHSEDB whole-stroke BF hits mean~0.21, med~0.21.
BF_TARGET_PATCH_RATIO_RANGE = (0.163, 0.258)
BF_MASK_DILATE_PX = 8
BF_MAX_STROKE_FRACTION = 0.75


def _safe_crop_box(mask, default_box):
    """Use fixed default crop [40,40,216,216] unless ink falls outside it."""
    y0, x0, y1, x1 = default_box
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return y0, x0, y1, x1
    ymin, ymax = int(ys.min()), int(ys.max()) + 1
    xmin, xmax = int(xs.min()), int(xs.max()) + 1
    if ymin >= y0 and ymax <= y1 and xmin >= x0 and xmax <= x1:
        return y0, x0, y1, x1
    pad = 8
    cy = 0.5 * (ymin + ymax)
    cx = 0.5 * (xmin + xmax)
    half = max(y1 - y0, x1 - x0, ymax - ymin + 2 * pad, xmax - xmin + 2 * pad) / 2.0
    h, w = mask.shape
    half = min(half, min(h, w) / 2.0)
    ny0 = max(0, int(round(cy - half)))
    nx0 = max(0, int(round(cx - half)))
    ny1 = min(h, int(round(ny0 + 2 * half)))
    nx1 = min(w, int(round(nx0 + 2 * half)))
    return ny0, nx0, ny1, nx1


def _mask_to_rgb_pil(mask_2d, box, size=448):
    """Convert bool ink mask (True=ink) into white-bg black-ink RGB PIL at native size."""
    y0, x0, y1, x1 = box
    crop = mask_2d[y0:y1, x0:x1]
    gray = np.where(crop, 0, 255).astype(np.uint8)
    return Image.fromarray(gray, mode="L").convert("RGB").resize(
        (size, size), Image.Resampling.BICUBIC
    )


def _dilate_binary(mask_u8, radius):
    if radius <= 0:
        return mask_u8
    ksize = 2 * int(radius) + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    return cv2.dilate(mask_u8, kernel)


def _patch_ratio(mask_u8, patch_size, threshold):
    grid = mask_u8.shape[0] // patch_size
    cov = mask_u8.reshape(grid, patch_size, grid, patch_size).mean((1, 3))
    return float((cov > threshold).mean())


def _strokes_to_mask(
    strokes_3d,
    box,
    size=448,
    *,
    patch_size=16,
    coverage_threshold=0.1,
    target_patch_range=BF_TARGET_PATCH_RATIO_RANGE,
    dilate_px=BF_MASK_DILATE_PX,
    max_stroke_fraction=BF_MAX_STROKE_FRACTION,
):
    """Select random whole strokes whose dilated 28x28 patch mask matches CalliPhase BF area."""
    n = int(strokes_3d.shape[0])
    if n < 1:
        return np.zeros((size, size), dtype=np.uint8), [], 0
    y0, x0, y1, x1 = box
    if n == 1:
        m = cv2.resize(
            strokes_3d[0, y0:y1, x0:x1].astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST
        )
        return _dilate_binary(m, dilate_px), [0], 1

    target_lo, target_hi = target_patch_range
    target_pr = random.uniform(target_lo, target_hi)
    max_k = max(1, min(n - 1, int(np.floor(n * max_stroke_fraction))))
    order = list(range(n))
    random.shuffle(order)

    chosen = []
    cur_mask = np.zeros((size, size), dtype=np.uint8)
    cur_pr = 0.0
    for idx in order:
        if len(chosen) >= max_k:
            break
        s_u8 = cv2.resize(
            strokes_3d[idx, y0:y1, x0:x1].astype(np.uint8),
            (size, size),
            interpolation=cv2.INTER_NEAREST,
        )
        s_dil = _dilate_binary(s_u8, dilate_px)
        cand = np.maximum(cur_mask, s_dil)
        cand_pr = _patch_ratio(cand, patch_size, coverage_threshold)
        if not chosen:
            chosen.append(idx)
            cur_mask = cand
            cur_pr = cand_pr
            if cur_pr >= target_pr:
                break
        elif cur_pr < target_lo or abs(cand_pr - target_pr) <= abs(cur_pr - target_pr):
            chosen.append(idx)
            cur_mask = cand
            cur_pr = cand_pr
            if cur_pr >= target_pr:
                break
        else:
            break
    return cur_mask, chosen, n


class RHSEDBReplayDataset(Dataset):
    """17-writer handwriting replay dataset backed directly by RHSEDB.zip."""

    def __init__(
        self,
        root,
        *,
        image_size=448,
        patch_size=16,
        mask_coverage_threshold=0.1,
        augment_all_modes=True,
        augment_shift=0.06,
        augment_scale=0.12,
        independent_row_augment=True,
        pixel_masking=False,
    ):
        self.root = Path(root)
        payload = json.loads((self.root / "rhsedb_train_index.json").read_text(encoding="utf-8"))
        self.records = payload["records"]
        if not self.records:
            raise ValueError(f"Empty RHSEDB replay index: {self.root}")
        self.zip_path = self.root / payload["source_zip"]
        self.ttf_dir = self.root / payload["ttf_dir"]
        self.crop_box = tuple(payload["crop_box"])
        self.image_size = int(image_size)
        self.patch_size = int(patch_size)
        self.mask_coverage_threshold = float(mask_coverage_threshold)
        self.augment_all_modes = bool(augment_all_modes)
        self.augment_shift = float(augment_shift)
        self.augment_scale = float(augment_scale)
        self.independent_row_augment = bool(independent_row_augment)
        self.pixel_masking = bool(pixel_masking)

        self.by_writer = defaultdict(list)
        for idx, rec in enumerate(self.records):
            self.by_writer[rec["writer"]].append(idx)
        for writer, idxs in self.by_writer.items():
            if len(idxs) < 2:
                raise ValueError(f"RHSEDB writer {writer} needs >=2 records for non-self pairing")
        self._zf = None
        self._zf_pid = None

    def validate_no_char_overlap(self, val_chars):
        overlap = sorted({r["character"] for r in self.records} & set(val_chars))
        if overlap:
            raise ValueError(
                f"RHSEDB replay leaks {len(overlap)} validation characters "
                f"(e.g. {overlap[:5]}); rebuild index with --exclude-val-dir"
            )

    def _zip(self):
        import os

        pid = os.getpid()
        if self._zf is None or self._zf_pid != pid:
            if self._zf is not None:
                self._zf.close()
            self._zf = zipfile.ZipFile(self.zip_path, "r")
            self._zf_pid = pid
        return self._zf

    def _load_ttf(self, char):
        with Image.open(self.ttf_dir / f"{char}.png") as im:
            im = im.convert("RGB")
        if im.size != (self.image_size, self.image_size):
            im = im.resize((self.image_size, self.image_size), Image.Resampling.BICUBIC)
        return im

    def _load_npz(self, member, *, need_strokes=False):
        raw = self._zip().read(member)
        with np.load(io.BytesIO(raw)) as data:
            target = np.asarray(data["target_image"][0], dtype=bool)
            strokes = (
                np.asarray(data["target_single_image"], dtype=bool) if need_strokes else None
            )
        return target, strokes

    def _pick_reference(self, bottom_idx):
        bottom = self.records[bottom_idx]
        pool = self.by_writer[bottom["writer"]]
        # Avoid self-pairing and same-character pairing within the same writer.
        for _ in range(16):
            ref_idx = random.choice(pool)
            if ref_idx != bottom_idx and self.records[ref_idx]["character"] != bottom["character"]:
                return ref_idx
        choices = [i for i in pool if i != bottom_idx]
        return random.choice(choices)

    def _sample_affine(self):
        shift = int(round(self.image_size * self.augment_shift))
        translate = [random.randint(-shift, shift), random.randint(-shift, shift)]
        scale = random.uniform(1.0 - self.augment_scale, 1.0 + self.augment_scale)
        return translate, scale

    def _semantic_mask(self, upper, lower):
        pixels = np.concatenate((upper, lower), axis=0)
        if self.pixel_masking:
            return pixels.astype(bool)
        grid = self.image_size // self.patch_size
        coverage = pixels.reshape(2 * grid, self.patch_size, grid, self.patch_size).mean((1, 3))
        return (coverage > self.mask_coverage_threshold).astype(bool)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, draw):
        index, mode, seed = int(draw[0]), draw[1], int(draw[2])
        win_mode_count = int(draw[3]) if len(draw) >= 4 else 0
        win_bf_active_count = int(draw[4]) if len(draw) >= 5 else 0
        if mode not in ("BF", "FULL"):
            raise ValueError(f"RHSEDB replay supports BF or FULL mode, got {mode}")

        with fixed_augmentation_seed(seed):
            bottom = self.records[index]
            top_idx = self._pick_reference(index)
            top = self.records[top_idx]
            rows = [top, bottom]
            need_strokes = mode == "BF"

            images = [self._load_ttf(r["character"]) for r in rows]
            targets = []
            layers = []
            bf_selected_ids = torch.full((2, BF_MASK_REGIONS), -1, dtype=torch.long)
            bf_available = torch.zeros(2, dtype=torch.long)
            for j, r in enumerate(rows):
                t_mask, strokes = self._load_npz(r["zip_member"], need_strokes=need_strokes)
                box = _safe_crop_box(t_mask, self.crop_box)
                targets.append(_mask_to_rgb_pil(t_mask, box, self.image_size))
                if need_strokes:
                    layer, chosen_ids, n_strokes = _strokes_to_mask(
                        strokes,
                        box,
                        self.image_size,
                        patch_size=self.patch_size,
                        coverage_threshold=self.mask_coverage_threshold,
                    )
                    layers.append(layer)
                    capped = chosen_ids[:BF_MASK_REGIONS]
                    if capped:
                        bf_selected_ids[j, : len(capped)] = torch.tensor(capped, dtype=torch.long)
                    bf_available[j] = n_strokes
                else:
                    layers.append(np.zeros((self.image_size, self.image_size), dtype=np.uint8))

            if self.augment_all_modes:
                if self.independent_row_augment:
                    affines = [self._sample_affine(), self._sample_affine()]
                else:
                    a0 = self._sample_affine()
                    affines = [a0, a0]
                images, targets, layers = map(
                    list,
                    zip(
                        *(
                            affine_row(im, gt, sem, tr, sc)
                            for im, gt, sem, (tr, sc) in zip(images, targets, layers, affines)
                        )
                    ),
                )

            grid = self.image_size // self.patch_size
            if mode == "BF":
                if self.pixel_masking:
                    bg_rows = [background_pixel_mask(gt) for gt in targets]
                    merged = [(layer > 0) | bg for layer, bg in zip(layers, bg_rows)]
                    mask = np.concatenate(merged, axis=0).astype(bool)
                else:
                    mask = self._semantic_mask(*layers)
            elif self.pixel_masking:
                mask = np.zeros((2 * self.image_size, self.image_size), dtype=bool)
                mask[self.image_size :] = True
            else:
                mask = np.zeros((2 * grid, grid), dtype=bool)
                mask[grid:] = True

            target_tensor = torch.cat([_normalize(im) for im in targets], 1)
            image_tensor = torch.cat([_normalize(im) for im in images], 1)
            return dict(
                image=image_tensor,
                target=target_tensor,
                mask=torch.from_numpy(mask),
                valid=torch.ones_like(target_tensor),
                mode=mode,
                win_mode_count=win_mode_count,
                win_bf_active_count=win_bf_active_count,
                sample_key=bottom["record_id"],
                target_path=f"rhsedb/{bottom['writer']}/train/{bottom['character']}.npz",
                reference_path=f"rhsedb/{top['writer']}/train/{top['character']}.npz",
                has_bf=mode == "BF",
                has_jt=False,
                is_replay=True,
                bf_selected_ids=bf_selected_ids,
                bf_available=bf_available,
                component_id=-1,
                component="",
                stroke_reference={
                    "BF_image": "",
                    "BF_annotation": "",
                    "JT_image": "",
                    "JT_annotation": "",
                    "jt_ids": torch.full((4,), -1, dtype=torch.long),
                    "geometry": "pad_square",
                    "crop": torch.tensor((0, 0, self.image_size, self.image_size)),
                    "affine": torch.tensor((0.0, 0.0, 1.0), dtype=torch.float32),
                },
            )


class MixedReplayDataset(Dataset):
    """Route non-negative Draw indices to CalliPhase and negative ones to RHSEDB replay."""

    def __init__(self, primary, replay):
        self.primary = primary
        self.replay = replay
        self.pairs = primary.pairs
        self.weights = primary.weights

    def __len__(self):
        return len(self.primary)

    def __getitem__(self, draw):
        if draw.index >= 0:
            item = self.primary[draw]
            item["is_replay"] = False
            return item
        replay_idx = -1 - draw.index
        return self.replay[(replay_idx, draw.mode, draw.seed, draw.win_mode_count, draw.win_bf_active_count)]


class MixedReplaySampler:
    """Interleave CalliPhase ModeSampler microbatches with balanced RHSEDB replay microbatches.

    Within every effective update window (`update_size`), allocates exact microbatch slots:
      - `calli_win` samples from primary CalliPhase ModeSampler (preserving BF/JT/FULL ratios)
      - `replay_win` samples from RHSEDB (balanced across 17 writers without replacement,
        split between FULL and whole-stroke BF modes).
    Negative indices (`-1 - replay_idx`) dispatch cleanly in `MixedReplayDataset`.
    """

    def __init__(
        self,
        primary_records,
        primary_weights,
        replay_records,
        *,
        seed=0,
        mode_cycle,
        microbatch_size=2,
        update_size=64,
        author_balance_power=0.0,
        sampler_mode="v2",
        replay_ratio=0.25,
        replay_bf_fraction=0.5,
    ):
        if not 0.0 < replay_ratio < 1.0:
            raise ValueError(f"replay_ratio must be in (0, 1), got {replay_ratio}")
        if not 0.0 <= replay_bf_fraction <= 1.0:
            raise ValueError(f"replay_bf_fraction must be in [0, 1], got {replay_bf_fraction}")
        mb = int(microbatch_size)
        up = int(update_size)
        if up % mb != 0:
            raise ValueError("update_size must be divisible by microbatch_size")
        total_mbs = up // mb
        replay_mbs = max(1, min(total_mbs - 1, int(round(total_mbs * replay_ratio))))
        calli_mbs = total_mbs - replay_mbs
        self.microbatch_size = mb
        self.update_size = up
        self.replay_win = replay_mbs * mb
        self.calli_win = calli_mbs * mb
        self.effective_replay_ratio = self.replay_win / up

        replay_bf_mbs = int(round(replay_mbs * replay_bf_fraction))
        replay_full_mbs = replay_mbs - replay_bf_mbs
        self.replay_bf_win = replay_bf_mbs * mb
        self.replay_full_win = replay_full_mbs * mb
        self.replay_mode_weights = {
            "BF": self.replay_bf_win / self.replay_win,
            "FULL": self.replay_full_win / self.replay_win,
            "JT": 0.0,
        }

        self.primary = ModeSampler(
            primary_records,
            primary_weights,
            seed=seed,
            mode_cycle=mode_cycle,
            microbatch_size=mb,
            update_size=self.calli_win,
            author_balance_power=author_balance_power,
            sampler_mode=sampler_mode,
        )
        # Group replay indices by writer so every writer gets equal exposure per cycle.
        self.writer_pools = defaultdict(list)
        for idx, rec in enumerate(replay_records):
            self.writer_pools[rec["writer"]].append(idx)
        self.writers = sorted(self.writer_pools)
        self.writer_queues = {w: [] for w in self.writers}
        self.writer_order = []
        self.rng = random.Random(seed + 918273)
        self.replay_draws_total = 0
        self.epoch = -1
        self.cursor = 0
        self.plan = []
        self.identity = f"{self.primary.identity}:replay={self.effective_replay_ratio:.4f}:bf={replay_bf_mbs}"

    def _pop_replay_index(self):
        if not self.writer_order:
            self.writer_order = list(self.writers)
            self.rng.shuffle(self.writer_order)
        writer = self.writer_order.pop()
        q = self.writer_queues[writer]
        if not q:
            q.extend(self.writer_pools[writer])
            self.rng.shuffle(q)
        self.replay_draws_total += 1
        return q.pop()

    def begin(self, epoch, size):
        if epoch == self.epoch:
            if size != len(self.plan):
                raise ValueError("cannot resize an existing epoch")
            return
        if size % self.update_size != 0:
            raise ValueError("epoch draw count must be divisible by update_size")
        n_windows = size // self.update_size
        self.primary.begin(epoch, n_windows * self.calli_win)
        mb = self.microbatch_size
        plan = []
        for w in range(n_windows):
            c_slice = self.primary.plan[w * self.calli_win : (w + 1) * self.calli_win]
            mbs = [c_slice[j : j + mb] for j in range(0, len(c_slice), mb)]
            if self.replay_bf_win > 0:
                bf_draws = [
                    Draw(-1 - self._pop_replay_index(), "BF", self.rng.getrandbits(63), self.replay_bf_win, 0)
                    for _ in range(self.replay_bf_win)
                ]
                mbs.extend(bf_draws[j : j + mb] for j in range(0, len(bf_draws), mb))
            if self.replay_full_win > 0:
                full_draws = [
                    Draw(-1 - self._pop_replay_index(), "FULL", self.rng.getrandbits(63), self.replay_full_win, 0)
                    for _ in range(self.replay_full_win)
                ]
                mbs.extend(full_draws[j : j + mb] for j in range(0, len(full_draws), mb))
            self.rng.shuffle(mbs)
            for chunk in mbs:
                plan.extend(chunk)
        self.plan = plan
        self.epoch = epoch
        self.cursor = 0

    def shard(self, rank=0, world=1):
        mb = self.microbatch_size
        block = mb * world
        if not 0 <= rank < world or self.cursor % block or len(self.plan) % block:
            raise ValueError("epoch and cursor must shard into whole microbatches without padding")
        result = []
        for start in range(self.cursor + rank * mb, len(self.plan), block):
            result.extend(self.plan[start : start + mb])
        return result

    def advance(self, global_count):
        if global_count < 1 or self.cursor + global_count > len(self.plan):
            raise ValueError("invalid consumed draw count")
        if global_count % self.update_size != 0:
            raise ValueError("MixedReplaySampler expects whole-window advance")
        n_win = global_count // self.update_size
        self.primary.advance(n_win * self.calli_win)
        self.cursor += global_count

    def statistics(self):
        stats = self.primary.statistics()
        stats["replay_ratio"] = self.effective_replay_ratio
        stats["replay_draws_total"] = self.replay_draws_total
        stats["replay_writers"] = len(self.writers)
        return stats

    def state_dict(self):
        return deepcopy(
            dict(
                identity=self.identity,
                primary=self.primary.state_dict(),
                writer_queues=self.writer_queues,
                writer_order=self.writer_order,
                rng=self.rng.getstate(),
                replay_draws_total=self.replay_draws_total,
                epoch=self.epoch,
                cursor=self.cursor,
                plan=self.plan,
            )
        )

    def load_state_dict(self, state):
        if state.get("identity") != self.identity:
            raise ValueError("MixedReplaySampler state identity mismatch")
        self.primary.load_state_dict(state["primary"])
        self.writer_queues = deepcopy(state["writer_queues"])
        self.writer_order = list(state["writer_order"])
        self.rng.setstate(state["rng"])
        self.replay_draws_total = int(state["replay_draws_total"])
        self.epoch = int(state["epoch"])
        self.cursor = int(state["cursor"])
        self.plan = [Draw(*d) for d in state["plan"]]
