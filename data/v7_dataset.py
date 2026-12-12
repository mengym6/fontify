"""Single-record, mode-dependent patch (default) or optional pixel masking on Run B data."""

import random
import numpy as np
import torch
from PIL import Image
from torchvision.transforms import InterpolationMode, functional as TF

from data.dual_dataset import DualDataset, MEAN, STD, fixed_augmentation_seed
from data.v7_sampler import is_mode_eligible
from util.calli_labels import JT_CLASSES
from util.dual_targets import load_cached_targets


BF_MASK_REGIONS = 11
BACKGROUND_GRAY_THRESHOLD = 230


def background_pixel_mask(target_image, threshold=BACKGROUND_GRAY_THRESHOLD):
    """Return (H, W) bool mask of background pixels (gray >= threshold)."""
    gray = np.asarray(target_image.convert("L"))
    return gray >= threshold


def affine_row(image, target, semantic, translate, scale):
    """One affine in native square coordinates, before pixel masking."""

    def warp(x, interpolation, fill):
        return TF.affine(
            x,
            angle=0,
            translate=translate,
            scale=scale,
            shear=0,
            interpolation=interpolation,
            fill=fill,
        )

    return (
        warp(image, InterpolationMode.BICUBIC, 255),
        warp(target, InterpolationMode.BICUBIC, 255),
        np.asarray(warp(Image.fromarray(semantic), InterpolationMode.NEAREST, 0)),
    )


def _normalize(image):
    return TF.normalize(TF.to_tensor(image), MEAN, STD)


def _affine_mask_2d(mask_u8, translate, scale):
    return np.asarray(
        TF.affine(
            Image.fromarray(mask_u8),
            angle=0,
            translate=translate,
            scale=scale,
            shear=0,
            interpolation=InterpolationMode.NEAREST,
            fill=0,
        )
    )


class V7TrainDataset(DualDataset):
    def __init__(
        self,
        *args,
        augment_bf=True,
        color_jitter=False,
        pixel_masking=False,
        num_mask_annotations_bf=BF_MASK_REGIONS,
        augment_all_modes=False,
        augment_shift=0.05,
        augment_scale=0.10,
        bf_aug_scale_mult=1.0,
        independent_row_augment=False,
        no_self_pair=False,
        allow_jt_only_full=False,
        **kwargs,
    ):
        if num_mask_annotations_bf != BF_MASK_REGIONS:
            raise ValueError(
                "v7 BF masking uses 11 distinct annotation regions per glyph where available"
            )
        super().__init__(
            *args,
            is_train=True,
            pixel_masking=bool(pixel_masking),
            num_mask_annotations_bf=BF_MASK_REGIONS,
            **kwargs,
        )
        self.augment_bf, self.color_jitter = augment_bf, color_jitter
        self.augment_all_modes = bool(augment_all_modes)
        self.augment_shift = float(augment_shift)
        self.augment_scale = float(augment_scale)
        self.bf_aug_scale_mult = float(bf_aug_scale_mult)
        if self.bf_aug_scale_mult < 0.0:
            raise ValueError("bf_aug_scale_mult must be non-negative")
        self.independent_row_augment = bool(independent_row_augment)
        self.no_self_pair = bool(no_self_pair)
        self.allow_jt_only_full = bool(allow_jt_only_full)
        self._id_to_index = {
            r["record_id"]: i for i, r in enumerate(self.pairs) if "record_id" in r
        }

    def _sample_affine(self, *, scale_mult=1.0):
        shift = int(self.image_size * self.augment_shift)
        translate = [random.randint(-shift, shift) for _ in range(2)]
        eff_scale = self.augment_scale * float(scale_mult)
        scale = random.uniform(1.0 - eff_scale, 1.0 + eff_scale)
        return translate, scale

    def _is_distinct_reference(self, bottom_idx, ref_idx):
        if ref_idx == bottom_idx:
            return False
        bottom = self.pairs[bottom_idx]
        ref = self.pairs[ref_idx]
        bottom_char = bottom.get("character")
        ref_char = ref.get("character")
        if bottom_char is not None and ref_char == bottom_char:
            return False
        bottom_orig = bottom.get("original_path")
        if bottom_orig is not None and ref.get("original_path") == bottom_orig:
            return False
        bottom_md5 = bottom.get("original_md5")
        if bottom_md5 is not None and ref.get("original_md5") == bottom_md5:
            return False
        return True

    def _pick_reference_index(self, bottom_idx, pool):
        if not self.no_self_pair:
            return random.choice(pool)
        candidates = [i for i in pool if self._is_distinct_reference(bottom_idx, i)]
        if not candidates:
            bottom = self.pairs[bottom_idx]
            rec_id = bottom.get("record_id", bottom.get("target_path", str(bottom_idx)))
            raise RuntimeError(
                f"No eligible non-self/distinct-character reference for record_id={rec_id} "
                f"(calligrapher={bottom.get('calligrapher')}, pool_type={bottom.get('pool_type')}, "
                f"character={bottom.get('character')}, pool_size={len(pool)})"
            )
        return random.choice(candidates)

    def _resolve_explicit_reference(self, bottom_idx, ref_index, ref_id):
        if ref_id is not None:
            if ref_id not in self._id_to_index:
                raise ValueError(f"Unknown explicit ref_id: {ref_id}")
            resolved = self._id_to_index[ref_id]
            if ref_index is not None and int(ref_index) != resolved:
                raise ValueError(
                    f"Conflicting explicit ref_index={ref_index} and ref_id={ref_id} (index {resolved})"
                )
            ref_index = resolved
        ref_index = int(ref_index)
        if not (0 <= ref_index < len(self.pairs)):
            raise IndexError(f"Explicit ref_index out of range: {ref_index}")
        bottom = self.pairs[bottom_idx]
        top = self.pairs[ref_index]
        if (top["calligrapher"], top["pool_type"]) != (bottom["calligrapher"], bottom["pool_type"]):
            raise ValueError(
                f"Explicit reference {top.get('record_id')} crosses author/pool for {bottom.get('record_id')}"
            )
        if self.no_self_pair and not self._is_distinct_reference(bottom_idx, ref_index):
            raise RuntimeError(
                f"Explicit reference {top.get('record_id')} violates no_self_pair for {bottom.get('record_id')}"
            )
        return ref_index

    def jt_component(self, row, *, pixel=None, affine=None):
        if pixel is None:
            pixel = self.pixel_masking
        raw = load_cached_targets(
            self.target_cache_dir, row, index=self._cache_index, metadata=self._cache_metadata
        )
        regions = raw["regions"].astype(bool)
        text = raw["text"].astype(bool)
        if affine is not None:
            translate, scale = affine
            regions = np.stack(
                [_affine_mask_2d(reg.astype(np.uint8), translate, scale) > 0 for reg in regions],
                axis=0,
            )
            text = _affine_mask_2d(text.astype(np.uint8), translate, scale) > 0
        valid = ((regions & text).sum((1, 2)) >= self.jieti_valid_ink) & (
            raw["classes"] >= 0
        )
        grid = self.image_size // self.patch_size
        coverage = regions.reshape(len(regions), grid, self.patch_size, grid, self.patch_size).mean(
            (2, 4)
        )
        patches = coverage > self.mask_coverage_threshold
        choices = np.flatnonzero(valid & patches.any((1, 2))).tolist()
        if not choices and affine is not None:
            # Fallback to unwarped component if extreme shift clipped valid ink below threshold.
            return self.jt_component(row, pixel=pixel, affine=None)
        if not choices:
            raise ValueError(f"No usable JT component: {row['record_id']}")
        slot = random.choice(choices)
        selected = regions[slot] if pixel else patches[slot]
        return (
            selected,
            self._cache_index[row["target_path"]]["annotation_ids"][slot],
            JT_CLASSES[int(raw["classes"][slot])],
        )

    def __getitem__(self, draw):
        if hasattr(draw, "source"):
            index = int(draw.index)
            mode = draw.mode
            seed = int(draw.seed)
            win_mode_count = int(draw.win_mode_count)
            win_bf_active_count = int(draw.win_bf_active_count)
            ref_index = draw.ref_index
            ref_id = draw.ref_id
        else:
            index, mode, seed = draw[:3]
            win_mode_count = int(draw[3]) if len(draw) >= 4 else 0
            win_bf_active_count = int(draw[4]) if len(draw) >= 5 else 0
            ref_index = draw.ref_index if hasattr(draw, "ref_index") else (draw[5] if len(draw) >= 6 else None)
            ref_id = draw.ref_id if hasattr(draw, "ref_id") else (draw[6] if len(draw) >= 7 else None)
        with fixed_augmentation_seed(seed):
            bottom = self.pairs[index]
            if not is_mode_eligible(bottom, mode, allow_jt_only_full=self.allow_jt_only_full):
                raise ValueError(f"Ineligible {mode} record: {bottom['record_id']}")
            key = bottom["calligrapher"], bottom["pool_type"]
            if ref_index is not None or ref_id is not None:
                top_idx = self._resolve_explicit_reference(index, ref_index, ref_id)
            else:
                top_idx = self._pick_reference_index(index, self.pair_type_dict[key])
            top = self.pairs[top_idx]
            rows = [top, bottom]
            images = [self._load_image(r["image_path"]) for r in rows]
            targets = [self._load_image(r["target_path"], is_target=True) for r in rows]
            grid = self.image_size // self.patch_size
            component_id, component = -1, ""
            bf_ids = torch.full((2, BF_MASK_REGIONS), -1, dtype=torch.long)
            bf_available = torch.zeros(2, dtype=torch.long)
            bottom_affine = None
            if mode == "BF":
                draws = [self._bf_mask(r, with_selection=True) for r in rows]
                layers = []
                for j, (layer, ids, available) in enumerate(draws):
                    layers.append(layer)
                    bf_ids[j, : len(ids)] = torch.tensor(ids)
                    bf_available[j] = available
                if self.augment_bf:
                    if self.independent_row_augment:
                        affines = [
                            self._sample_affine(scale_mult=self.bf_aug_scale_mult),
                            self._sample_affine(scale_mult=self.bf_aug_scale_mult),
                        ]
                    else:
                        a0 = self._sample_affine(scale_mult=self.bf_aug_scale_mult)
                        affines = [a0, a0]
                    bottom_affine = affines[1]
                    images, targets, layers = map(
                        list,
                        zip(
                            *(
                                affine_row(im, gt, sem, tr, sc)
                                for im, gt, sem, (tr, sc) in zip(images, targets, layers, affines)
                            )
                        ),
                    )
                bg_rows = (
                    [background_pixel_mask(gt) for gt in targets] if self.pixel_masking else None
                )
                if self.augment_bf and self.color_jitter:
                    brightness, contrast = random.uniform(0.9, 1.1), random.uniform(0.9, 1.1)

                    def jitter(im):
                        return TF.adjust_contrast(TF.adjust_brightness(im, brightness), contrast)

                    images, targets = list(map(jitter, images)), list(map(jitter, targets))
                if self.pixel_masking:
                    merged = [(layer > 0) | bg for layer, bg in zip(layers, bg_rows)]
                    mask = np.concatenate(merged, axis=0).astype(bool)
                else:
                    mask = self._semantic_mask(*layers).astype(bool)
            else:
                if self.augment_all_modes:
                    if self.independent_row_augment:
                        affines = [self._sample_affine(), self._sample_affine()]
                    else:
                        a0 = self._sample_affine()
                        affines = [a0, a0]
                    bottom_affine = affines[1]
                    dummy = np.zeros((self.image_size, self.image_size), dtype=np.uint8)
                    images, targets, _ = map(
                        list,
                        zip(
                            *(
                                affine_row(im, gt, dummy, tr, sc)
                                for im, gt, (tr, sc) in zip(images, targets, affines)
                            )
                        ),
                    )
                if self.pixel_masking:
                    mask = np.zeros((2 * self.image_size, self.image_size), dtype=bool)
                    if mode == "FULL":
                        mask[self.image_size :] = True
                    else:
                        comp_pixels, component_id, component = self.jt_component(
                            bottom, pixel=True, affine=bottom_affine
                        )
                        mask[self.image_size :] = comp_pixels | background_pixel_mask(targets[1])
                else:
                    mask = np.zeros((2 * grid, grid), dtype=bool)
                    if mode == "FULL":
                        mask[grid:] = True
                    else:
                        mask[grid:], component_id, component = self.jt_component(
                            bottom, pixel=False, affine=bottom_affine
                        )
            target = torch.cat([_normalize(im) for im in targets], 1)
            crop = torch.tensor((0, 0, self.image_size, self.image_size))
            stroke_ref = self.stroke_reference(bottom, crop)
            if self.augment_all_modes:
                tx, ty = (0.0, 0.0) if bottom_affine is None else (float(bottom_affine[0][0]), float(bottom_affine[0][1]))
                sc = 1.0 if bottom_affine is None else float(bottom_affine[1])
                stroke_ref["affine"] = torch.tensor((tx, ty, sc), dtype=torch.float32)
            return dict(
                image=torch.cat([_normalize(im) for im in images], 1),
                target=target,
                mask=torch.from_numpy(mask),
                valid=torch.ones_like(target),
                mode=mode,
                win_mode_count=win_mode_count,
                win_bf_active_count=win_bf_active_count,
                sample_key=bottom["record_id"],
                reference_id=top.get("record_id", ""),
                target_path=bottom["target_path"],
                reference_path=top["target_path"],
                has_bf=bottom["has_bf"],
                has_jt=bottom["has_jt"],
                bf_selected_ids=bf_ids,
                bf_available=bf_available,
                component_id=component_id,
                component=component,
                stroke_reference=stroke_ref,
            )
