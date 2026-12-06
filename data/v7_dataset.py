"""Single-record, mode-dependent patch (default) or optional pixel masking on Run B data."""

import random
import numpy as np
import torch
from PIL import Image
from torchvision.transforms import InterpolationMode, functional as TF

from data.dual_dataset import DualDataset, MEAN, STD, fixed_augmentation_seed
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


class V7TrainDataset(DualDataset):
    def __init__(
        self,
        *args,
        augment_bf=True,
        color_jitter=False,
        pixel_masking=False,
        num_mask_annotations_bf=BF_MASK_REGIONS,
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

    def jt_component(self, row, *, pixel=None):
        if pixel is None:
            pixel = self.pixel_masking
        raw = load_cached_targets(
            self.target_cache_dir, row, index=self._cache_index, metadata=self._cache_metadata
        )
        regions = raw["regions"].astype(bool)
        valid = ((regions & raw["text"].astype(bool)).sum((1, 2)) >= self.jieti_valid_ink) & (
            raw["classes"] >= 0
        )
        grid = self.image_size // self.patch_size
        coverage = regions.reshape(len(regions), grid, self.patch_size, grid, self.patch_size).mean(
            (2, 4)
        )
        patches = coverage > self.mask_coverage_threshold
        choices = np.flatnonzero(valid & patches.any((1, 2))).tolist()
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
        index, mode, seed = draw[:3]
        win_mode_count = int(draw[3]) if len(draw) >= 4 else 0
        win_bf_active_count = int(draw[4]) if len(draw) >= 5 else 0
        with fixed_augmentation_seed(seed):
            bottom = self.pairs[index]
            if (
                mode not in ("BF", "JT", "FULL")
                or not bottom["has_jt" if mode == "JT" else "has_bf"]
            ):
                raise ValueError(f"Ineligible {mode} record: {bottom['record_id']}")
            key = bottom["calligrapher"], bottom["pool_type"]
            top = self.pairs[random.choice(self.pair_type_dict[key])]
            rows = [top, bottom]
            images = [self._load_image(r["image_path"]) for r in rows]
            targets = [self._load_image(r["target_path"], is_target=True) for r in rows]
            grid = self.image_size // self.patch_size
            component_id, component = -1, ""
            bf_ids = torch.full((2, BF_MASK_REGIONS), -1, dtype=torch.long)
            bf_available = torch.zeros(2, dtype=torch.long)
            if mode == "BF":
                draws = [self._bf_mask(r, with_selection=True) for r in rows]
                layers = []
                for j, (layer, ids, available) in enumerate(draws):
                    layers.append(layer)
                    bf_ids[j, : len(ids)] = torch.tensor(ids)
                    bf_available[j] = available
                if self.augment_bf:
                    shift = int(self.image_size * 0.05)
                    translate = [random.randint(-shift, shift) for _ in range(2)]
                    scale = random.uniform(0.9, 1.1)
                    images, targets, layers = map(
                        list,
                        zip(
                            *(
                                affine_row(im, gt, sem, translate, scale)
                                for im, gt, sem in zip(images, targets, layers)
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
            elif self.pixel_masking:
                mask = np.zeros((2 * self.image_size, self.image_size), dtype=bool)
                if mode == "FULL":
                    mask[self.image_size :] = True
                else:
                    comp_pixels, component_id, component = self.jt_component(bottom, pixel=True)
                    mask[self.image_size :] = comp_pixels | background_pixel_mask(targets[1])
            else:
                mask = np.zeros((2 * grid, grid), dtype=bool)
                if mode == "FULL":
                    mask[grid:] = True
                else:
                    mask[grid:], component_id, component = self.jt_component(bottom, pixel=False)
            target = torch.cat([_normalize(im) for im in targets], 1)
            crop = torch.tensor((0, 0, self.image_size, self.image_size))
            return dict(
                image=torch.cat([_normalize(im) for im in images], 1),
                target=target,
                mask=torch.from_numpy(mask),
                valid=torch.ones_like(target),
                mode=mode,
                win_mode_count=win_mode_count,
                win_bf_active_count=win_bf_active_count,
                sample_key=bottom["record_id"],
                target_path=bottom["target_path"],
                reference_path=top["target_path"],
                has_bf=bottom["has_bf"],
                has_jt=bottom["has_jt"],
                bf_selected_ids=bf_ids,
                bf_available=bf_available,
                component_id=component_id,
                component=component,
                stroke_reference=self.stroke_reference(bottom, crop),
            )
