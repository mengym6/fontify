"""Single-record, mode-dependent patch (default) or optional pixel masking on Run B data."""

import random
import numpy as np
import torch
from PIL import Image
from torchvision.transforms import InterpolationMode, functional as TF

from data.dual_dataset import DualDataset, MEAN, STD, fixed_augmentation_seed
from data.v7_sampler import is_mode_eligible
from tools.build_bf_focus_index import (
    DEFAULT_ACTIVE_FOCUS_TAGS,
    FOCUS_TAGS,
    load_bf_focus_index,
)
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
        bf_unmasked_top=False,
        bf_mask_policy="fixed",
        bf_target_ink_ratio=0.65,
        bf_focus_index=None,
        bf_focus_prob=0.0,
        bf_focus_tags=DEFAULT_ACTIVE_FOCUS_TAGS,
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
            bf_unmasked_top=bf_unmasked_top,
            bf_mask_policy=bf_mask_policy,
            bf_target_ink_ratio=bf_target_ink_ratio,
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
        self.bf_id_capacity = max(BF_MASK_REGIONS, int(getattr(self, "bf_max_regions", BF_MASK_REGIONS)))
        self.bf_focus_prob = float(bf_focus_prob)
        if not (0.0 <= self.bf_focus_prob <= 1.0):
            raise ValueError(f"bf_focus_prob must be in [0, 1], got {bf_focus_prob}")
        if isinstance(bf_focus_tags, str):
            parsed_tags = tuple(t.strip() for t in bf_focus_tags.split(",") if t.strip())
        else:
            parsed_tags = tuple(str(t).strip() for t in bf_focus_tags if str(t).strip())
        if not parsed_tags or any(t not in FOCUS_TAGS for t in parsed_tags):
            raise ValueError(f"Invalid bf_focus_tags={bf_focus_tags!r}; valid={FOCUS_TAGS}")
        self.bf_focus_tags = tuple(dict.fromkeys(parsed_tags))
        if self.bf_focus_prob > 0.0 and bf_focus_index is None:
            raise ValueError("bf_focus_prob > 0 requires bf_focus_index")
        if bf_focus_index is None:
            self.bf_focus_map = None
        elif isinstance(bf_focus_index, dict):
            allowed = set(self.bf_focus_tags)
            self.bf_focus_map = {
                str(rid): {
                    str(t): sorted({int(x) for x in lids})
                    for t, lids in tmap.items()
                    if str(t) in allowed and lids
                }
                for rid, tmap in bf_focus_index.items()
            }
            self.bf_focus_map = {rid: tm for rid, tm in self.bf_focus_map.items() if tm}
        else:
            self.bf_focus_map = load_bf_focus_index(bf_focus_index, allowed_tags=self.bf_focus_tags)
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

    def _pick_focus_layer(self, bottom, n_layers, seed):
        """Sample a targeted BF stage anchor using an independent RNG stream (zero base RNG drift)."""
        focus_seed = (int(seed) ^ 0x2F6E2B109C4D5E7A) if seed is not None else 0x2F6E2B109C4D5E7A
        focus_rng = random.Random(focus_seed)
        if self.bf_focus_prob <= 0.0 or not self.bf_focus_map:
            return None, False, "", "none", focus_rng
        if focus_rng.random() >= self.bf_focus_prob:
            return None, False, "", "none", focus_rng
        tag_map = self.bf_focus_map.get(str(bottom.get("record_id", "")))
        avail = {
            t: [int(lid) for lid in lids if 0 <= int(lid) < int(n_layers)]
            for t, lids in (tag_map or {}).items()
        }
        avail = {t: lids for t, lids in avail.items() if lids}
        if not avail:
            return None, True, "", "no_focus_tag", focus_rng
        chosen_tag = focus_rng.choice(sorted(avail.keys()))
        anchor_lid = int(focus_rng.choice(avail[chosen_tag]))
        return anchor_lid, True, chosen_tag, "none", focus_rng

    def _select_dynamic_bf_lower(
        self,
        bottom,
        lower_gt_ink,
        bottom_affine,
        seed,
        *,
        max_retries=16,
        focus_layer_id=None,
        focus_meta=None,
    ):
        """Select a prefix of shuffled lower BF layers targeting `bf_target_ink_ratio`.

        Uses a dedicated RNG stream derived from `seed` so the base augmentation/upper-row
        RNG sequence is never perturbed. Evaluates hidden ink ratio on the augmented 448x448
        target GT (gray < 128) after 16x16 patch projection (`cov > mask_coverage_threshold`).
        """
        raw_layers, all_ids = self._load_bf_layers(bottom, with_ids=True)
        n_layers = int(len(raw_layers))
        side = self.image_size
        ps = self.patch_size
        grid = side // ps
        target_ratio = float(self.bf_target_ink_ratio)
        if focus_layer_id is not None and not (0 <= int(focus_layer_id) < n_layers):
            focus_layer_id = None

        dyn_seed = (int(seed) ^ 0x5BF03635A1B2C3D4) if seed is not None else 0x5BF03635A1B2C3D4
        dyn_rng = random.Random(dyn_seed)

        warped_cache = {}

        def get_warped(idx):
            arr = warped_cache.get(idx)
            if arr is None:
                base = (raw_layers[idx] > 0).astype(np.uint8)
                if bottom_affine is not None:
                    tr, sc = bottom_affine
                    arr = _affine_mask_2d(base, tr, sc) > 0
                else:
                    arr = base > 0
                warped_cache[idx] = arr
            return arr

        pix = lower_gt_ink.reshape(grid, ps, grid, ps).sum((1, 3))
        total_ink = int(pix.sum())
        if total_ink <= 0:
            if focus_layer_id is not None:
                chosen0 = int(focus_layer_id)
            else:
                chosen0 = dyn_rng.sample(range(n_layers), n_layers)[0]
            if focus_meta is not None:
                focus_meta["hit"] = focus_layer_id is not None and chosen0 == int(focus_layer_id)
            return get_warped(chosen0).astype(np.uint8), [all_ids[chosen0]], 0, "zero_gt_ink"

        fallback_best = None
        fallback_dist = float("inf")
        for attempt in range(max_retries + 1):
            if attempt == 0 and focus_layer_id is not None:
                fl = int(focus_layer_id)
                others = [j for j in range(n_layers) if j != fl]
                order = [fl] + dyn_rng.sample(others, len(others))
            else:
                order = dyn_rng.sample(range(n_layers), n_layers)
            region = np.zeros((side, side), dtype=bool)
            best_valid = None
            best_valid_dist = float("inf")
            for k in range(1, n_layers + 1):
                region = region | get_warped(order[k - 1])
                cov = region.reshape(grid, ps, grid, ps).mean((1, 3))
                patch_mask = cov > self.mask_coverage_threshold
                hidden_ink = int(pix[patch_mask].sum())
                ratio = hidden_ink / total_ink
                dist = abs(ratio - target_ratio)
                if attempt == 0 and dist < fallback_dist - 1e-12:
                    fallback_dist = dist
                    fallback_best = (region.copy(), list(order[:k]))
                if 0 < hidden_ink < total_ink and dist < best_valid_dist - 1e-12:
                    best_valid_dist = dist
                    best_valid = (region.copy(), list(order[:k]))
                if ratio >= target_ratio:
                    break
            if best_valid is not None:
                chosen_lids = best_valid[1]
                if focus_meta is not None:
                    focus_meta["hit"] = focus_layer_id is not None and int(focus_layer_id) in chosen_lids
                reason = "none" if attempt == 0 else "reshuffle_valid"
                return (
                    best_valid[0].astype(np.uint8),
                    [all_ids[j] for j in chosen_lids],
                    attempt,
                    reason,
                )

        # Deterministic single-layer scan if every random permutation jumped 0 -> 1.
        best_single = None
        best_single_dist = float("inf")
        for idx in range(n_layers):
            layer_b = get_warped(idx)
            cov = layer_b.reshape(grid, ps, grid, ps).mean((1, 3))
            patch_mask = cov > self.mask_coverage_threshold
            hidden_ink = int(pix[patch_mask].sum())
            if 0 < hidden_ink < total_ink:
                dist = abs((hidden_ink / total_ink) - target_ratio)
                if dist < best_single_dist - 1e-12:
                    best_single_dist = dist
                    best_single = (layer_b.copy(), [idx])
        if best_single is not None:
            chosen_lids = best_single[1]
            if focus_meta is not None:
                focus_meta["hit"] = focus_layer_id is not None and int(focus_layer_id) in chosen_lids
            return (
                best_single[0].astype(np.uint8),
                [all_ids[j] for j in chosen_lids],
                max_retries + 1,
                "single_layer_scan",
            )

        assert fallback_best is not None
        chosen_lids = fallback_best[1]
        if focus_meta is not None:
            focus_meta["hit"] = focus_layer_id is not None and int(focus_layer_id) in chosen_lids
        return (
            fallback_best[0].astype(np.uint8),
            [all_ids[j] for j in chosen_lids],
            max_retries + 1,
            "no_strict_valid_candidate",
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
            cap = int(getattr(self, "bf_id_capacity", BF_MASK_REGIONS))
            bf_ids = torch.full((2, cap), -1, dtype=torch.long)
            bf_selected_lengths = torch.zeros(2, dtype=torch.long)
            bf_top_sampled_ids = torch.full((cap,), -1, dtype=torch.long)
            bf_top_sampled_length = 0
            bf_top_effective_ids = torch.full((cap,), -1, dtype=torch.long)
            bf_top_effective_length = 0
            bf_available = torch.zeros(2, dtype=torch.long)
            bf_mask_retry_count = 0
            mask_fallback = "none"
            bf_target_ink_ratio = -1.0
            bf_focus_triggered = False
            bf_focus_hit = False
            bf_focus_tag = ""
            bf_focus_fallback = "none"
            bottom_affine = None
            if mode == "BF":
                # Keep original RNG draw order intact across R1 / U1 / D65 / D50 / UD.
                draws = [self._bf_mask(r, with_selection=True) for r in rows]
                layers = []
                for j, (layer, _ids, available) in enumerate(draws):
                    layers.append(layer)
                    bf_available[j] = available
                top_sampled_ids = list(draws[0][1])
                bot_effective_ids = list(draws[1][1])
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
                anchor_lid = None
                focus_rng = None
                if self.bf_focus_prob > 0.0 and self.bf_focus_map is not None:
                    (
                        anchor_lid,
                        bf_focus_triggered,
                        bf_focus_tag,
                        bf_focus_fallback,
                        focus_rng,
                    ) = self._pick_focus_layer(bottom, int(bf_available[1].item()), seed)
                if self.bf_mask_policy == "dynamic_ink":
                    bf_target_ink_ratio = float(self.bf_target_ink_ratio)
                    lower_gt_ink = np.asarray(targets[1].convert("L")) < 128
                    focus_meta = {}
                    (
                        dyn_lower,
                        bot_effective_ids,
                        bf_mask_retry_count,
                        mask_fallback,
                    ) = self._select_dynamic_bf_lower(
                        bottom,
                        lower_gt_ink,
                        bottom_affine,
                        seed,
                        focus_layer_id=anchor_lid,
                        focus_meta=focus_meta,
                    )
                    layers[1] = dyn_lower
                    if anchor_lid is not None:
                        bf_focus_hit = bool(focus_meta.get("hit", False))
                        if not bf_focus_hit and bf_focus_fallback == "none":
                            bf_focus_fallback = "dynamic_retry_dropped_anchor"
                elif anchor_lid is not None:
                    raw_layers, all_ids = self._load_bf_layers(bottom, with_ids=True)
                    n_layers = int(len(raw_layers))
                    k = min(BF_MASK_REGIONS, n_layers)
                    others = [j for j in range(n_layers) if j != anchor_lid]
                    chosen_lids = [anchor_lid] + (focus_rng.sample(others, k - 1) if k > 1 else [])
                    raw_union = raw_layers[chosen_lids].any(axis=0).astype(np.uint8)
                    if bottom_affine is not None:
                        tr, sc = bottom_affine
                        layers[1] = _affine_mask_2d(raw_union, tr, sc)
                    else:
                        layers[1] = raw_union
                    bot_effective_ids = [all_ids[j] for j in chosen_lids]
                    bf_focus_hit = True
                if self.pixel_masking:
                    merged = [(layer > 0) | bg for layer, bg in zip(layers, bg_rows)]
                    mask = np.concatenate(merged, axis=0).astype(bool)
                else:
                    mask = self._semantic_mask(*layers).astype(bool)
                if self.bf_unmasked_top:
                    top_effective_ids = []
                    mask[: mask.shape[0] // 2] = False
                else:
                    top_effective_ids = list(top_sampled_ids)
                if max(len(top_sampled_ids), len(bot_effective_ids)) > cap:
                    raise ValueError(
                        f"BF selected ID count exceeds capacity {cap}: "
                        f"top={len(top_sampled_ids)}, bottom={len(bot_effective_ids)}"
                    )
                if top_sampled_ids:
                    bf_top_sampled_ids[: len(top_sampled_ids)] = torch.tensor(
                        top_sampled_ids, dtype=torch.long
                    )
                bf_top_sampled_length = len(top_sampled_ids)
                if top_effective_ids:
                    t_eff = torch.tensor(top_effective_ids, dtype=torch.long)
                    bf_ids[0, : len(top_effective_ids)] = t_eff
                    bf_top_effective_ids[: len(top_effective_ids)] = t_eff
                bf_top_effective_length = len(top_effective_ids)
                if bot_effective_ids:
                    bf_ids[1, : len(bot_effective_ids)] = torch.tensor(
                        bot_effective_ids, dtype=torch.long
                    )
                bf_selected_lengths[0] = len(top_effective_ids)
                bf_selected_lengths[1] = len(bot_effective_ids)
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
            lower_mask = mask[mask.shape[0] // 2 :]
            masked_patch_ratio = float(lower_mask.mean())
            if mode == "FULL":
                hidden_ink_ratio = 1.0
            else:
                lower_gt_ink = np.asarray(targets[1].convert("L")) < 128
                total_ink = int(lower_gt_ink.sum())
                if total_ink > 0:
                    if self.pixel_masking:
                        lower_mask_px = lower_mask
                    else:
                        lower_mask_px = np.repeat(
                            np.repeat(lower_mask, self.patch_size, axis=0), self.patch_size, axis=1
                        )
                    hidden_ink_ratio = float((lower_gt_ink & lower_mask_px).sum() / total_ink)
                else:
                    hidden_ink_ratio = 0.0
            target = torch.cat([_normalize(im) for im in targets], 1)
            crop = torch.tensor((0, 0, self.image_size, self.image_size))
            stroke_ref = self.stroke_reference(bottom, crop)
            tx, ty = (
                (0.0, 0.0)
                if bottom_affine is None
                else (float(bottom_affine[0][0]), float(bottom_affine[0][1]))
            )
            sc = 1.0 if bottom_affine is None else float(bottom_affine[1])
            bf_affine_params = torch.tensor((tx, ty, sc), dtype=torch.float32)
            if self.augment_all_modes:
                stroke_ref["affine"] = bf_affine_params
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
                calligrapher=bottom.get("calligrapher", ""),
                target_path=bottom["target_path"],
                reference_path=top["target_path"],
                has_bf=bottom["has_bf"],
                has_jt=bottom["has_jt"],
                bf_selected_ids=bf_ids,
                bf_selected_lengths=bf_selected_lengths,
                bf_top_sampled_ids=bf_top_sampled_ids,
                bf_top_sampled_length=bf_top_sampled_length,
                bf_top_effective_ids=bf_top_effective_ids,
                bf_top_effective_length=bf_top_effective_length,
                bf_available=bf_available,
                bf_mask_retry_count=bf_mask_retry_count,
                bf_target_ink_ratio=bf_target_ink_ratio,
                bf_focus_triggered=bf_focus_triggered,
                bf_focus_hit=bf_focus_hit,
                bf_focus_tag=bf_focus_tag,
                bf_focus_fallback=bf_focus_fallback,
                bf_affine_params=bf_affine_params,
                masked_patch_ratio=masked_patch_ratio,
                hidden_ink_ratio=hidden_ink_ratio,
                mask_fallback=mask_fallback,
                component_id=component_id,
                component=component,
                stroke_reference=stroke_ref,
            )
