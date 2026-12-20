"""Train Run B v7.7. v7.6 objective + FULL-budget mode cycles, warm-start continuation, Skeleton Recall
and native-resolution VGG content on the JT/FULL lower glyph."""

import argparse
from collections import Counter
from contextlib import contextmanager, nullcontext
import json
import math
import os
from pathlib import Path
import random

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader

from data.dual_dataset import DualDataset
from data.v7_dataset import BACKGROUND_GRAY_THRESHOLD, BF_MASK_REGIONS, V7TrainDataset
from data.v7_sampler import (
    DEFAULT_MODE_CYCLE,
    DEFAULT_MODE_RATIOS,
    ModeSampler,
    SAMPLER_VERSION,
    epoch_draw_count,
)
from data.v9_dataset import V9Dataset
from data.v9_sampler import V9MultiSourceSampler, parse_source_ratios
from stroke_extraction import RGB_PARENT_SHA256, V3_TEACHER_SHA256, weight_files
from stroke_extraction.regions import FrozenStrokeRegions
from tools.build_bf_focus_index import (
    DEFAULT_ACTIVE_FOCUS_TAGS,
    FOCUS_TAGS,
    load_bf_focus_index,
)
from tools.dual_view_protocol import cache_hash, hash_files, sha256_file
from util.checkpoint import read_rgb_checkpoint
from util.lr_decay import (
    FREEZE_MODES,
    apply_freeze_mode,
    inspect_param_groups,
    param_groups_lrd,
    parameter_sha256,
    set_frozen_modules_eval,
)
from util.lr_sched import adjust_learning_rate
from util.masking_generator import MaskingGenerator
from util.misc import NativeScalerWithGradNormCount
from util.pen_loss import (
    STYLE_GEOMS,
    blur_pyramid_loss,
    local_bf_loss,
    multiscale_soft_dice_loss,
    pixel_domain,
    skeleton_recall_loss,
    terminal_detail_loss,
    ink_spread_loss,
    uniform_rgb_loss,
    vgg_content_per_sample,
    vgg_style_per_sample,
)
from util.runb_data import DATA_PROFILES, fixed_counts, validation_files
from util.stroke_rgb_validation import rgb01
from util.v8_gen_metrics import (
    ModelEMA,
    OfflineVGGPerceptual,
    per_glyph_gen_metrics,
    summarize_gen_metrics,
)
from util.v7_gan import (
    PatchDiscriminator,
    attach_discriminator,
    discriminator_hinge,
    generator_adv_per_sample,
    get_discriminator,
)
from util.v7_loss import (
    _edge_loss,
    _static_bf_domains,
    adv_schedule,
    BF_EXTRA_DEFECT_WEIGHT,
    BF_MIN_SUPPORT_PIXELS,
    BF_MISSING_DEFECT_WEIGHT,
    BF_NORM_MODE,
    BF_WARMUP_DURATION,
    BF_WARMUP_EPOCHS,
    BF_WEIGHT_FINAL,
    DEFAULT_MODE_WEIGHTS,
    EDGE_BETA,
    EDGE_SCALES,
    EDGE_SCALE_WEIGHTS,
    EDGE_WARMUP_DURATION,
    EDGE_WARMUP_EPOCHS,
    EDGE_WEIGHT_FINAL,
    GLOBAL_RGB_EXTRA_WEIGHT,
    SMOOTH_L1_BETA,
    STYLE_WEIGHT_FINAL,
    bf_local_weight,
    configure_v7,
    teacher_row,
)
from util.v7_preview import card, png
from util.v7_stroke_card import jt_training_card, validation_card
try:
    from util.v7_dashboard import DASHBOARD, PARTS, TRAIN_SLOTS, Dashboard, parts_dict, train_slots
except ModuleNotFoundError as _tb_exc:
    if _tb_exc.name not in ("tensorboard", "torch.utils.tensorboard"):
        raise
    DASHBOARD = "tensorboard-v2"
    PARTS = (
        "RGB",
        "VGG Style",
        "Edge",
        "Local BF",
        "Skeleton",
        "Content",
        "Tolerance",
        "Adversarial",
        "Terminal",
        "Spread",
        "Dice",
    )
    TRAIN_SLOTS = 128

    def parts_dict(values):
        return {k: float(x) for k, x in zip(PARTS, values, strict=True)}

    def train_slots(plan, world, limit=TRAIN_SLOTS, microbatch_size=1):
        if not 1 <= limit <= TRAIN_SLOTS:
            raise ValueError(f"train preview count must be between 1 and {TRAIN_SLOTS}")
        mb = max(1, int(microbatch_size))
        block = mb * world
        pools = {}
        for start in range(0, len(plan), block):
            for offset in range(min(mb, len(plan) - start)):
                index = start + offset
                pools.setdefault(plan[index].mode, []).append(index)
        n = sum(map(len, pools.values()))
        limit = min(limit, n)
        counts = {m: limit * len(p) // n for m, p in pools.items()}
        for m in sorted(pools, key=lambda k: -(limit * len(pools[k]) % n))[
            : limit - sum(counts.values())
        ]:
            counts[m] += 1
        if limit >= len(pools):
            for m in pools:
                if not counts[m]:
                    donor = max(counts, key=counts.get)
                    counts[donor] -= 1
                    counts[m] += 1
        indices = sorted(
            pool[(2 * j + 1) * len(pool) // (2 * counts[m])]
            for m, pool in pools.items()
            for j in range(counts[m])
        )
        return {idx: slot for slot, idx in enumerate(indices)}

    class Dashboard:
        def __init__(self, directory):
            raise ModuleNotFoundError("tensorboard is required for Dashboard logging") from _tb_exc

VERSION = "runb-v7.7-full-budget-9"
TRAIN_SHA = "1e50d03d4b47023c2671a0acba3329230a0d7319c0d586c6c2fb1810d839c43b"
VAL_SHA = "5a21de10e308f3f204e042203d7b17d65f96954c0523a7815a6ac8177bb4a384"
CACHE_SHA = "8798820cc0043ffc37cf6965af78fb1c12a9eff25f18e596c0fa6f7c65f3ac65"
ARCH = "vit_base_patch16_input896x448_win_dec64_8glb_sl1"
# Named mode cycles. bf70 is the v7.4-v7.6 default; full40 moves budget from saturated BF to FULL.
MODE_CYCLES = {
    "bf70": DEFAULT_MODE_CYCLE,
    "bf60_jt20_full20": ("BF", "BF", "JT", "BF", "FULL", "BF", "BF", "JT", "BF", "FULL"),
    "bf50_jt20_full30": ("BF", "FULL", "JT", "BF", "BF", "FULL", "BF", "JT", "BF", "FULL"),
    "full100": ("FULL",),
    "bf50_full50": ("BF", "FULL"),
    "full40": ("BF", "FULL", "JT", "BF", "FULL", "BF", "FULL", "JT", "BF", "FULL"),
    "full50": ("BF", "FULL", "JT", "FULL", "BF", "FULL", "BF", "JT", "FULL", "FULL"),
    "full60": ("FULL", "BF", "FULL", "JT", "FULL", "FULL", "BF", "FULL", "JT", "FULL"),
}


def mode_cycle(args):
    return MODE_CYCLES[getattr(args, "mode_cycle", "bf70")]


def mode_ratios(cycle):
    return {m: cycle.count(m) / len(cycle) for m in ("BF", "JT", "FULL")}


def data_profile(args):
    name = getattr(args, "data_profile", "reviewed_229")
    if name not in DATA_PROFILES:
        raise ValueError(f"unknown data profile: {name}")
    return name, DATA_PROFILES[name]


def check_inputs(args):
    root = args.data_path
    _, profile = data_profile(args)
    train_file = root / "train_json_dual_complete/train_dual.json"
    fixed = root / "val_pairs_fixed_clean.json"
    val_files = validation_files(root)
    stamp = dict(
        train_sha256=sha256_file(train_file),
        val_sha256=hash_files(val_files),
        fixed_sha256=sha256_file(fixed),
        target_cache_sha256=cache_hash(root / "dual_targets_complete"),
        teacher_sha256=hash_files(weight_files(args.teacher)),
        parent_sha256=sha256_file(args.parent),
    )
    if (
        stamp["train_sha256"],
        stamp["val_sha256"],
        fixed_counts(fixed),
        stamp["target_cache_sha256"],
        stamp["teacher_sha256"],
        stamp["parent_sha256"],
    ) != (
        profile["train_sha256"],
        profile["val_sha256"],
        profile["fixed_counts"],
        profile["cache_sha256"],
        V3_TEACHER_SHA256,
        RGB_PARENT_SHA256,
    ):
        raise ValueError(
            "dataset split, RGB ep14 parent, or frozen v3 epoch-30 teacher does not match profile"
        )
    return train_file, val_files, fixed, stamp


def datasets(args, train_file, val_files, fixed):
    root = args.data_path
    _, profile = data_profile(args)
    mask = MaskingGenerator((56, 28), 784, max_num_patches=392)
    cache = root / "dual_targets_complete"
    train = V7TrainDataset(
        root,
        [train_file],
        cache,
        mask,
        augment_bf=not args.no_bf_augment,
        color_jitter=args.bf_color_jitter,
        pixel_masking=args.pixel_masking,
        augment_all_modes=bool(getattr(args, "augment_all_modes", False)),
        augment_shift=float(getattr(args, "augment_shift", 0.05)),
        augment_scale=float(getattr(args, "augment_scale", 0.10)),
        bf_aug_scale_mult=float(getattr(args, "bf_aug_scale_mult", 1.0)),
        independent_row_augment=bool(getattr(args, "independent_row_augment", False)),
        no_self_pair=bool(getattr(args, "no_self_pair", False)),
        allow_jt_only_full=bool(getattr(args, "allow_jt_only_full", False)),
        bf_unmasked_top=bool(getattr(args, "bf_unmasked_top", False)),
        bf_mask_policy=str(getattr(args, "bf_mask_policy", "fixed")),
        bf_target_ink_ratio=float(getattr(args, "bf_target_ink_ratio", 0.65)),
        bf_focus_index=(
            getattr(args, "bf_focus_index", None)
            if float(getattr(args, "bf_focus_prob", 0.0)) > 0.0
            else None
        ),
        bf_focus_prob=float(getattr(args, "bf_focus_prob", 0.0)),
        bf_focus_tags=getattr(args, "bf_focus_tags", ",".join(DEFAULT_ACTIVE_FOCUS_TAGS)),
    )
    val = DualDataset(
        root, val_files, cache, mask, is_train=False, fixed_pair_path=fixed, stroke_references=True
    )
    if (
        Counter(r["pool_type"] for r in train.pairs) != profile["train_pools"]
        or len(val) != profile["val_len"]
    ):
        raise ValueError("wrong v7 training or fixed validation population")
    return train, val


def generator(args, state=None):
    import models_train

    decoder_type = getattr(args, "decoder", "linear")
    drop_path_rate = float(getattr(args, "drop_path", 0.1))
    model = getattr(models_train, ARCH)(
        dual_view=False, decoder_type=decoder_type, drop_path_rate=drop_path_rate
    )
    if state is None:
        state = read_rgb_checkpoint(args.parent)["model"]
    if decoder_type == "progressive" and not any(
        k.startswith("progressive_decoder.") for k in state
    ):
        filtered = {
            k: v for k, v in state.items() if not k.startswith(("decoder_embed.", "decoder_pred."))
        }
        missing, unexpected = model.load_state_dict(filtered, strict=False)
        if unexpected or not all(k.startswith("progressive_decoder.") for k in missing):
            raise ValueError(
                f"encoder warm-start mismatch: missing={missing[:5]}, unexpected={unexpected[:5]}"
            )
    else:
        model.load_state_dict(state, strict=True)
    teacher = FrozenStrokeRegions(args.teacher, args.data_path, capture_matched=True, bf_only=True)
    model = configure_v7(model, teacher)
    model.style_weight = float(getattr(args, "style_weight", STYLE_WEIGHT_FINAL))
    model.style_geom = str(getattr(args, "style_geom", "canvas_224"))
    model.bf_loss_lower_only = bool(getattr(args, "bf_loss_lower_only", False))
    model.edge_weight_final = float(getattr(args, "edge_weight", EDGE_WEIGHT_FINAL))
    model.edge_warmup_epochs = int(getattr(args, "edge_start_epoch", EDGE_WARMUP_EPOCHS))
    model.loss_warmup_duration = int(getattr(args, "edge_ramp_epochs", EDGE_WARMUP_DURATION))
    model.bf_weight_final = float(getattr(args, "bf_weight", BF_WEIGHT_FINAL))
    model.bf_warmup_epochs = int(getattr(args, "bf_start_epoch", BF_WARMUP_EPOCHS))
    model.bf_warmup_duration = int(getattr(args, "bf_ramp_epochs", BF_WARMUP_DURATION))
    model.bf_extra_defect_weight = float(getattr(args, "bf_extra_k", BF_EXTRA_DEFECT_WEIGHT))
    model.bf_missing_defect_weight = float(getattr(args, "bf_missing_k", BF_MISSING_DEFECT_WEIGHT))
    model.bf_source = getattr(args, "bf_source", "teacher")
    model.edge_mode = getattr(args, "edge_mode", "smooth_ms")
    model.mode_weights = mode_ratios(mode_cycle(args))
    model.skeleton_weight = float(getattr(args, "skeleton_weight", 0.0))
    model.skeleton_tube_radius = int(getattr(args, "skeleton_tube_radius", 1))
    model.skeleton_match_gt = bool(getattr(args, "skeleton_match_gt", False))
    model.content_weight = float(getattr(args, "content_weight", 0.0))
    model.tolerance_weight = float(getattr(args, "tolerance_weight", 0.0))
    model.adv_weight = float(getattr(args, "adv_weight", 0.0))
    model.adv_start_epoch = int(getattr(args, "adv_start_epoch", 1))
    model.adv_ramp_epochs = int(getattr(args, "adv_ramp_epochs", 2))
    model.terminal_weight = float(getattr(args, "terminal_weight", 0.0))
    model.terminal_radius = int(getattr(args, "terminal_radius", 6))
    model.terminal_missing_k = float(getattr(args, "terminal_missing_k", 2.0))
    model.hard_gamma = float(getattr(args, "hard_gamma", 0.0))
    model.spread_weight = float(getattr(args, "spread_weight", 0.0))
    model.dice_weight = float(getattr(args, "dice_weight", 0.0))
    if getattr(args, "init_from", None) is not None:
        # Warm-started continuation: the parent run already finished its Local BF / Edge warmups.
        model.bf_warmup_epochs = model.bf_warmup_duration = 0
        model.edge_warmup_epochs = model.loss_warmup_duration = 0
    return model


def gather(obj, world):
    if world == 1:
        return [obj]
    result = [None] * world if dist.get_rank() == 0 else None
    dist.gather_object(obj, result, dst=0)
    return result


def atomic_save(value, path):
    tmp = path.with_suffix(".tmp")
    torch.save(value, tmp)
    tmp.replace(path)


def _parse_epoch_set(spec):
    if not spec:
        return set()
    if isinstance(spec, (set, list, tuple)):
        out = {int(x) for x in spec}
    else:
        out = {int(part.strip()) for part in str(spec).split(",") if part.strip()}
    if any(ep < 0 for ep in out):
        raise ValueError(f"Epoch indices must be non-negative, got {sorted(out)}")
    return out


def _serialize_np_rng(state):
    return (
        str(state[0]),
        [int(x) for x in state[1].tolist()],
        int(state[2]),
        int(state[3]),
        float(state[4]),
    )


def _deserialize_np_rng(state):
    return (
        state[0],
        np.asarray(state[1], dtype=np.uint32),
        int(state[2]),
        int(state[3]),
        float(state[4]),
    )


_STAGE2_FORK_IGNORED_KEYS = frozenset(
    (
        "stage2_start_epoch",
        "stage2_source_ratios",
        "stage2_mode_cycle",
        "stage2_bf_scale_mult",
        "stage2_lr_mult",
        "stage2_keep_augment",
        "stage2_bf_focus_index_sha256",
        "stage2_bf_focus_prob",
        "stage2_bf_focus_tags",
        "parent_state_sha256",
    )
)


def _parse_focus_tags(raw):
    if isinstance(raw, (list, tuple, set)):
        tags = tuple(str(t).strip() for t in raw if str(t).strip())
    else:
        tags = tuple(t.strip() for t in str(raw).split(",") if t.strip())
    if not tags or any(t not in FOCUS_TAGS for t in tags):
        raise ValueError(f"invalid --bf-focus-tags: {raw!r} (valid: {FOCUS_TAGS})")
    return tuple(dict.fromkeys(tags))


def _bf_stage_bucket(n_avail):
    n = int(n_avail)
    if n <= 11:
        return "3-11"
    if n <= 20:
        return "12-20"
    if n <= 35:
        return "21-35"
    return "36+"


def _empty_bf_mask_acc():
    return dict(
        count=0,
        hidden_ink_sum=0.0,
        masked_patch_sum=0.0,
        top_sampled_sum=0,
        top_effective_sum=0,
        bot_effective_sum=0,
        gt11_selected=0,
        empty_hidden=0,
        empty_visible=0,
        within_10pp=0,
        retry_sum=0,
        fallbacks={},
        focus_triggered=0,
        focus_hit=0,
        focus_by_tag={},
        focus_fallbacks={},
        by_bucket={},
        by_author={},
    )


def _empty_local_bf_acc():
    return dict(
        count=0,
        union_px=0,
        extra_domain_px=0,
        missing_domain_px=0,
        extra_active_px=0,
        missing_active_px=0,
        matched_stages=0,
        total_stages=0,
        missing_stages=0,
        by_author={},
    )


def _update_bf_bucket(slot, hir, mpr, bot_eff, retry, fb, target_ratio):
    slot["count"] = slot.get("count", 0) + 1
    slot["hidden_ink_sum"] = slot.get("hidden_ink_sum", 0.0) + hir
    slot["masked_patch_sum"] = slot.get("masked_patch_sum", 0.0) + mpr
    slot["bot_effective_sum"] = slot.get("bot_effective_sum", 0) + bot_eff
    slot["gt11_selected"] = slot.get("gt11_selected", 0) + int(bot_eff > BF_MASK_REGIONS)
    slot["empty_hidden"] = slot.get("empty_hidden", 0) + int(hir <= 0.0)
    slot["empty_visible"] = slot.get("empty_visible", 0) + int(hir >= 1.0)
    slot["retry_sum"] = slot.get("retry_sum", 0) + retry
    if target_ratio > 0.0:
        slot["within_10pp"] = slot.get("within_10pp", 0) + int(abs(hir - target_ratio) <= 0.10)
    if fb != "none":
        slot["fallback_count"] = slot.get("fallback_count", 0) + 1


def _merge_bf_mask_accs(accs):
    out = _empty_bf_mask_acc()
    for a in accs:
        if not a:
            continue
        for k in (
            "count", "top_sampled_sum", "top_effective_sum", "bot_effective_sum",
            "gt11_selected", "empty_hidden", "empty_visible", "within_10pp", "retry_sum",
            "focus_triggered", "focus_hit",
        ):
            out[k] += int(a.get(k, 0))
        out["hidden_ink_sum"] += float(a.get("hidden_ink_sum", 0.0))
        out["masked_patch_sum"] += float(a.get("masked_patch_sum", 0.0))
        for dict_key in ("fallbacks", "focus_by_tag", "focus_fallbacks"):
            for fk, cnt in (a.get(dict_key) or {}).items():
                out[dict_key][fk] = out[dict_key].get(fk, 0) + int(cnt)
        for group_key in ("by_bucket", "by_author"):
            dst = out[group_key]
            for name, slot in (a.get(group_key) or {}).items():
                cur = dst.setdefault(name, {})
                for sk, sv in slot.items():
                    cur[sk] = cur.get(sk, 0.0 if isinstance(sv, float) else 0) + sv
    return out


def _finalize_bf_mask_summary(acc, *, has_target=False):
    def _fmt(slot):
        n = int(slot.get("count", 0))
        if n <= 0:
            return {"count": 0}
        res = dict(
            count=n,
            hidden_ink_mean=float(slot.get("hidden_ink_sum", 0.0)) / n,
            masked_patch_mean=float(slot.get("masked_patch_sum", 0.0)) / n,
            bot_selected_mean=float(slot.get("bot_effective_sum", 0)) / n,
            gt11_selected=int(slot.get("gt11_selected", 0)),
            empty_hidden=int(slot.get("empty_hidden", 0)),
            empty_visible=int(slot.get("empty_visible", 0)),
            retry_total=int(slot.get("retry_sum", 0)),
            fallback_count=int(slot.get("fallback_count", 0)),
        )
        if has_target:
            res["within_10pp_rate"] = float(slot.get("within_10pp", 0)) / n
        return res

    n = int(acc.get("count", 0))
    overall = _fmt(acc)
    if n > 0:
        overall["top_sampled_mean"] = float(acc.get("top_sampled_sum", 0)) / n
        overall["top_effective_mean"] = float(acc.get("top_effective_sum", 0)) / n
        overall["fallbacks"] = dict(sorted((acc.get("fallbacks") or {}).items()))
        f_trig = int(acc.get("focus_triggered", 0))
        f_hit = int(acc.get("focus_hit", 0))
        overall["focus_triggered"] = f_trig
        overall["focus_hit"] = f_hit
        overall["focus_hit_rate"] = (float(f_hit) / f_trig) if f_trig > 0 else 0.0
        overall["focus_by_tag"] = dict(sorted((acc.get("focus_by_tag") or {}).items()))
        overall["focus_fallbacks"] = dict(sorted((acc.get("focus_fallbacks") or {}).items()))
    return dict(
        overall=overall,
        by_stage_bucket={
            b: _fmt(acc["by_bucket"][b])
            for b in ("3-11", "12-20", "21-35", "36+")
            if b in (acc.get("by_bucket") or {})
        },
        by_author={
            au: _fmt(slot)
            for au, slot in sorted((acc.get("by_author") or {}).items())
        },
    )


def _merge_local_bf_accs(accs):
    out = _empty_local_bf_acc()
    int_keys = (
        "count", "union_px", "extra_domain_px", "missing_domain_px",
        "extra_active_px", "missing_active_px",
        "matched_stages", "total_stages", "missing_stages",
    )
    for a in accs:
        if not a:
            continue
        for k in int_keys:
            out[k] += int(a.get(k, 0))
        for au, slot in (a.get("by_author") or {}).items():
            cur = out["by_author"].setdefault(au, {k: 0 for k in int_keys})
            for k in int_keys:
                cur[k] += int(slot.get(k, 0))
    return out


def _finalize_local_bf_summary(acc):
    def _fmt(slot):
        n = int(slot.get("count", 0))
        if n <= 0:
            return {"count": 0}
        return dict(
            count=n,
            union_px_mean=float(slot["union_px"]) / n,
            extra_domain_px_mean=float(slot["extra_domain_px"]) / n,
            missing_domain_px_mean=float(slot["missing_domain_px"]) / n,
            extra_active_px_mean=float(slot["extra_active_px"]) / n,
            missing_active_px_mean=float(slot["missing_active_px"]) / n,
            extra_domain_px_total=int(slot["extra_domain_px"]),
            missing_domain_px_total=int(slot["missing_domain_px"]),
            matched_stages=int(slot["matched_stages"]),
            total_stages=int(slot["total_stages"]),
            missing_stages=int(slot["missing_stages"]),
        )

    return dict(
        overall=_fmt(acc),
        by_author={au: _fmt(slot) for au, slot in sorted((acc.get("by_author") or {}).items())},
    )


def checkpoint(
    output,
    raw,
    opt,
    scaler,
    sampler,
    signature,
    progress,
    local,
    device,
    rank,
    world,
    ema=None,
    polish_sampler=None,
    filename="checkpoint-last.pth",
    extra_meta=None,
):
    shard = dict(
        partial=local,
        cpu_rng=torch.get_rng_state(),
        cuda_rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        py_rng=random.getstate(),
        np_rng=_serialize_np_rng(np.random.get_state()),
    )
    shards = gather(shard, world)
    if rank == 0:
        extra = gan_state(raw)
        if ema is not None:
            extra["ema"] = ema.state_dict()
        if polish_sampler is not None:
            extra["polish_sampler"] = polish_sampler.state_dict()
        if extra_meta:
            extra.update(extra_meta)
        payload = dict(
            version=VERSION,
            model=raw.state_dict(),
            optimizer=opt.state_dict(),
            args={
                "model": ARCH,
                "dual_view": False,
                "decoder_type": getattr(raw, "decoder_type", "linear"),
            },
            signature=signature,
            epoch=sampler.epoch,
            sampler=sampler.state_dict(),
            scaler=scaler.state_dict(),
            progress=progress,
            shards=shards,
            cpu_rng=shards[0]["cpu_rng"],
            cuda_rng=shards[0]["cuda_rng"],
            py_rng=shards[0]["py_rng"],
            np_rng=shards[0]["np_rng"],
            **extra,
        )
        atomic_save(payload, output / filename)


def gan_state(raw):
    disc = get_discriminator(raw)
    if disc is None:
        return {}
    return dict(discriminator=disc.state_dict(), disc_optimizer=raw._v7_disc_opt.state_dict())


def disc_is_active(disc, epoch, adv_start_epoch, disc_start_epoch=None):
    """Warm up D 1 epoch before adv_start_epoch by default, or from disc_start_epoch when set."""
    if disc is None:
        return False
    start = max(0, int(adv_start_epoch) - 1) if disc_start_epoch is None else int(disc_start_epoch)
    return epoch >= start


def _step_disc(disc, opt_d, d_mb_count, device, world):
    """Synchronize (when world > 1) and apply one discriminator optimizer step without DDP deadlock."""
    if world == 1:
        if d_mb_count <= 0:
            return 0
        for p in disc.parameters():
            if p.grad is not None:
                p.grad.div_(d_mb_count)
        opt_d.step()
        opt_d.zero_grad(set_to_none=True)
        return 0
    total = torch.tensor([d_mb_count], dtype=torch.float64, device=device)
    dist.all_reduce(total)
    n = int(total.item())
    if n <= 0:
        return 0
    for p in disc.parameters():
        if p.grad is None:
            p.grad = torch.zeros_like(p)
        dist.all_reduce(p.grad)
        p.grad.div_(n)
    opt_d.step()
    opt_d.zero_grad(set_to_none=True)
    for buf in disc.buffers():
        dist.broadcast(buf.data, src=0)
    return 0


def make_loader(ds, indices, args, device, seed):
    return DataLoader(
        ds,
        sampler=indices,
        batch_size=args.batch_size,
        num_workers=args.workers,
        drop_last=False,
        pin_memory=device.type == "cuda",
        generator=torch.Generator().manual_seed(seed),
    )


def samples_to(batch, device):
    return [batch[k].to(device, non_blocking=True) for k in ("image", "target", "mask", "valid")]


@torch.no_grad()
def validate(
    raw,
    loader,
    device,
    epoch,
    world,
    *,
    render_cards=True,
    expected_counts=(133, 96),
    compute_gen_metrics=False,
    train_chars=None,
):
    """One full-mask prediction for historical L1, v7.3 objective & optional Route-E G_score."""
    raw.eval()
    # [l1_bf_sum, n_bf_hist, l1_jt_sum, n_jt_hist, calls]
    sums = torch.zeros(5, device=device, dtype=torch.float64)
    # [rgb_sum, style_sum, edge_sum, bf_sum, bf_eligible_n]
    part_acc = torch.zeros(5, device=device, dtype=torch.float64)
    # [fg_l1_sum, bg_l1_sum, ink_inter, ink_union, bf_matched_refs, bf_total_refs,
    #  pred_ink_px, gt_ink_px, mid_gray_px, valid_px]
    diag = torch.zeros(10, device=device, dtype=torch.float64)
    frames = {}
    gen_rows = []
    vgg_perc = OfflineVGGPerceptual(raw.vgg_loss) if compute_gen_metrics else None

    beta = float(getattr(raw, "smooth_l1_beta", SMOOTH_L1_BETA))
    edge_beta = float(getattr(raw, "edge_beta", EDGE_BETA))
    edge_scales = tuple(getattr(raw, "edge_scales", EDGE_SCALES))
    edge_scale_weights = tuple(getattr(raw, "edge_scale_weights", EDGE_SCALE_WEIGHTS))
    defect_k = float(getattr(raw, "bf_defect_ink_weight", 1.5))
    extra_k = getattr(raw, "bf_extra_defect_weight", BF_EXTRA_DEFECT_WEIGHT)
    missing_k = getattr(raw, "bf_missing_defect_weight", BF_MISSING_DEFECT_WEIGHT)
    overlap_policy = getattr(raw, "bf_overlap_policy", "independent")
    min_support = int(getattr(raw, "bf_min_support_pixels", BF_MIN_SUPPORT_PIXELS))
    bf_norm_mode = getattr(raw, "bf_norm_mode", BF_NORM_MODE)
    style_weight = float(getattr(raw, "style_weight", STYLE_WEIGHT_FINAL))
    _, edge_weight = raw.get_dynamic_loss_weights(epoch)
    bf_weight = bf_local_weight(raw, epoch)
    skel_weight = float(getattr(raw, "skeleton_weight", 0.0))
    skel_match_gt = bool(getattr(raw, "skeleton_match_gt", False))
    content_weight = float(getattr(raw, "content_weight", 0.0))
    tol_weight = float(getattr(raw, "tolerance_weight", 0.0))
    adv_weight = adv_schedule(raw, epoch)
    term_weight = float(getattr(raw, "terminal_weight", 0.0))
    spread_weight = float(getattr(raw, "spread_weight", 0.0))
    dice_weight = float(getattr(raw, "dice_weight", 0.0))
    # [skeleton_sum, content_sum, tolerance_sum, adversarial_sum, terminal_sum, spread_sum, dice_sum]
    aux_acc = torch.zeros(7, device=device, dtype=torch.float64)

    for batch in loader:
        im, gt, mask, valid = samples_to(batch, device)
        pred = raw.predict_full(im, gt, mask=mask.flatten(1))
        area = pixel_domain(mask, gt, raw.patch_size) * valid
        l1 = ((pred - gt).abs() * area).sum((1, 2, 3)) / (area.sum((1, 2, 3)) + 0.01)
        jt = batch["has_jt"].to(device).bool()
        sums += torch.stack(
            (
                l1[~jt].double().sum(),
                (~jt).sum(),
                l1[jt].double().sum(),
                jt.sum(),
                sums.new_ones(()),
            )
        )

        lower = gt.shape[2] // 2
        pg, gt_l, v_l = pred[:, :, lower:], gt[:, :, lower:], valid[:, :, lower:].bool()
        rgb_ps = uniform_rgb_loss(pg, gt_l, v_l, beta=beta)
        style_pred = torch.cat((gt[:, :, :lower], pg), dim=2)
        style_ps = vgg_style_per_sample(raw, style_pred, gt)
        edge_ps = _edge_loss(
            raw,
            pg,
            gt_l,
            v_l.all(dim=1, keepdim=True),
            beta=edge_beta,
            scales=edge_scales,
            scale_weights=edge_scale_weights,
        )
        part_acc[0] += rgb_ps.double().sum()
        part_acc[1] += (style_weight * style_ps).double().sum()
        part_acc[2] += (edge_weight * edge_ps).double().sum()
        full_sup = v_l.all(dim=1, keepdim=True)
        if skel_weight > 0:
            skel_ps = skeleton_recall_loss(
                pg, gt_l, full_sup, tube_radius=int(getattr(raw, "skeleton_tube_radius", 1)),
                match_gt_gray=skel_match_gt,
            )
            aux_acc[0] += (skel_weight * skel_ps).double().sum()
        if content_weight > 0:
            content_ps = vgg_content_per_sample(
                raw, pg, gt_l, full_sup, layers=int(getattr(raw, "content_layers", 4))
            )
            aux_acc[1] += (content_weight * content_ps).double().sum()
        if tol_weight > 0:
            aux_acc[2] += (tol_weight * blur_pyramid_loss(pg, gt_l, full_sup)).double().sum()
        if adv_weight > 0:
            adv_ps = generator_adv_per_sample(get_discriminator(raw), im[:, :, lower:], pg)
            aux_acc[3] += (adv_weight * adv_ps).double().sum()
        if term_weight > 0:
            term_ps = terminal_detail_loss(
                pg, gt_l, full_sup, radius=int(getattr(raw, "terminal_radius", 6)),
                missing_k=float(getattr(raw, "terminal_missing_k", 2.0)),
            )
            aux_acc[4] += (term_weight * term_ps).double().sum()
        if spread_weight > 0:
            aux_acc[5] += (spread_weight * ink_spread_loss(pg, gt_l, full_sup)).double().sum()
        if dice_weight > 0:
            aux_acc[6] += (dice_weight * multiscale_soft_dice_loss(pg, gt_l, full_sup)).double().sum()

        # Diagnostic [0,1] FG/BG L1, corpus IoU, ink_ratio and mid_gray fraction.
        pr01, gt01 = rgb01(pg), rgb01(gt_l)
        pr_gray = 0.299 * pr01[:, 0] + 0.587 * pr01[:, 1] + 0.114 * pr01[:, 2]
        gt_gray = 0.299 * gt01[:, 0] + 0.587 * gt01[:, 1] + 0.114 * gt01[:, 2]
        pm, gm = pr_gray < 0.5, gt_gray < 0.5
        mid_g = (pr_gray >= 0.15) & (pr_gray <= 0.85)
        q = v_l.all(dim=1)
        err01 = (pr01 - gt01).abs().mean(dim=1)
        vgg_dists = (
            vgg_perc.per_sample_distance(pg, gt_l) if vgg_perc is not None else [None] * len(pred)
        )
        batch_gen_rows = [None] * len(pred)
        if compute_gen_metrics:
            pg_np = pr_gray.cpu().numpy()
            gg_np = gt_gray.cpu().numpy()
            pr_rgb_np = pr01.permute(0, 2, 3, 1).cpu().numpy()
            gt_rgb_np = gt01.permute(0, 2, 3, 1).cpu().numpy()
        for i in range(len(pred)):
            qi = q[i]
            fg_m = qi & gm[i]
            bg_m = qi & ~gm[i]
            if fg_m.any():
                diag[0] += err01[i][fg_m].double().mean()
            if bg_m.any():
                diag[1] += err01[i][bg_m].double().mean()
            diag[2] += (pm[i] & gm[i] & qi).double().sum()
            diag[3] += ((pm[i] | gm[i]) & qi).double().sum()
            diag[6] += (pm[i] & qi).double().sum()
            diag[7] += (gm[i] & qi).double().sum()
            diag[8] += (mid_g[i] & qi).double().sum()
            diag[9] += qi.double().sum()
            if compute_gen_metrics:
                tpath = batch["target_path"][i]
                folder = Path(tpath).parts[3]
                author = folder[:-2] if folder.endswith(("BF", "JT")) else folder
                g_row = dict(
                    index=int(batch["fixed_index"][i]),
                    author=author,
                    character=Path(tpath).stem.rstrip("0123456789") or Path(tpath).stem,
                    target_path=tpath,
                    has_bf=bool(batch["has_bf"][i]),
                )
                g_row.update(
                    per_glyph_gen_metrics(
                        pg_np[i], gg_np[i], pr_rgb_np[i], gt_rgb_np[i], vgg_dist=vgg_dists[i]
                    )
                )
                batch_gen_rows[i] = g_row

        for i, index in enumerate(batch["fixed_index"].tolist()):
            sl = slice(i, i + 1)
            shown = render_cards and (index in range(0, 80, 2))
            capture = [] if shown else None
            flags = batch["has_bf"][sl].to(device).bool()
            if flags.item():
                row = teacher_row(batch, i)
                d = raw.stroke_regions(pred[sl], gt[sl], row, capture=capture)
                loss_domains = (
                    _static_bf_domains(raw, pg[sl], gt_l[sl], row["stroke_reference"])
                    if getattr(raw, "bf_source", "teacher") == "gt_static" else d
                )
                bf_i, _ = local_bf_loss(
                    pg[sl],
                    gt_l[sl],
                    v_l[sl],
                    loss_domains.bf,
                    flags,
                    bf_extra_domain=loss_domains.bf_extra,
                    bf_missing_domain=loss_domains.bf_missing,
                    defect_k=defect_k,
                    extra_defect_k=extra_k,
                    missing_defect_k=missing_k,
                    overlap_policy=overlap_policy,
                    beta=beta,
                    min_support_pixels=min_support,
                    norm_mode=bf_norm_mode,
                )
                part_acc[3] += (bf_weight * bf_i[0]).double()
                part_acc[4] += 1.0
                if getattr(d, "bf_counts", None) is not None:
                    diag[4] += d.bf_counts[0, 0].double()
                    diag[5] += d.bf_counts[0, 1].double()
                    if compute_gen_metrics and batch_gen_rows[i] is not None:
                        m_cnt, t_cnt = d.bf_counts[0].tolist()
                        batch_gen_rows[i]["bf_matched_count"] = int(m_cnt)
                        batch_gen_rows[i]["bf_total_refs"] = int(t_cnt)
            if compute_gen_metrics and batch_gen_rows[i] is not None:
                gen_rows.append(batch_gen_rows[i])
            if shown:
                frames[index] = validation_card(
                    batch, i, pred, raw.stroke_regions, raw.patch_size, epoch, captured=capture
                )

    if world > 1:
        dist.all_reduce(sums)
        dist.all_reduce(part_acc)
        dist.all_reduce(diag)
        dist.all_reduce(aux_acc)
    shards = gather(frames, world)
    gen_shards = gather(gen_rows, world) if compute_gen_metrics else None
    bf_sum, bf_n, jt_sum, jt_n, calls = sums.tolist()
    if (bf_n, jt_n) != expected_counts:
        raise ValueError(f"fixed validation evaluated BF={bf_n}, JT={jt_n}, expected {expected_counts}")
    if not all(map(math.isfinite, (bf_sum, jt_sum))):
        raise FloatingPointError("nonfinite fixed validation loss")
    total_n = bf_n + jt_n
    rgb_s, style_s, edge_s, bf_local_s, bf_elig_n = part_acc.tolist()
    fg_l1_s, bg_l1_s, inter_s, union_s, m_ref_s, tot_ref_s, p_ink, g_ink, mg_px, v_px = diag.tolist()
    val_parts = [
        rgb_s / total_n,
        style_s / total_n,
        edge_s / total_n,
        (bf_local_s / bf_elig_n) if bf_elig_n > 0 else 0.0,
        aux_acc[0].item() / total_n,
        aux_acc[1].item() / total_n,
        aux_acc[2].item() / total_n,
        aux_acc[3].item() / total_n,
        aux_acc[4].item() / total_n,
        aux_acc[5].item() / total_n,
        aux_acc[6].item() / total_n,
    ]
    objective = math.fsum(val_parts)
    stats = dict(
        loss=(bf_sum + jt_sum) / total_n,
        L1_BF=bf_sum / bf_n,
        L1_JT=jt_sum / jt_n,
        n_bf=int(bf_n),
        n_jt=int(jt_n),
        n_bf_active=int(bf_elig_n),
        FG_L1=fg_l1_s / total_n,
        BG_L1=bg_l1_s / total_n,
        IoU=inter_s / max(union_s, 1.0),
        BF_match_rate=(m_ref_s / tot_ref_s) if tot_ref_s > 0 else 0.0,
        ink_ratio=p_ink / max(g_ink, 1.0),
        mid_gray=mg_px / max(v_px, 1.0),
        generator_batch_calls=int(calls),
        samples=int(total_n),
        objective=objective,
        components=parts_dict(val_parts),
    )
    if compute_gen_metrics:
        g_score_val = 0.0
        if gen_shards is not None:
            all_rows = [r for shard_rows in gen_shards for r in shard_rows]
            gen_summary = summarize_gen_metrics(all_rows, train_chars=train_chars)
            stats["G_score"] = gen_summary["G_score"]
            stats["gen_summary"] = gen_summary
            g_score_val = float(gen_summary["G_score"])
        if world > 1:
            g_tensor = torch.tensor([g_score_val], dtype=torch.float64, device=device)
            dist.broadcast(g_tensor, src=0)
            stats["G_score"] = float(g_tensor.item())
    return stats, (
        {i: frame for d in shards for i, frame in d.items()} if shards is not None else {}
    )


def empty_partial():
    return dict(
        loss_sum=0.0,
        samples=0,
        generator_calls=0,
        updates=0,
        train_previews={},
        component_sums=[0.0] * len(PARTS),
        parts_complete=True,
        bf_mask_acc=_empty_bf_mask_acc(),
        local_bf_acc=_empty_local_bf_acc(),
        style_active_rows={"0": 0, "1": 0, "2": 0},
    )


def fit(args, rank, world, device):
    eb = int(getattr(args, "effective_batch", 64))
    wd = float(getattr(args, "weight_decay", 0.1))
    ld = float(getattr(args, "layer_decay", 0.8))
    clip_grad = float(getattr(args, "clip_grad", 3.0))
    style_w = float(getattr(args, "style_weight", STYLE_WEIGHT_FINAL))
    edge_w = float(getattr(args, "edge_weight", EDGE_WEIGHT_FINAL))
    edge_start = int(getattr(args, "edge_start_epoch", EDGE_WARMUP_EPOCHS))
    edge_ramp = int(getattr(args, "edge_ramp_epochs", EDGE_WARMUP_DURATION))
    bf_w = float(getattr(args, "bf_weight", BF_WEIGHT_FINAL))
    bf_start = int(getattr(args, "bf_start_epoch", BF_WARMUP_EPOCHS))
    bf_ramp = int(getattr(args, "bf_ramp_epochs", BF_WARMUP_DURATION))
    disc_start = getattr(args, "disc_start_epoch", None)
    if disc_start is not None:
        disc_start = int(disc_start)
    extra_k = float(getattr(args, "bf_extra_k", BF_EXTRA_DEFECT_WEIGHT))
    missing_k = float(getattr(args, "bf_missing_k", BF_MISSING_DEFECT_WEIGHT))
    bf_source = getattr(args, "bf_source", "teacher")
    edge_mode = getattr(args, "edge_mode", "smooth_ms")
    sampler_mode = getattr(args, "sampler_mode", "v2")
    profile_name, profile = data_profile(args)
    drop_path = float(getattr(args, "drop_path", 0.1))
    ema_decay = float(getattr(args, "ema_decay", 0.0))
    replay_path = getattr(args, "replay_path", None)
    replay_ratio = float(getattr(args, "replay_ratio", 0.0))
    replay_bf_fraction = float(getattr(args, "replay_bf_fraction", 0.5))
    val_metric = getattr(args, "val_metric", "val_l1")
    augment_all_modes = bool(getattr(args, "augment_all_modes", False))
    augment_shift = float(getattr(args, "augment_shift", 0.05))
    augment_scale = float(getattr(args, "augment_scale", 0.10))
    bf_aug_scale_mult = float(getattr(args, "bf_aug_scale_mult", 1.0))
    independent_row_augment = bool(getattr(args, "independent_row_augment", False))
    no_self_pair = bool(getattr(args, "no_self_pair", False))
    allow_jt_only_full = bool(getattr(args, "allow_jt_only_full", False))
    full_author_quota_from_b0 = bool(getattr(args, "full_author_quota_from_b0", False))
    pair_mode = getattr(args, "pair_mode", "standard")
    b2_group_fraction = float(getattr(args, "b2_group_fraction", 0.25))
    v9_dataset_dir = getattr(args, "v9_dataset", None)
    v9_roots = getattr(args, "v9_roots", None)
    source_ratios_raw = getattr(args, "source_ratios", None)
    source_ratios = parse_source_ratios(source_ratios_raw) if source_ratios_raw is not None else None
    font_patch_fraction = float(getattr(args, "font_patch_fraction", 0.5))
    epoch_target_draws = int(getattr(args, "epoch_target_draws", 0))
    freeze_mode = getattr(args, "freeze_mode", "none")
    late_blocks_lr_mult = float(getattr(args, "late_blocks_lr_mult", 1.0))
    stage2_start = int(getattr(args, "stage2_start_epoch", -1))
    stage2_ratios_raw = getattr(args, "stage2_source_ratios", None)
    stage2_source_ratios = (
        parse_source_ratios(stage2_ratios_raw) if stage2_ratios_raw is not None else None
    )
    stage2_bf_scale_mult = getattr(args, "stage2_bf_scale_mult", None)
    stage2_lr_mult = float(getattr(args, "stage2_lr_mult", 1.0))
    stage2_keep_augment = bool(getattr(args, "stage2_keep_augment", True))
    stage2_mode_cycle_name = getattr(args, "stage2_mode_cycle", None)
    bf_unmasked_top = bool(getattr(args, "bf_unmasked_top", False))
    bf_loss_lower_only = bool(getattr(args, "bf_loss_lower_only", False))
    bf_mask_policy = str(getattr(args, "bf_mask_policy", "fixed"))
    bf_target_ink_ratio = float(getattr(args, "bf_target_ink_ratio", 0.65))
    bf_focus_index = getattr(args, "bf_focus_index", None)
    bf_focus_prob = float(getattr(args, "bf_focus_prob", 0.0))
    bf_focus_tags = _parse_focus_tags(
        getattr(args, "bf_focus_tags", ",".join(DEFAULT_ACTIVE_FOCUS_TAGS))
    )
    stage2_bf_focus_index = getattr(args, "stage2_bf_focus_index", None)
    stage2_bf_focus_prob_raw = getattr(args, "stage2_bf_focus_prob", None)
    if stage2_bf_focus_index is not None and stage2_bf_focus_prob_raw is None:
        stage2_bf_focus_prob = 0.5
    else:
        stage2_bf_focus_prob = (
            float(stage2_bf_focus_prob_raw) if stage2_bf_focus_prob_raw is not None else None
        )
    style_geom = str(getattr(args, "style_geom", "canvas_224"))
    snapshot_epochs = _parse_epoch_set(getattr(args, "snapshot_epochs", ""))
    save_state_epochs = _parse_epoch_set(getattr(args, "save_state_epochs", ""))
    stop_after_epoch = int(getattr(args, "stop_after_epoch", -1))
    resume_from = getattr(args, "resume_from", None)
    polish_start = int(getattr(args, "polish_start_epoch", -1))
    if (
        min(args.batch_size, args.epochs, eb) < 1
        or args.save_every_updates < 0
        or args.skeleton_tube_radius < 0
        or args.author_balance_power < 0
        or wd < 0
        or not (0.0 < ld <= 1.0)
        or clip_grad < 0
        or not (0.0 <= drop_path < 1.0)
        or not (0.0 <= ema_decay < 1.0)
        or not (0.0 <= replay_ratio < 1.0)
        or not (0.0 <= replay_bf_fraction <= 1.0)
        or not (0.0 <= b2_group_fraction <= 1.0)
        or not (0.0 <= font_patch_fraction <= 1.0)
        or bf_aug_scale_mult < 0.0
        or (stage2_bf_scale_mult is not None and float(stage2_bf_scale_mult) < 0.0)
        or not (late_blocks_lr_mult > 0.0 and math.isfinite(late_blocks_lr_mult))
        or not (stage2_lr_mult > 0.0 and math.isfinite(stage2_lr_mult))
        or freeze_mode not in FREEZE_MODES
        or pair_mode not in ("standard", "b2", "b2c")
        or bf_mask_policy not in ("fixed", "dynamic_ink")
        or not (0.0 < bf_target_ink_ratio < 1.0 and math.isfinite(bf_target_ink_ratio))
        or not (0.0 <= bf_focus_prob <= 1.0 and math.isfinite(bf_focus_prob))
        or (
            stage2_bf_focus_prob is not None
            and not (0.0 <= stage2_bf_focus_prob <= 1.0 and math.isfinite(stage2_bf_focus_prob))
        )
        or style_geom not in STYLE_GEOMS
        or (stage2_mode_cycle_name is not None and stage2_mode_cycle_name not in MODE_CYCLES)
        or epoch_target_draws < 0
        or min(style_w, edge_w, bf_w, float(getattr(args, "dice_weight", 0.0))) < 0
        or min(edge_start, edge_ramp, bf_start, bf_ramp) < 0
        or (disc_start is not None and disc_start < 0)
        or not all(math.isfinite(k) and k >= 0 for k in (extra_k, missing_k))
        or not (0 <= args.train_preview_count <= TRAIN_SLOTS)
        or eb % (world * args.batch_size)
    ):
        raise ValueError(
            "invalid batch/effective_batch/epochs/decay/clip/loss-weight/preview setting"
        )
    if (replay_ratio > 0.0) != (replay_path is not None):
        raise ValueError("--replay-path and --replay-ratio (> 0) must be specified together")
    if args.resume and resume_from is not None:
        raise ValueError("--resume and --resume-from cannot be used together")
    if resume_from is not None and args.init_from is not None:
        raise ValueError("--resume-from and --init-from cannot be used together")
    if stage2_start >= 0 and polish_start >= 0:
        raise ValueError("--stage2-start-epoch and --polish-start-epoch cannot be used together")
    if stage2_mode_cycle_name is not None and stage2_start < 0:
        raise ValueError("--stage2-mode-cycle requires --stage2-start-epoch >= 0")
    if bf_focus_prob > 0.0 and bf_focus_index is None:
        raise ValueError("--bf-focus-prob > 0 requires --bf-focus-index")
    if bf_focus_index is not None and bf_focus_prob <= 0.0 and stage2_bf_focus_prob is None:
        raise ValueError(
            "--bf-focus-index requires --bf-focus-prob > 0 (or use --stage2-bf-focus-index for stage-2 only)"
        )
    if (stage2_bf_focus_index is not None or stage2_bf_focus_prob is not None) and stage2_start < 0:
        raise ValueError("--stage2-bf-focus-* requires --stage2-start-epoch >= 0")
    effective_stage2_focus_path = (
        stage2_bf_focus_index
        if stage2_bf_focus_index is not None
        else (bf_focus_index if stage2_bf_focus_prob is not None else None)
    )
    if stage2_bf_focus_prob is not None and stage2_bf_focus_prob > 0.0 and effective_stage2_focus_path is None:
        raise ValueError(
            "--stage2-bf-focus-prob > 0 requires --stage2-bf-focus-index (or --bf-focus-index)"
        )
    if bf_focus_index is not None and not Path(bf_focus_index).is_file():
        raise FileNotFoundError(f"--bf-focus-index file not found: {bf_focus_index}")
    if (
        effective_stage2_focus_path is not None
        and stage2_bf_focus_prob is not None
        and stage2_bf_focus_prob > 0.0
        and not Path(effective_stage2_focus_path).is_file()
    ):
        raise FileNotFoundError(f"--stage2-bf-focus-index file not found: {effective_stage2_focus_path}")
    if bf_unmasked_top and bf_loss_lower_only:
        raise ValueError("--bf-unmasked-top and --bf-loss-lower-only are mutually exclusive controls")
    if getattr(args, "no_save_last", False) and (args.resume or args.save_every_updates > 0):
        raise ValueError("--no-save-last cannot be combined with --resume or --save-every-updates")
    if full_author_quota_from_b0:
        if not allow_jt_only_full:
            raise ValueError("--full-author-quota-from-b0 requires --allow-jt-only-full")
        if float(args.author_balance_power) > 0.0:
            raise ValueError(
                "--full-author-quota-from-b0 cannot be combined with --author-balance-power > 0"
            )
    use_v9_sampler = (
        v9_dataset_dir is not None
        or source_ratios is not None
        or stage2_source_ratios is not None
        or stage2_mode_cycle_name is not None
        or pair_mode != "standard"
        or full_author_quota_from_b0
    )
    if sampler_mode == "naive_random" and use_v9_sampler:
        raise ValueError(
            "--sampler-mode naive_random cannot be combined with --v9-dataset, --source-ratios, "
            "--stage2-source-ratios, --pair-mode != standard, or --full-author-quota-from-b0"
        )
    if use_v9_sampler and replay_path is not None:
        raise ValueError("Cannot combine legacy --replay-path with v9 multi-source / B2 / stage2 options")
    accum = eb // (world * args.batch_size)
    files = check_inputs(args)
    train, val = datasets(args, *files[:3])
    stage1_focus_map = getattr(train, "bf_focus_map", None) if train is not None else None
    stage1_focus_prob = float(getattr(train, "bf_focus_prob", 0.0)) if train is not None else 0.0
    stage2_focus_map = None
    if stage2_bf_focus_prob is not None and stage2_bf_focus_prob > 0.0:
        if (
            effective_stage2_focus_path is not None
            and bf_focus_index is not None
            and Path(effective_stage2_focus_path).resolve() == Path(bf_focus_index).resolve()
            and stage1_focus_map is not None
        ):
            stage2_focus_map = stage1_focus_map
        else:
            stage2_focus_map = load_bf_focus_index(
                effective_stage2_focus_path, allowed_tags=bf_focus_tags
            )
    train_chars = {r["character"] for r in train.pairs if "character" in r} if train is not None else set()
    replay_ds = None
    v9_ds = None
    if v9_dataset_dir is not None and train is not None:
        v9_ds = V9Dataset(
            train,
            pkg_dir=v9_dataset_dir,
            roots=v9_roots,
            image_size=getattr(train, "image_size", 448),
            patch_size=getattr(train, "patch_size", 16),
            mask_coverage_threshold=getattr(train, "mask_coverage_threshold", 0.1),
            pixel_masking=args.pixel_masking,
        )
        train_source = v9_ds
    elif use_v9_sampler and train is not None:
        v9_ds = V9Dataset.from_cp_only(train)
        train_source = v9_ds
    elif replay_path is not None:
        from data.rhsedb_dataset import MixedReplayDataset, MixedReplaySampler, RHSEDBReplayDataset

        replay_ds = RHSEDBReplayDataset(
            replay_path,
            augment_all_modes=augment_all_modes or (not args.no_bf_augment),
            augment_shift=augment_shift,
            augment_scale=augment_scale,
            independent_row_augment=independent_row_augment,
            pixel_masking=args.pixel_masking,
        )
        if profile_name == "no_leak_116":
            val_chars = {Path(p["image_path"]).stem for p in val.pairs}
            if val._fixed_pairs:
                val_chars |= {Path(p["image_path"]).stem for p in val._fixed_pairs.values()}
            replay_ds.validate_no_char_overlap(val_chars)
        train_source = MixedReplayDataset(train, replay_ds)
    else:
        train_source = train
    signature = dict(
        **files[3],
        version=VERSION,
        sampler_version=SAMPLER_VERSION,
        rgb_reduction="per_sample_uniform_window_mean",
        smooth_l1_beta=SMOOTH_L1_BETA,
        f2_extra_ink_weight=GLOBAL_RGB_EXTRA_WEIGHT,
        style_scope="masked_composite_canvas",
        style_weight=style_w,
        edge_formulation="stride1_adjdiff_ms_1_3_5",
        edge_beta=EDGE_BETA,
        edge_scales=list(EDGE_SCALES),
        edge_scale_weights=list(EDGE_SCALE_WEIGHTS),
        edge_warmup_epochs=edge_start,
        edge_warmup_duration=edge_ramp,
        edge_weight_final=edge_w,
        bf_local_reduction="window_conditional_active_full_area_asym_norm",
        bf_norm_mode=BF_NORM_MODE,
        bf_warmup_epochs=bf_start,
        bf_warmup_duration=bf_ramp,
        bf_weight_final=bf_w,
        bf_extra_defect_weight=extra_k,
        bf_missing_defect_weight=missing_k,
        bf_min_support_pixels=BF_MIN_SUPPORT_PIXELS,
        pixel_masking=bool(args.pixel_masking),
        background_gray_threshold=BACKGROUND_GRAY_THRESHOLD if args.pixel_masking else None,
        modes=list(mode_ratios(mode_cycle(args)).values()),
        mode_weights=mode_ratios(mode_cycle(args)),
        mode_cycle_name=args.mode_cycle,
        skeleton_weight=float(args.skeleton_weight),
        skeleton_tube_radius=int(args.skeleton_tube_radius),
        content_weight=float(args.content_weight),
        tolerance_weight=float(args.tolerance_weight),
        adv_weight=float(args.adv_weight),
        adv_start_epoch=int(args.adv_start_epoch),
        adv_ramp_epochs=int(args.adv_ramp_epochs),
        adv_discriminator="cond_snpatchgan_hinge_gray" if args.adv_weight > 0 else None,
        disc_accum=int(args.disc_accum) if args.adv_weight > 0 else 0,
        decoder_type=args.decoder,
        content_layers=4,
        init_from_sha256=sha256_file(args.init_from) if args.init_from else None,
        loss_warmups_disabled=args.init_from is not None,
        fp32_decoder_pred=True,
        input_tokens_lrd_layer0=True,
        bf16_grad_scaler_enabled=False,
        batch_size=args.batch_size,
        effective_batch=eb,
        epochs=args.epochs,
        seed=args.seed,
        world_size=world,
        device=device.type,
        augment_bf=not args.no_bf_augment,
        color_jitter=args.bf_color_jitter,
        lr=args.lr,
        warmup_epochs=args.warmup_epochs,
        min_lr=args.min_lr,
    )
    if bf_source != "teacher":
        signature["bf_source"] = bf_source
    if edge_mode != "smooth_ms":
        signature["edge_mode"] = edge_mode
    if sampler_mode != "v2":
        signature["sampler_mode"] = sampler_mode
    if disc_start is not None:
        signature["disc_start_epoch"] = disc_start
    if wd != 0.1:
        signature["weight_decay"] = wd
    if ld != 0.8:
        signature["layer_decay"] = ld
    if clip_grad != 3.0:
        signature["clip_grad"] = clip_grad
    if float(args.author_balance_power) > 0.0:
        signature["author_balance_power"] = float(args.author_balance_power)
    if args.terminal_weight > 0:
        signature.update(terminal_weight=args.terminal_weight, terminal_radius=args.terminal_radius,
                         terminal_missing_k=args.terminal_missing_k)
    if args.hard_gamma > 0:
        signature.update(hard_gamma=args.hard_gamma, hard_clamp=[0.5, 2.0], hard_ema=0.3)
    if args.spread_weight > 0:
        signature.update(spread_weight=args.spread_weight, spread_light=0.8)
    if getattr(args, "skeleton_match_gt", False):
        signature["skeleton_match_gt"] = True
    if float(getattr(args, "dice_weight", 0.0)) > 0.0:
        signature.update(dice_weight=float(args.dice_weight), dice_formulation="ms_l1_dice_1_5_11")
    if polish_start >= 0:
        signature["polish_start_epoch"] = polish_start
    if profile_name != "reviewed_229":
        signature["data_profile"] = profile_name
    if augment_all_modes:
        signature.update(
            augment_all_modes=True,
            augment_shift=augment_shift,
            augment_scale=augment_scale,
        )
    if bf_aug_scale_mult != 1.0:
        signature["bf_aug_scale_mult"] = bf_aug_scale_mult
    if independent_row_augment:
        signature["independent_row_augment"] = True
    if no_self_pair:
        signature["no_self_pair"] = True
    if allow_jt_only_full:
        signature["allow_jt_only_full"] = True
    if full_author_quota_from_b0:
        signature["full_author_quota_from_b0"] = True
    if pair_mode != "standard":
        signature.update(pair_mode=pair_mode, b2_group_fraction=b2_group_fraction)
    if drop_path != 0.1:
        signature["drop_path"] = drop_path
    if ema_decay > 0.0:
        signature["ema_decay"] = ema_decay
    if replay_ds is not None:
        signature.update(
            replay_ratio=replay_ratio,
            replay_bf_fraction=replay_bf_fraction,
            replay_records=len(replay_ds),
        )
    if v9_dataset_dir is not None:
        v9_build_id = (
            str(v9_ds.dataset_meta["build_id"])
            if (v9_ds is not None and v9_ds.dataset_meta.get("build_id"))
            else (
                str(v9_ds.dataset_meta["version"])
                if (v9_ds is not None and v9_ds.dataset_meta.get("version"))
                else Path(v9_dataset_dir).name
            )
        )
        signature["v9_dataset"] = v9_build_id
        if v9_ds is not None and v9_ds.dataset_meta.get("version"):
            signature["v9_dataset_version"] = str(v9_ds.dataset_meta["version"])
    if source_ratios is not None:
        signature["source_ratios"] = [round(x, 8) for x in source_ratios]
    if font_patch_fraction != 0.5:
        signature["font_patch_fraction"] = font_patch_fraction
    if epoch_target_draws > 0:
        signature["epoch_target_draws"] = epoch_target_draws
    if freeze_mode != "none":
        signature["freeze_mode"] = freeze_mode
    if late_blocks_lr_mult != 1.0:
        signature["late_blocks_lr_mult"] = late_blocks_lr_mult
    if bf_unmasked_top:
        signature["bf_unmasked_top"] = True
    if bf_loss_lower_only:
        signature["bf_loss_lower_only"] = True
    if bf_mask_policy != "fixed":
        signature.update(
            bf_mask_policy=bf_mask_policy,
            bf_target_ink_ratio=bf_target_ink_ratio,
        )
    if bf_focus_prob > 0.0:
        signature.update(
            bf_focus_index_sha256=sha256_file(bf_focus_index),
            bf_focus_prob=bf_focus_prob,
            bf_focus_tags=list(bf_focus_tags),
        )
    if style_geom != "canvas_224":
        signature["style_geom"] = style_geom
    if stage2_start >= 0:
        signature.update(
            stage2_start_epoch=stage2_start,
            stage2_source_ratios=(
                [round(x, 8) for x in stage2_source_ratios]
                if stage2_source_ratios is not None
                else None
            ),
            stage2_bf_scale_mult=(
                float(stage2_bf_scale_mult) if stage2_bf_scale_mult is not None else None
            ),
            stage2_lr_mult=stage2_lr_mult,
            stage2_keep_augment=stage2_keep_augment,
        )
        if stage2_mode_cycle_name is not None:
            signature["stage2_mode_cycle"] = stage2_mode_cycle_name
        if stage2_bf_focus_prob is not None:
            signature.update(
                stage2_bf_focus_index_sha256=(
                    sha256_file(effective_stage2_focus_path)
                    if effective_stage2_focus_path is not None and stage2_bf_focus_prob > 0.0
                    else None
                ),
                stage2_bf_focus_prob=stage2_bf_focus_prob,
                stage2_bf_focus_tags=list(bf_focus_tags),
            )
    if val_metric != "val_l1":
        signature["val_metric"] = val_metric
    parent_state_sha256 = None
    forked_from_epoch = None
    out = args.output
    saved = None
    if args.resume:
        saved = read_rgb_checkpoint(out / "checkpoint-last.pth")
        if saved.get("version") != VERSION or saved.get("signature") != signature:
            raise ValueError("not a compatible v7 checkpoint for this run")
    elif resume_from is not None:
        resume_path = Path(resume_from)
        if not resume_path.is_file():
            raise FileNotFoundError(f"--resume-from checkpoint not found: {resume_path}")
        parent_state_sha256 = sha256_file(resume_path)
        saved = read_rgb_checkpoint(resume_path)
        required_state = ("model", "optimizer", "sampler", "scaler", "progress", "shards")
        missing_keys = [k for k in required_state if k not in saved]
        if missing_keys:
            raise ValueError(
                f"Cannot resume from model-only snapshot {resume_path}; missing state keys: {missing_keys}"
            )
        if saved.get("version") != VERSION:
            raise ValueError("not a compatible v7 state checkpoint version for --resume-from")
        saved_base = {
            k: v for k, v in saved.get("signature", {}).items() if k not in _STAGE2_FORK_IGNORED_KEYS
        }
        curr_base = {
            k: v for k, v in signature.items() if k not in _STAGE2_FORK_IGNORED_KEYS
        }
        if saved_base != curr_base:
            raise ValueError(
                f"--resume-from base signature mismatch (saved={saved_base}, current={curr_base})"
            )
        forked_from_epoch = int(saved.get("epoch", -1))
        if stage2_start >= 0 and (forked_from_epoch + 1) > stage2_start:
            saved_sig = saved.get("signature", {})
            if any(
                saved_sig.get(k) != signature.get(k)
                for k in _STAGE2_FORK_IGNORED_KEYS
                if k != "parent_state_sha256"
            ):
                raise ValueError(
                    f"--resume-from epoch {forked_from_epoch} already passed --stage2-start-epoch {stage2_start}"
                )
    if not args.resume and rank == 0:
        out.mkdir(parents=True, exist_ok=False)
        (out / "epochs").mkdir()
    if world > 1:
        dist.barrier()
    torch.manual_seed(args.seed + rank)
    init_state = None
    if not saved and args.init_from is not None:
        init = read_rgb_checkpoint(args.init_from)
        if not str(init.get("version", "")).startswith("runb-v7"):
            raise ValueError("--init-from expects a Run B v7 checkpoint")
        init_state = init["model"]
        del init
    raw = generator(args, saved["model"] if saved else init_state).to(device)
    freeze_audit = apply_freeze_mode(raw, freeze_mode)
    frozen_param_names = list(freeze_audit["frozen_param_names"])
    frozen_params_init_sha256 = parameter_sha256(raw, frozen_param_names)
    prog_names = [n for n, _ in raw.named_parameters() if n.startswith("progressive_decoder.")]
    progressive_decoder_init_sha256 = parameter_sha256(raw, prog_names) if prog_names else None
    ema = ModelEMA(raw, ema_decay) if ema_decay > 0.0 else None
    disc = opt_d = None
    if args.adv_weight > 0:
        disc = PatchDiscriminator().to(device)
        if world > 1:
            for t in list(disc.parameters()) + list(disc.buffers()):
                dist.broadcast(t.data, src=0)
        opt_d = torch.optim.Adam(disc.parameters(), lr=args.disc_lr, betas=(0.5, 0.999))
        attach_discriminator(raw, disc)
        object.__setattr__(raw, "_v7_disc_opt", opt_d)
    gan_stats = [0.0, 0.0, 0.0, 0]  # d_loss, d_real, d_fake, steps (per epoch, log only)
    model = (
        torch.nn.parallel.DistributedDataParallel(
            raw,
            device_ids=[device.index] if device.type == "cuda" else None,
            broadcast_buffers=False,
        )
        if world > 1
        else raw
    )
    opt = torch.optim.AdamW(
        param_groups_lrd(
            raw,
            wd,
            raw.no_weight_decay(),
            ld,
            late_blocks_lr_mult=late_blocks_lr_mult,
        ),
        lr=args.lr,
        betas=(0.9, 0.999),
    )
    param_groups_summary = inspect_param_groups(raw, opt, args.lr)
    if not args.resume and rank == 0:
        hparams_payload = {
            **signature,
            "optimizer": "AdamW",
            "bf_mask_regions_per_glyph": BF_MASK_REGIONS,
            "bf_short_glyph_policy": "use_all_available",
            "jt_training_preview": (
                "bf_only_inside_actual_pixel_mask"
                if args.pixel_masking
                else "bf_only_inside_actual_patch_mask"
            ),
            "mode_cycle": list(mode_cycle(args)),
            "init_from": str(args.init_from) if args.init_from else None,
            "betas": [0.9, 0.999],
            "weight_decay": wd,
            "layer_decay": ld,
            "clip_grad": clip_grad,
            "bf_extra_ink_weight": 1.0,
            "bf_defect_ink_weight": 1.5,
            "bf_overlap_policy": "independent",
            "data_commit": "8ac368d4363c3f8127a5171d0d55d65b1a01246f",
            "freeze_audit": freeze_audit,
            "param_groups_summary": param_groups_summary,
            "progressive_decoder_init_sha256": progressive_decoder_init_sha256,
            "frozen_params_init_sha256": frozen_params_init_sha256,
        }
        if resume_from is not None:
            hparams_payload.update(
                parent_state_path=str(resume_from),
                parent_state_sha256=parent_state_sha256,
                forked_from_epoch=forked_from_epoch,
            )
        (out / "hparams.json").write_text(json.dumps(hparams_payload, indent=2) + "\n")
    if rank == 0:
        print(
            f"[v9-init] freeze={freeze_mode}, late_blocks_lr_mult={late_blocks_lr_mult}, "
            f"params total={freeze_audit['total_params']:,} "
            f"trainable={freeze_audit['trainable_params']:,} "
            f"frozen={freeze_audit['frozen_params']:,}, "
            f"prog_dec_sha={progressive_decoder_init_sha256}, "
            f"frozen_sha={frozen_params_init_sha256}"
            + (
                f", forked_from={resume_from} (ep={forked_from_epoch}, sha={parent_state_sha256})"
                if resume_from is not None
                else ""
            ),
            flush=True,
        )
    optimizer_calls = [0]

    def count_update(*unused):
        optimizer_calls[0] += 1

    opt.register_step_post_hook(count_update)
    # Disable redundant FP16 GradScaler under bfloat16/CPU while keeping grad clipping & norm count.
    scaler = NativeScalerWithGradNormCount(enabled=False)
    polish_sampler = None
    if use_v9_sampler:
        sampler = V9MultiSourceSampler(
            train.pairs,
            train.weights,
            font_records=v9_ds.font_records if v9_ds is not None else None,
            bcss_records=v9_ds.bcss_records if v9_ds is not None else None,
            mmh_records=v9_ds.mmh_records if v9_ds is not None else None,
            seed=args.seed,
            mode_cycle=mode_cycle(args),
            microbatch_size=args.batch_size,
            update_size=eb,
            author_balance_power=args.author_balance_power,
            allow_jt_only_full=allow_jt_only_full,
            full_author_quota_from_b0=full_author_quota_from_b0,
            pair_mode=pair_mode,
            b2_group_fraction=b2_group_fraction,
            source_ratios=source_ratios if source_ratios is not None else (1.0, 0.0, 0.0, 0.0),
            font_patch_fraction=font_patch_fraction,
            stage2_start_epoch=stage2_start,
            stage2_source_ratios=stage2_source_ratios,
            stage2_mode_cycle=(
                MODE_CYCLES[stage2_mode_cycle_name] if stage2_mode_cycle_name is not None else None
            ),
            no_self_pair=no_self_pair,
        )
        raw.replay_ratio = 0.0
    elif replay_ds is not None:
        sampler = MixedReplaySampler(
            train.pairs,
            train.weights,
            replay_ds.records,
            seed=args.seed,
            mode_cycle=mode_cycle(args),
            microbatch_size=args.batch_size,
            update_size=eb,
            author_balance_power=args.author_balance_power,
            sampler_mode=sampler_mode,
            replay_ratio=replay_ratio,
            replay_bf_fraction=replay_bf_fraction,
        )
        raw.replay_ratio = sampler.effective_replay_ratio
        raw.replay_mode_weights = sampler.replay_mode_weights
        if polish_start >= 0:
            polish_sampler = ModeSampler(
                train.pairs,
                train.weights,
                args.seed,
                mode_cycle=mode_cycle(args),
                microbatch_size=args.batch_size,
                update_size=eb,
                author_balance_power=args.author_balance_power,
                sampler_mode=sampler_mode,
                allow_jt_only_full=allow_jt_only_full,
            )
    else:
        sampler = ModeSampler(
            train.pairs,
            train.weights,
            args.seed,
            mode_cycle=mode_cycle(args),
            microbatch_size=args.batch_size,
            update_size=eb,
            author_balance_power=args.author_balance_power,
            sampler_mode=sampler_mode,
            allow_jt_only_full=allow_jt_only_full,
        )
        raw.replay_ratio = 0.0
    progress = dict(
        next_epoch=0,
        updates=0,
        samples=0,
        generator_calls=0,
        best_val=float("inf"),
        best_gen=None,
        best_gen_ema=None,
    )
    local = empty_partial()
    if saved:
        if isinstance(sampler, V9MultiSourceSampler):
            sampler.load_state_dict(saved["sampler"], allow_stage2_fork=(resume_from is not None))
        else:
            sampler.load_state_dict(saved["sampler"])
        if polish_sampler is not None and "polish_sampler" in saved:
            polish_sampler.load_state_dict(saved["polish_sampler"])
        opt.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["scaler"])
        if ema is not None and "ema" in saved:
            ema.load_state_dict(saved["ema"])
        if disc is not None:
            disc.load_state_dict(saved["discriminator"])
            opt_d.load_state_dict(saved["disc_optimizer"])
        progress = saved["progress"]
        for _gk in ("best_gen", "best_gen_ema"):
            if progress.get(_gk) is not None and not math.isfinite(progress[_gk]):
                progress[_gk] = None
            progress.setdefault(_gk, None)
        shard = saved["shards"][rank]
        previous = shard["partial"]
        local.update(previous)
        local.setdefault("bf_mask_acc", _empty_bf_mask_acc())
        local.setdefault("local_bf_acc", _empty_local_bf_acc())
        local.setdefault("style_active_rows", {"0": 0, "1": 0, "2": 0})
        if "component_sums" not in previous and previous["samples"]:
            local["parts_complete"] = False
        local.pop("train_png", None)
        torch.set_rng_state(shard["cpu_rng"])
        if device.type == "cuda" and shard.get("cuda_rng") is not None:
            torch.cuda.set_rng_state(shard["cuda_rng"], device)
        if "py_rng" in shard and shard["py_rng"] is not None:
            random.setstate(shard["py_rng"])
        if "np_rng" in shard and shard["np_rng"] is not None:
            np.random.set_state(_deserialize_np_rng(shard["np_rng"]))
        del saved, shard
    ckpt_extra_meta = (
        dict(parent_state_sha256=parent_state_sha256, forked_from_epoch=forked_from_epoch)
        if parent_state_sha256 is not None
        else None
    )
    trainable_params = [p for p in raw.parameters() if p.requires_grad]
    writer = Dashboard(out / DASHBOARD) if rank == 0 else None
    try:
        for epoch in range(progress["next_epoch"], args.epochs):
            raw.train()
            set_frozen_modules_eval(raw, freeze_mode)
            in_stage2 = stage2_start >= 0 and epoch >= stage2_start
            in_polish = polish_start >= 0 and epoch >= polish_start
            if in_stage2:
                train.augment_bf = (not args.no_bf_augment) and stage2_keep_augment
                train.augment_all_modes = augment_all_modes and stage2_keep_augment
                if hasattr(train, "bf_aug_scale_mult"):
                    train.bf_aug_scale_mult = (
                        float(stage2_bf_scale_mult)
                        if stage2_bf_scale_mult is not None
                        else float(bf_aug_scale_mult)
                    )
                active_sampler = sampler
                active_source = train_source
                raw.replay_ratio = 0.0
                if stage2_mode_cycle_name is not None:
                    raw.mode_weights = mode_ratios(MODE_CYCLES[stage2_mode_cycle_name])
                else:
                    raw.mode_weights = mode_ratios(mode_cycle(args))
                if hasattr(train, "bf_focus_prob"):
                    if stage2_bf_focus_prob is not None:
                        train.bf_focus_prob = float(stage2_bf_focus_prob)
                        train.bf_focus_map = (
                            stage2_focus_map if stage2_bf_focus_prob > 0.0 else None
                        )
                    else:
                        train.bf_focus_prob = stage1_focus_prob
                        train.bf_focus_map = stage1_focus_map
            elif in_polish:
                train.augment_all_modes = False
                train.augment_bf = False
                if hasattr(train, "bf_aug_scale_mult"):
                    train.bf_aug_scale_mult = float(bf_aug_scale_mult)
                if hasattr(train, "bf_focus_prob"):
                    train.bf_focus_prob = stage1_focus_prob
                    train.bf_focus_map = stage1_focus_map
                active_sampler = polish_sampler if polish_sampler is not None else sampler
                active_source = train
                raw.replay_ratio = 0.0
                raw.mode_weights = mode_ratios(mode_cycle(args))
            else:
                train.augment_all_modes = augment_all_modes
                train.augment_bf = not args.no_bf_augment
                if hasattr(train, "bf_aug_scale_mult"):
                    train.bf_aug_scale_mult = float(bf_aug_scale_mult)
                if hasattr(train, "bf_focus_prob"):
                    train.bf_focus_prob = stage1_focus_prob
                    train.bf_focus_map = stage1_focus_map
                active_sampler = sampler
                active_source = train_source
                raw.replay_ratio = sampler.effective_replay_ratio if replay_ds is not None else 0.0
                raw.mode_weights = mode_ratios(mode_cycle(args))
            target_draws = epoch_target_draws if epoch_target_draws > 0 else len(train)
            size = epoch_draw_count(epoch, target_draws, eb)
            active_sampler.begin(epoch, size)
            slots = (
                train_slots(
                    active_sampler.plan, world, args.train_preview_count, microbatch_size=args.batch_size
                )
                if rank == 0 and args.train_preview_count > 0
                else {}
            )
            loader = make_loader(active_source, active_sampler.shard(rank, world), args, device, args.seed + epoch)
            opt.zero_grad(set_to_none=True)
            if opt_d is not None:
                opt_d.zero_grad(set_to_none=True)
            d_mb_count = 0
            for step, batch in enumerate(loader):
                if step % accum == 0:
                    base_lr = adjust_learning_rate(
                        opt, epoch + (active_sampler.cursor + 0.5 * eb) / size, args
                    )
                    if in_stage2 and stage2_lr_mult != 1.0:
                        eff_lr = max(float(args.min_lr), base_lr * stage2_lr_mult)
                        for pg in opt.param_groups:
                            pg["lr"] = eff_lr * pg.get("lr_scale", 1.0)
                update = (step + 1) % accum == 0
                sync = model.no_sync() if world > 1 and not update else nullcontext()
                im, gt, mask, valid = samples_to(batch, device)
                with sync:
                    with torch.autocast(
                        device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
                    ):
                        batch["report_loss_parts"] = True
                        batch["world_size"] = world
                        loss, pred, regions, part_sums = model(
                            im, gt, mask, valid, epoch=epoch, no_gan=True, v7_batch=batch
                        )
                        if sampler_mode == "naive_random":
                            loss = loss / accum
                            part_sums = part_sums / accum
                    value = loss.detach().item()
                    if not math.isfinite(value):
                        raise FloatingPointError("nonfinite v7 training loss")
                    previous_calls = optimizer_calls[0]
                    scaler(
                        loss,
                        opt,
                        clip_grad=clip_grad if clip_grad > 0 else None,
                        parameters=trainable_params,
                        update_grad=update,
                    )
                disc_active = disc_is_active(disc, epoch, args.adv_start_epoch, disc_start)
                if disc_active:
                    is_rep_raw = batch.get("is_replay")
                    if is_rep_raw is None:
                        is_rep_flags = [False] * len(batch["mode"])
                    elif torch.is_tensor(is_rep_raw):
                        is_rep_flags = [bool(x) for x in is_rep_raw.tolist()]
                    else:
                        is_rep_flags = [bool(x) for x in is_rep_raw]
                    rows = [
                        i
                        for i, (m, rep) in enumerate(zip(batch["mode"], is_rep_flags))
                        if m != "BF" and not rep
                    ]
                    if rows:
                        lower = gt.shape[2] // 2
                        sup = pixel_domain(mask, gt, raw.patch_size)[rows, :, lower:]
                        real = gt[rows, :, lower:]
                        fake = torch.where(sup.expand_as(real), pred[rows, :, lower:], real)
                        disc.train()
                        d_loss, d_real, d_fake = discriminator_hinge(
                            disc, im[rows, :, lower:], real, fake
                        )
                        d_loss.backward()
                        d_mb_count += 1
                        gan_stats[0] += float(d_loss)
                        gan_stats[1] += float(d_real)
                        gan_stats[2] += float(d_fake)
                        gan_stats[3] += 1
                    if world == 1:
                        if args.disc_accum > 0 and d_mb_count >= args.disc_accum:
                            d_mb_count = _step_disc(disc, opt_d, d_mb_count, device, world)
                    elif args.disc_accum > 0 and (step + 1) % args.disc_accum == 0 and not update:
                        d_mb_count = _step_disc(disc, opt_d, d_mb_count, device, world)
                start = active_sampler.cursor + (step % accum) * args.batch_size * world
                for i in range(len(im)) if rank == 0 else ():
                    slot = slots.get(start + i)
                    if slot is not None:
                        is_rep_i = bool(batch["is_replay"][i]) if "is_replay" in batch else False
                        caption = f"Epoch {epoch + 1:02d}   #{slot + 1}/{len(slots)}   |   "
                        if (
                            not is_rep_i
                            and batch["mode"][i] == "JT"
                            and bf_w > 0
                            and bf_source == "teacher"
                        ):
                            blob = jt_training_card(
                                batch, i, pred, raw.stroke_regions, raw.patch_size, caption
                            )
                        else:
                            domains = regions[i] if (bf_source == "teacher" and not is_rep_i) else None
                            blob = png(
                                card(batch, i, pred, domains, raw.patch_size, caption=caption)
                            )
                        local["train_previews"][slot] = blob
                local["component_sums"] = [
                    a + b / world for a, b in zip(local["component_sums"], part_sums.tolist())
                ]
                with torch.no_grad():
                    n_mb = len(im)
                    is_rep_raw_log = batch.get("is_replay")
                    if is_rep_raw_log is None:
                        is_rep_log = [False] * n_mb
                    elif torch.is_tensor(is_rep_raw_log):
                        is_rep_log = [bool(x) for x in is_rep_raw_log.tolist()]
                    else:
                        is_rep_log = [bool(x) for x in is_rep_raw_log]
                    dom_log = pixel_domain(mask, gt, raw.patch_size)
                    half_h = gt.shape[2] // 2
                    for bi in range(n_mb):
                        m_bi = batch["mode"][bi]
                        top_on = bool(dom_log[bi, :, :half_h, :].any().item())
                        bot_on = bool(dom_log[bi, :, half_h:, :].any().item())
                        if bf_loss_lower_only and m_bi == "BF" and not is_rep_log[bi]:
                            top_on = False
                        n_rows_act = int(bot_on) if style_geom in ("lower_224", "lower_448") else (int(top_on) + int(bot_on))
                        local["style_active_rows"][str(n_rows_act)] = (
                            local["style_active_rows"].get(str(n_rows_act), 0) + 1
                        )
                        if m_bi == "BF" and not is_rep_log[bi] and "bf_available" in batch:
                            b_acc = local["bf_mask_acc"]
                            n_av = int(batch["bf_available"][bi, 1].item())
                            bkt = _bf_stage_bucket(n_av)
                            au = (
                                str(batch["calligrapher"][bi])
                                if "calligrapher" in batch and batch["calligrapher"][bi]
                                else Path(batch["target_path"][bi]).parent.parent.name.removesuffix("BF").removesuffix("JT")
                            )
                            hir = float(batch["hidden_ink_ratio"][bi]) if "hidden_ink_ratio" in batch else -1.0
                            mpr = float(batch["masked_patch_ratio"][bi]) if "masked_patch_ratio" in batch else float(dom_log[bi, :, half_h:, :].float().mean().item())
                            top_s = int(batch["bf_top_sampled_length"][bi]) if "bf_top_sampled_length" in batch else 0
                            top_e = int(batch["bf_top_effective_length"][bi]) if "bf_top_effective_length" in batch else (
                                int(batch["bf_selected_lengths"][bi, 0].item()) if "bf_selected_lengths" in batch else 0
                            )
                            bot_e = (
                                int(batch["bf_selected_lengths"][bi, 1].item())
                                if "bf_selected_lengths" in batch
                                else int((batch["bf_selected_ids"][bi, 1] >= 0).sum().item())
                            )
                            retry_i = int(batch["bf_mask_retry_count"][bi]) if "bf_mask_retry_count" in batch else 0
                            fb_i = str(batch["mask_fallback"][bi]) if "mask_fallback" in batch else "none"
                            tgt_r = float(batch["bf_target_ink_ratio"][bi]) if "bf_target_ink_ratio" in batch else -1.0
                            f_trig = (
                                bool(batch["bf_focus_triggered"][bi])
                                if "bf_focus_triggered" in batch
                                else False
                            )
                            f_hit = (
                                bool(batch["bf_focus_hit"][bi])
                                if "bf_focus_hit" in batch
                                else False
                            )
                            f_tag = str(batch["bf_focus_tag"][bi]) if "bf_focus_tag" in batch else ""
                            f_fb = (
                                str(batch["bf_focus_fallback"][bi])
                                if "bf_focus_fallback" in batch
                                else "none"
                            )
                            if hir >= 0.0:
                                _update_bf_bucket(b_acc, hir, mpr, bot_e, retry_i, fb_i, tgt_r)
                                b_acc["top_sampled_sum"] += top_s
                                b_acc["top_effective_sum"] += top_e
                                b_acc["fallbacks"][fb_i] = b_acc["fallbacks"].get(fb_i, 0) + 1
                                if f_trig:
                                    b_acc["focus_triggered"] = b_acc.get("focus_triggered", 0) + 1
                                    if f_hit:
                                        b_acc["focus_hit"] = b_acc.get("focus_hit", 0) + 1
                                    if f_tag:
                                        ft_map = b_acc.setdefault("focus_by_tag", {})
                                        ft_map[f_tag] = ft_map.get(f_tag, 0) + 1
                                    if f_fb and f_fb != "none":
                                        ffb_map = b_acc.setdefault("focus_fallbacks", {})
                                        ffb_map[f_fb] = ffb_map.get(f_fb, 0) + 1
                                _update_bf_bucket(
                                    b_acc["by_bucket"].setdefault(bkt, {}), hir, mpr, bot_e, retry_i, fb_i, tgt_r
                                )
                                _update_bf_bucket(
                                    b_acc["by_author"].setdefault(au, {}), hir, mpr, bot_e, retry_i, fb_i, tgt_r
                                )
                        d_bi = regions[bi] if bi < len(regions) else None
                        if d_bi is not None:
                            l_acc = local["local_bf_acc"]
                            au = (
                                str(batch["calligrapher"][bi])
                                if "calligrapher" in batch and batch["calligrapher"][bi]
                                else Path(batch["target_path"][bi]).parent.parent.name.removesuffix("BF").removesuffix("JT")
                            )
                            u_mask = d_bi.bf.bool().to(gt.device)
                            e_mask = (
                                d_bi.bf_extra.bool().to(gt.device) & u_mask
                                if getattr(d_bi, "bf_extra", None) is not None
                                else torch.zeros_like(u_mask)
                            )
                            m_mask = (
                                d_bi.bf_missing.bool().to(gt.device) & u_mask
                                if getattr(d_bi, "bf_missing", None) is not None
                                else torch.zeros_like(u_mask)
                            )
                            pg_l = pred[bi : bi + 1, :, half_h:]
                            gt_l = gt[bi : bi + 1, :, half_h:]
                            ex_ink = (pg_l < gt_l).any(dim=1, keepdim=True)
                            u_px = int(u_mask.sum().item())
                            e_px = int(e_mask.sum().item())
                            m_px = int(m_mask.sum().item())
                            ea_px = int((ex_ink & e_mask).sum().item())
                            ma_px = int(((~ex_ink) & m_mask).sum().item())
                            m_st = t_st = ms_st = 0
                            if getattr(d_bi, "bf_counts", None) is not None:
                                m_st, t_st = [int(x) for x in d_bi.bf_counts[0].tolist()]
                                ms_st = max(0, t_st - m_st)
                            for target_slot in (
                                l_acc,
                                l_acc["by_author"].setdefault(
                                    au,
                                    {
                                        "count": 0, "union_px": 0, "extra_domain_px": 0,
                                        "missing_domain_px": 0, "extra_active_px": 0,
                                        "missing_active_px": 0, "matched_stages": 0,
                                        "total_stages": 0, "missing_stages": 0,
                                    },
                                ),
                            ):
                                target_slot["count"] += 1
                                target_slot["union_px"] += u_px
                                target_slot["extra_domain_px"] += e_px
                                target_slot["missing_domain_px"] += m_px
                                target_slot["extra_active_px"] += ea_px
                                target_slot["missing_active_px"] += ma_px
                                target_slot["matched_stages"] += m_st
                                target_slot["total_stages"] += t_st
                                target_slot["missing_stages"] += ms_st
                local["loss_sum"] += value / world
                local["samples"] += len(im)
                local["generator_calls"] += 1
                if update:
                    if ema is not None:
                        ema.update(raw)
                    opt.zero_grad(set_to_none=True)
                    if disc_active:
                        d_mb_count = _step_disc(disc, opt_d, d_mb_count, device, world)
                    active_sampler.advance(eb)
                    local["updates"] += optimizer_calls[0] - previous_calls
                    if (
                        args.save_every_updates
                        and active_sampler.cursor < size
                        and (progress["updates"] + local["updates"]) % args.save_every_updates == 0
                    ):
                        checkpoint(
                            out,
                            raw,
                            opt,
                            scaler,
                            sampler,
                            signature,
                            progress,
                            local,
                            device,
                            rank,
                            world,
                            ema=ema,
                            polish_sampler=polish_sampler,
                        )

            epoch_totals = torch.tensor(
                [local[k] for k in ("loss_sum", "samples", "generator_calls")]
                + [int(local["parts_complete"]), *local["component_sums"]],
                dtype=torch.float64,
                device=device,
            )
            if world > 1:
                dist.all_reduce(epoch_totals)
                if disc is not None:
                    gs = torch.tensor(gan_stats, dtype=torch.float64, device=device)
                    dist.all_reduce(gs)
                    gan_stats = [float(gs[0]), float(gs[1]), float(gs[2]), int(gs[3].item())]
            bf_mask_shards = gather(local.get("bf_mask_acc"), world)
            local_bf_shards = gather(local.get("local_bf_acc"), world)
            style_rows_shards = gather(local.get("style_active_rows"), world)
            loss_sum, samples, calls, complete, *component_sums = epoch_totals.tolist()
            if samples != size or active_sampler.cursor != size:
                raise RuntimeError("draw plan and completed generator forwards disagree")
            # Hard verification: frozen parameters MUST remain bit-exact after every epoch.
            cur_frozen_sha = parameter_sha256(raw, frozen_param_names)
            if cur_frozen_sha != frozen_params_init_sha256:
                raise RuntimeError(
                    f"Frozen parameter hash drifted during epoch {epoch}: "
                    f"init={frozen_params_init_sha256}, current={cur_frozen_sha}"
                )
            epoch_updates = size // eb
            train_loss = loss_sum / epoch_updates
            val_loader = make_loader(val, range(rank, len(val), world), args, device, args.seed)
            use_gen_metric = val_metric == "gen_score"
            val_stats, frames = validate(
                raw,
                val_loader,
                device,
                epoch,
                world,
                render_cards=not getattr(args, "no_val_cards", False),
                expected_counts=profile["fixed_counts"],
                compute_gen_metrics=use_gen_metric,
                train_chars=train_chars,
            )
            ema_val_stats = None
            if ema is not None:
                with ema.applied(raw):
                    ema_val_stats, _ = validate(
                        raw,
                        val_loader,
                        device,
                        epoch,
                        world,
                        render_cards=False,
                        expected_counts=profile["fixed_counts"],
                        compute_gen_metrics=use_gen_metric,
                        train_chars=train_chars,
                    )
            progress["next_epoch"] = epoch + 1
            progress["samples"] += int(samples)
            progress["generator_calls"] += int(calls)
            progress["updates"] += local["updates"]
            best = val_stats["loss"] < progress["best_val"]
            progress["best_val"] = min(progress["best_val"], val_stats["loss"])
            best_gen = False
            best_gen_ema = False
            if use_gen_metric:
                prev_g = progress.get("best_gen")
                best_gen = prev_g is None or val_stats["G_score"] > prev_g
                progress["best_gen"] = val_stats["G_score"] if best_gen else prev_g
                if ema_val_stats is not None:
                    prev_ge = progress.get("best_gen_ema")
                    best_gen_ema = prev_ge is None or ema_val_stats["G_score"] > prev_ge
                    progress["best_gen_ema"] = ema_val_stats["G_score"] if best_gen_ema else prev_ge
            if rank == 0:
                train_parts = (
                    parts_dict(x / epoch_updates for x in component_sums)
                    if complete == world
                    else None
                )
                if train_parts is not None and not math.isclose(
                    math.fsum(train_parts.values()), train_loss, rel_tol=2e-6, abs_tol=1e-7
                ):
                    raise ValueError("training components do not reproduce actual mixed loss")
                sampling_stats = active_sampler.statistics()
                bf_mask_summary = _finalize_bf_mask_summary(
                    _merge_bf_mask_accs(bf_mask_shards),
                    has_target=(bf_mask_policy == "dynamic_ink"),
                )
                local_bf_diag = _finalize_local_bf_summary(_merge_local_bf_accs(local_bf_shards))
                style_rows_hist = {"0": 0, "1": 0, "2": 0}
                for sh_sr in style_rows_shards or ():
                    for rk, rv in (sh_sr or {}).items():
                        style_rows_hist[str(rk)] = style_rows_hist.get(str(rk), 0) + int(rv)
                report = dict(
                    epoch=epoch,
                    train_loss=train_loss,
                    train_components=train_parts,
                    train_image_count=len(local["train_previews"]),
                    validation=val_stats,
                    ema_validation=ema_val_stats,
                    optimizer_updates=local["updates"],
                    train_samples=int(samples),
                    train_generator_batch_calls=int(calls),
                    cumulative=dict(progress),
                    sampling=sampling_stats,
                    bf_mask_stats=bf_mask_summary,
                    local_bf_diagnostics=local_bf_diag,
                    style_active_rows=style_rows_hist,
                    freeze_verified_sha256=cur_frozen_sha,
                    stage=(2 if in_stage2 else 1),
                    gan=(
                        dict(
                            d_loss=gan_stats[0] / max(gan_stats[3], 1),
                            d_real=gan_stats[1] / max(gan_stats[3], 1),
                            d_fake=gan_stats[2] / max(gan_stats[3], 1),
                            d_steps=gan_stats[3],
                            adv_weight=adv_schedule(raw, epoch),
                        )
                        if disc is not None
                        else None
                    ),
                )
                writer.epoch(epoch, report, local["train_previews"], frames)
                (out / "epochs" / f"epoch-{epoch:03d}.json").write_text(
                    json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
                )
                exposure_entry = dict(
                    epoch=epoch,
                    stage=(2 if in_stage2 else 1),
                    train_samples=int(samples),
                    optimizer_updates=local["updates"],
                    modes=sampling_stats.get("modes"),
                    by_source=sampling_stats.get("by_source"),
                    by_source_task=sampling_stats.get("by_source_task"),
                    by_author_uses={
                        k: v.get("uses", 0) for k, v in (sampling_stats.get("by_author") or {}).items()
                    },
                    by_character_summary=sampling_stats.get("by_character_summary"),
                    b2_group_stats=sampling_stats.get("b2_group_stats"),
                    win_bf_active_summary=sampling_stats.get("win_bf_active_summary"),
                    freeze_verified_sha256=cur_frozen_sha,
                )
                with (out / "v9_exposure_log.jsonl").open("a", encoding="utf-8") as ef:
                    ef.write(json.dumps(exposure_entry, ensure_ascii=False, allow_nan=False) + "\n")
                active_bf_focus_prob = (
                    float(getattr(train, "bf_focus_prob", 0.0)) if train is not None else 0.0
                )
                bf_stats_entry = dict(
                    epoch=epoch,
                    stage=(2 if in_stage2 else 1),
                    bf_mask_policy=bf_mask_policy,
                    bf_target_ink_ratio=(bf_target_ink_ratio if bf_mask_policy == "dynamic_ink" else None),
                    bf_focus_prob=active_bf_focus_prob,
                    bf_focus_tags=(list(bf_focus_tags) if active_bf_focus_prob > 0.0 else None),
                    bf_unmasked_top=bf_unmasked_top,
                    bf_loss_lower_only=bf_loss_lower_only,
                    style_geom=style_geom,
                    style_active_rows=style_rows_hist,
                    bf_missing_defect_weight=missing_k,
                    bf_extra_defect_weight=extra_k,
                    bf_mask_stats=bf_mask_summary,
                    local_bf_diagnostics=local_bf_diag,
                )
                with (out / "bf_mask_stats.jsonl").open("a", encoding="utf-8") as bf_f:
                    bf_f.write(json.dumps(bf_stats_entry, ensure_ascii=False, allow_nan=False) + "\n")
                gen_msg = ""
                if use_gen_metric:
                    gen_msg = f", G_score {val_stats['G_score']:.4f}"
                    if ema_val_stats is not None:
                        gen_msg += f" (EMA {ema_val_stats['G_score']:.4f})"
                print(
                    f"Epoch {epoch}: train {train_loss:.6f}, val {val_stats['loss']:.6f} "
                    f"(IoU {val_stats['IoU']:.4f}, FG {val_stats['FG_L1']:.4f}, "
                    f"BG {val_stats['BG_L1']:.4f}, BF {val_stats['BF_match_rate']:.3f}, "
                    f"inkR {val_stats['ink_ratio']:.3f}, midG {100 * val_stats['mid_gray']:.2f}%{gen_msg}), "
                    f"samples {size}",
                    flush=True,
                )
                snapshot = dict(
                    version=VERSION,
                    epoch=epoch,
                    args={
                        "model": ARCH,
                        "dual_view": False,
                        "decoder_type": getattr(raw, "decoder_type", "linear"),
                    },
                    model=raw.state_dict(),
                    signature=signature,
                )
                if best:
                    atomic_save(snapshot, out / "checkpoint-best-val-l1.pth")
                if best_gen:
                    atomic_save(snapshot, out / "checkpoint-best-gen.pth")
                if best_gen_ema and ema is not None:
                    with ema.applied(raw):
                        ema_snapshot = {**snapshot, "model": raw.state_dict(), "is_ema": True}
                        atomic_save(ema_snapshot, out / "checkpoint-best-gen-ema.pth")
                save_snap = (
                    (args.snapshot_every > 0 and (epoch + 1) % args.snapshot_every == 0)
                    or (epoch in snapshot_epochs)
                )
                if save_snap:
                    atomic_save(snapshot, out / f"checkpoint-epoch-{epoch:03d}.pth")
                    if ema is not None:
                        with ema.applied(raw):
                            ema_snapshot = {**snapshot, "model": raw.state_dict(), "is_ema": True}
                            atomic_save(ema_snapshot, out / f"checkpoint-epoch-{epoch:03d}-ema.pth")
            local = empty_partial()
            gan_stats = [0.0, 0.0, 0.0, 0]
            if not getattr(args, "no_save_last", False):
                checkpoint(
                    out,
                    raw,
                    opt,
                    scaler,
                    sampler,
                    signature,
                    progress,
                    local,
                    device,
                    rank,
                    world,
                    ema=ema,
                    polish_sampler=polish_sampler,
                    extra_meta=ckpt_extra_meta,
                )
            if epoch in save_state_epochs or (stop_after_epoch >= 0 and epoch == stop_after_epoch):
                checkpoint(
                    out,
                    raw,
                    opt,
                    scaler,
                    sampler,
                    signature,
                    progress,
                    local,
                    device,
                    rank,
                    world,
                    ema=ema,
                    polish_sampler=polish_sampler,
                    filename=f"checkpoint-state-epoch-{epoch:03d}.pth",
                    extra_meta=ckpt_extra_meta,
                )
            if stop_after_epoch >= 0 and epoch >= stop_after_epoch:
                if rank == 0:
                    print(
                        f"Safely stopped after epoch {epoch} "
                        f"(full state saved to {out / f'checkpoint-state-epoch-{epoch:03d}.pth'})",
                        flush=True,
                    )
                break
    finally:
        if writer:
            writer.close()


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-path", type=Path, default=Path("fontdata_runb_reviewed"))
    p.add_argument("--parent", type=Path, default=Path("models/vit_base_font/checkpoint-14.pth"))
    p.add_argument("--teacher", type=Path, default=Path("stroke_extraction/weights_v3_ep30"))
    p.add_argument("--output", type=Path, default=Path("models/fontify-stroke-v7.7"))
    p.add_argument("--resume", action="store_true")
    p.add_argument(
        "--init-from",
        type=Path,
        default=None,
        help="warm-start generator weights from a finished v7 checkpoint (fresh optimizer/sampler; "
        "Local BF and Edge warmups disabled)",
    )
    p.add_argument("--mode-cycle", choices=sorted(MODE_CYCLES), default="bf70")
    p.add_argument("--sampler-mode", choices=("v2", "naive_random"), default="v2")
    p.add_argument("--style-weight", type=float, default=STYLE_WEIGHT_FINAL)
    p.add_argument("--edge-weight", type=float, default=EDGE_WEIGHT_FINAL)
    p.add_argument("--edge-start-epoch", type=int, default=EDGE_WARMUP_EPOCHS)
    p.add_argument("--edge-ramp-epochs", type=int, default=EDGE_WARMUP_DURATION)
    p.add_argument("--edge-mode", choices=("smooth_ms", "legacy_sigmoid"), default="smooth_ms")
    p.add_argument("--bf-weight", type=float, default=BF_WEIGHT_FINAL)
    p.add_argument("--bf-start-epoch", type=int, default=BF_WARMUP_EPOCHS)
    p.add_argument("--bf-ramp-epochs", type=int, default=BF_WARMUP_DURATION)
    p.add_argument("--bf-source", choices=("teacher", "gt_static"), default="teacher")
    p.add_argument("--bf-extra-k", type=float, default=BF_EXTRA_DEFECT_WEIGHT)
    p.add_argument("--bf-missing-k", type=float, default=BF_MISSING_DEFECT_WEIGHT)
    p.add_argument("--skeleton-weight", type=float, default=0.0)
    p.add_argument("--skeleton-tube-radius", type=int, default=1)
    p.add_argument("--skeleton-match-gt", action="store_true")
    p.add_argument("--author-balance-power", type=float, default=0.0)
    p.add_argument("--content-weight", type=float, default=0.0)
    p.add_argument("--tolerance-weight", type=float, default=0.0)
    p.add_argument("--terminal-weight", type=float, default=0.0)
    p.add_argument("--terminal-radius", type=int, default=6)
    p.add_argument("--terminal-missing-k", type=float, default=2.0)
    p.add_argument("--hard-gamma", type=float, default=0.0)
    p.add_argument("--spread-weight", type=float, default=0.0)
    p.add_argument("--dice-weight", type=float, default=0.0)
    p.add_argument("--adv-weight", type=float, default=0.0)
    p.add_argument("--adv-start-epoch", type=int, default=1)
    p.add_argument("--adv-ramp-epochs", type=int, default=2)
    p.add_argument("--disc-start-epoch", type=int, default=None)
    p.add_argument("--disc-lr", type=float, default=2e-4)
    p.add_argument("--disc-accum", type=int, default=0)
    p.add_argument("--decoder", choices=("linear", "progressive"), default="linear")
    p.add_argument("--lr", type=float, default=0.00195699)
    p.add_argument("--warmup-epochs", type=float, default=10)
    p.add_argument("--min-lr", type=float, default=0.0)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--layer-decay", type=float, default=0.8)
    p.add_argument("--clip-grad", type=float, default=3.0)
    p.add_argument("--effective-batch", type=int, default=64)
    p.add_argument(
        "--save-every-updates",
        type=int,
        default=0,
        help="optional additional mid-epoch checkpoints",
    )
    p.add_argument(
        "--snapshot-every",
        type=int,
        default=10,
        help="epoch interval for model-only offline evaluation snapshots",
    )
    p.add_argument(
        "--train-preview-count",
        type=int,
        default=TRAIN_SLOTS,
        help="real rank-zero samples per epoch (0–128; 0 disables training preview cards)",
    )
    p.add_argument(
        "--no-val-cards",
        action="store_true",
        help="skip rendering 40 per-epoch validation PNG cards (scalars and metrics unchanged)",
    )
    p.add_argument(
        "--no-save-last",
        action="store_true",
        help="skip writing 1.2 GB checkpoint-last.pth (keeps best-val-l1 and snapshot checkpoints)",
    )
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--epochs", type=int, default=51)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-bf-augment", action="store_true")
    p.add_argument("--bf-color-jitter", action="store_true")
    p.add_argument("--pixel-masking", action="store_true")
    p.add_argument("--data-profile", choices=sorted(DATA_PROFILES), default="reviewed_229")
    p.add_argument("--augment-all-modes", action="store_true")
    p.add_argument("--augment-shift", type=float, default=0.05)
    p.add_argument("--augment-scale", type=float, default=0.10)
    p.add_argument("--independent-row-augment", action="store_true")
    p.add_argument("--no-self-pair", action="store_true")
    p.add_argument("--drop-path", type=float, default=0.1)
    p.add_argument("--ema-decay", type=float, default=0.0)
    p.add_argument("--replay-path", type=Path, default=None)
    p.add_argument("--replay-ratio", type=float, default=0.0)
    p.add_argument("--replay-bf-fraction", type=float, default=0.5)
    p.add_argument(
        "--polish-start-epoch",
        type=int,
        default=-1,
        help="epoch (>=0) to disable affine jitter and RHSEDB replay for pure CalliPhase tip polish",
    )
    # v9 generalization experiments: B0/B1/B2/B2c, F1/F2/F2-low/F3, R1/R2, M0/M1 & milestones.
    p.add_argument(
        "--allow-jt-only-full",
        action="store_true",
        help="expand CP FULL pool from 846 (has_bf) to all 1,040 records including jt_only (B1+)",
    )
    p.add_argument(
        "--full-author-quota-from-b0",
        action="store_true",
        help="B1-balanced: keep B0 author proportions (N_has_bf/846) on CP FULL only while traversing all B1 chars uniformly",
    )
    p.add_argument(
        "--pair-mode",
        choices=("standard", "b2", "b2c"),
        default="standard",
        help="CP FULL pairing strategy: standard, b2 (same-char cross-author groups), b2c (decoupled)",
    )
    p.add_argument(
        "--b2-group-fraction",
        type=float,
        default=0.25,
        help="fraction of CP FULL draws formed into cross-author pairs under b2/b2c",
    )
    p.add_argument(
        "--bf-aug-scale-mult",
        type=float,
        default=1.0,
        help="multiplier on BF affine random scale amplitude (translation unchanged; 0.5 for M1-scale)",
    )
    p.add_argument(
        "--v9-dataset",
        type=Path,
        default=None,
        help="path to published/staged fontdata_v9/<ver>/ package directory",
    )
    p.add_argument(
        "--v9-roots",
        type=str,
        default=None,
        help="JSON file path or inline JSON mapping logical roots (cp_root/font_root/src_root/bcss_root/mmh_root/pkg_root)",
    )
    p.add_argument(
        "--source-ratios",
        type=str,
        default=None,
        help="comma-separated 4-source ratios cp,font,bcss,mmh (e.g. '0.50,0.35,0.05,0.10')",
    )
    p.add_argument(
        "--font-patch-fraction",
        type=float,
        default=0.5,
        help="fraction of FONT draws using PATCH vs FULL (default 0.5)",
    )
    p.add_argument(
        "--epoch-target-draws",
        type=int,
        default=0,
        help="target draws per epoch before rounding to effective_batch (0 = len(CP train), i.e. 1040)",
    )
    p.add_argument(
        "--freeze-mode",
        choices=FREEZE_MODES,
        default="none",
        help="encoder freeze strategy: none (F0), f1 (patch+blocks 0..5), f2 (patch+blocks 0..7), f3 (full encoder)",
    )
    p.add_argument(
        "--late-blocks-lr-mult",
        type=float,
        default=1.0,
        help="LR multiplier for blocks.8..11 (layers 9-12; set 0.1 for F2-low)",
    )
    p.add_argument(
        "--stage2-start-epoch",
        type=int,
        default=-1,
        help="zero-based epoch index to switch to stage-2 ratios/scale/lr while keeping global 80-ep cosine schedule",
    )
    p.add_argument(
        "--stage2-source-ratios",
        type=str,
        default=None,
        help="stage-2 comma-separated ratios cp,font,bcss,mmh (e.g. '0.85,0.10,0.05,0.0')",
    )
    p.add_argument(
        "--stage2-mode-cycle",
        choices=sorted(MODE_CYCLES),
        default=None,
        help="stage-2 CP task mode cycle (e.g. bf60_jt20_full20) taking effect at epoch >= stage2-start-epoch",
    )
    p.add_argument(
        "--bf-unmasked-top",
        action="store_true",
        help="U1: keep CP BF upper reference fully visible (mask[:half]=False) while preserving R1 RNG & lower row",
    )
    p.add_argument(
        "--bf-loss-lower-only",
        action="store_true",
        help="U1 attribution control: keep upper BF masked in encoder, restrict BF RGB/Edge/Style loss domain to lower row",
    )
    p.add_argument(
        "--bf-mask-policy",
        choices=("fixed", "dynamic_ink"),
        default="fixed",
        help="CP BF lower-row masking policy: fixed (<=11 random stages) or dynamic_ink (match --bf-target-ink-ratio)",
    )
    p.add_argument(
        "--bf-target-ink-ratio",
        type=float,
        default=0.65,
        help="target lower-row hidden ink ratio in (0, 1) when --bf-mask-policy=dynamic_ink (D65=0.65, D85=0.85, D50=0.50)",
    )
    p.add_argument(
        "--bf-focus-index",
        type=Path,
        default=None,
        help="P2: zero-leakage bf_focus_index.jsonl built from training BF annotations only",
    )
    p.add_argument(
        "--bf-focus-prob",
        type=float,
        default=0.0,
        help="P2: fraction of CP BF lower-row draws anchored on a focus tag (0.0=off; 0.5 for P2)",
    )
    p.add_argument(
        "--bf-focus-tags",
        type=str,
        default=",".join(DEFAULT_ACTIVE_FOCUS_TAGS),
        help="comma-separated active P2 focus tags from pie_na_end,tip_hook_turn,thin_stroke,adhesion_risk",
    )
    p.add_argument(
        "--stage2-bf-focus-index",
        type=Path,
        default=None,
        help="P2/P3 stage-2 fork: bf_focus_index.jsonl enabled for epoch >= stage2-start-epoch",
    )
    p.add_argument(
        "--stage2-bf-focus-prob",
        type=float,
        default=None,
        help="P2/P3 stage-2 fork: focus probability for epoch >= stage2-start-epoch (defaults to 0.5 with --stage2-bf-focus-index)",
    )
    p.add_argument(
        "--style-geom",
        choices=STYLE_GEOMS,
        default="canvas_224",
        help="VGG Style input geometry: canvas_224 (V0), canvas_448x224 (V1), split_224 (V2), lower_224 (V2-L), lower_448 (V3)",
    )
    p.add_argument(
        "--stage2-bf-scale-mult",
        type=float,
        default=None,
        help="optional override of bf_aug_scale_mult in stage 2 (e.g. 0.5 for M1-scale)",
    )
    p.add_argument(
        "--stage2-lr-mult",
        type=float,
        default=1.0,
        help="multiplier on generator LR in stage 2 preserving min_lr floor and optimizer state (0.5 for M1-lr)",
    )
    p.add_argument(
        "--stage2-keep-augment",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="whether to preserve BF/all-mode augmentation in stage 2 (default True; use --no-stage2-keep-augment to disable)",
    )
    p.add_argument(
        "--snapshot-epochs",
        type=str,
        default="",
        help="comma-separated zero-based epochs for lightweight model-only snapshots (e.g. '11,15,25,29,34,49,79')",
    )
    p.add_argument(
        "--save-state-epochs",
        type=str,
        default="",
        help="comma-separated zero-based epochs to save full resumable checkpoint-state-epoch-NNN.pth (e.g. '29,49')",
    )
    p.add_argument(
        "--stop-after-epoch",
        type=int,
        default=-1,
        help="safely save full state and exit cleanly after finishing this zero-based epoch (e.g. 29)",
    )
    p.add_argument(
        "--resume-from",
        type=Path,
        default=None,
        help="resume/fork full training state from an explicit state checkpoint into a new --output dir",
    )
    p.add_argument("--val-metric", choices=("val_l1", "gen_score"), default="val_l1")
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    return p


if __name__ == "__main__":
    args = parser().parse_args()
    world, rank = int(os.environ.get("WORLD_SIZE", 1)), int(os.environ.get("RANK", 0))
    device = torch.device(args.device)
    if device.type == "cuda":
        device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
        torch.cuda.set_device(device)
        if not torch.cuda.is_bf16_supported():
            raise ValueError("v7 CUDA training uses bfloat16")
    if world > 1:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    try:
        fit(args, rank, world, device)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
