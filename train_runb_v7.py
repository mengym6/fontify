"""Train Run B v7. The training graph never constructs the dual-view modules."""

import argparse
from collections import Counter
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader

from data.dual_dataset import DualDataset
from data.v7_dataset import BACKGROUND_GRAY_THRESHOLD, BF_MASK_REGIONS, V7TrainDataset
from data.v7_sampler import DEFAULT_MODE_CYCLE, DEFAULT_MODE_RATIOS, ModeSampler, epoch_draw_count
from stroke_extraction import RGB_PARENT_SHA256, V3_TEACHER_SHA256, weight_files
from stroke_extraction.regions import FrozenStrokeRegions
from tools.dual_view_protocol import cache_hash, hash_files, sha256_file
from util.checkpoint import read_rgb_checkpoint
from util.lr_decay import param_groups_lrd
from util.lr_sched import adjust_learning_rate
from util.masking_generator import MaskingGenerator
from util.misc import NativeScalerWithGradNormCount
from util.pen_loss import full_glyph_loss, pixel_domain
from util.runb_data import fixed_counts, validation_files
from util.v7_loss import (
    BF_WARMUP_DURATION,
    BF_WARMUP_EPOCHS,
    BF_WEIGHT_FINAL,
    GLOBAL_RGB_EXTRA_WEIGHT,
    SMUDGE_GRAY_BAND,
    SMUDGE_GT_BG_MIN,
    bf_local_weight,
    configure_v7,
    detached_parts,
    expand_bf_domains,
    local_batch_objective,
    teacher_row,
)
from util.v7_preview import card, png
from util.v7_stroke_card import jt_training_card, validation_card
from util.v7_dashboard import DASHBOARD, PARTS, TRAIN_SLOTS, Dashboard, parts_dict, train_slots

VERSION = "runb-v7.2-anti-smudge-4"
TRAIN_SHA = "1e50d03d4b47023c2671a0acba3329230a0d7319c0d586c6c2fb1810d839c43b"
VAL_SHA = "5a21de10e308f3f204e042203d7b17d65f96954c0523a7815a6ac8177bb4a384"
CACHE_SHA = "8798820cc0043ffc37cf6965af78fb1c12a9eff25f18e596c0fa6f7c65f3ac65"
ARCH = "vit_base_patch16_input896x448_win_dec64_8glb_sl1"


def check_inputs(args):
    root = args.data_path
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
    ) != (TRAIN_SHA, VAL_SHA, (133, 96), CACHE_SHA, V3_TEACHER_SHA256, RGB_PARENT_SHA256):
        raise ValueError(
            "v7 requires the reviewed split, original RGB ep14 and frozen v3 epoch-30 teacher"
        )
    return train_file, val_files, fixed, stamp


def datasets(args, train_file, val_files, fixed):
    root = args.data_path
    mask = MaskingGenerator((56, 28), 784, max_num_patches=392)
    cache = root / "dual_targets_complete"
    train = V7TrainDataset(
        root,
        [train_file],
        cache,
        mask,
        augment_bf=not args.no_bf_augment,
        color_jitter=args.bf_color_jitter,
        mask_background_patches=not args.no_mask_background_patches,
    )
    val = DualDataset(
        root, val_files, cache, mask, is_train=False, fixed_pair_path=fixed, stroke_references=True
    )
    if (
        Counter(r["pool_type"] for r in train.pairs)
        != {"dual": 617, "bf_only": 263, "jt_only": 193}
        or len(val) != 229
    ):
        raise ValueError("wrong v7 training or fixed validation population")
    return train, val


def generator(args, state=None):
    import models_train

    model = getattr(models_train, ARCH)(dual_view=False)
    # The historical head warm-up changed only dual modules. All retained
    # parent tensors, including the RGB decoder, come from the identical ep14.
    if state is None:
        state = read_rgb_checkpoint(args.parent)["model"]
    model.load_state_dict(state, strict=True)
    teacher = FrozenStrokeRegions(args.teacher, args.data_path, capture_matched=True, bf_only=True)
    return configure_v7(model, teacher)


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


def checkpoint(output, raw, opt, scaler, sampler, signature, progress, local, device, rank, world):
    shard = dict(
        partial=local,
        cpu_rng=torch.get_rng_state(),
        cuda_rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    )
    shards = gather(shard, world)
    if rank == 0:
        atomic_save(
            dict(
                version=VERSION,
                model=raw.state_dict(),
                optimizer=opt.state_dict(),
                args={"model": ARCH, "dual_view": False},
                signature=signature,
                epoch=sampler.epoch,
                sampler=sampler.state_dict(),
                scaler=scaler.state_dict(),
                progress=progress,
                shards=shards,
            ),
            output / "checkpoint-last.pth",
        )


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
def validate(raw, loader, device, epoch, world):
    """One full-mask prediction for both the historical L1 and the v7 FULL objective."""
    raw.eval()
    sums = torch.zeros(5, device=device, dtype=torch.float64)
    full_sums = torch.zeros(1 + len(PARTS), device=device, dtype=torch.float64)
    frames = {}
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
        rgb_sums, groups = [], []
        bf_weight = bf_local_weight(raw, epoch)
        for i, index in enumerate(batch["fixed_index"].tolist()):
            sl = slice(i, i + 1)
            shown = index in range(0, 80, 2)
            capture = [] if shown else None
            flags = batch["has_bf"][sl].to(device)
            if bool(batch["has_bf"][i]):
                d = raw.stroke_regions(pred[sl], gt[sl], teacher_row(batch, i), capture=capture)
                union, extra, missing = d.bf, d.bf_extra, d.bf_missing
                union, extra = expand_bf_domains(raw, pred[sl], gt[sl], union, extra)
            else:
                union = torch.zeros_like(area[sl, :1, gt.shape[2] // 2 :], dtype=torch.bool)
                extra = missing = union
            terms = full_glyph_loss(
                raw,
                pred[sl],
                gt[sl],
                valid[sl],
                union,
                flags,
                epoch,
                bf_weight=bf_weight,
                bf_extra_domain=extra,
                bf_missing_domain=missing,
                rgb_sums=rgb_sums,
            )
            groups.append((1, terms))
            if shown:
                frames[index] = validation_card(
                    batch, i, pred, raw.stroke_regions, raw.patch_size, epoch, captured=capture
                )
        batch_loss, parts = local_batch_objective(raw, rgb_sums, groups, epoch)
        full_sums[0] += batch_loss.double() * len(pred)
        full_sums[1:] += detached_parts(parts) * len(pred)
    if world > 1:
        dist.all_reduce(sums)
        dist.all_reduce(full_sums)
    shards = gather(frames, world)
    bf_sum, bf_n, jt_sum, jt_n, calls = sums.tolist()
    if (bf_n, jt_n) != (133, 96):
        raise ValueError(f"fixed validation evaluated BF={bf_n}, JT={jt_n}")
    if not all(map(math.isfinite, (bf_sum, jt_sum))):
        raise FloatingPointError("nonfinite fixed validation loss")
    stats = dict(
        loss=(bf_sum + jt_sum) / (bf_n + jt_n),
        L1_BF=bf_sum / bf_n,
        L1_JT=jt_sum / jt_n,
        n_bf=int(bf_n),
        n_jt=int(jt_n),
        generator_batch_calls=int(calls),
        samples=int(bf_n + jt_n),
    )
    full_means = (full_sums / (bf_n + jt_n)).tolist()
    stats.update(objective=full_means[0], components=parts_dict(full_means[1:]))
    if not math.isclose(math.fsum(full_means[1:]), full_means[0], rel_tol=2e-6, abs_tol=1e-7):
        raise ValueError("validation components do not reproduce the full-glyph objective")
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
    )


def fit(args, rank, world, device):
    if (
        min(args.batch_size, args.epochs) < 1
        or args.save_every_updates < 0
        or 64 % (world * args.batch_size)
    ):
        raise ValueError("global microbatch must divide 64; epochs and batch size must be positive")
    accum = 64 // (world * args.batch_size)
    files = check_inputs(args)
    train, val = datasets(args, *files[:3])
    signature = dict(
        **files[3],
        version=VERSION,
        rgb_reduction="valid_rgb_channels_per_rank_per_forward",
        smooth_l1_beta=0.01,
        f2_extra_ink_weight=GLOBAL_RGB_EXTRA_WEIGHT,
        batch_size=args.batch_size,
        effective_batch=64,
        epochs=args.epochs,
        seed=args.seed,
        world_size=world,
        device=device.type,
        augment_bf=not args.no_bf_augment,
        color_jitter=args.bf_color_jitter,
        mask_background_patches=not args.no_mask_background_patches,
        background_gray_threshold=BACKGROUND_GRAY_THRESHOLD,
        modes=list(DEFAULT_MODE_RATIOS),
        bf_warmup_epochs=BF_WARMUP_EPOCHS,
        bf_warmup_duration=BF_WARMUP_DURATION,
        bf_weight_final=BF_WEIGHT_FINAL,
        bf_smudge_gray_band=list(SMUDGE_GRAY_BAND),
        bf_smudge_gt_bg_min=SMUDGE_GT_BG_MIN,
        fp32_decoder_pred=True,
        input_tokens_lrd_layer0=True,
        lr=args.lr,
        warmup_epochs=args.warmup_epochs,
        min_lr=args.min_lr,
    )
    out = args.output
    if not args.resume and rank == 0:
        out.mkdir(parents=True, exist_ok=False)
        (out / "epochs").mkdir()
        (out / "hparams.json").write_text(
            json.dumps(
                dict(
                    **signature,
                    optimizer="AdamW",
                    bf_mask_regions_per_glyph=BF_MASK_REGIONS,
                    bf_short_glyph_policy="use_all_available",
                    jt_training_preview="bf_only_inside_actual_patch_mask",
                    mode_cycle=list(DEFAULT_MODE_CYCLE),
                    betas=[0.9, 0.999],
                    weight_decay=0.1,
                    layer_decay=0.8,
                    clip_grad=3.0,
                    style_weight=14.73,
                    edge_warmup_epochs=10,
                    loss_warmup_duration=8,
                    edge_weight_final=0.2,
                    bf_extra_ink_weight=1.0,
                    bf_defect_ink_weight=1.5,
                    bf_overlap_policy="independent",
                    data_commit="8ac368d4363c3f8127a5171d0d55d65b1a01246f",
                ),
                indent=2,
            )
            + "\n"
        )
    if world > 1:
        dist.barrier()
    saved = read_rgb_checkpoint(out / "checkpoint-last.pth") if args.resume else None
    if saved and (saved.get("version") != VERSION or saved.get("signature") != signature):
        raise ValueError("not a compatible v7 checkpoint for this run")
    torch.manual_seed(args.seed + rank)
    raw = generator(args, saved["model"] if saved else None).to(device)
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
        param_groups_lrd(raw, 0.1, raw.no_weight_decay(), 0.8), lr=args.lr, betas=(0.9, 0.999)
    )
    optimizer_calls = [0]

    def count_update(*unused):
        optimizer_calls[0] += 1

    opt.register_step_post_hook(count_update)
    scaler = NativeScalerWithGradNormCount()
    sampler = ModeSampler(train.pairs, train.weights, args.seed)
    progress = dict(next_epoch=0, updates=0, samples=0, generator_calls=0, best_val=float("inf"))
    local = empty_partial()
    if saved:
        sampler.load_state_dict(saved["sampler"])
        opt.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["scaler"])
        progress = saved["progress"]
        shard = saved["shards"][rank]
        previous = shard["partial"]
        local.update(previous)
        if "component_sums" not in previous and previous["samples"]:
            local["parts_complete"] = False
        local.pop("train_png", None)
        torch.set_rng_state(shard["cpu_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(shard["cuda_rng"], device)
        del saved, shard
    writer = Dashboard(out / DASHBOARD) if rank == 0 else None
    try:
        for epoch in range(progress["next_epoch"], args.epochs):
            raw.train()
            size = epoch_draw_count(epoch, len(train), 64)
            sampler.begin(epoch, size)
            slots = train_slots(sampler.plan, world, args.train_preview_count) if rank == 0 else {}
            loader = make_loader(train, sampler.shard(rank, world), args, device, args.seed + epoch)
            opt.zero_grad(set_to_none=True)
            for step, batch in enumerate(loader):
                if step % accum == 0:
                    adjust_learning_rate(opt, epoch + sampler.cursor / size, args)
                update = (step + 1) % accum == 0
                sync = model.no_sync() if world > 1 and not update else nullcontext()
                im, gt, mask, valid = samples_to(batch, device)
                with sync:
                    with torch.autocast(
                        device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
                    ):
                        batch["report_loss_parts"] = True
                        loss, pred, regions, part_sums = model(
                            im, gt, mask, valid, epoch=epoch, no_gan=True, v7_batch=batch
                        )
                    value = loss.detach().item()
                    if not math.isfinite(value):
                        raise FloatingPointError("nonfinite v7 training loss")
                    previous_calls = optimizer_calls[0]
                    scaler(
                        loss / accum,
                        opt,
                        clip_grad=3.0,
                        parameters=raw.parameters(),
                        update_grad=update,
                    )
                start = sampler.cursor + (step % accum) * args.batch_size * world
                for i in range(len(im)) if rank == 0 else ():
                    slot = slots.get(start + i * world)
                    if slot is not None:
                        caption = f"Epoch {epoch + 1:02d}   #{slot + 1}/{len(slots)}   |   "
                        if batch["mode"][i] == "JT":
                            blob = jt_training_card(
                                batch, i, pred, raw.stroke_regions, raw.patch_size, caption
                            )
                        else:
                            blob = png(
                                card(batch, i, pred, regions[i], raw.patch_size, caption=caption)
                            )
                        local["train_previews"][slot] = blob
                local["component_sums"] = [
                    a + b for a, b in zip(local["component_sums"], part_sums.tolist())
                ]
                local["loss_sum"] += value * len(im)
                local["samples"] += len(im)
                local["generator_calls"] += 1
                if update:
                    opt.zero_grad(set_to_none=True)
                    sampler.advance(64)
                    local["updates"] += optimizer_calls[0] - previous_calls
                    if (
                        args.save_every_updates
                        and sampler.cursor < size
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
                        )

            epoch_totals = torch.tensor(
                [local[k] for k in ("loss_sum", "samples", "generator_calls")]
                + [int(local["parts_complete"]), *local["component_sums"]],
                dtype=torch.float64,
                device=device,
            )
            if world > 1:
                dist.all_reduce(epoch_totals)
            loss_sum, samples, calls, complete, *component_sums = epoch_totals.tolist()
            if samples != size or sampler.cursor != size:
                raise RuntimeError("draw plan and completed generator forwards disagree")
            train_loss = loss_sum / samples
            val_loader = make_loader(val, range(rank, len(val), world), args, device, args.seed)
            val_stats, frames = validate(raw, val_loader, device, epoch, world)
            progress["next_epoch"] = epoch + 1
            progress["samples"] += int(samples)
            progress["generator_calls"] += int(calls)
            progress["updates"] += local["updates"]
            best = val_stats["loss"] < progress["best_val"]
            progress["best_val"] = min(progress["best_val"], val_stats["loss"])
            if rank == 0:
                train_parts = (
                    parts_dict(x / samples for x in component_sums) if complete == world else None
                )
                if train_parts is not None and not math.isclose(
                    math.fsum(train_parts.values()), train_loss, rel_tol=2e-6, abs_tol=1e-7
                ):
                    raise ValueError("training components do not reproduce actual mixed loss")
                report = dict(
                    epoch=epoch,
                    train_loss=train_loss,
                    train_components=train_parts,
                    train_image_count=len(local["train_previews"]),
                    validation=val_stats,
                    optimizer_updates=local["updates"],
                    train_samples=int(samples),
                    train_generator_batch_calls=int(calls),
                    cumulative=dict(progress),
                    sampling=sampler.statistics(),
                )
                writer.epoch(epoch, report, local["train_previews"], frames)
                (out / "epochs" / f"epoch-{epoch:03d}.json").write_text(
                    json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
                )
                print(
                    f"Epoch {epoch}: train {train_loss:.6f}, val {val_stats['loss']:.6f}, samples {size}",
                    flush=True,
                )
                snapshot = dict(
                    version=VERSION,
                    epoch=epoch,
                    args={"model": ARCH, "dual_view": False},
                    model=raw.state_dict(),
                    signature=signature,
                )
                if best:
                    atomic_save(snapshot, out / "checkpoint-best-val-l1.pth")
                if args.snapshot_every > 0 and (epoch + 1) % args.snapshot_every == 0:
                    atomic_save(snapshot, out / f"checkpoint-epoch-{epoch:03d}.pth")
            local = empty_partial()
            checkpoint(
                out, raw, opt, scaler, sampler, signature, progress, local, device, rank, world
            )
    finally:
        if writer:
            writer.close()


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-path", type=Path, default=Path("fontdata_runb_reviewed"))
    p.add_argument("--parent", type=Path, default=Path("models/vit_base_font/checkpoint-14.pth"))
    p.add_argument("--teacher", type=Path, default=Path("stroke_extraction/weights_v3_ep30"))
    p.add_argument("--output", type=Path, default=Path("models/fontify-stroke-v7"))
    p.add_argument("--resume", action="store_true")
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
        help="real rank-zero samples per epoch (1–128)",
    )
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--epochs", type=int, default=51)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-bf-augment", action="store_true")
    p.add_argument("--bf-color-jitter", action="store_true")
    p.add_argument("--no-mask-background-patches", action="store_true")
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.set_defaults(lr=0.00195699, min_lr=0.0, warmup_epochs=10)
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
