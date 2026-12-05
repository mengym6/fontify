"""Training adapters for the opt-in dual-view run B path."""

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from util import misc


def historical_score(stats, baseline):
    """Original three-term Run B checkpoint selection index."""
    keys = ("L1_JT", "L1_BF", "jieti_J")
    if baseline is None or not all(key in stats for key in keys):
        return None
    return sum(stats[key] / baseline[denom] for key, denom in zip(keys, ("L1_JT", "L1_BF", "J")))


def complete_accumulation_steps(micro_batches, accumulation):
    """Keep each run B update a full effective batch without changing sampling."""
    if accumulation < 1 or micro_batches < accumulation:
        raise ValueError('an epoch must contain a complete accumulation window')
    return micro_batches - micro_batches % accumulation


def training_preview(model, patch_prediction, mask, extra=None):
    """Display the original-mask pen forward without another model call."""
    if getattr(model, "dual_view", False):
        return extra["pen_prediction"], extra["pen_mask"]
    return model.unpatchify(patch_prediction), mask


def validation_frame(image, target, prediction, pixel_mask):
    """Use the legacy x/masked-target/prediction/GT panel order."""
    frame = torch.cat(
        (image, target * (1 - pixel_mask), prediction, target), dim=2,
    ).permute(1, 2, 0).float().cpu().numpy()
    return np.clip(
        (frame * np.array([0.229, 0.224, 0.225])
         + np.array([0.485, 0.456, 0.406])) * 255, 0, 255,
    ).astype(np.uint8)


def unpack_batch(batch, device):
    """Move supervision separately from the four image/mask inputs."""
    if isinstance(batch, dict):
        inputs = [batch[key] for key in ("image", "target", "mask", "valid")]
        labels = {
            key: batch[key].to(device, non_blocking=True)
            for key in (
                "has_jt", "instance_occupancy", "instance_valid",
                "instance_classes", "voro", "valid_parts",
            )
        }
        if "stroke_reference" in batch:
            labels["stroke_reference"] = batch["stroke_reference"]
            labels["has_bf"] = batch["has_bf"].to(device, non_blocking=True)
        return (*inputs, {"dual_targets": labels})
    inputs = list(batch[:4])
    labels = {}
    if len(batch) > 4:
        labels = {
            "voro": batch[4].to(device, non_blocking=True),
            "valid_parts": batch[5].to(device, non_blocking=True),
            "is_jt": batch[6].to(device, non_blocking=True),
        }
    return (*inputs, labels)


def save_probe_snapshot(model, args, epoch):
    """Save model-only ep2/25 snapshots without touching RNG or optimizers."""
    if epoch not in (2, 25) or not misc.is_main_process():
        return
    raw = model.module if hasattr(model, "module") else model
    destination = Path(args.output_dir) / f"checkpoint-probe-{epoch}.pth"
    misc.save_on_master({"model": raw.state_dict(), "args": args,
                         "epoch": epoch, "probe_only": True}, destination)


@torch.no_grad()
def evaluate_dual(data_loader, model, device, epoch, args, log_writer=None):
    """Evaluate every fixed-val item once using the shared evaluation J.

    Call the unwrapped model: rank shards may have different lengths. There
    are no DDP forward collectives here; sum/count reductions happen once.
    J is evaluated per image to preserve the standalone evaluator's contract.
    """
    from util.dual_loss import LowerJietiLoss

    raw = model.module if hasattr(model, "module") else model
    raw.eval()
    f1_only = getattr(raw, "f1_only_epochs", 0) > 0 and raw.is_f1_only_epoch(epoch)
    coefficients = json.loads(
        Path(args.dual_eval_calibration_json).read_text(encoding="utf-8")
    )["coef"]
    jmod = LowerJietiLoss(
        pool=args.jieti_pool, k_max=args.jieti_k_max,
        soft_fg=args.jieti_soft_fg,
        pred_mass_ratio=args.jieti_pred_mass_ratio,
        w_centroid=coefficients["centroid"],
        w_logsigma=coefficients["logsigma"],
        w_shape=coefficients["shape"],
    ).to(device)
    sums = torch.zeros(8, dtype=torch.float64, device=device)
    region_teacher = getattr(raw, "stroke_regions", None)
    if region_teacher is not None:
        from util.pen_loss import full_glyph_loss
        from util.stroke_rgb_validation import (
            Metrics, collect_quality, preview_png, validation_views, write_previews,
        )
        rgb_metrics = Metrics(device)
        # A headless v7 checkpoint can use the historical offline metrics.
        # The additional region-J diagnostic exists only for dual-view models.
        region_j = (torch.zeros((), dtype=torch.float64, device=device)
                    if not getattr(raw, "runb_v7", False) else None)
        previews = {}
    frames = []
    image_count = 0
    region_cards = bool(getattr(args, "stroke_region_weights", None))
    image_limit = 40 if region_cards else getattr(args, "val_tb_image_limit", 0)
    image_tag = (f"epoch:{epoch:03d}/validation" if region_cards
                 else f"epoch:{epoch} val x; im_masked; y; tgt")
    images_per_batch = max(1, getattr(args, "val_tb_images_per_batch", 1))
    image_frequency = max(1, getattr(args, "val_tb_image_freq", 1))
    write_tb = (log_writer is not None and misc.is_main_process()
                and (region_cards or (epoch + 1) % image_frequency == 0))
    for batch in data_loader:
        image = batch["image"].to(device)
        target = batch["target"].to(device)
        mask = batch["mask"].to(device).flatten(1)
        # Evaluation uses fp32, matching eval_s_baseline.py.
        pred = (raw.predict_full(image, target, f1_only=True) if f1_only
                else raw.predict_full(image, target))
        pixel_mask = raw.unpatchify(
            mask[..., None].float().repeat(1, 1, raw.patch_size ** 2 * 3)
        )
        valid = batch["valid"].to(device)
        area = pixel_mask * valid
        l1 = ((pred - target).abs() * area).sum((1, 2, 3))
        l1 = l1 / (area.sum((1, 2, 3)) + 1e-2)
        has_jt = batch["has_jt"].to(device).bool()
        if region_teacher is not None:
            domains = region_teacher(pred, target, batch)
            has_bf = batch["has_bf"].to(device)
            parts = batch["instance_valid"].to(device) & has_jt[:, None]
            full = full_glyph_loss(
                raw, pred, target, valid, domains.bf, has_bf, epoch,
                bf_extra_domain=getattr(domains, "bf_extra", None),
                bf_missing_domain=getattr(domains, "bf_missing", None),
            )
            if region_j is not None:
                _, details, _ = raw.dual_jieti_loss(
                    pred, target, None, parts & domains.matched, has_jt,
                    region_masks=(domains.gen_parts, domains.gt_parts),
                )
                region_j += details["per_sample"].sum()
            for key, term in (("R_global", full.pixel), ("R_BF", full.bf_local),
                              ("R_BF_extra", full.bf_extra), ("R_BF_missing", full.bf_missing),
                              ("R_global_extra", full.global_extra), ("R_global_missing", full.global_missing),
                              ("R_BF_extra_boost", full.bf_extra_boost),
                              ("R_BF_missing_boost", full.bf_missing_boost),
                              ("E_global", full.edge), ("S_global", full.style), ("L_full", full.total)):
                rgb_metrics.add(key, term * len(l1), len(l1))
            collect_quality(rgb_metrics, pred, target, valid, domains,
                            None if getattr(region_teacher, "bf_only", False) else parts)
            views = validation_views(raw, batch, image, target, valid, epoch, rgb_metrics)
            if log_writer is not None or getattr(args, "vis_every_epoch", False) or getattr(args, "log_dir", None):
                for i, sample_index in enumerate(batch["fixed_index"].tolist()):
                    if sample_index in range(0, 80, 2):
                        previews[sample_index] = preview_png(
                            i, image, target, pred, pixel_mask, bool(has_bf[i]), views, domains,
                            f1_only=f1_only,
                        )
        sums[0] += l1.sum()
        sums[1] += len(l1)
        sums[2] += l1[has_jt].sum()
        sums[3] += has_jt.sum()
        sums[4] += l1[~has_jt].sum()
        sums[5] += (~has_jt).sum()
        for index in range(len(l1)):
            if has_jt[index]:
                value, _, _ = jmod(
                    pred[index:index + 1], target[index:index + 1],
                    batch["voro"][index:index + 1].to(device),
                    batch["valid_parts"][index:index + 1].to(device),
                    has_jt[index:index + 1],
                )
                sums[6] += value.double()
                sums[7] += 1
        if region_teacher is not None:
            continue
        save_grid = (misc.is_main_process()
                     and getattr(args, "vis_every_epoch", False))
        # The regional card takes consecutive samples from rank 0's fixed shard.
        show_count = len(l1) if region_cards else min(images_per_batch, len(l1))
        if image_limit > 0:
            show_count = min(show_count, max(0, image_limit - image_count))
        grid_count = min(max(0, 4 - len(frames)), len(l1)) if save_grid else 0
        for index in range(max(show_count if write_tb else 0, grid_count)):
            frame = validation_frame(
                image[index], target[index], pred[index], pixel_mask[index],
            )
            if write_tb and index < show_count:
                log_writer.add_image(
                    image_tag, frame, image_count, dataformats="HWC",
                )
                image_count += 1
            if index < grid_count:
                frames.append(frame)
    if misc.is_dist_avail_and_initialized():
        torch.distributed.all_reduce(sums)
        if region_teacher is not None and region_j is not None:
            torch.distributed.all_reduce(region_j)
    if not torch.isfinite(sums).all():
        raise FloatingPointError('nonfinite dual-view validation values')
    if any(sums[index] <= 0 for index in (1, 3, 5, 7)):
        raise ValueError("dual-view fixed validation must contain JT and BF")
    result = {
        "loss": (sums[0] / sums[1]).item(),
        "L1_JT": (sums[2] / sums[3]).item(),
        "L1_BF": (sums[4] / sums[5]).item(),
        "jieti_J": (sums[6] / sums[7]).item(),
        "n_jt": sums[3].item(), "n_bf": sums[5].item(),
    }
    if region_teacher is not None:
        if region_j is not None:
            result["stroke_region_J"] = (region_j / sums[3]).item()
        result.update(rgb_metrics.result())
        write_previews(previews, log_writer, args, epoch)
    if not all(np.isfinite(value) for value in result.values() if value is not None):
        raise FloatingPointError('nonfinite dual-view validation result')
    if frames:
        vis_dir = Path(args.output_dir) / "vis"
        vis_dir.mkdir(parents=True, exist_ok=True)
        grid = np.concatenate(frames, axis=0)
        Image.fromarray(grid).save(vis_dir / f"epoch_{epoch:03d}.png")
    return result
