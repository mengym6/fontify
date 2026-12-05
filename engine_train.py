import csv
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import torch.nn.functional as F

import util.lr_sched as lr_sched
import util.misc as misc


_GRADIENT_GROUP_PREFIXES = (
    "patch_embed",
    "pos_embed",
    "mask_token",
    "segment_token_x",
    "segment_token_y",
    "norm",
    "decoder_embed",
    "decoder_pred",
    "discriminator",
    "vgg_loss",
)


def _gradient_group_name(name):
    if name.startswith("blocks."):
        parts = name.split(".")
        if len(parts) >= 2 and parts[1].isdigit():
            return f"blocks.{parts[1]}"
    for prefix in _GRADIENT_GROUP_PREFIXES:
        if name == prefix or name.startswith(prefix + "."):
            return prefix
    return "other"


def _collect_gradient_stats(model):
    raw_model = model.module if hasattr(model, "module") else model
    groups = defaultdict(
        lambda: {
            "params": 0,
            "elements": 0,
            "trainable": 0,
            "with_grad": 0,
            "no_grad": 0,
            "frozen": 0,
            "nonfinite": 0,
            "grad_elements": 0,
            "sum_sq": 0.0,
            "max": 0.0,
        }
    )

    for name, param in raw_model.named_parameters():
        group = _gradient_group_name(name)
        stats = groups[group]
        stats["params"] += 1
        stats["elements"] += param.numel()
        if not param.requires_grad:
            stats["frozen"] += 1
            continue
        stats["trainable"] += 1
        grad = param.grad
        if grad is None:
            stats["no_grad"] += 1
            continue
        finite = torch.isfinite(grad)
        if not bool(finite.all()):
            stats["nonfinite"] += 1
        grad = torch.where(finite, grad, torch.zeros_like(grad))
        stats["with_grad"] += 1
        stats["grad_elements"] += grad.numel()
        stats["sum_sq"] += float(grad.square().sum().item())
        stats["max"] = max(stats["max"], float(grad.abs().max().item()))

    rows = []
    computed_norm = 0.0
    for group, stats in groups.items():
        grad_norm = math.sqrt(stats["sum_sq"])
        grad_mean = math.sqrt(stats["sum_sq"] / stats["grad_elements"]) if stats["grad_elements"] else 0.0
        computed_norm += stats["sum_sq"]
        rows.append((group, grad_norm, grad_mean, stats))
    computed_norm = math.sqrt(computed_norm)
    return rows, computed_norm


class GradientMonitor:
    """Export grouped gradient statistics to a CSV in the model output directory."""

    CSV_FIELDS = [
        "epoch",
        "data_iter_step",
        "update_idx",
        "rank",
        "reported_grad_norm",
        "pre_clip_grad_norm",
        "post_clip_grad_norm",
        "grad_clip_ratio",
        "computed_grad_norm",
        "group",
        "params",
        "elements",
        "trainable",
        "with_grad",
        "no_grad",
        "frozen",
        "nonfinite",
        "grad_elements",
        "grad_norm",
        "grad_mean",
        "grad_max",
        "norm_ratio",
    ]

    def __init__(self, output_dir, interval, rank=0):
        self.enabled = bool(output_dir and interval and interval > 0 and rank == 0)
        self.interval = max(1, int(interval))
        self.path = os.path.join(output_dir, "gradient_log.csv") if output_dir else None
        self.file = None
        self.writer = None
        if self.enabled:
            is_new = not os.path.exists(self.path) or os.path.getsize(self.path) == 0
            self.file = open(self.path, "a", encoding="utf-8", newline="")
            self.writer = csv.DictWriter(self.file, fieldnames=self.CSV_FIELDS)
            if is_new:
                self.writer.writeheader()
                self.file.flush()

    def log(
        self,
        epoch,
        data_iter_step,
        update_idx,
        model,
        reported_grad_norm=None,
        pre_clip_grad_norm=None,
        post_clip_grad_norm=None,
    ):
        if not self.enabled or update_idx % self.interval != 0:
            return

        def as_float(value):
            if value is None:
                return float("nan")
            if torch.is_tensor(value):
                return float(value.detach().item())
            return float(value)

        reported_grad_norm = as_float(reported_grad_norm)
        pre_clip_grad_norm = as_float(pre_clip_grad_norm)
        post_clip_grad_norm = as_float(post_clip_grad_norm)
        grad_clip_ratio = (
            post_clip_grad_norm / pre_clip_grad_norm
            if pre_clip_grad_norm > 0
            else 0.0
        )
        rows, computed_norm = _collect_gradient_stats(model)
        print(
            f"[grad] epoch={epoch} step={data_iter_step} update={update_idx} "
            f"pre_clip={pre_clip_grad_norm:.6f} post_clip={post_clip_grad_norm:.6f} "
            f"clip_ratio={grad_clip_ratio:.6f} "
            f"computed={computed_norm:.6f}"
        )
        for group, grad_norm, grad_mean, stats in rows:
            if stats["frozen"] == stats["params"]:
                state = f"frozen params={stats['params']}"
            elif stats["with_grad"] == 0:
                state = f"no-grad trainable={stats['trainable']}"
            else:
                state = (
                    f"norm={grad_norm:.6f} mean={grad_mean:.6f} "
                    f"max={stats['max']:.6f} nonfinite={stats['nonfinite']}"
                )
            print(f"[grad]   {group:16s} {state}")
            self.writer.writerow(
                {
                    "epoch": epoch,
                    "data_iter_step": data_iter_step,
                    "update_idx": update_idx,
                    "rank": 0,
                    "reported_grad_norm": reported_grad_norm,
                    "pre_clip_grad_norm": pre_clip_grad_norm,
                    "post_clip_grad_norm": post_clip_grad_norm,
                    "grad_clip_ratio": grad_clip_ratio,
                    "computed_grad_norm": computed_norm,
                    "group": group,
                    "params": stats["params"],
                    "elements": stats["elements"],
                    "trainable": stats["trainable"],
                    "with_grad": stats["with_grad"],
                    "no_grad": stats["no_grad"],
                    "frozen": stats["frozen"],
                    "nonfinite": stats["nonfinite"],
                    "grad_elements": stats["grad_elements"],
                    "grad_norm": grad_norm,
                    "grad_mean": grad_mean,
                    "grad_max": stats["max"],
                    "norm_ratio": grad_norm / computed_norm if computed_norm > 0 else 0.0,
                }
            )
        self.file.flush()

    def close(self):
        if self.file is not None:
            self.file.close()
            self.file = None


#检索关键词tb调整画图数量
def get_loss_scale_for_deepspeed(model):
    optimizer = model.optimizer
    loss_scale = None
    if hasattr(optimizer, 'loss_scale'):
        loss_scale = optimizer.loss_scale
    elif hasattr(optimizer, 'cur_scale'):
        loss_scale = optimizer.cur_scale
    return loss_scale, optimizer._global_grad_norm
    # return optimizer.loss_scale if hasattr(optimizer, "loss_scale") else optimizer.cur_scale


def _write_dual_diagnostics(args, epoch, step, extra, pre_clip, post_clip):
    """Preserve per-batch matching/slot values and per-update clipping data."""
    if not args.output_dir or not misc.is_main_process():
        return
    row = {"epoch": epoch, "micro_batch": step}
    for key in (
        "L_pen", "L_full", "L_H", "J", "assignments", "slot_existence",
        "slot_occupancy", "matched_count", "has_jt", "head_bce",
        "head_dice", "head_existence", "head_class",
        "sample_key", "query_target_path", "reference_target_path",
        "geometry_seed", "geometry_crop",
        "j_downsample_lost", "j_partition_lost",
    ):
        if key in extra:
            value = extra[key]
            if torch.is_tensor(value):
                value = value.detach().cpu().tolist()
            row[key] = value
    if pre_clip is not None and (step + 1) % args.accum_iter == 0:
        row["pre_clip_grad_norm"] = float(pre_clip)
        row["post_clip_grad_norm"] = float(post_clip)
        row["clip_ratio"] = (
            float(post_clip) / float(pre_clip) if pre_clip > 0 else 1.0
        )
        row["clip_triggered"] = row["clip_ratio"] < 1.0 - 1e-6
    with open(Path(args.output_dir) / "dual_diagnostics.jsonl", "a",
              encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_validation_scalars(writer, stats, epoch, regional):
    """Use the metric names of the active RGB validation protocol."""
    if not regional:
        writer.add_scalars("test_loss", {"loss": stats["loss"]}, epoch)
    elif "stroke_region_pen" in stats and "R_global" not in stats:
        # Older RGB regional runs used these four public TensorBoard tags.
        for tag, key in (("whole_L1", "loss"), ("S", "S"),
                         ("region_pen", "stroke_region_pen"), ("region_J", "stroke_region_J")):
            writer.add_scalar(f"validation/{tag}", stats[key], epoch)
    else:
        for key, value in stats.items():
            if value is not None:
                writer.add_scalar("validation/" + key, value, epoch)
    writer.flush()


def train_one_epoch(model: torch.nn.Module,
                    data_loader: Iterable, optimizer: torch.optim.Optimizer,
                    device: torch.device, epoch: int, loss_scaler,
                    log_writer=None,
                    global_rank=None,
                    args=None,
                    optimizer_d=None,
                    gradient_monitor=None):
    model.train(True)
    metric_logger = misc.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', misc.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    header = 'Epoch: [{}]'.format(epoch)
    print_freq = 20

    accum_iter = args.accum_iter
    micro_batches = len(data_loader)
    if getattr(args, 'dual_view', False):
        from util.dual_training import complete_accumulation_steps
        micro_batches = complete_accumulation_steps(micro_batches, accum_iter)
        skipped = len(data_loader) - micro_batches
        print(f'Run B accumulation: {micro_batches} micro-batches, '
              f'{skipped} tail micro-batches skipped per rank')
    num_updates = 0
    raw_model = model.module if hasattr(model, "module") else model
    f1_only = (getattr(raw_model, "f1_only_epochs", 0) > 0
               and raw_model.is_f1_only_epoch(epoch))
    if f1_only:
        full_mask_count = torch.zeros((), dtype=torch.long, device=device)
        f1_sample_count = 0
    adv_weight, edge_weight = raw_model.get_dynamic_loss_weights(epoch)

    optimizer.zero_grad()


    if log_writer is not None:
        print('log_dir: {}'.format(log_writer.log_dir))

    # wandb_images = []
    for data_iter_step, batch in enumerate(metric_logger.log_every(data_loader, print_freq, header)):
        if data_iter_step >= micro_batches:
            break
        from util.dual_training import unpack_batch
        if f1_only:
            samples, targets, bool_masked_pos, valid = (
                batch[name] for name in ("image", "target", "mask", "valid")
            )
            jieti_kwargs = {}
        else:
            samples, targets, bool_masked_pos, valid, jieti_kwargs = unpack_batch(
                batch, device,
            )
        if bool_masked_pos.ndim == 3:
            bool_masked_pos = bool_masked_pos.flatten(1)
        # we use a per iteration (instead of per epoch) lr scheduler
        if data_iter_step % accum_iter == 0:
            lr_sched.adjust_learning_rate(
                optimizer, data_iter_step / micro_batches + epoch, args,
            )

        samples = samples.to(device, non_blocking=True, dtype=torch.bfloat16)
        targets = targets.to(device, non_blocking=True, dtype=torch.bfloat16)
        bool_masked_pos = bool_masked_pos.to(device, non_blocking=True, dtype=torch.bfloat16)
        valid = valid.to(device, non_blocking=True, dtype=torch.bfloat16)

        if getattr(args, "stroke_region_weights", None):
            raw_model.measure_rgb_gradients = not f1_only and data_iter_step == 0
        with torch.cuda.amp.autocast(dtype=torch.bfloat16):
            (
                loss,
                loss_l1l2,
                loss_vgg,
                loss_edge,
                adv_loss,
                y,
                mask,
                pred,
                jieti_extra,
            ) = model(
                samples, targets, bool_masked_pos=bool_masked_pos,
                valid=valid, epoch=epoch, no_gan=args.no_gan, **jieti_kwargs
            )

        if f1_only:
            upper, lower = mask.chunk(2, dim=1)
            full_mask_count += (lower.all(1) & ~upper.any(1)).sum()
            f1_sample_count += mask.shape[0]

        if jieti_extra is not None and "rgb_grad_F1" in jieti_extra:
            for key in ("rgb_grad_F1", "rgb_grad_F2", "rgb_grad_cosine"):
                value = jieti_extra[key]
                reduced = misc.all_reduce_mean(value.item())
                metric_logger.update(**{key: reduced})
                if log_writer is not None:
                    log_writer.add_scalar("train/" + key, reduced, epoch)

        if not args.no_gan:
            raw_model = model.module if hasattr(model, "module") else model
            requires_grad_original = {}
            for name, param in raw_model.named_parameters():
                requires_grad_original[name] = param.requires_grad
                if 'discriminator' not in name:
                    param.requires_grad = False

            raw_model.discriminator.requires_grad_(True)
            optimizer_d.zero_grad()

            with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                real_imgs = raw_model.resize(targets)
                real_output = raw_model.discriminator(real_imgs)
                real_loss = F.binary_cross_entropy_with_logits(real_output, torch.ones_like(real_output))

                fake_imgs = raw_model.resize(pred.detach())
                fake_output = raw_model.discriminator(fake_imgs)
                fake_loss = F.binary_cross_entropy_with_logits(fake_output, torch.zeros_like(fake_output))

                d_loss = (real_loss + fake_loss) / 2

            d_loss.backward()
            optimizer_d.step()
            # D gradients are for optimizer_d only. Clear them before the
            # generator backward/update so G gradient logs do not include stale
            # discriminator gradients.
            raw_model.discriminator.zero_grad(set_to_none=True)

            raw_model.discriminator.requires_grad_(False)
            for name, param in raw_model.named_parameters():
                param.requires_grad = requires_grad_original[name]

        loss_value = loss.item()

        if not math.isfinite(loss_value):
            print("Loss is {}, stopping training".format(loss_value))
            sys.exit(1)

        pre_clip_grad_norm = None
        post_clip_grad_norm = None
        if loss_scaler is None:
            loss /= accum_iter
            model.backward(loss)
            model.step()

            # if (data_iter_step + 1) % update_freq == 0:
                # model.zero_grad()
                # Deepspeed will call step() & model.zero_grad() automatic
            # grad_norm = None
            loss_scale_value, grad_norm = get_loss_scale_for_deepspeed(model)
        else:
            loss /= accum_iter
            update_grad = (data_iter_step + 1) % accum_iter == 0
            grad_norm = loss_scaler(loss, optimizer, clip_grad=args.clip_grad,
                                    parameters=model.parameters(),
                                    update_grad=update_grad)
            pre_clip_grad_norm = getattr(loss_scaler, "last_unclipped_norm", None)
            post_clip_grad_norm = getattr(loss_scaler, "last_clipped_norm", None)

            if update_grad:
                num_updates += 1
                if gradient_monitor is not None:
                    gradient_monitor.log(
                        epoch,
                        data_iter_step,
                        num_updates,
                        model,
                        grad_norm,
                        pre_clip_grad_norm,
                        post_clip_grad_norm,
                    )
                optimizer.zero_grad()
            loss_scale_value = loss_scaler.state_dict()["scale"]

        torch.cuda.synchronize()
        #print(f"loss:{loss},grad_norm:{grad_norm}")
        metric_logger.update(loss=loss_value)
        lr = optimizer.param_groups[0]["lr"]
        metric_logger.update(lr=lr)

        metric_logger.update(loss_scale=loss_scale_value)
        metric_logger.update(grad_norm=grad_norm)
        if pre_clip_grad_norm is not None:
            metric_logger.update(grad_norm_pre_clip=pre_clip_grad_norm)
            if post_clip_grad_norm is not None:
                metric_logger.update(grad_norm_post_clip=post_clip_grad_norm)
                metric_logger.update(grad_clip_ratio=(
                    post_clip_grad_norm / pre_clip_grad_norm
                    if pre_clip_grad_norm > 0
                    else 0.0
                ))

        loss_value_reduce = misc.all_reduce_mean(loss_value)
        loss_l1l2_reduce = misc.all_reduce_mean(loss_l1l2)
        loss_vgg_reduce = misc.all_reduce_mean(loss_vgg)
        # Match the contributions actually added to the generator loss.
        loss_edge_reduce = misc.all_reduce_mean(loss_edge * edge_weight)
        loss_adv_reduce = misc.all_reduce_mean(adv_loss * adv_weight)
        rgb_detail = {}
        if jieti_extra is not None:
            # 结体项写进 TensorBoard：J 及三分项、屏蔽次数。
            jieti_reduce = {
                k: misc.all_reduce_mean(jieti_extra[k].item())
                for k in ("J", "centroid", "logsigma", "shape", "shield")
            }
            metric_logger.update(jieti_J=jieti_reduce["J"])
            metric_logger.update(jieti_shield=jieti_reduce["shield"])
            if getattr(args, "dual_view", False):
                if "R_global" in jieti_extra:
                    for key in ("R_pen", "E_pen", "S_pen", "R_global", "E_global", "S_global", "R_BF",
                                "R_BF_extra", "R_BF_missing", "R_global_extra", "R_global_missing",
                                "R_BF_extra_boost", "R_BF_missing_boost"):
                        rgb_detail[key] = misc.all_reduce_mean(jieti_extra[key].detach().item())
                    metric_logger.update(**rgb_detail)
                for key in ("L_pen", "L_full", "L_H"):
                    metric_logger.update(**{
                        f"dual_{key}": misc.all_reduce_mean(
                            jieti_extra[key].detach().item(),
                        ),
                    })
                for key in (
                    "sample_key", "query_target_path", "reference_target_path",
                    "geometry_seed", "geometry_crop",
                    "j_downsample_lost", "j_partition_lost",
                ):
                    if key in batch:
                        jieti_extra[key] = batch[key]
                _write_dual_diagnostics(
                    args, epoch, data_iter_step, jieti_extra,
                    pre_clip_grad_norm, post_clip_grad_norm,
                )
        if log_writer is not None and grad_norm is not None:
            with open(os.path.join(args.output_dir, "log_detail.txt"), mode="a", encoding="utf-8") as f:
                f.write(
                    f"[{time.time()}] Epoch: [{epoch}]  [{data_iter_step}/{len(data_loader)}]  lr: {lr}  loss: {loss}   "
                    f"loss_scale_value: {loss_scale_value}  grad_norm: {grad_norm} "
                    f"grad_pre_clip: "
                    f"{pre_clip_grad_norm if pre_clip_grad_norm is not None else float('nan'):.6f} "
                    f"grad_post_clip: "
                    f"{post_clip_grad_norm if post_clip_grad_norm is not None else float('nan'):.6f}\n")
        write_tb = log_writer is not None and (data_iter_step + 1) % accum_iter == 0
        if write_tb:
            """ We use epoch_1000x as the x-axis in tensorboard.
            This calibrates different curves when batch size changes.
            """
            epoch_1000x = int((data_iter_step / len(data_loader) + epoch) * 1000)
            log_writer.add_scalar('train_loss', loss_value_reduce, epoch_1000x)
            log_writer.add_scalar('lr', lr, epoch_1000x)
            if pre_clip_grad_norm is not None:
                log_writer.add_scalar('grad_pre_clip', pre_clip_grad_norm, epoch_1000x)
                log_writer.add_scalar(
                    'grad_post_clip',
                    post_clip_grad_norm if post_clip_grad_norm is not None else grad_norm,
                    epoch_1000x,
                )
                log_writer.add_scalar(
                    'grad_clip_ratio',
                    (
                        post_clip_grad_norm / pre_clip_grad_norm
                        if post_clip_grad_norm is not None and pre_clip_grad_norm > 0
                        else 0.0
                    ),
                    epoch_1000x,
                )
            detail = {
                'loss_l1l2': loss_l1l2_reduce,
                'loss_vgg': loss_vgg_reduce,
                'loss_edge_weighted': loss_edge_reduce,
                'loss_adv_weighted': loss_adv_reduce,
            }
            if jieti_extra is not None:
                raw = model.module if hasattr(model, "module") else model
                _jw = (raw.jieti_loss_weight if getattr(args, "dual_view", False)
                       else raw.jieti_w)
                detail.update({
                    'jieti_J_weighted': jieti_reduce["J"] * _jw,
                    'jieti_centroid': jieti_reduce["centroid"],
                    'jieti_logsigma': jieti_reduce["logsigma"],
                    'jieti_shape': jieti_reduce["shape"],
                    'jieti_shield': jieti_reduce["shield"],
                })
                if getattr(args, "dual_view", False):
                    detail.update({
                        "dual_L_pen": jieti_extra["L_pen"].detach().item(),
                        "dual_L_full_weighted": (
                            raw.dual_lambda_full
                            * jieti_extra["L_full"].detach().item()
                        ),
                        "dual_L_H_weighted": (
                            raw.dual_head_weight
                            * jieti_extra["L_H"].detach().item()
                        ),
                    })
            if rgb_detail:
                for key, value in {**detail, **rgb_detail}.items():
                    log_writer.add_scalar("train/" + key, value, epoch_1000x)
            elif getattr(args, "stroke_region_weights", None):
                for key, value in detail.items():
                    log_writer.add_scalar("train_loss_detail/" + key, value, epoch_1000x)
            else:
                log_writer.add_scalars('train_loss_detail', detail, epoch_1000x)

        if write_tb and not rgb_detail and not getattr(args, "stroke_region_weights", None):
            with torch.no_grad():
                imagenet_mean = np.array([0.485, 0.456, 0.406])
                imagenet_std = np.array([0.229, 0.224, 0.225])
                raw = model.module if hasattr(model, "module") else model
                from util.dual_training import training_preview

                if f1_only:
                    y = pred
                else:
                    y, mask = training_preview(raw, y, mask, jieti_extra)
                y = y[[0]].float()
                y = torch.einsum('nchw->nhwc', y).detach().cpu()
                mask = mask[[0]]
                mask = mask.detach().float().cpu()
                from util.pixel_mask import expand_mask
                mask = expand_mask(mask, targets[[0]].cpu(), raw.patch_size)
                mask = torch.einsum('nchw->nhwc', mask).detach().cpu()
                x = samples[[0]]
                x = x.detach().float().cpu()
                x = torch.einsum('nchw->nhwc', x)
                tgt = targets[[0]]
                tgt = tgt.detach().float().cpu()
                tgt = torch.einsum('nchw->nhwc', tgt)
                im_masked = tgt * (1 - mask)

                frame = torch.cat((x, im_masked, y, tgt), dim=2)
                frame = frame[0]
                # print(frame.shape)
                frame = torch.clip((frame * imagenet_std + imagenet_mean) * 255, 0, 255).to(torch.uint8)
                #frame = frame[:, :, [2, 1, 0]]
                log_writer.add_image('x; im_masked; y; tgt', frame.numpy(), epoch_1000x, dataformats='HWC')

            # if global_rank == 0 and args.log_wandb:
            #     wandb.log({'train_loss': loss_value_reduce, 'lr': lr, 'train_loss_scale': loss_scale_value, 'grad_norm': grad_norm})
            #     if len(tensorboard_images) < 20:
            #         imagenet_mean = np.array([0.485, 0.456, 0.406])
            #         imagenet_std = np.array([0.229, 0.224, 0.225]) 
            #         y = y[[0]]
            #         y = model.module.unpatchify(y)
            #         y = torch.einsum('nchw->nhwc', y).detach().cpu()
            #         mask = mask[[0]]
            #         mask = mask.detach().float().cpu()
            #         mask = mask.unsqueeze(-1).repeat(1, 1, model.module.patch_size**2 *3)  # (N, H*W, p*p*3)
            #         mask = model.module.unpatchify(mask)  # 1 is removing, 0 is keeping
            #         mask = torch.einsum('nchw->nhwc', mask).detach().cpu()
            #         x = samples[[0]]
            #         x = x.detach().float().cpu()
            #         x = torch.einsum('nchw->nhwc', x)
            #         tgt = targets[[0]]
            #         tgt = tgt.detach().float().cpu()
            #         tgt = torch.einsum('nchw->nhwc', tgt)
            #         im_masked = tgt * (1 - mask)
                    
            #         frame = torch.cat((x, im_masked, y, tgt), dim=2)
            #         frame = frame[0]
            #         frame = torch.clip((frame * imagenet_std + imagenet_mean) * 255, 0, 255).int()
            #         wandb_images.append(wandb.Image(frame.numpy(), caption="x; im_masked; y; tgt"))

    # if global_rank == 0 and args.log_wandb and len(wandb_images) > 0:
    #     wandb.log({"Training examples": wandb_images})


    # gather the stats from all processes
    if f1_only and f1_sample_count:
        metric_logger.meters["f1_full_mask_fraction"].update(
            full_mask_count.item() / f1_sample_count, n=f1_sample_count,
        )
    metric_logger.synchronize_between_processes()
    if f1_only and log_writer is not None and f1_sample_count:
        log_writer.add_scalar("train/f1_full_mask_fraction",
                              metric_logger.f1_full_mask_fraction.global_avg, epoch)
    print("Averaged stats:", metric_logger)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}

@torch.no_grad()
def evaluate_pt(data_loader, model, device, epoch=None, global_rank=None, args=None, log_writer=None, dataformats=None):
    metric_logger = misc.MetricLogger(delimiter="  ")
    header = 'Test:'
    # switch to evaluation mode
    model.eval()
    # wandb_images = []
    num_batch = 0
    num_tb_images = 0
    # rank 0 写 TB 比其他 rank 慢一个数量级，间隔写避免拖慢同步导致 NCCL timeout
    tb_save_every = 1
    val_tb_image_limit = getattr(args, "val_tb_image_limit", 0) if args is not None else 0
    val_tb_images_per_batch = max(
        1, getattr(args, "val_tb_images_per_batch", 1) if args is not None else 1
    )
    val_tb_image_freq = max(1, getattr(args, "val_tb_image_freq", 1) if args is not None else 1)
    write_tb_image_this_epoch = True
    if epoch is not None and val_tb_image_freq > 1:
        write_tb_image_this_epoch = (epoch + 1) % val_tb_image_freq == 0
        total_epochs = getattr(args, "epochs", None) if args is not None else None
        if total_epochs is not None:
            write_tb_image_this_epoch = write_tb_image_this_epoch or (epoch + 1 == total_epochs)
    # U4：每 epoch 导出 4 张固定 val 视觉图。val 顺序固定（shuffle=False）+ 固定配对，
    # 所以取前 4 张即固定样本。
    vis_every = bool(getattr(args, "vis_every_epoch", False)) if args is not None else False
    vis_frames = []
    # 排序指标 S 的 val 分项用本地累加器（sum,count），循环后以固定顺序手动 all_reduce，
    # 不走 MetricLogger：避免 defaultdict 惰性建 meter 在各 rank 顺序不一致导致 all_reduce
    # 跨类错配/死锁，也避免 count=0 的 meter 触发 global_avg 的 0/0。
    jieti_val = bool(getattr(args, "jieti_loss", False)) if args is not None else False
    jieti_acc = {"L1_JT": [0.0, 0], "L1_BF": [0.0, 0], "jieti_J": [0.0, 0]}
    for batch in metric_logger.log_every(data_loader, 10, header):

        samples = batch[0]
        targets = batch[1]
        bool_masked_pos = batch[2]
        valid = batch[3]
        jieti_kwargs = {}
        if len(batch) > 4:
            jieti_kwargs = {
                "voro": batch[4].to(device, non_blocking=True),
                "valid_parts": batch[5].to(device, non_blocking=True),
                "is_jt": batch[6].to(device, non_blocking=True),
            }
        samples = samples.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        bool_masked_pos = bool_masked_pos.to(device, non_blocking=True)
        valid = valid.to(device, non_blocking=True)

        # compute output
        with torch.cuda.amp.autocast(dtype=torch.bfloat16):
            (
                loss,
                loss_l1l2,
                loss_vgg,
                _loss_edge,
                _adv_loss,
                y,
                mask,
                pred,
                jieti_extra,
            ) = model(
                samples, targets, bool_masked_pos=bool_masked_pos,
                valid=valid, epoch=epoch, no_gan=args.no_gan, **jieti_kwargs
            )

        metric_logger.update(loss=loss.item())
        metric_logger.update(loss_l1l2=loss_l1l2)
        metric_logger.update(loss_vgg=loss_vgg)
        if jieti_extra is not None:
            # 排序指标 S 的 val 分项累计到本地 [sum, count]（按样本数加权）。
            is_jt_b = jieti_kwargs["is_jt"].to(torch.bool)
            l1ps = jieti_extra["l1_per_sample"].float()
            n_jt = int(is_jt_b.sum())
            n_bf = int((~is_jt_b).sum())
            if n_jt:
                jieti_acc["L1_JT"][0] += float(l1ps[is_jt_b].sum().item())
                jieti_acc["L1_JT"][1] += n_jt
                jieti_acc["jieti_J"][0] += float(jieti_extra["J"].item()) * n_jt
                jieti_acc["jieti_J"][1] += n_jt
            if n_bf:
                jieti_acc["L1_BF"][0] += float(l1ps[~is_jt_b].sum().item())
                jieti_acc["L1_BF"][1] += n_bf
        """
            在tensorboard内展示图片nchw->nhwc
        """
        write_tb_image = (
            log_writer is not None
            and write_tb_image_this_epoch
            and num_batch % tb_save_every == 0
            and (val_tb_image_limit <= 0 or num_tb_images < val_tb_image_limit)
        )
        if write_tb_image:
            imagenet_mean = np.array([0.485, 0.456, 0.406])
            imagenet_std = np.array([0.229, 0.224, 0.225])
            batch_show_count = min(
                val_tb_images_per_batch,
                samples.shape[0],
                val_tb_image_limit - num_tb_images if val_tb_image_limit > 0 else samples.shape[0],
            )
            batch_show_count = max(0, batch_show_count)
            for image_idx in range(batch_show_count):
                y_show = y[[image_idx]]
                y_show = model.module.unpatchify(y_show)
                y_show = torch.einsum('nchw->nhwc', y_show).detach().cpu()
                mask_show = mask[[image_idx]]
                mask_show = mask_show.detach().float().cpu()
                mask_show = mask_show.unsqueeze(-1).repeat(
                    1, 1, model.module.patch_size ** 2 * 3
                )  # (N, H*W, p*p*3)
                mask_show = model.module.unpatchify(mask_show)  # 1 is removing, 0 is keeping
                mask_show = torch.einsum('nchw->nhwc', mask_show).detach().cpu()
                x_show = samples[[image_idx]]
                x_show = x_show.detach().float().cpu()
                x_show = torch.einsum('nchw->nhwc', x_show)
                tgt_show = targets[[image_idx]]
                tgt_show = tgt_show.detach().float().cpu()
                tgt_show = torch.einsum('nchw->nhwc', tgt_show)
                im_masked_show = tgt_show * (1 - mask_show)

                frame = torch.cat((x_show, im_masked_show, y_show, tgt_show), dim=2)
                frame = frame[0]
                frame = torch.clip(
                    (frame * imagenet_std + imagenet_mean) * 255, 0, 255
                ).to(torch.uint8)
                log_writer.add_image(
                    f'epoch:{epoch} val x; im_masked; y; tgt',
                    frame.numpy(),
                    num_batch * val_tb_images_per_batch + image_idx,
                    dataformats='HWC',
                )
                num_tb_images += 1
        if vis_every and misc.is_main_process() and len(vis_frames) < 4:
            raw = model.module if hasattr(model, "module") else model
            imagenet_mean = np.array([0.485, 0.456, 0.406])
            imagenet_std = np.array([0.229, 0.224, 0.225])
            take = min(4 - len(vis_frames), samples.shape[0])
            for image_idx in range(take):
                y_show = torch.einsum(
                    'nchw->nhwc', raw.unpatchify(y[[image_idx]])).detach().float().cpu()
                m_show = mask[[image_idx]].detach().float().cpu().unsqueeze(-1).repeat(
                    1, 1, raw.patch_size ** 2 * 3)
                m_show = torch.einsum('nchw->nhwc', raw.unpatchify(m_show)).detach().cpu()
                x_show = torch.einsum('nchw->nhwc', samples[[image_idx]].detach().float().cpu())
                tgt_show = torch.einsum('nchw->nhwc', targets[[image_idx]].detach().float().cpu())
                frame = torch.cat((x_show, tgt_show * (1 - m_show), y_show, tgt_show), dim=2)[0]
                frame = torch.clip((frame * imagenet_std + imagenet_mean) * 255, 0, 255).to(torch.uint8)
                vis_frames.append(frame.numpy())
        num_batch += 1

        # if global_rank == 0 and args.log_wandb:
        #     imagenet_mean = np.array([0.485, 0.456, 0.406])
        #     imagenet_std = np.array([0.229, 0.224, 0.225])
        #     y = y[[0]]
        #     y = model.module.unpatchify(y)
        #     y = torch.einsum('nchw->nhwc', y).detach().cpu()
        #     mask = mask[[0]]
        #     mask = mask.detach().float().cpu()
        #     mask = mask.unsqueeze(-1).repeat(1, 1, model.module.patch_size**2 *3)  # (N, H*W, p*p*3)
        #     mask = model.module.unpatchify(mask)  # 1 is removing, 0 is keeping
        #     mask = torch.einsum('nchw->nhwc', mask).detach().cpu()
        #     x = samples[[0]]
        #     x = x.detach().float().cpu()
        #     x = torch.einsum('nchw->nhwc', x)
        #     tgt = targets[[0]]
        #     tgt = tgt.detach().float().cpu()
        #     tgt = torch.einsum('nchw->nhwc', tgt)
        #     im_masked = tgt * (1 - mask)

        #     frame = torch.cat((x, im_masked, y, tgt), dim=2)
        #     frame = frame[0]
        #     frame = torch.clip((frame * imagenet_std + imagenet_mean) * 255, 0, 255).int()
        #     wandb_images.append(wandb.Image(frame.numpy(), caption="x; im_masked; y; tgt"))

    metric_logger.synchronize_between_processes()
    print('Val loss {losses.global_avg:.3f}'.format(losses=metric_logger.loss))

    out = {k: meter.global_avg for k, meter in metric_logger.meters.items()}

    if jieti_val:
        # 固定顺序手动跨 rank 规约 [sum,count]，再取加权均值写进 out（→ log.txt 的 test_*）。
        for key in ("L1_JT", "L1_BF", "jieti_J"):
            s, c = jieti_acc[key]
            t = torch.tensor([s, c], dtype=torch.float64, device=device)
            if misc.is_dist_avail_and_initialized():
                torch.distributed.all_reduce(t)
            if t[1].item() > 0:
                out[key] = (t[0] / t[1]).item()

    if vis_every and misc.is_main_process() and vis_frames:
        # 4 张固定样本竖向拼成一张，存 vis/epoch_XXX.png（按 epoch 命名）。
        from PIL import Image as _Image
        grid = np.concatenate(vis_frames, axis=0)
        vis_dir = os.path.join(args.output_dir, "vis")
        os.makedirs(vis_dir, exist_ok=True)
        _Image.fromarray(grid).save(os.path.join(vis_dir, f"epoch_{epoch:03d}.png"))

    # if global_rank == 0 and args.log_wandb:
    #     wandb.log({**{f'test_{k}': v for k, v in out.items()},'epoch': epoch})
    #     if len(wandb_images) > 0:
    #         wandb.log({"Testing examples": wandb_images[::2][:20]})
    return out
