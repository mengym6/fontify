#!/usr/bin/env python3
"""Objective Stage-0 gradient-norm probe for Option A unbiased [0, 1] loss-weight HPO.

Measures raw unweighted loss values and decoder-head (or prediction-space) gradient norms of all 8
Run B v8 losses at a reference from-scratch checkpoint (with symmetric bf_extra_k=1, bf_missing_k=1),
then exports frozen scale factors s_i = median(g_rgb) / median(g_i) so alpha_i in [0, 1] corresponds
to 0%..100% of the primary RGB loss gradient pull.
"""

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from util.checkpoint import read_rgb_checkpoint
from util.pen_loss import pixel_domain
from util.v7_gan import PatchDiscriminator, attach_discriminator, discriminator_hinge
from util.v7_loss import per_sample_losses

LOSS_NAMES = ("rgb", "style", "edge", "bf", "skeleton", "content", "tolerance", "adv")
SCALED_KEYS = ("style", "edge", "bf", "skeleton", "content", "tolerance", "adv")


def _head_param(model: torch.nn.Module) -> torch.nn.Parameter:
    if hasattr(model, "progressive_decoder") and hasattr(model.progressive_decoder, "head"):
        for mod in reversed(list(model.progressive_decoder.head.modules())):
            if isinstance(mod, torch.nn.Conv2d):
                return mod.weight
    if hasattr(model, "decoder_pred"):
        for mod in reversed(list(model.decoder_pred.modules())):
            if isinstance(mod, (torch.nn.Conv2d, torch.nn.Linear)):
                return mod.weight
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise RuntimeError("generator has no trainable parameters")
    return params[-1]


def _raw_term_means(
    model: torch.nn.Module,
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    valid: torch.Tensor,
    batch: dict[str, Any],
) -> dict[str, torch.Tensor | None]:
    """Compute unweighted mean of each active loss term on a microbatch."""
    parts = per_sample_losses(model, pred, target, mask, valid, batch, adv_active=True)
    rgb_ps, style_ps, edge_ps, bf_ps, bf_eligible, _, skel_ps, content_ps, tol_ps, adv_ps = parts[:10]
    modes = batch["mode"]
    non_bf = [i for i, m in enumerate(modes) if m in ("JT", "FULL")]
    bf_idx = [i for i, ok in enumerate(bf_eligible) if ok]

    def _mean_idx(vec: torch.Tensor, idxs: list[int]) -> torch.Tensor | None:
        return vec[idxs].mean() if idxs else None

    return {
        "rgb": rgb_ps.mean(),
        "style": style_ps.mean(),
        "edge": edge_ps.mean(),
        "bf": _mean_idx(bf_ps, bf_idx),
        "skeleton": _mean_idx(skel_ps, non_bf),
        "content": _mean_idx(content_ps, non_bf),
        "tolerance": _mean_idx(tol_ps, non_bf),
        "adv": _mean_idx(adv_ps, non_bf),
    }


def probe_gradient_scales(
    model: torch.nn.Module,
    loader: Any,
    device: torch.device,
    *,
    disc: PatchDiscriminator | None = None,
    disc_warmup_steps: int = 0,
    disc_lr: float = 2e-4,
    max_batches: int = 16,
    eps: float = 1e-8,
) -> dict[str, Any]:
    """Measure per-loss raw scalar values, decoder-head gradient norms, cosines & s_i factors."""
    model.eval()
    for p in model.parameters():
        p.requires_grad_(True)
    head_w = _head_param(model)

    # Probe all 8 terms unweighted, with symmetric Local BF (extra_k=1, missing_k=1).
    model.bf_weight_final = 1.0
    model.bf_extra_defect_weight = 1.0
    model.bf_missing_defect_weight = 1.0
    model.skeleton_weight = 1.0
    model.content_weight = 1.0
    model.tolerance_weight = 1.0
    model.adv_weight = 1.0

    if disc is None:
        disc = PatchDiscriminator().to(device)
    attach_discriminator(model, disc)

    batches = []
    for step, batch in enumerate(loader):
        if step >= max_batches:
            break
        batches.append(batch)
    if not batches:
        raise ValueError("probe loader yielded zero batches")

    # Optional short D warmup when checkpoint only stored generator weights (no discriminator state).
    if disc_warmup_steps > 0:
        disc.train()
        opt_d = torch.optim.Adam(disc.parameters(), lr=disc_lr, betas=(0.5, 0.999))
        w_steps = 0
        for batch in batches:
            if w_steps >= disc_warmup_steps:
                break
            rows = [i for i, m in enumerate(batch["mode"]) if m != "BF"]
            if not rows:
                continue
            im = batch["image"].to(device)
            gt = batch["target"].to(device)
            mask = batch["mask"].to(device).flatten(1).bool()
            with torch.no_grad():
                pred = model.forward_decoder(model.forward_encoder(im, gt, mask))
            lower = gt.shape[2] // 2
            sup = pixel_domain(mask, gt, model.patch_size)[rows, :, lower:]
            real = gt[rows, :, lower:]
            fake = torch.where(sup.expand_as(real), pred[rows, :, lower:], real)
            opt_d.zero_grad(set_to_none=True)
            d_loss, _, _ = discriminator_hinge(disc, im[rows, :, lower:], real, fake)
            d_loss.backward()
            opt_d.step()
            w_steps += 1

    raw_vals: dict[str, list[float]] = {k: [] for k in LOSS_NAMES}
    head_norms: dict[str, list[float]] = {k: [] for k in LOSS_NAMES}
    pred_norms: dict[str, list[float]] = {k: [] for k in LOSS_NAMES}
    cos_rgb: dict[str, list[float]] = {k: [] for k in LOSS_NAMES}

    for batch in batches:
        im = batch["image"].to(device)
        gt = batch["target"].to(device)
        mask = batch["mask"].to(device).flatten(1).bool()
        valid = batch["valid"].to(device)
        batch_dev = {**batch, "_image": im}

        pred = model.forward_decoder(model.forward_encoder(im, gt, mask))
        pred.retain_grad()
        terms = _raw_term_means(model, pred, gt, mask, valid, batch_dev)
        active_names = [k for k in LOSS_NAMES if terms[k] is not None and terms[k].requires_grad]

        grads_head: dict[str, torch.Tensor] = {}
        for idx, name in enumerate(active_names):
            t = terms[name]
            assert t is not None
            val = float(t.detach().item())
            if not math.isfinite(val):
                continue
            raw_vals[name].append(val)
            retain = idx < len(active_names) - 1
            gh, gp = torch.autograd.grad(
                t, (head_w, pred), retain_graph=retain, allow_unused=True
            )
            if gh is not None:
                gh_f = gh.detach().float().flatten()
                hn = float(gh_f.norm().item())
                if math.isfinite(hn):
                    head_norms[name].append(hn)
                    grads_head[name] = gh_f
            if gp is not None:
                pn = float(gp.detach().float().norm().item())
                if math.isfinite(pn):
                    pred_norms[name].append(pn)

        if "rgb" in grads_head:
            g_rgb = grads_head["rgb"]
            n_rgb = float(g_rgb.norm().item())
            if n_rgb > eps:
                for name, gv in grads_head.items():
                    nv = float(gv.norm().item())
                    if nv > eps:
                        cos_rgb[name].append(float(torch.dot(gv, g_rgb).item() / (nv * n_rgb)))

    summary: dict[str, dict[str, float | int | None]] = {}
    for name in LOSS_NAMES:
        hn = head_norms[name]
        pn = pred_norms[name]
        rv = raw_vals[name]
        cs = cos_rgb[name]
        summary[name] = {
            "n_batches": len(hn),
            "raw_loss_median": float(np.median(rv)) if rv else None,
            "head_grad_median": float(np.median(hn)) if hn else None,
            "head_grad_mean": float(np.mean(hn)) if hn else None,
            "pred_grad_median": float(np.median(pn)) if pn else None,
            "cos_with_rgb_mean": float(np.mean(cs)) if cs else None,
        }

    rgb_g = summary["rgb"]["head_grad_median"]
    if rgb_g is None or rgb_g <= eps:
        raise RuntimeError(f"invalid RGB reference gradient norm: {rgb_g}")

    scale_factors: dict[str, float] = {}
    for name in SCALED_KEYS:
        gi = summary[name]["head_grad_median"]
        if gi is None or gi <= eps:
            raise RuntimeError(f"missing/zero head gradient norm for loss '{name}' (batches={len(batches)})")
        scale_factors[name] = float(f"{rgb_g / gi:.6g}")

    return {
        "schema_version": 1,
        "basis": "decoder_head_grad_median",
        "bf_reference": {"bf_extra_k": 1.0, "bf_missing_k": 1.0},
        "n_batches": len(batches),
        "rgb_head_grad_median": float(rgb_g),
        "scale_factors": scale_factors,
        "terms": summary,
    }


def main() -> None:
    import train_runb_v7 as train
    from data.v7_sampler import ModeSampler, epoch_draw_count

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=Path, required=True, help="checkpoint-epoch-XXX.pth or checkpoint-last.pth")
    ap.add_argument("--disc-checkpoint", type=Path, default=None, help="optional checkpoint-last.pth containing discriminator")
    ap.add_argument("--data-path", type=Path, default=Path("fontdata_runb_reviewed"))
    ap.add_argument("--parent", type=Path, default=Path("models/vit_base_font/checkpoint-14.pth"))
    ap.add_argument("--teacher", type=Path, default=Path("stroke_extraction/weights_v3_ep30"))
    ap.add_argument("--mode-cycle", default="full40")
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--batches", type=int, default=16, help="number of microbatches to probe (default 16 -> 32 samples)")
    ap.add_argument("--disc-warmup-steps", type=int, default=8, help="fallback D warmup steps if no saved D state")
    ap.add_argument("--disc-lr", type=float, default=2e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    ap.add_argument("--output", type=Path, required=True)
    cli = ap.parse_args()

    device = torch.device(cli.device)
    torch.manual_seed(cli.seed)

    ck = read_rgb_checkpoint(cli.checkpoint)
    decoder_type = ck.get("args", {}).get("decoder_type", ck.get("signature", {}).get("decoder_type", "progressive"))
    t_argv = [
        "--data-path", str(cli.data_path),
        "--parent", str(cli.parent),
        "--teacher", str(cli.teacher),
        "--decoder", str(decoder_type),
        "--mode-cycle", str(cli.mode_cycle),
        "--batch-size", str(cli.batch_size),
        "--workers", "0",
        "--device", cli.device,
    ]
    if ck.get("signature", {}).get("pixel_masking"):
        t_argv.append("--pixel-masking")
    t_args = train.parser().parse_args(t_argv)
    files = train.check_inputs(t_args)
    train_ds, _ = train.datasets(t_args, *files[:3])
    model = train.generator(t_args, state=ck["model"]).to(device)

    disc = PatchDiscriminator().to(device)
    disc_loaded = False
    for src in (ck, read_rgb_checkpoint(cli.disc_checkpoint) if cli.disc_checkpoint else None):
        if src and "discriminator" in src:
            disc.load_state_dict(src["discriminator"])
            disc_loaded = True
            break
    if not disc_loaded:
        sibling = cli.checkpoint.parent / "checkpoint-last.pth"
        if sibling.is_file() and sibling != cli.checkpoint:
            sib_ck = read_rgb_checkpoint(sibling)
            if "discriminator" in sib_ck:
                disc.load_state_dict(sib_ck["discriminator"])
                disc_loaded = True

    sampler = ModeSampler(
        train_ds.pairs,
        train_ds.weights,
        cli.seed,
        mode_cycle=train.mode_cycle(t_args),
        microbatch_size=cli.batch_size,
        update_size=64,
        author_balance_power=0.0,
        sampler_mode="v2",
    )
    sampler.begin(0, epoch_draw_count(0, len(train_ds), 64))
    loader = DataLoader(train_ds, sampler=sampler.shard(0, 1), batch_size=cli.batch_size, num_workers=0)

    report = probe_gradient_scales(
        model,
        loader,
        device,
        disc=disc,
        disc_warmup_steps=0 if disc_loaded else cli.disc_warmup_steps,
        disc_lr=cli.disc_lr,
        max_batches=cli.batches,
    )
    report["checkpoint"] = str(cli.checkpoint)
    report["checkpoint_epoch"] = ck.get("epoch")
    report["discriminator_loaded_from_checkpoint"] = disc_loaded

    cli.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = cli.output.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(cli.output)
    print(json.dumps(report["scale_factors"], indent=2))


if __name__ == "__main__":
    main()
