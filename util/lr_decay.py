# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# --------------------------------------------------------
# References:
# ELECTRA https://github.com/google-research/electra
# BEiT: https://github.com/microsoft/unilm/tree/master/beit
# --------------------------------------------------------

import hashlib
import json

import torch

FREEZE_MODES = ("none", "f1", "f2", "f3")
_AUX_FROZEN_PREFIXES = ("discriminator.", "vgg_loss.")
_ENCODER_TOKEN_NAMES = frozenset(
    ("cls_token", "pos_embed", "mask_token", "segment_token_x", "segment_token_y")
)


def _block_index(name):
    if not name.startswith("blocks."):
        return None
    parts = name.split(".")
    if len(parts) < 2 or not parts[1].isdigit():
        return None
    return int(parts[1])


def is_encoder_frozen_param(name, freeze_mode):
    """Return True if parameter `name` must be frozen under `freeze_mode`."""
    if freeze_mode == "none":
        return False
    if freeze_mode == "f1":
        b = _block_index(name)
        return name.startswith("patch_embed.") or (b is not None and b < 6)
    if freeze_mode == "f2":
        b = _block_index(name)
        return name.startswith("patch_embed.") or (b is not None and b < 8)
    if freeze_mode == "f3":
        return (
            name.startswith("patch_embed.")
            or name.startswith("blocks.")
            or name.startswith("norm.")
            or name in _ENCODER_TOKEN_NAMES
        )
    raise ValueError(f"unknown freeze_mode: {freeze_mode!r}")


def apply_freeze_mode(model, freeze_mode="none"):
    """Apply encoder freezing BEFORE optimizer/DDP construction and return parameter audit."""
    if freeze_mode not in FREEZE_MODES:
        raise ValueError(f"freeze_mode must be one of {FREEZE_MODES}, got {freeze_mode!r}")
    if freeze_mode in ("f1", "f2"):
        min_blocks = 6 if freeze_mode == "f1" else 8
        if len(getattr(model, "blocks", ())) < min_blocks:
            raise ValueError(
                f"freeze_mode={freeze_mode!r} requires at least {min_blocks} transformer blocks"
            )

    frozen_encoder = []
    for n, p in model.named_parameters():
        if n.startswith(_AUX_FROZEN_PREFIXES):
            continue
        if is_encoder_frozen_param(n, freeze_mode):
            p.requires_grad = False
            frozen_encoder.append(n)

    trainable_names = []
    frozen_names = []
    total_params = 0
    trainable_params = 0
    frozen_params = 0
    for n, p in model.named_parameters():
        cnt = int(p.numel())
        total_params += cnt
        if p.requires_grad:
            trainable_names.append(n)
            trainable_params += cnt
        else:
            frozen_names.append(n)
            frozen_params += cnt

    return dict(
        freeze_mode=freeze_mode,
        total_params=total_params,
        trainable_params=trainable_params,
        frozen_params=frozen_params,
        trainable_param_names=trainable_names,
        frozen_param_names=frozen_names,
        frozen_encoder_param_names=frozen_encoder,
    )


def set_frozen_modules_eval(model, freeze_mode="none"):
    """Switch frozen encoder submodules to eval() so DropPath stays deterministic during training.

    LayerNorm is invariant to eval(); unfrozen blocks and progressive_decoder remain in train().
    """
    if freeze_mode not in FREEZE_MODES:
        raise ValueError(f"freeze_mode must be one of {FREEZE_MODES}, got {freeze_mode!r}")
    if freeze_mode == "none":
        return []
    blocks = getattr(model, "blocks", ())
    if freeze_mode in ("f1", "f2"):
        min_blocks = 6 if freeze_mode == "f1" else 8
        if len(blocks) < min_blocks:
            raise ValueError(
                f"freeze_mode={freeze_mode!r} requires at least {min_blocks} transformer blocks"
            )
    frozen_modules = []
    pe = getattr(model, "patch_embed", None)
    if pe is not None:
        pe.eval()
        frozen_modules.append("patch_embed")
    n_freeze = 6 if freeze_mode == "f1" else (8 if freeze_mode == "f2" else len(blocks))
    for idx in range(n_freeze):
        blocks[idx].eval()
        frozen_modules.append(f"blocks.{idx}")
    if freeze_mode == "f3":
        norm = getattr(model, "norm", None)
        if norm is not None:
            norm.eval()
            frozen_modules.append("norm")
    return frozen_modules


def parameter_sha256(model, param_names):
    """Exact dtype-safe SHA-256 over the named parameter tensors (works for fp32/bf16/fp16)."""
    named = dict(model.named_parameters())
    h = hashlib.sha256()
    for name in sorted(param_names):
        if name not in named:
            raise KeyError(f"Parameter not found for SHA-256 check: {name}")
        t = named[name].detach().cpu().contiguous()
        header = f"{name}|{tuple(t.shape)}|{t.dtype}|".encode("utf-8")
        h.update(header)
        raw_bytes = t.view(torch.uint8).numpy().tobytes() if t.numel() > 0 else b""
        h.update(raw_bytes)
    return h.hexdigest()


def inspect_param_groups(model, optimizer, base_lr):
    """Return human- and JSON-readable summary of optimizer parameter groups and effective LRs."""
    id_to_name = {id(p): n for n, p in model.named_parameters()}
    summary = []
    for idx, g in enumerate(optimizer.param_groups):
        names = [id_to_name.get(id(p), f"<unknown:{id(p)}>") for p in g["params"]]
        n_params = sum(int(p.numel()) for p in g["params"])
        lr_scale = float(g.get("lr_scale", 1.0))
        summary.append(
            dict(
                group_idx=idx,
                lr_scale=lr_scale,
                effective_lr=float(base_lr) * lr_scale,
                weight_decay=float(g.get("weight_decay", 0.0)),
                num_tensors=len(names),
                num_params=n_params,
                param_names=names,
            )
        )
    return summary


def param_groups_lrd(
    model,
    weight_decay=0.05,
    no_weight_decay_list=(),
    layer_decay=0.75,
    late_blocks_lr_mult=1.0,
    late_block_start=8,
):
    """
    Parameter groups for layer-wise lr decay
    Following BEiT: https://github.com/microsoft/unilm/blob/master/beit/optim_factory.py#L58
    """
    late_mult = float(late_blocks_lr_mult)
    if not (late_mult > 0.0):
        raise ValueError(f"late_blocks_lr_mult must be > 0, got {late_blocks_lr_mult}")
    late_start = int(late_block_start)

    param_group_names = {}
    param_groups = {}

    num_layers = len(model.blocks) + 1

    layer_scales = list(layer_decay ** (num_layers - i) for i in range(num_layers + 1))

    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue

        # no decay: all 1D parameters and model specific ones
        if p.ndim == 1 or n in no_weight_decay_list:
            g_decay = "no_decay"
            this_decay = 0.
        else:
            g_decay = "decay"
            this_decay = weight_decay

        layer_id = get_layer_id_for_vit(n, num_layers)
        b_idx = _block_index(n)
        is_late = late_mult != 1.0 and b_idx is not None and b_idx >= late_start
        group_name = (
            "layer_%d_%s_late" % (layer_id, g_decay)
            if is_late
            else "layer_%d_%s" % (layer_id, g_decay)
        )

        if group_name not in param_group_names:
            this_scale = layer_scales[layer_id] * (late_mult if is_late else 1.0)

            param_group_names[group_name] = {
                "lr_scale": this_scale,
                "weight_decay": this_decay,
                "params": [],
            }
            param_groups[group_name] = {
                "lr_scale": this_scale,
                "weight_decay": this_decay,
                "params": [],
            }

        param_group_names[group_name]["params"].append(n)
        param_groups[group_name]["params"].append(p)

    # print("parameter groups: \n%s" % json.dumps(param_group_names, indent=2))

    return list(param_groups.values())


def get_layer_id_for_vit(name, num_layers):
    """
    Assign a parameter with its layer id
    Following BEiT: https://github.com/microsoft/unilm/blob/master/beit/optim_factory.py#L33
    """
    if name in ['cls_token', 'pos_embed', 'mask_token', 'segment_token_x', 'segment_token_y']:
        return 0
    elif name.startswith('patch_embed'):
        return 0
    elif name.startswith('blocks'):
        return int(name.split('.')[1]) + 1
    else:
        return num_layers