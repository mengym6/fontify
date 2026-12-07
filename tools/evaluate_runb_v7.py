"""Offline fixed-pair Run B quality metrics and historical S for a v7 checkpoint."""
# ruff: noqa: E402 -- support the existing python tools/script.py convention.

import argparse
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from torch.utils.data import DataLoader

from data.dual_dataset import DualDataset
from stroke_extraction import weight_files, V3_TEACHER_SHA256
from tools.dual_view_protocol import cache_hash, hash_files, sha256_file
from tools.evaluate_stroke_rgb_b import validate_reference
from train_runb_v7 import generator, VERSION, VAL_SHA, CACHE_SHA
from util.checkpoint import read_rgb_checkpoint
from util.dual_training import evaluate_dual, historical_score
from util.masking_generator import MaskingGenerator
from util.runb_data import validation_files, fixed_counts


@torch.no_grad()
def evaluate(args):
    root = args.data_path
    files, fixed = validation_files(root), root / "val_pairs_fixed_clean.json"
    if fixed_counts(fixed) != (133, 96) or hash_files(files) != VAL_SHA:
        raise ValueError("v7 evaluation requires the reviewed 229 pairs")
    if cache_hash(root / "dual_targets_complete") != CACHE_SHA:
        raise ValueError("wrong reviewed target cache")
    base = validate_reference(files, fixed, args.eval_coef, args.s_baseline)
    if hash_files(weight_files(args.teacher)) != V3_TEACHER_SHA256:
        raise ValueError("expected the frozen v3 epoch-30 teacher")
    saved = read_rgb_checkpoint(args.checkpoint)
    protocol = saved.get("version")
    archived_protocols = (
        "runb-v7.6-clean-recall-8",
        "runb-v7.5-sharp-balanced-7",
        "runb-v7.4-patch-balanced-6",
        "runb-v7.3-pixel-balanced-5",
        "runb-v7.2-anti-smudge-4",
        "runb-v7-rgb-symmetric-3",
        "runb-v7-rgb-local-batch-2",
    )
    if protocol not in (VERSION, *archived_protocols):
        raise ValueError("expected a v7 checkpoint")
    epoch = int(saved["epoch"])
    args.decoder = (saved.get("args") or {}).get("decoder_type", "linear")
    model = generator(args, saved["model"]).to(args.device).eval()
    if protocol == "runb-v7.5-sharp-balanced-7":
        model.style_weight = 14.73
        model.bf_warmup_epochs = 5
        model.bf_warmup_duration = 5
        model.bf_weight_final = 0.20
        model.bf_extra_defect_weight = 1.5
        model.bf_missing_defect_weight = 1.5
        model.bf_norm_mode = "full"
        model.smooth_l1_beta = 0.01
        model.edge_warmup_epochs = 5
        model.loss_warmup_duration = 5
        model.edge_weight_final = 1.0
        model.mode_weights = {"BF": 0.7, "JT": 0.2, "FULL": 0.1}
    elif protocol == "runb-v7.4-patch-balanced-6":
        model.style_weight = 4.0
        model.bf_warmup_epochs = 5
        model.bf_warmup_duration = 5
        model.bf_weight_final = 0.15
        model.bf_norm_mode = "union"
        model.smooth_l1_beta = 0.05
        model.edge_warmup_epochs = 10
        model.loss_warmup_duration = 8
        model.edge_weight_final = 1.8
        model.mode_weights = {"BF": 0.7, "JT": 0.2, "FULL": 0.1}
    elif protocol == "runb-v7.3-pixel-balanced-5":
        model.style_weight = 12.0
        model.bf_warmup_epochs = 5
        model.bf_warmup_duration = 5
        model.bf_weight_final = 0.40
        model.bf_norm_mode = "union"
        model.smooth_l1_beta = 0.05
        model.edge_warmup_epochs = 10
        model.loss_warmup_duration = 8
        model.edge_weight_final = 8.0
        model.mode_weights = {"BF": 0.5, "JT": 0.1, "FULL": 0.4}
    elif protocol == "runb-v7.2-anti-smudge-4":
        model.style_weight = 14.73
        model.bf_warmup_epochs = 10
        model.bf_warmup_duration = 8
        model.bf_weight_final = 0.5
        model.smooth_l1_beta = 0.01
        model.edge_weight_final = 0.2
    elif protocol in ("runb-v7-rgb-symmetric-3", "runb-v7-rgb-local-batch-2"):
        model.style_weight = 14.73
        model.bf_warmup_epochs = 0
        model.bf_warmup_duration = 0
        model.bf_weight_final = 1.0
        model.smooth_l1_beta = 0.01
        model.edge_weight_final = 0.2
        model.fp32_decoder_pred = False
    if protocol == "runb-v7-rgb-local-batch-2":
        model.f2_extra_ink_weight = 1.5  # Reproduce the objective recorded for these checkpoints.
    del saved
    data = DualDataset(
        root,
        files,
        root / "dual_targets_complete",
        MaskingGenerator((56, 28), 784, max_num_patches=392),
        is_train=False,
        fixed_pair_path=fixed,
        stroke_references=True,
    )
    settings = SimpleNamespace(
        dual_eval_calibration_json=args.eval_coef,
        jieti_pool=224,
        jieti_k_max=4,
        jieti_soft_fg="linear",
        jieti_pred_mass_ratio=0.1,
    )
    stats = evaluate_dual(
        DataLoader(data, batch_size=args.batch_size, shuffle=False),
        model,
        args.device,
        epoch,
        settings,
    )
    if (stats["n_bf"], stats["n_jt"]) != (133, 96):
        raise ValueError("incomplete fixed validation")
    stats["S"] = historical_score(stats, base)
    if not math.isfinite(stats["S"]):
        raise FloatingPointError("nonfinite historical S")
    result = dict(
        epoch=epoch,
        loss_protocol=protocol,
        f2_extra_ink_weight=model.f2_extra_ink_weight,
        checkpoint=sha256_file(args.checkpoint),
        fixed=sha256_file(fixed),
        eval_coef=sha256_file(args.eval_coef),
        baseline=sha256_file(args.s_baseline),
        teacher=V3_TEACHER_SHA256,
        metrics=stats,
    )
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--data-path", type=Path, default=Path("fontdata_runb_reviewed"))
    p.add_argument("--teacher", type=Path, default=Path("stroke_extraction/weights_v3_ep30"))
    p.add_argument("--eval-coef", type=Path, required=True)
    p.add_argument("--s-baseline", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--output", type=Path, required=True)
    evaluate(p.parse_args())
