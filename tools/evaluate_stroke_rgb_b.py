"""Evaluate RGB experiment B on the reviewed fixed pairs without starting training."""

import argparse
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from util.runb_data import REVIEWED_ROOT, fixed_counts, validation_files
from stroke_extraction import BASELINE_TEACHER_SHA256, V3_TEACHER_SHA256, RGB_PARENT_SHA256, weight_files
from tools.dual_view_protocol import hash_files, load_dual_model, sha256_file


def validate_reference(val_files, fixed_pairs, eval_coef, s_baseline):
    coef = json.loads(Path(eval_coef).read_text())
    base = json.loads(Path(s_baseline).read_text())
    if (coef.get("purpose"), base.get("purpose")) != ("evaluation", "s_baseline"):
        raise ValueError("Use the historical evaluation coefficients and S denominator")
    identity = {"fixed_pair_sha256": sha256_file(fixed_pairs),
                "val_manifest_sha256": hash_files(val_files)}
    if any(v.get(k) != h for v in (coef, base) for k, h in identity.items()):
        raise ValueError("Fixed validation files differ from the evaluation reference")
    if base.get("eval_coef_sha256") != sha256_file(eval_coef):
        raise ValueError("The S denominator belongs to another evaluation calibration")
    return base


def run(args):
    from torch.utils.data import DataLoader
    from torch.utils.tensorboard import SummaryWriter

    from data.dual_dataset import DualDataset
    from util.checkpoint import build_checkpoint_model, checkpoint_args, read_rgb_checkpoint
    from util.dual_training import evaluate_dual, historical_score
    from util.masking_generator import MaskingGenerator

    args.val_json = args.val_json or validation_files(args.data_path)
    args.fixed_pairs = args.fixed_pairs or args.data_path / "val_pairs_fixed_clean.json"
    args.target_cache = args.target_cache or args.data_path / "dual_targets_complete"
    expected = fixed_counts(args.fixed_pairs)
    base = validate_reference(args.val_json, args.fixed_pairs, args.eval_coef, args.s_baseline)
    teacher_hash = hash_files(weight_files(args.teacher))
    if teacher_hash not in (BASELINE_TEACHER_SHA256, V3_TEACHER_SHA256):
        raise ValueError("Unrecognized CalliPhase teacher identity")
    data = DualDataset(args.data_path, args.val_json, args.target_cache,
                       MaskingGenerator((56, 28), 784, max_num_patches=392),
                       is_train=False, fixed_pair_path=args.fixed_pairs, stroke_references=True)
    if data.native_geometry != "pad_square" or len(data) != sum(expected):
        raise ValueError("Incomplete fixed validation or incorrect target geometry")

    checkpoint_hash = sha256_file(args.checkpoint)
    if checkpoint_hash == RGB_PARENT_SHA256:
        model, saved = load_dual_model(str(args.checkpoint), args.device, seed=0, allow_new=True)
        epoch, stage = 0, "rgb_parent_seed0_before_training"
    else:
        saved = read_rgb_checkpoint(args.checkpoint)
        model = build_checkpoint_model(saved).to(args.device)
        if not model.dual_view:
            raise ValueError("Expected the original RGB parent or a Run B dual-view checkpoint")
        cfg = checkpoint_args(saved)
        if cfg.get("dual_pixel_mask"):
            raise ValueError("This entry evaluates the RGB patch-mask protocol")
        for key, default in (("style_weight", 14.73), ("edge_warmup_epochs", 10),
                             ("loss_warmup_duration", 8), ("edge_weight_final", 0.2)):
            setattr(model, key, cfg.get(key, default))
        warmup = "dual_warmup" in saved
        epoch = 0 if warmup else int(saved["epoch"])
        stage = "shared_warmup_before_training" if warmup else "dual_rgb_checkpoint"
    del saved
    model.enable_stroke_regions(args.teacher, args.data_path)
    evaluation = SimpleNamespace(dual_eval_calibration_json=args.eval_coef, jieti_pool=224,
                                 jieti_k_max=4, jieti_soft_fg="linear", jieti_pred_mass_ratio=.1,
                                 vis_every_epoch=True, output_dir=args.output, log_dir=args.output / "logs")
    args.output.mkdir(parents=True, exist_ok=False)
    with SummaryWriter(str(evaluation.log_dir)) as writer:
        stats = evaluate_dual(DataLoader(data, batch_size=args.batch_size, shuffle=False),
                              model, args.device, epoch, evaluation, writer)
        if (stats["n_bf"], stats["n_jt"]) != expected:
            raise ValueError("BF/JT counts differ from the selected fixed split")
        stats["S"] = historical_score(stats, base)
        if not math.isfinite(stats["S"]):
            raise FloatingPointError("Nonfinite historical S")
        for name, value in stats.items():
            if value is not None:
                writer.add_scalar("validation/" + name, value, epoch)
    result = {"stage": stage, "checkpoint_sha256": checkpoint_hash, "teacher_sha256": teacher_hash,
              "fixed_pair_sha256": sha256_file(args.fixed_pairs), "epoch_step": epoch, "metrics": stats}
    text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    (args.output / "metrics.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-path", type=Path, default=REVIEWED_ROOT)
    parser.add_argument("--val-json", type=Path, nargs="+")
    parser.add_argument("--fixed-pairs", type=Path)
    parser.add_argument("--target-cache", type=Path)
    parser.add_argument("--teacher", type=Path, default=Path("stroke_extraction/weights_v3_ep30"))
    parser.add_argument("--eval-coef", type=Path, required=True)
    parser.add_argument("--s-baseline", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
