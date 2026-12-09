"""Evaluate FULL predictions on the 229 reviewed pairs at native 448px resolution."""

import argparse
import csv
import json
import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from skimage.metrics import structural_similarity
from skimage.morphology import skeletonize
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.dual_dataset import DualDataset
from stroke_extraction import V3_TEACHER_SHA256, weight_files
from stroke_extraction.regions import FrozenStrokeRegions
from tools.dual_view_protocol import cache_hash, hash_files
from train_runb_v7 import ARCH, CACHE_SHA, VAL_SHA
from util.checkpoint import checkpoint_args, read_rgb_checkpoint
from util.masking_generator import MaskingGenerator
from util.runb_data import fixed_counts, validation_files
from util.stroke_rgb_validation import rgb01
from util.v7_loss import teacher_row

IDX = [22, 7, 12, 6, 0, 4, 1, 62, 63, 64, 165, 168]
WIDTH_BINS = ((0, 8), (8, 14), (14, 20), (20, 30), (30, 999))
SCALARS = (
    "iou@0.5", "iou_bbox_aligned", "iou_dil6", "tolR@2", "tolR@4", "tolR@8",
    "tolP@2", "tolP@4", "bF@2", "perim_ratio", "prec", "rec", "inkR",
    "mid_gray", "sk_missing4", "MAE", "PSNR", "SSIM",
)


def _iou(pred, gt):
    return float((pred & gt).sum() / max((pred | gt).sum(), 1))


def _bbox(mask):
    ys, xs = np.nonzero(mask)
    if ys.size:
        return slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1)
    return None


def _aligned_iou(pred, gt):
    bp, bg = _bbox(pred), _bbox(gt)
    if bp is None or bg is None:
        return 0.0
    image = Image.fromarray(pred[bp].astype(np.uint8) * 255)
    height, width = gt[bg].shape
    aligned = np.zeros_like(gt)
    aligned[bg] = np.asarray(image.resize((width, height), Image.Resampling.NEAREST)) > 127
    return _iou(aligned, gt)


def _dist(mask):
    return ndi.distance_transform_edt(~mask) if mask.any() else np.full(mask.shape, 999.0)


def geometry_metrics(pred_gray, gt_gray):
    """Per-glyph geometry, retaining skeleton hit counts for pooled width-bin recall."""
    pred, gt = pred_gray < 0.5, gt_gray < 0.5
    intersection = (pred & gt).sum()
    dp, dg = _dist(pred), _dist(gt)
    bp, bg = pred & ~ndi.binary_erosion(pred), gt & ~ndi.binary_erosion(gt)
    bp_hit = float((_dist(bg)[bp] <= 2).mean()) if bp.any() else 0.0
    bg_hit = float((_dist(bp)[bg] <= 2).mean()) if bg.any() else 0.0
    sk = skeletonize(gt)
    widths = 2 * ndi.distance_transform_edt(gt)[sk]
    sk_dist = dp[sk]
    row = {
        "iou@0.5": _iou(pred, gt),
        "iou_bbox_aligned": _aligned_iou(pred, gt),
        "iou_dil6": _iou(ndi.binary_dilation(pred, iterations=6),
                         ndi.binary_dilation(gt, iterations=6)),
        "prec": float(intersection / max(pred.sum(), 1)),
        "rec": float(intersection / max(gt.sum(), 1)),
        "inkR": float(pred.sum() / max(gt.sum(), 1)),
        "bF@2": 2 * bp_hit * bg_hit / max(bp_hit + bg_hit, 1e-8),
        "perim_ratio": float(bp.sum() / max(bg.sum(), 1)),
        "mid_gray": float(((pred_gray >= 0.15) & (pred_gray <= 0.85)).mean()),
        "sk_missing4": float((sk_dist > 4).mean()) if sk_dist.size else 0.0,
    }
    for radius in (2, 4, 8):
        row[f"tolR@{radius}"] = float((dp[gt] <= radius).mean()) if gt.any() else 0.0
    for radius in (2, 4):
        row[f"tolP@{radius}"] = float((dg[pred] <= radius).mean()) if pred.any() else 0.0
    for lo, hi in WIDTH_BINS:
        selected = (widths >= lo) & (widths < hi)
        count = int(selected.sum())
        hits = int(((sk_dist <= 2) & selected).sum())
        row[f"skN_{lo}_{hi}"] = count
        row[f"skHit_{lo}_{hi}"] = hits
        row[f"skRecall_w{lo}-{hi}"] = hits / max(count, 1)
    return row


def image_metrics(pred_rgb, gt_rgb):
    """RGB [0,1] before quantization; the project's PSNR ceiling is 120 dB."""
    error = pred_rgb - gt_rgb
    return {
        "MAE": float(np.abs(error).mean()),
        "PSNR": -10 * math.log10(max(float(np.square(error).mean()), 1e-12)),
        "SSIM": float(structural_similarity(gt_rgb, pred_rgb, channel_axis=-1,
                                            win_size=7, data_range=1.0)),
    }


def _cohort(rows):
    stats = {k: float(np.mean([row[k] for row in rows])) for k in SCALARS}
    stats["n"] = len(rows)
    stats["LPIPS_VGG"] = (float(np.mean([r["LPIPS_VGG"] for r in rows]))
                          if rows[0].get("LPIPS_VGG") is not None else None)
    for lo, hi in WIDTH_BINS:
        count = sum(r[f"skN_{lo}_{hi}"] for r in rows)
        hits = sum(r[f"skHit_{lo}_{hi}"] for r in rows)
        stats[f"skRecall_w{lo}-{hi}"] = hits / max(count, 1)
    bf = [r for r in rows if r["has_bf"]]
    total = sum(r["bf_total_refs"] for r in bf)
    matched = sum(r["bf_matched_count"] for r in bf)
    missing = sum(r["bf_missing_stage_count"] for r in bf)
    stats.update(n_bf=len(bf), bf_total_refs=total, bf_matched_count=matched,
                 bf_missing_stage_count=missing, bf_match_rate=matched / total if total else None,
                 bf_missing_stage_rate=missing / total if total else None)
    for key in ("bf_extra_area_ratio", "bf_missing_area_ratio"):
        stats[key] = float(np.mean([r[key] for r in bf])) if bf else None
    return stats


def summarize(rows):
    groups = {}
    for row in rows:
        groups.setdefault(row["author"], []).append(row)
    by_author = {author: _cohort(group) for author, group in sorted(groups.items())}
    overall = _cohort(rows)
    overall["macro9_iou"] = float(np.mean([group["iou@0.5"] for group in by_author.values()]))
    return {"overall": overall, "by_author": by_author}


def _stroke_metrics(teacher, pred, target, labels):
    """Stage rates use BF refs. Area fractions use the complete lower 448x448 canvas."""
    capture = []
    domains = teacher(pred, target, labels, capture=capture)
    matched, total = domains.bf_counts[0].tolist()
    refs = capture[0][1]["by_ref"]
    missing = sum(item["status"] == "missing" for item in refs if item["level"] == "BF")
    return {
        "bf_matched_count": matched, "bf_total_refs": total, "bf_missing_stage_count": missing,
        "bf_match_rate": matched / total if total else None,
        "bf_missing_stage_rate": missing / total if total else None,
        "bf_extra_area_ratio": domains.bf_extra.float().mean().item(),
        "bf_missing_area_ratio": domains.bf_missing.float().mean().item(),
    }


def _lpips(device):
    try:
        import lpips
    except ModuleNotFoundError as exc:
        if exc.name != "lpips":
            raise
        raise SystemExit("LPIPS-VGG requires lpips. Install with 'python -m pip install lpips' "
                         "or pass --skip-lpips.") from exc
    return lpips.LPIPS(net="vgg").to(device).eval()


def _model(path, device):
    import models_train

    checkpoint = read_rgb_checkpoint(path)
    decoder = checkpoint_args(checkpoint).get("decoder_type", "linear")
    model = getattr(models_train, ARCH)(dual_view=False, decoder_type=decoder)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.fp32_decoder_pred = True
    return model.to(device).eval()


def _gray(rgb):
    return (0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]).cpu().numpy()


def _tile(rgb):
    array = (rgb.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    return Image.fromarray(array).resize((192, 192), Image.Resampling.BICUBIC)


@torch.no_grad()
def _evaluate(model, loader, teacher, lpips_model, device, spotlight):
    rows, tiles = [], {}
    for batch in loader:
        image, target = batch["image"].to(device), batch["target"].to(device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            pred = model.predict_full(image, target)
        rgb, gt = rgb01(pred[:, :, 448:]), rgb01(target[:, :, 448:])
        pg, gg = _gray(rgb), _gray(gt)
        p_img, g_img = (v.permute(0, 2, 3, 1).cpu().numpy() for v in (rgb, gt))
        distances = (lpips_model(rgb * 2 - 1, gt * 2 - 1).reshape(-1).tolist()
                     if lpips_model is not None else [None] * len(rgb))
        for i, path in enumerate(batch["target_path"]):
            folder = Path(path).parts[3]
            author = folder[:-2] if folder.endswith(("BF", "JT")) else folder
            idx = int(batch["fixed_index"][i])
            row = dict(index=idx, author=author, target_path=path,
                       reference_target_path=batch["reference_target_path"][i],
                       has_bf=bool(batch["has_bf"][i]), LPIPS_VGG=distances[i])
            row.update(geometry_metrics(pg[i], gg[i]), **image_metrics(p_img[i], g_img[i]))
            if row["has_bf"]:
                row.update(_stroke_metrics(teacher, pred[i:i + 1], target[i:i + 1],
                                           teacher_row(batch, i)))
            rows.append(row)
            if spotlight and idx in IDX:
                source = rgb01(image[i:i + 1, :, 448:])[0]
                tiles[idx] = (_tile(source), _tile(rgb[i]), _tile(gt[i]), author)
    summary = summarize(rows)
    if (len(rows), summary["overall"]["n_bf"], len(summary["by_author"])) != (229, 133, 9):
        raise ValueError("Expected 229 fixed pairs, 133 BF pairs and nine authors")
    return rows, summary, tiles


def _spotlight(path, models):
    names = list(models)
    first = models[names[0]]
    width, step, left, top = 192, 196, 112, 24
    canvas = Image.new("RGB", (left + (len(names) + 2) * step, top + len(IDX) * step), "white")
    draw = ImageDraw.Draw(canvas)
    for col, name in enumerate(["Source", *names, "GT"]):
        draw.text((left + step * col, 4), name, fill="black")
    for row, idx in enumerate(IDX):
        y = top + row * step
        source, _, gt, author = first[idx]
        draw.text((4, y + width // 2), f"{author} #{idx}", fill="black")
        for col, tile in enumerate([source, *(models[n][idx][1] for n in names), gt]):
            canvas.paste(tile, (left + step * col, y))
    canvas.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("fontdata_runb_reviewed"))
    parser.add_argument("--ckpt", metavar="NAME=PATH", action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, default=Path("stroke_extraction/weights_v3_ep30"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--bs", type=int, default=8)
    parser.add_argument("--spotlight", action="store_true")
    parser.add_argument("--skip-lpips", action="store_true")
    args = parser.parse_args()
    checkpoints = {}
    for spec in args.ckpt:
        name, _, path = spec.partition("=")
        if not name or not path or Path(name).name != name or name in checkpoints:
            parser.error("--ckpt requires a unique NAME=PATH with no directory in NAME")
        checkpoints[name] = path
    if args.bs < 1:
        parser.error("--bs must be positive")
    device = torch.device(args.device)
    perceptual = None if args.skip_lpips else _lpips(device)
    fixed = args.data / "val_pairs_fixed_clean.json"
    files = validation_files(args.data)
    cache = args.data / "dual_targets_complete"
    if fixed_counts(fixed) != (133, 96) or hash_files(files) != VAL_SHA or cache_hash(cache) != CACHE_SHA:
        parser.error("Expected the reviewed 229-pair validation split and target cache")
    if hash_files(weight_files(args.teacher)) != V3_TEACHER_SHA256:
        parser.error("Expected the frozen StrokeExtraction v3 ep30 weights")
    data = DualDataset(args.data, files, cache, MaskingGenerator((56, 28), 784, max_num_patches=392),
                       is_train=False, fixed_pair_path=fixed, stroke_references=True)
    loader = DataLoader(data, batch_size=args.bs, shuffle=False)
    teacher = FrozenStrokeRegions(args.teacher, args.data, bf_only=True)
    summaries, panels, csv_rows = {}, {}, []
    args.out.mkdir(parents=True, exist_ok=True)
    for name, path in checkpoints.items():
        rows, summary, tiles = _evaluate(_model(path, device), loader, teacher,
                                         perceptual, device, args.spotlight)
        summaries[name] = summary
        if args.spotlight:
            panels[name] = tiles
        csv_rows.append({"checkpoint": name, "group": "all229", **summary["overall"]})
        for author, values in summary["by_author"].items():
            csv_rows.append({"checkpoint": name, "group": author, **values})
        (args.out / f"{name}_per_sample.json").write_text(
            json.dumps({"val": rows}, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    (args.out / "ablation_eval_summary.json").write_text(
        json.dumps(summaries, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    with (args.out / "ablation_eval_summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)
    if panels:
        _spotlight(args.out / "ablation_spotlight_12.png", panels)


if __name__ == "__main__":
    main()
