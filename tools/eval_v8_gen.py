"""Route-E offline generalization evaluation suite for v8-gen (strictly non-leaking 116 pairs)."""

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.dual_dataset import DualDataset
from stroke_extraction import V3_TEACHER_SHA256, weight_files
from stroke_extraction.regions import FrozenStrokeRegions
from tools.dual_view_protocol import cache_hash, hash_files
from util.checkpoint import checkpoint_args, read_rgb_checkpoint
from util.masking_generator import MaskingGenerator
from util.runb_data import DATA_PROFILES, NO_LEAK_ROOT, fixed_counts, validation_files
from util.stroke_rgb_validation import rgb01
from util.v7_loss import teacher_row
from util.v8_gen_metrics import (
    OfflineVGGPerceptual,
    per_glyph_gen_metrics,
    summarize_gen_metrics,
)

ARCH = "vit_base_patch16_input896x448_win_dec64_8glb_sl1"


def _gray(rgb):
    return (0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]).cpu().numpy()


def _tile(rgb, size=192):
    arr = (rgb.permute(1, 2, 0).cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
    return Image.fromarray(arr).resize((size, size), Image.Resampling.BICUBIC)


def _load_model(path, device):
    import models_train

    ckpt = read_rgb_checkpoint(path)
    dec = checkpoint_args(ckpt).get("decoder_type", "linear")
    model = getattr(models_train, ARCH)(dual_view=False, decoder_type=dec)
    model.load_state_dict(ckpt["model"], strict=True)
    model.fp32_decoder_pred = True
    return model.to(device).eval()


def _maybe_lpips(device, enabled):
    if not enabled:
        return None
    try:
        import lpips
    except ModuleNotFoundError:
        return None
    return lpips.LPIPS(net="vgg").to(device).eval()


def _select_panel_indices(dataset, per_author=2):
    """Select deterministic unseen glyphs (1 BF + 1 JT per author where available -> 18 glyphs)."""
    by_author_bf = {}
    by_author_jt = {}
    for idx, pair in enumerate(dataset.pairs):
        fixed = dataset._fixed_pairs[pair["target_path"]]
        author = fixed["calligrapher"]
        if fixed["has_bf"]:
            by_author_bf.setdefault(author, []).append(idx)
        else:
            by_author_jt.setdefault(author, []).append(idx)
    chosen = []
    for author in sorted(set(by_author_bf) | set(by_author_jt)):
        bf_list = by_author_bf.get(author, [])
        jt_list = by_author_jt.get(author, [])
        picked = []
        if bf_list:
            picked.append(bf_list[0])
        if jt_list and len(picked) < per_author:
            picked.append(jt_list[0])
        for extra in bf_list[1:] + jt_list[1:]:
            if len(picked) >= per_author:
                break
            picked.append(extra)
        chosen.extend(picked)
    return chosen


@torch.no_grad()
def _probe_prompt_sensitivity(model, dataset, indices, device):
    """Measure In-Context Prompt Sensitivity (ICS) by swapping top-row RefGT across authors.

    Higher ICS means predictions genuinely respond to the top-row style prompt instead of
    collapsing to a fixed `(source_ttf, author_ID)` lookup table.
    """
    by_author = {}
    for idx in range(len(dataset)):
        pair = dataset.pairs[idx]
        fixed = dataset._fixed_pairs[pair["target_path"]]
        by_author.setdefault(fixed["calligrapher"], []).append(idx)
    authors = sorted(by_author)

    l1_deltas, iou_deltas = [], []
    for idx in indices:
        sample = dataset[idx]
        cur_author = dataset._fixed_pairs[dataset.pairs[idx]["target_path"]]["calligrapher"]
        other_author = authors[(authors.index(cur_author) + 1) % len(authors)]
        other_sample = dataset[by_author[other_author][0]]

        im_orig = sample["image"].unsqueeze(0).to(device)
        gt_orig = sample["target"].unsqueeze(0).to(device)
        im_swap = im_orig.clone()
        gt_swap = gt_orig.clone()
        im_swap[:, :, :448] = other_sample["image"][:, :448].unsqueeze(0).to(device)
        gt_swap[:, :, :448] = other_sample["target"][:, :448].unsqueeze(0).to(device)

        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            p1 = rgb01(model.predict_full(im_orig, gt_orig)[:, :, 448:])
            p2 = rgb01(model.predict_full(im_swap, gt_swap)[:, :, 448:])
        g1 = (0.299 * p1[:, 0] + 0.587 * p1[:, 1] + 0.114 * p1[:, 2])[0].cpu().numpy()
        g2 = (0.299 * p2[:, 0] + 0.587 * p2[:, 1] + 0.114 * p2[:, 2])[0].cpu().numpy()
        l1_deltas.append(float(np.abs(g1 - g2).mean()))
        m1, m2 = g1 < 0.5, g2 < 0.5
        iou_deltas.append(1.0 - float((m1 & m2).sum() / max((m1 | m2).sum(), 1)))
    return {
        "n_probes": len(indices),
        "ics_mean_l1_change": float(np.mean(l1_deltas)) if l1_deltas else 0.0,
        "ics_mean_mask_diff": float(np.mean(iou_deltas)) if iou_deltas else 0.0,
    }


@torch.no_grad()
def evaluate_checkpoint(
    model,
    dataset,
    loader,
    teacher,
    vgg_perc,
    lpips_model,
    device,
    *,
    train_chars,
    panel_indices,
    probe_ics=False,
):
    rows = []
    tiles = {}
    panel_set = set(panel_indices)
    for batch in loader:
        image, target = batch["image"].to(device), batch["target"].to(device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            pred = model.predict_full(image, target)
        pred_l, gt_l = pred[:, :, 448:], target[:, :, 448:]
        vgg_dists = vgg_perc.per_sample_distance(pred_l, gt_l) if vgg_perc is not None else [None] * len(pred)
        rgb, gt = rgb01(pred_l), rgb01(gt_l)
        pg, gg = _gray(rgb), _gray(gt)
        p_img, g_img = (v.permute(0, 2, 3, 1).cpu().numpy() for v in (rgb, gt))
        lp_vals = (
            lpips_model(rgb * 2 - 1, gt * 2 - 1).reshape(-1).tolist()
            if lpips_model is not None
            else [None] * len(rgb)
        )
        for i, path in enumerate(batch["target_path"]):
            folder = Path(path).parts[3]
            author = folder[:-2] if folder.endswith(("BF", "JT")) else folder
            idx = int(batch["fixed_index"][i])
            fixed = dataset._fixed_pairs[dataset.pairs[idx]["target_path"]]
            ch = fixed.get("character") or Path(fixed["image_path"]).stem
            row = {
                "index": idx,
                "author": author,
                "character": ch,
                "target_path": path,
                "reference_target_path": batch["reference_target_path"][i],
                "has_bf": bool(batch["has_bf"][i]),
                "LPIPS_VGG": lp_vals[i],
            }
            row.update(
                per_glyph_gen_metrics(
                    pg[i], gg[i], p_img[i], g_img[i], vgg_dist=vgg_dists[i]
                )
            )
            if row["has_bf"] and teacher is not None:
                domains = teacher(pred[i : i + 1], target[i : i + 1], teacher_row(batch, i))
                matched, total = domains.bf_counts[0].tolist()
                row["bf_matched_count"] = int(matched)
                row["bf_total_refs"] = int(total)
                row["bf_match_rate"] = float(matched / total) if total else None
            rows.append(row)
            if idx in panel_set:
                ref_rgb = rgb01(target[i : i + 1, :, :448])[0]
                src_rgb = rgb01(image[i : i + 1, :, 448:])[0]
                tiles[idx] = (_tile(ref_rgb), _tile(src_rgb), _tile(rgb[i]), _tile(gt[i]), author)

    summary = summarize_gen_metrics(rows, train_chars=train_chars)
    if probe_ics:
        summary["prompt_sensitivity"] = _probe_prompt_sensitivity(model, dataset, panel_indices, device)
    return rows, summary, tiles


def _save_panel(path, panel_indices, models_tiles):
    names = list(models_tiles)
    first = models_tiles[names[0]]
    width, step, left, top = 192, 196, 120, 24
    cols = ["RefGT", "Source", *names, "GT"]
    canvas = Image.new("RGB", (left + len(cols) * step, top + len(panel_indices) * step), "white")
    draw = ImageDraw.Draw(canvas)
    for col, title in enumerate(cols):
        draw.text((left + step * col, 4), title, fill="black")
    for r_idx, idx in enumerate(panel_indices):
        y = top + r_idx * step
        ref_t, src_t, _, gt_t, author = first[idx]
        draw.text((4, y + width // 2), f"{author} #{idx}", fill="black")
        row_tiles = [ref_t, src_t, *(models_tiles[n][idx][2] for n in names), gt_t]
        for col, tile in enumerate(row_tiles):
            canvas.paste(tile, (left + step * col, y))
    canvas.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=NO_LEAK_ROOT)
    parser.add_argument("--ckpt", metavar="NAME=PATH", action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, default=Path("stroke_extraction/weights_v3_ep30"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--bs", type=int, default=8)
    parser.add_argument("--panel", action="store_true", help="save 18-glyph strictly-unseen panel")
    parser.add_argument("--with-lpips", action="store_true")
    parser.add_argument("--skip-teacher", action="store_true")
    parser.add_argument("--probe-prompt-sensitivity", action="store_true")
    args = parser.parse_args()

    ckpts = {}
    for spec in args.ckpt:
        name, _, path = spec.partition("=")
        if not name or not path or Path(name).name != name or name in ckpts:
            parser.error("--ckpt requires unique NAME=PATH")
        ckpts[name] = path

    profile = DATA_PROFILES["no_leak_116"]
    fixed = args.data / "val_pairs_fixed_clean.json"
    files = validation_files(args.data)
    cache = args.data / "dual_targets_complete"
    if (
        fixed_counts(fixed) != profile["fixed_counts"]
        or hash_files(files) != profile["val_sha256"]
        or cache_hash(cache) != profile["cache_sha256"]
    ):
        parser.error("Route-E evaluator strictly requires the verified no_leak_116 dataset")

    train_rows = json.loads((args.data / "train_json_dual_complete/train_dual.json").read_text(encoding="utf-8"))
    train_chars = {r["character"] for r in train_rows}

    device = torch.device(args.device)
    dataset = DualDataset(
        args.data,
        files,
        cache,
        MaskingGenerator((56, 28), 784, max_num_patches=392),
        is_train=False,
        fixed_pair_path=fixed,
        stroke_references=True,
    )
    loader = DataLoader(dataset, batch_size=args.bs, shuffle=False)
    panel_indices = _select_panel_indices(dataset, per_author=2)

    teacher = None
    if not args.skip_teacher:
        if hash_files(weight_files(args.teacher)) != V3_TEACHER_SHA256:
            parser.error("Expected frozen StrokeExtraction v3 ep30 teacher weights")
        teacher = FrozenStrokeRegions(args.teacher, args.data, bf_only=True)

    vgg_perc = OfflineVGGPerceptual().to(device)
    lpips_model = _maybe_lpips(device, args.with_lpips)

    args.out.mkdir(parents=True, exist_ok=True)
    summaries, panels, csv_rows = {}, {}, []
    for name, path in ckpts.items():
        model = _load_model(path, device)
        rows, summary, tiles = evaluate_checkpoint(
            model,
            dataset,
            loader,
            teacher,
            vgg_perc,
            lpips_model,
            device,
            train_chars=train_chars,
            panel_indices=panel_indices,
            probe_ics=args.probe_prompt_sensitivity,
        )
        summaries[name] = summary
        if args.panel:
            panels[name] = tiles
        (args.out / f"{name}_per_sample.json").write_text(
            json.dumps({"val": rows}, ensure_ascii=False, allow_nan=False), encoding="utf-8"
        )
        csv_rows.append({"checkpoint": name, "group": "macro9", "G_score": summary["G_score"], **summary["macro9"]})
        csv_rows.append({"checkpoint": name, "group": "all116", "G_score": summary["G_score"], **summary["overall"]})
        for s_name, s_vals in summary["strata"].items():
            csv_rows.append({"checkpoint": name, "group": s_name, "G_score": None, **s_vals})
        for author, a_vals in summary["by_author"].items():
            csv_rows.append({"checkpoint": name, "group": f"author:{author}", "G_score": None, **a_vals})

    (args.out / "v8_gen_eval_summary.json").write_text(
        json.dumps(summaries, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )
    fieldnames = []
    for r in csv_rows:
        for k in r:
            if k not in fieldnames:
                fieldnames.append(k)
    with (args.out / "v8_gen_eval_summary.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_rows)
    if panels:
        _save_panel(args.out / "v8_gen_unseen_panel_18.png", panel_indices, panels)


if __name__ == "__main__":
    main()
