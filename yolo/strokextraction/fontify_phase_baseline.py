"""Score direct transfer of existing CalliPhase BF stage annotations on Run B GEN."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def mask_for(polygons, size):
    width, height = size
    image = Image.new("1", size)
    draw = ImageDraw.Draw(image)
    for polygon in polygons:
        points = [(round(x * (width - 1)), round(y * (height - 1))) for x, y in polygon]
        draw.polygon(points, fill=1)
    return np.asarray(image)


def iou(pred, truth):
    return float(np.count_nonzero(pred & truth) / np.count_nonzero(pred | truth))


def mean_over_pairs(rows, key):
    pairs = defaultdict(list)
    for row in rows:
        value = row[key]
        if value is not None:
            pairs[row["pair_id"]].append(value)
    return float(np.mean([np.mean(values) for values in pairs.values()])) if pairs else None


def summarize(rows):
    data = {
        "pairs": len({r["pair_id"] for r in rows}),
        "gt_identities": len({r["calli_id"] for r in rows}),
        "characters": len({r["character"] for r in rows}),
        "regions": len(rows),
        "regions_with_nonempty_weak_ink": sum(r["copy_ink_iou"] is not None for r in rows),
    }
    for key in ("copy_iou", "copy_masked_iou", "copy_ink_iou"):
        values = np.array([r[key] for r in rows if r[key] is not None])
        data[key] = {
            "macro_by_pair": mean_over_pairs(rows, key),
            "micro_by_region": float(np.mean(values)),
            "iou_at_least_0_5": int(np.count_nonzero(values >= 0.5)),
            "iou_at_least_0_75": int(np.count_nonzero(values >= 0.75)),
            "support": len(values),
        }
    return data


def read_image(root, pair, field):
    path = root / pair[field]
    if hashlib.sha256(path.read_bytes()).hexdigest() != pair[f"{field}_sha256"]:
        raise ValueError(f"Image content differs from annotated source: {path}")
    with Image.open(path) as image:
        return image.convert("L")


def evaluate(manifest):
    payload = manifest.read_bytes()
    document = json.loads(payload)
    root = manifest.parent
    rows = []
    seen_ids = set()
    empty_reference = 0
    for pair in document["pairs"]:
        eligible = [region for region in pair["regions"]
                    if region["group"] == "BF" and region["matchable"] is True
                    and region["annotation_status"] == "matched"
                    and region["gt_polygons"] and region["gen_polygons"]]
        if not eligible:
            continue
        read_image(root, pair, "image_a")
        gen = read_image(root, pair, "image_b")
        foreground = np.asarray(gen) < 128
        for region in eligible:
            region_id = region["gt_id"]
            key = (pair["id"], region_id)
            if key in seen_ids:
                raise ValueError(f"Duplicate GT query {key}")
            seen_ids.add(key)
            copied = mask_for(region["gt_polygons"], gen.size)
            reference = mask_for(region["gen_polygons"], gen.size)
            if not reference.any():
                empty_reference += 1
                continue
            clipped = copied & foreground
            reference_ink = reference & foreground
            rows.append({
                "pair_id": pair["id"], "gt_region_id": region_id, "calli_id": pair["calli_id"],
                "character": pair["character"], "split": pair["split"], "author": pair["author"],
                "copy_iou": iou(copied, reference),
                "copy_masked_iou": iou(clipped, reference),
                "copy_ink_iou": iou(clipped, reference_ink) if reference_ink.any() else None,
                "pred_ink_pixels": int(clipped.sum()),
                "reference_pixels": int(reference.sum()),
                "reference_ink_pixels": int(reference_ink.sum()),
                "reference_type": region["reference_type"], "reference_method": region["source_method"],
            })
    validation = [r for r in rows if r["split"] == "val"]
    summary = {"source_pairs": len(document["pairs"]),
               "manifest_sha256": hashlib.sha256(payload).hexdigest(),
               "threshold_for_gen_foreground": "grayscale < 128",
               "excluded_empty_reference": empty_reference,
               "all": summarize(rows), "val": summarize(validation)}
    return document, rows, summary


def highlighted(gray, mask, color, size):
    rgb = np.array(gray.convert("RGB"))
    rgb[mask] = np.uint8(rgb[mask] * 0.3 + np.array(color) * 0.7)
    return Image.fromarray(rgb).resize((size, size), Image.Resampling.LANCZOS)


def previews(manifest, document, rows, output, font_path):
    colors = {"gt": (210, 42, 72), "prediction": (210, 42, 72), "overlap": (25, 145, 119),
              "reference": (48, 105, 195)}
    labels = (["GT 阶段标注", "GEN 原位复制", "GEN 原位墨迹", "GEN 侧标注"] if font_path else
              ["GT + phase", "GEN + copied GT", "GEN + copied ink", "GEN + weak label"])
    fonts = [ImageFont.truetype(str(font_path), n) for n in (26, 18, 16)] if font_path else [
        ImageFont.load_default(size=n) for n in (26, 18, 16)
    ]
    validation = sorted([r for r in rows if r["split"] == "val"], key=lambda r: r["copy_iou"])
    chosen = []
    used = set()
    for quantile in (0.05, 0.25, 0.50, 0.75, 0.95):
        pivot = round((len(validation) - 1) * quantile)
        ordered = sorted(range(len(validation)), key=lambda i: abs(i - pivot))
        item = next(validation[i] for i in ordered if validation[i]["calli_id"] not in used)
        used.add(item["calli_id"])
        chosen.append((quantile, item))
    pairs = {pair["id"]: pair for pair in document["pairs"]}
    size, gap, margin, step = 174, 14, 20, 216
    canvas = Image.new("RGB", (2 * margin + 4 * size + 3 * gap, 80 + len(chosen) * step), "#f3f5f7")
    draw = ImageDraw.Draw(canvas)
    header = "Run B ep49 · BF 阶段标注原位基线" if font_path else "Run B ep49 | BF phase coordinate baseline"
    draw.text((margin, 15), header, font=fonts[0], fill="#18212b")
    for i, text in enumerate(labels):
        draw.text((margin + i * (size + gap), 54), text, font=fonts[1], fill="#273741")
    selection = []
    for j, (quantile, row) in enumerate(chosen):
        pair = pairs[row["pair_id"]]
        region = next(r for r in pair["regions"] if r["gt_id"] == row["gt_region_id"])
        gt = read_image(manifest.parent, pair, "image_a")
        gen = read_image(manifest.parent, pair, "image_b")
        copied = mask_for(region["gt_polygons"], gen.size)
        y = 83 + j * step
        id_suffix = row["gt_region_id"].split(":")[-1]
        char = f' {row["character"]}' if font_path else ""
        info = (f"P{int(100 * quantile):02d}{char}  ID {id_suffix}   "
                f"Copy IoU {row['copy_iou']:.3f}   {row['pair_id']}")
        draw.text((margin, y), info, font=fonts[2], fill="#273741")
        panels = [
            highlighted(gt, mask_for(region["gt_polygons"], gt.size), colors["gt"], size),
            highlighted(gen, copied, colors["prediction"], size),
            highlighted(gen, copied & (np.asarray(gen) < 128), colors["overlap"], size),
            highlighted(gen, mask_for(region["gen_polygons"], gen.size), colors["reference"], size),
        ]
        for i, panel in enumerate(panels):
            canvas.paste(panel, (margin + i * (size + gap), y + 24))
        selection.append({**row, "rank_quantile": quantile})
    canvas.save(output / "preview.png")
    (output / "preview_selection.json").write_text(json.dumps(selection, ensure_ascii=False, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--font", type=Path)
    args = parser.parse_args()
    document, rows, summary = evaluate(args.pairs)
    args.output.mkdir(exist_ok=True, parents=True)
    (args.output / "metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    with (args.output / "regions.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    previews(args.pairs, document, rows, args.output, args.font)


if __name__ == "__main__":
    main()
