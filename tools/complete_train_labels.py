"""Complete BF/JT annotations for existing training members, preserving every image pair."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).digest()


def complete(root, rows):
    # Index original COCO records, including donors omitted from both clean lists.
    root = Path(root)
    catalog = defaultdict(list)
    for anno in sorted((root / "font/train/new").glob("*/annotations/instances_default.json")):
        folder = anno.parent.parent
        level = folder.name[-2:]
        if level not in ("BF", "JT"):
            continue
        coco = json.loads(anno.read_text())
        text_ids = {c["id"] for c in coco["categories"] if c["name"] == "text"}
        annotated = {a["image_id"] for a in coco["annotations"] if a["category_id"] not in text_ids}
        with_text = {a["image_id"] for a in coco["annotations"] if a["category_id"] in text_ids}
        for im in coco["images"]:
            if im["id"] not in annotated:
                continue
            name = Path(im["file_name"]).name
            native = folder / "images" / name
            catalog[folder.name[:-2], digest(native), level].append(
                (native.relative_to(root), anno.relative_to(root), im["width"], im["height"],
                 im["id"] in with_text))
    output = []
    for original in rows:
        row = dict(original)
        identity = row["calligrapher"], digest(root / row["original_path"])
        for level in ("BF", "JT"):
            flag = "has_" + level.lower()
            candidates = catalog.get((*identity, level), [])
            if row[flag]:
                if not candidates:
                    raise ValueError(f"Active label absent from source COCO: {row['record_id']} {level}")
                continue
            if not candidates:
                continue
            exact = [v for v in candidates if v[0].name == Path(row["target_path"]).name]
            choices = exact or candidates
            if len(choices) != 1:
                raise ValueError(f"Ambiguous source annotation: {row['record_id']} {level}")
            native, anno, width, height, has_text = choices[0]
            from PIL import Image
            with Image.open(root / row["original_path"]) as scan:
                if scan.size != (width, height):
                    raise ValueError(f"COCO and original scan geometry differ: {native}")
            if level == "BF":
                mask = native.parent.parent / "semantic_masks" / native.with_suffix(".npy").name
                if not (root / mask).is_file():
                    raise FileNotFoundError(mask)
                row.update(bf_original_path=str(native), bf_annotation_path=str(anno),
                           bf_semantic_mask_path=str(mask))
            else:
                # This field selects the COCO filename. Prefer historical denoised
                # source if present; the native file is sufficient for lookup.
                jt_target = native.parent.parent / "images_text_denoised" / native.name
                row.update(jt_original_path=str(native), jt_annotation_path=str(anno),
                           jt_target_path=str(jt_target if (root / jt_target).is_file() else native))
                if not has_text:
                    row["jt_text_annotation_path"] = row["annotation_path"]
            row[flag] = True
        row["pool_type"] = "dual" if row["has_bf"] and row["has_jt"] else row["pool_type"]
        output.append(row)
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-path", type=Path, default=Path("fontdata_example"))
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    source = json.loads(a.input.read_text())
    fixed = complete(a.data_path, source)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("x", encoding="utf-8") as f:
        json.dump(fixed, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(len(fixed), dict(Counter(x["pool_type"] for x in fixed)))
