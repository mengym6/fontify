"""Build Run B's reviewed split from v4, matching original scans across BF/JT."""
import argparse
import hashlib
import json
import os
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def original(target):
    path = Path(target)
    return path.parent.parent / "images" / path.name


def prepare(src, val_dir, dst, policy):
    decisions = {(x["author"], x["sha256"]): x["action"] for x in read(policy)}
    observed = set()

    @lru_cache(None)
    def identity(path):
        folder = path.parent.parent.name
        if not folder.endswith(("BF", "JT")):
            raise ValueError(path)
        return folder[:-2], hashlib.sha256((src / path).read_bytes()).hexdigest()

    def permitted(row):
        scans = {original(row["target_path"])}
        for r in [row] + row.get("source_records", []):
            scans.add(original(r["target_path"]))
            scans.update(Path(v) for k, v in r.items() if k.endswith("original_path") and v)
        keys = {identity(p) for p in scans}
        observed.update(keys)
        if len(keys) != 1:
            raise ValueError(f"Mixed original scans in {row['target_path']}")
        return decisions.get(keys.pop()) != "exclude"

    tr = Path("train_json_dual_complete/train_dual.json")
    fp = Path("val_pairs_fixed_clean.json")
    train = read(src / tr)
    fixed = read(src / fp)
    train_out = [r for r in train if permitted(r)]
    fixed_out = {k:v for k,v in fixed.items()
                 if permitted({"target_path":k}) and permitted(v)}
    val = {p.name: [r for r in read(p) if permitted(r) and r["target_path"] in fixed_out]
           for p in sorted(val_dir.glob("*.json"))}
    queries = [r for rows in val.values() for r in rows]
    if not fixed_out or Counter(r["target_path"] for r in queries) != Counter(fixed_out.keys()):
        raise ValueError("Fixed validation pairs and queries do not agree")
    if {k for k, v in decisions.items() if v == "keep"} - observed:
        raise ValueError("A scan explicitly marked for retention is missing from the source split")
    dst.mkdir(parents=True, exist_ok=False)
    write(dst / tr, train_out)
    write(dst / fp, fixed_out)
    for name, rows in val.items():
        write(dst / "val_json_clean_v2" / name, rows)
    # Expose only selected input files. COCO catalogues are also cut to retained images.
    files, raw_by_folder = set(), defaultdict(set)
    for row in train_out + queries + list(fixed_out.values()):
        for r in [row] + row.get("source_records", []):
            for k,v in r.items():
                if k.endswith("_path") and isinstance(v,str):
                    p = Path(v)
                    if p.is_absolute() or ".." in p.parts:
                        raise ValueError(v)
                    if (src/p).is_file():
                        files.add(p)
                    elif k != "semantic_mask_path":
                        raise FileNotFoundError(src/p)
            files.add(original(r["target_path"]))
            for k,v in r.items():
                if k.endswith("original_path"):
                    files.add(Path(v))
    for p in files:
        if p.parent.name == "images":
            raw_by_folder[p.parent.parent].add(p.name)
    for p in sorted(files):
        out = dst/p
        out.parent.mkdir(parents=True, exist_ok=True)
        if p.parent.name == "annotations" and p.suffix == ".json":
            data = read(src/p)
            images = [x for x in data["images"] if Path(x["file_name"]).name in raw_by_folder[p.parent.parent]]
            ids = {x["id"] for x in images}
            data.update(images=images, annotations=[a for a in data["annotations"] if a["image_id"] in ids])
            write(out, data)
        else:
            out.symlink_to(os.path.relpath((src/p).absolute(), out.parent.absolute()))
    print(json.dumps({"train_before": len(train), "train_after": len(train_out),
                      "pools": dict(Counter(x["pool_type"] for x in train_out)),
                      "fixed_before": len(fixed), "fixed_after": len(fixed_out),
                      "input_files": len(files)}, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "validation", "output"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--policy", type=Path, default=Path(__file__).with_name("runb_glyph_review.json"))
    args = parser.parse_args()
    prepare(args.source.resolve(), args.validation.resolve(), args.output.absolute(), args.policy)
