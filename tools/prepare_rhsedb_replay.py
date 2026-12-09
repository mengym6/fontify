"""Build a lightweight 17-writer replay index from RHSEDB.zip without 53 GiB extraction."""

import argparse
import io
import json
import os
from pathlib import Path
import zipfile

import numpy as np

# RHSEDB renders every glyph inside [52:202, 52:202] of a 256x256 canvas.
# Cropping [40:216, 40:216] (176x176) preserves 100% of natural aspect/scale while
# matching CalliPhase (~0.81) and SourceHanSansSC (~0.79) vertical ink occupancy.
DEFAULT_CROP_BOX = (40, 40, 216, 216)


def detect_writer_blocks(names):
    """Recover the 17 contiguous Unicode-sorted writer blocks in RHSEDB/train."""
    blocks = []
    start = 0
    for idx, ch in enumerate(names):
        if idx > start and (ch == "一" or (ord(names[idx - 1]) - ord(ch) > 0x3500 and ch != "啥")):
            blocks.append((start, idx))
            start = idx
    blocks.append((start, len(names)))
    return blocks


def build_index(
    zip_path,
    ttf_dir,
    output_dir,
    *,
    crop_box=DEFAULT_CROP_BOX,
    exclude_val_dir=None,
    copy_ttf=False,
):
    zip_path = Path(zip_path)
    ttf_dir = Path(ttf_dir)
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {output_dir}")

    excluded_chars = set()
    if exclude_val_dir:
        for path in sorted(Path(exclude_val_dir).glob("*.json")):
            for row in json.loads(path.read_text(encoding="utf-8")):
                excluded_chars.add(Path(row["image_path"]).stem)

    avail_ttf = {p.stem for p in ttf_dir.glob("*.png")}

    with zipfile.ZipFile(zip_path) as zf:
        members = sorted(
            (n for n in zf.namelist() if n.startswith("RHSEDB/train/") and n.endswith(".npz")),
            key=lambda x: int(Path(x).stem),
        )
        chars = []
        stroke_counts = []
        for member in members:
            with zipfile.ZipFile(io.BytesIO(zf.read(member))) as inner:
                ch = str(np.load(io.BytesIO(inner.read("name.npy"))))
                labels = np.load(io.BytesIO(inner.read("stroke_label.npy")))
            chars.append(ch)
            stroke_counts.append(int(labels.shape[0]))

    blocks = detect_writer_blocks(chars)
    records = []
    writer_counts = {}
    skipped_missing_ttf = 0
    skipped_excluded = 0
    used_chars = set()

    for writer_idx, (start, end) in enumerate(blocks):
        writer = f"rhsedb_w{writer_idx:02d}"
        count = 0
        for i in range(start, end):
            ch = chars[i]
            if ch not in avail_ttf:
                skipped_missing_ttf += 1
                continue
            if ch in excluded_chars:
                skipped_excluded += 1
                continue
            records.append(
                {
                    "writer": writer,
                    "character": ch,
                    "zip_member": members[i],
                    "stroke_count": stroke_counts[i],
                    "record_id": f"{writer}:{Path(members[i]).stem}",
                }
            )
            used_chars.add(ch)
            count += 1
        writer_counts[writer] = count

    output_dir.mkdir(parents=True, exist_ok=False)
    zip_link = output_dir / "RHSEDB.zip"
    zip_link.symlink_to(os.path.relpath(zip_path.resolve(), output_dir.resolve()))

    if copy_ttf:
        dst_ttf = output_dir / "ttf"
        dst_ttf.mkdir()
        import shutil

        for ch in sorted(used_chars):
            shutil.copy2(ttf_dir / f"{ch}.png", dst_ttf / f"{ch}.png")
    else:
        (output_dir / "ttf").symlink_to(os.path.relpath(ttf_dir.resolve(), output_dir.resolve()))

    payload = {
        "schema": "rhsedb-replay-index-v1",
        "source_zip": "RHSEDB.zip",
        "ttf_dir": "ttf",
        "crop_box": list(crop_box),
        "num_writers": len(blocks),
        "num_records": len(records),
        "num_unique_chars": len(used_chars),
        "skipped_missing_ttf": skipped_missing_ttf,
        "skipped_excluded_val_chars": skipped_excluded,
        "writer_counts": writer_counts,
        "records": records,
    }
    (output_dir / "rhsedb_train_index.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return payload


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--zip-path", type=Path, default=Path("yolo/strokextraction/assets/RHSEDB.zip"))
    p.add_argument(
        "--ttf-dir", type=Path, default=Path("fontdata_example/ttf/SourceHanSansSC-Regular")
    )
    p.add_argument("--output-dir", type=Path, default=Path("fontdata_rhsedb_replay"))
    p.add_argument("--exclude-val-dir", type=Path, default=None)
    p.add_argument("--copy-ttf", action="store_true")
    args = p.parse_args()
    payload = build_index(
        args.zip_path,
        args.ttf_dir,
        args.output_dir,
        exclude_val_dir=args.exclude_val_dir,
        copy_ttf=args.copy_ttf,
    )
    print(
        json.dumps(
            {k: v for k, v in payload.items() if k != "records"},
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
