"""Build a zero-leakage, alignment-audited 17-writer replay index from RHSEDB.zip without 53 GiB extraction."""

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import zipfile

import numpy as np

# RHSEDB renders every glyph inside [52:202, 52:202] of a 256x256 canvas.
# Cropping [40:216, 40:216] (176x176) preserves 100% of natural aspect/scale while
# matching CalliPhase max(h,w)=0.850 (RHSEDB=0.852) and SourceHanSansSC (~0.849).
DEFAULT_CROP_BOX = (40, 40, 216, 216)
DEFAULT_EXCLUDE_VAL_DIR = Path("fontdata_runb_reviewed_no_leak/val_json_clean_v2")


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


def _audit_npz(inner, crop_box):
    """Verify target_image and target_single_image alignment and geometry."""
    target = np.asarray(np.load(io.BytesIO(inner.read("target_image.npy"))), dtype=bool)
    strokes = np.asarray(np.load(io.BytesIO(inner.read("target_single_image.npy"))), dtype=bool)
    labels = np.load(io.BytesIO(inner.read("stroke_label.npy")))
    if target.ndim != 3 or target.shape != (1, 256, 256):
        return False, "bad_target_shape", 0.0, False, 0
    t2d = target[0]
    if not t2d.any():
        return False, "empty_target", 0.0, False, 0
    if strokes.ndim != 3 or strokes.shape[1:] != (256, 256) or strokes.shape[0] < 1:
        return False, "bad_stroke_shape", 0.0, False, 0
    if int(labels.shape[0]) != int(strokes.shape[0]):
        return False, "label_stroke_count_mismatch", 0.0, False, 0
    if not strokes.reshape(strokes.shape[0], -1).any(axis=1).all():
        return False, "empty_stroke_channel", 0.0, False, 0
    union = strokes.any(axis=0)
    inter = int((union & t2d).sum())
    denom = int((union | t2d).sum())
    union_iou = inter / max(denom, 1)
    if union_iou < 0.999:
        return False, "union_mismatch", union_iou, False, 0
    y0, x0, y1, x1 = crop_box
    ys, xs = np.nonzero(t2d)
    outside_crop = bool(ys.min() < y0 or ys.max() >= y1 or xs.min() < x0 or xs.max() >= x1)
    return True, "ok", union_iou, outside_crop, int(strokes.shape[0])


def build_index(
    zip_path,
    ttf_dir,
    output_dir,
    *,
    crop_box=DEFAULT_CROP_BOX,
    exclude_val_dir=DEFAULT_EXCLUDE_VAL_DIR,
    copy_ttf=False,
    audit_alignment=True,
    overwrite=False,
):
    zip_path = Path(zip_path)
    ttf_dir = Path(ttf_dir)
    output_dir = Path(output_dir)
    if output_dir.exists() and not overwrite:
        raise FileExistsError(f"Output directory already exists: {output_dir}")

    excluded_chars = set()
    if exclude_val_dir is not None:
        val_dir = Path(exclude_val_dir)
        val_files = sorted(val_dir.glob("*.json"))
        if not val_files:
            raise FileNotFoundError(f"No validation JSONs found in {val_dir}")
        for path in val_files:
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
        audit_ok = []
        audit_reasons = {}
        min_union_iou = 1.0
        outside_default_crop = 0
        for member in members:
            with zipfile.ZipFile(io.BytesIO(zf.read(member))) as inner:
                ch = str(np.load(io.BytesIO(inner.read("name.npy"))))
                chars.append(ch)
                if audit_alignment and ch in avail_ttf and ch not in excluded_chars:
                    ok, reason, uiou, outside, n_str = _audit_npz(inner, crop_box)
                    audit_ok.append(ok)
                    stroke_counts.append(n_str)
                    if ok:
                        min_union_iou = min(min_union_iou, uiou)
                        if outside:
                            outside_default_crop += 1
                    else:
                        audit_reasons[reason] = audit_reasons.get(reason, 0) + 1
                else:
                    labels = np.load(io.BytesIO(inner.read("stroke_label.npy")))
                    audit_ok.append(True)
                    stroke_counts.append(int(labels.shape[0]))

    blocks = detect_writer_blocks(chars)
    records = []
    writer_counts = {}
    skipped_missing_ttf = 0
    skipped_excluded = 0
    skipped_bad_alignment = 0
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
            if not audit_ok[i]:
                skipped_bad_alignment += 1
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

    if output_dir.exists() and overwrite:
        import shutil

        shutil.rmtree(output_dir)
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

    excluded_sha = hashlib.sha256(
        "\n".join(sorted(excluded_chars)).encode("utf-8")
    ).hexdigest()

    payload = {
        "schema": "rhsedb-replay-index-v2",
        "source_zip": "RHSEDB.zip",
        "ttf_dir": "ttf",
        "crop_box": list(crop_box),
        "num_writers": len(blocks),
        "num_records": len(records),
        "num_unique_chars": len(used_chars),
        "skipped_missing_ttf": skipped_missing_ttf,
        "skipped_excluded_val_chars": skipped_excluded,
        "skipped_bad_alignment": skipped_bad_alignment,
        "excluded_val_dir": str(exclude_val_dir) if exclude_val_dir is not None else None,
        "excluded_val_char_count": len(excluded_chars),
        "excluded_val_chars_sha256": excluded_sha,
        "alignment_audit": {
            "enabled": bool(audit_alignment),
            "min_union_iou": float(min_union_iou),
            "outside_default_crop": int(outside_default_crop),
            "dropped_reasons": audit_reasons,
        },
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
    p.add_argument("--exclude-val-dir", type=Path, default=DEFAULT_EXCLUDE_VAL_DIR)
    p.add_argument("--no-exclude-val", action="store_true")
    p.add_argument("--no-audit-alignment", action="store_true")
    p.add_argument("--copy-ttf", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    payload = build_index(
        args.zip_path,
        args.ttf_dir,
        args.output_dir,
        exclude_val_dir=None if args.no_exclude_val else args.exclude_val_dir,
        copy_ttf=args.copy_ttf,
        audit_alignment=not args.no_audit_alignment,
        overwrite=args.overwrite,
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
