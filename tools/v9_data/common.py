"""Shared deterministic hashing, I/O, image transforms, and shard caching for v9 data prep."""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np
from PIL import Image

CST = timezone(timedelta(hours=8))


def now_cst_str() -> str:
    return datetime.now(CST).strftime("%Y-%m-%d %H:%M:%S")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def sha256_json(obj: Any) -> str:
    return sha256_bytes(canonical_json_bytes(obj))


def bundle_sha256(files: Iterable[str | Path]) -> str:
    """Order-independent deterministic digest over file names and contents (matches Appendix A)."""
    h = hashlib.sha256()
    for p in sorted((Path(f) for f in files), key=lambda x: x.name):
        name = p.name.encode("utf-8")
        h.update(len(name).to_bytes(8, "big") + name + bytes.fromhex(sha256_file(p)))
    return h.hexdigest()


def write_json(path: str | Path, obj: Any) -> str:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    p.write_text(text, encoding="utf-8")
    return sha256_text(text)


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_jsonl(path: str | Path, rows: Iterable[Mapping[str, Any]]) -> Tuple[int, str]:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    count = 0
    with p.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            line = json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
            f.write(line)
            h.update(line.encode("utf-8"))
            count += 1
    return count, h.hexdigest()


def read_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def git_head_commit(repo_dir: str | Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out
    except Exception:
        return "unknown"


def portable_config_subset(cfg: Mapping[str, Any]) -> Dict[str, Any]:
    """Extract machine-independent build parameters for deterministic build_id / shard hashing."""
    keys = (
        "version",
        "seed",
        "image_size",
        "patch_size",
        "foreground_threshold",
        "mask_threshold",
        "empty_ref_convention",
        "mmh_quotas",
        "d2_pair_count",
        "d2_in_cp_pair_count",
    )
    return {k: cfg[k] for k in keys if k in cfg}


def unicode_hex(ch: str) -> str:
    if len(ch) != 1:
        raise ValueError(f"Expected single character, got {ch!r}")
    return f"{ord(ch):04X}"


def unicode_codepoint(ch: str) -> str:
    return f"U+{unicode_hex(ch)}"


def stable_font_id(folder_name: str) -> str:
    """Deterministic cross-split font ID shared between train and test_unknown_content."""
    return f"f_{sha256_text(folder_name)[:12]}"


def composite_white_gray(im: Image.Image) -> Tuple[Image.Image, bool]:
    """Composite transparent images onto white background and convert to grayscale L."""
    has_alpha = im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info)
    if has_alpha:
        rgba = im.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        gray = Image.alpha_composite(bg, rgba).convert("L")
    else:
        gray = im.convert("L")
    return gray, has_alpha


def pad_square_and_resize_gray(
    gray: Image.Image,
    target_size: int = 448,
    *,
    fill: int = 255,
    resample: Image.Resampling = Image.Resampling.BICUBIC,
) -> Tuple[Image.Image, Dict[str, Any]]:
    """Pad rectangular image to centered square then resize without tight cropping or sharpening."""
    orig_w, orig_h = gray.size
    side = max(orig_w, orig_h)
    pad_left = (side - orig_w) // 2
    pad_top = (side - orig_h) // 2
    pad_right = side - orig_w - pad_left
    pad_bottom = side - orig_h - pad_top
    if orig_w != orig_h:
        canvas = Image.new("L", (side, side), fill)
        canvas.paste(gray, (pad_left, pad_top))
    else:
        canvas = gray
    if side != target_size:
        out = canvas.resize((target_size, target_size), resample)
    else:
        out = canvas.copy()
    transform = {
        "op": "white_composite_pad_square_resize",
        "orig_size": [orig_w, orig_h],
        "square_side": side,
        "pad_ltrb": [pad_left, pad_top, pad_right, pad_bottom],
        "target_size": [target_size, target_size],
        "resample": resample.name.lower(),
        "fill": fill,
    }
    return out, transform


def apply_shared_pad_resize_mask(
    mask_bool: np.ndarray,
    transform: Mapping[str, Any],
) -> np.ndarray:
    """Apply exact padding and NEAREST resize parameters from `transform` to a 2D boolean mask."""
    h, w = mask_bool.shape
    orig_w, orig_h = transform["orig_size"]
    if (w, h) != (orig_w, orig_h):
        raise ValueError(f"Mask shape {(w, h)} does not match transform orig_size {(orig_w, orig_h)}")
    side = int(transform["square_side"])
    pad_left, pad_top, _, _ = [int(v) for v in transform["pad_ltrb"]]
    target_w, target_h = [int(v) for v in transform["target_size"]]
    if w != h:
        square = np.zeros((side, side), dtype=np.uint8)
        square[pad_top : pad_top + h, pad_left : pad_left + w] = mask_bool.astype(np.uint8) * 255
    else:
        square = mask_bool.astype(np.uint8) * 255
    im = Image.fromarray(square, mode="L")
    if (side, side) != (target_w, target_h):
        im = im.resize((target_w, target_h), Image.Resampling.NEAREST)
    return np.asarray(im) >= 128


def shard_meta_path(out_dir: Path, shard_name: str) -> Path:
    return out_dir / ".shards" / f"{shard_name}.meta.json"


def can_reuse_shard(
    out_dir: Path,
    shard_name: str,
    expected_fingerprint: str,
    required_files: Sequence[Path],
    force: bool = False,
) -> Dict[str, Any] | None:
    """Return cached shard metadata if fingerprint matches and all outputs exist intact."""
    if force:
        return None
    mp = shard_meta_path(out_dir, shard_name)
    if not mp.exists():
        return None
    try:
        meta = read_json(mp)
    except Exception:
        return None
    if meta.get("fingerprint") != expected_fingerprint or meta.get("status") != "completed":
        return None
    for p in required_files:
        if not p.exists():
            return None
    # Verify recorded output digests for key JSON/JSONL files
    recorded = meta.get("output_sha256", {})
    for rel, digest in recorded.items():
        fp = out_dir / rel
        if not fp.exists() or sha256_file(fp) != digest:
            return None
    return meta


def save_shard_meta(
    out_dir: Path,
    shard_name: str,
    fingerprint: str,
    summary: Dict[str, Any],
    key_output_paths: Sequence[Path],
) -> Dict[str, Any]:
    digests = {}
    for p in key_output_paths:
        if p.exists() and p.is_file():
            digests[p.relative_to(out_dir).as_posix()] = sha256_file(p)
    meta = {
        "shard": shard_name,
        "status": "completed",
        "fingerprint": fingerprint,
        "completed_at_cst": now_cst_str(),
        "output_sha256": digests,
        "summary": summary,
    }
    write_json(shard_meta_path(out_dir, shard_name), meta)
    return meta
