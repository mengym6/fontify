"""A1: Build and fully verify CalliPhase (CP) training pool (1,040 unique scans)."""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Set

import numpy as np
from PIL import Image

from util.calli_labels import JT_CLASSES
from util.dual_targets import (
    CACHE_SCHEMA,
    DEFINITION,
    SOURCE_SEAL,
    cache_key as dual_cache_key,
    cache_native_geometry,
    load_cached_targets,
    record_source_paths,
)
from util.v9_paths import encode_alias_path

from .common import (
    can_reuse_shard,
    portable_config_subset,
    read_json,
    save_shard_meta,
    sha256_file,
    sha256_json,
    unicode_codepoint,
    write_json,
    write_jsonl,
)

PATH_KEYS_IN_SOURCE_RECORD = (
    "image_path",
    "target_path",
    "annotation_path",
    "semantic_mask_path",
    "original_path",
    "bf_semantic_mask_path",
    "bf_original_path",
    "bf_annotation_path",
    "jt_annotation_path",
    "jt_target_path",
    "jt_original_path",
    "jt_text_annotation_path",
)


def _encode_source_records(source_records: List[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    encoded: List[Dict[str, Any]] = []
    for sr in source_records:
        item = {}
        for k, v in sr.items():
            if k in PATH_KEYS_IN_SOURCE_RECORD and isinstance(v, str) and v:
                item[k] = encode_alias_path("cp_root", v)
            else:
                item[k] = v
        encoded.append(item)
    return encoded


def run_a1_cp(
    cfg: Mapping[str, Any],
    roots: Mapping[str, Path],
    out_dir: Path,
    audit_dir: Path,
    a0_summary: Mapping[str, Any],
    repo_commit: str,
    force: bool = False,
) -> Dict[str, Any]:
    """Verify all 1,040 CalliPhase scans/masks/JT-components and emit records/cp.jsonl."""
    cp_root = roots["cp_root"]
    image_size = int(cfg.get("image_size", 448))
    patch_size = int(cfg.get("patch_size", 16))
    fg_thr = int(cfg.get("foreground_threshold", 128))
    jieti_valid_ink = 200
    mask_cov_thr = 0.1

    a1_fp = sha256_json(
        {
            "stage": "a1_cp_v1",
            "repo_commit": repo_commit,
            "cfg": portable_config_subset(cfg),
            "cp_manifests": a0_summary["manifests"],
        }
    )

    records_path = out_dir / "records/cp.jsonl"
    a1_audit_path = audit_dir / "a1_cp_audit.json"

    cached = can_reuse_shard(
        out_dir,
        "a1_cp",
        a1_fp,
        [records_path, a1_audit_path],
        force=force,
    )
    if cached is not None:
        return cached["summary"]

    train_json = cp_root / "train_json_dual_complete/train_dual.json"
    cache_dir = cp_root / "dual_targets_complete"
    cache_index: Dict[str, Dict[str, Any]] = read_json(cache_dir / "index.json")
    cache_meta: Dict[str, Any] = read_json(cache_dir / "metadata.json")

    assert cache_meta.get("definition") == DEFINITION
    assert cache_meta.get("status") == "complete"
    assert cache_meta.get("schema") == CACHE_SCHEMA
    assert cache_meta.get("source_seal") == SOURCE_SEAL
    native_geometry = cache_native_geometry(cache_meta)

    bf_audit_block = cache_meta.get("bf_coordinate_audit", {})
    assert bf_audit_block.get("status") == "passed", "BF coordinate audit not passed in cache metadata"
    bf_audit_records: Dict[str, Dict[str, Any]] = bf_audit_block.get("records", {})
    sealed_source_sha: Dict[str, str] = cache_meta.get("source_sha256", {})

    train_rows: List[Dict[str, Any]] = read_json(train_json)
    assert len(train_rows) == 1040

    blocked_scans: Set[str] = set(
        (out_dir / "eval/blocked_scans.txt").read_text(encoding="utf-8").splitlines()
    )
    blocked_chars: Set[str] = set(a0_summary["blocked_chars"])

    # Pre-check same-(author, pool_type) diff-char reference availability
    pool_chars_by_key: Dict[tuple[str, str], Dict[str, List[str]]] = defaultdict(lambda: defaultdict(list))
    for r in train_rows:
        pool_chars_by_key[(r["calligrapher"], r["pool_type"])][r["character"]].append(r["record_id"])

    seen_record_ids: Set[str] = set()
    seen_raw_hashes: Set[str] = set()
    file_sha_cache: Dict[str, str] = {}

    def get_cp_sha(rel: str) -> str:
        if rel not in file_sha_cache:
            file_sha_cache[rel] = sha256_file(cp_root / rel)
        return file_sha_cache[rel]

    out_records: List[Dict[str, Any]] = []
    pool_counts: Counter[str] = Counter()
    author_counts: Counter[str] = Counter()
    author_b0_counts: Counter[str] = Counter()
    char_authors_b0: Dict[str, Set[str]] = defaultdict(set)
    char_authors_b1: Dict[str, Set[str]] = defaultdict(set)
    bf_layer_counts: List[int] = []
    jt_valid_counts: List[int] = []
    min_ref_candidates = 10**9
    cross_val_char_train_records = 0
    bf_mask_areas: List[float] = []

    grid = image_size // patch_size

    for manifest_idx, row in enumerate(train_rows):
        rid = row["record_id"]
        if rid in seen_record_ids:
            raise ValueError(f"Duplicate CP record_id: {rid}")
        seen_record_ids.add(rid)

        ch = row["character"]
        author = row["calligrapher"]
        pool_type = row["pool_type"]
        has_bf = bool(row["has_bf"])
        has_jt = bool(row["has_jt"])
        if pool_type == "dual":
            assert has_bf and has_jt
        elif pool_type == "bf_only":
            assert has_bf and not has_jt
        elif pool_type == "jt_only":
            assert not has_bf and has_jt
        else:
            raise ValueError(f"Unknown CP pool_type: {pool_type}")

        # Verify all sealed source file hashes
        src_paths_map = record_source_paths(row)
        for field_name, rel_p in src_paths_map.items():
            actual_sha = get_cp_sha(rel_p)
            expected_sha = sealed_source_sha.get(rel_p)
            if expected_sha is not None and actual_sha != expected_sha:
                raise ValueError(f"CP sealed source hash mismatch for {rid} ({field_name}: {rel_p})")

        raw_sha = get_cp_sha(row["original_path"])
        target_sha = get_cp_sha(row["target_path"])
        if raw_sha in seen_raw_hashes:
            raise ValueError(f"Duplicate CP raw scan SHA-256 in train: {rid}")
        if raw_sha in blocked_scans:
            raise ValueError(f"CP train scan leaked into blocked val116 scans: {rid}")
        seen_raw_hashes.add(raw_sha)

        # Decode original scan, source glyph, and 448 denoised target
        with Image.open(cp_root / row["original_path"]) as orig_im:
            orig_w, orig_h = orig_im.size
            orig_im.load()
        with Image.open(cp_root / row["image_path"]) as src_im:
            src_w, src_h = src_im.size
            src_gray = np.asarray(src_im.convert("L"))
        if src_gray.size == 0 or not (src_gray < fg_thr).any():
            raise ValueError(f"Empty CP source glyph: {rid} -> {row['image_path']}")

        with Image.open(cp_root / row["target_path"]) as tgt_im:
            tgt_w, tgt_h = tgt_im.size
            tgt_gray = np.asarray(tgt_im.convert("L"))
        if (tgt_w, tgt_h) != (image_size, image_size):
            raise ValueError(f"CP target GT is not {image_size}x{image_size}: {rid} ({tgt_w}x{tgt_h})")
        tgt_ink_px = int((tgt_gray < fg_thr).sum())
        if tgt_ink_px == 0:
            raise ValueError(f"CP target GT has zero ink: {rid}")

        quality_flags: List[str] = []
        if ch in blocked_chars:
            cross_val_char_train_records += 1
            quality_flags.append("cross_author_val_char_retained_in_cp")

        # Verify BF semantic mask and coordinate alignment
        bf_layer_count = 0
        bf_annotation_ids: List[int] = []
        bf_native_size: List[int] | None = None
        if has_bf:
            bf_rel = row["bf_semantic_mask_path"]
            layers = np.load(cp_root / bf_rel, allow_pickle=False)
            if layers.ndim != 3 or layers.shape[1:] != (image_size, image_size) or layers.shape[0] < 1:
                raise ValueError(f"Invalid BF mask shape for {rid}: {layers.shape}")
            layer_has_fg = (layers > 0).reshape(layers.shape[0], -1).any(axis=1)
            if not bool(layer_has_fg.all()):
                raise ValueError(f"Empty BF semantic mask layer in {rid}: {bf_rel}")
            bf_layer_count = int(layers.shape[0])
            bf_layer_counts.append(bf_layer_count)
            # Record approximate BF mask area ratio (union of all layers vs full 448x448)
            bf_union_cov = float((layers > 0).any(axis=0).mean())
            bf_mask_areas.append(bf_union_cov)

            bf_rec = bf_audit_records.get(row["target_path"])
            if bf_rec is None:
                raise ValueError(f"Missing bf_coordinate_audit entry for {rid}")
            if bf_rec.get("mask_path") != bf_rel:
                raise ValueError(f"BF audit mask_path mismatch for {rid}")
            if int(bf_rec.get("different_mask_pixels", -1)) != 0:
                raise ValueError(f"BF coordinate audit has non-zero diff pixels for {rid}")
            bf_annotation_ids = [int(x) for x in bf_rec.get("annotation_ids", [])]
            if len(bf_annotation_ids) != bf_layer_count:
                raise ValueError(f"BF annotation_ids length mismatch for {rid}")
            bf_native_size = [int(x) for x in bf_rec["native_size"]]
            if [orig_h, orig_w] != bf_native_size:
                raise ValueError(
                    f"BF original scan size {[orig_h, orig_w]} != audit native_size {bf_native_size} for {rid}"
                )

        # Verify JT cached instance targets and coordinate alignment
        jt_valid_count = 0
        jt_annotation_ids: List[int] = []
        jt_valid_classes: List[str] = []
        jt_cache_rel: str | None = None
        jt_native_size: List[int] | None = None
        ckey = dual_cache_key(row)
        if has_jt:
            c_entry = cache_index.get(row["target_path"])
            if c_entry is None:
                raise ValueError(f"Missing JT cache entry for {rid}")
            jt_cache_rel = f"dual_targets_complete/{c_entry['cache_path']}"
            raw_jt = load_cached_targets(
                cache_dir, row, verify=True, index=cache_index, metadata=cache_meta
            )
            regions = raw_jt["regions"].astype(bool)
            text = raw_jt["text"].astype(bool)
            classes = raw_jt["classes"]
            if regions.shape[1:] != (image_size, image_size) or text.shape != (image_size, image_size):
                raise ValueError(f"JT cache shape mismatch for {rid}")
            ink_per_slot = (regions & text[None]).sum(axis=(1, 2))
            valid_ink = (ink_per_slot >= jieti_valid_ink) & (classes >= 0)
            cov = regions.reshape(len(regions), grid, patch_size, grid, patch_size).mean(axis=(2, 4))
            has_patch = (cov > mask_cov_thr).any(axis=(1, 2))
            valid_slots = np.flatnonzero(valid_ink & has_patch).tolist()
            if not valid_slots:
                raise ValueError(f"No valid ink-bearing JT component for {rid}")
            jt_valid_count = len(valid_slots)
            jt_valid_counts.append(jt_valid_count)
            jt_annotation_ids = [int(c_entry["annotation_ids"][s]) for s in valid_slots]
            jt_valid_classes = [JT_CLASSES[int(classes[s])] for s in valid_slots]
            jt_native_size = [int(x) for x in c_entry["native_size"]]
            coord_audit = c_entry.get("coordinate_audit", {})
            if not coord_audit.get("native_size_verified"):
                raise ValueError(f"JT native_size not verified for {rid}")
            if has_bf:
                jt_orig_sha = get_cp_sha(row["jt_original_path"])
                if jt_orig_sha != raw_sha:
                    raise ValueError(f"Dual record BF/JT original scan mismatch for {rid}")
            else:
                if [orig_h, orig_w] != jt_native_size:
                    raise ValueError(f"JT-only original scan size mismatch for {rid}")

        # Verify reference pool has at least 1 different-character candidate in same (author, pool_type)
        same_pool_map = pool_chars_by_key[(author, pool_type)]
        diff_char_refs = sum(len(ids) for other_c, ids in same_pool_map.items() if other_c != ch)
        if diff_char_refs < 1:
            raise ValueError(
                f"CP record {rid} ({author}/{pool_type}/{ch}) has 0 diff-char same-pool reference candidates!"
            )
        min_ref_candidates = min(min_ref_candidates, diff_char_refs)

        full_b0_eligible = has_bf
        full_b1_eligible = True
        allowed_tasks = []
        allowed_tasks_b0 = []
        if has_bf:
            allowed_tasks.append("BF")
            allowed_tasks_b0.append("BF")
        if has_jt:
            allowed_tasks.append("JT")
            allowed_tasks_b0.append("JT")
        allowed_tasks.append("FULL")
        if full_b0_eligible:
            allowed_tasks_b0.append("FULL")

        mask_ref: Dict[str, Any] = {
            "cache_key": ckey,
            "bf_semantic_mask_path": encode_alias_path("cp_root", row["bf_semantic_mask_path"]) if has_bf else None,
            "bf_annotation_path": encode_alias_path("cp_root", src_paths_map["bf_annotation_path"]) if has_bf else None,
            "bf_layer_count": bf_layer_count,
            "bf_annotation_ids": bf_annotation_ids,
            "jt_cache_path": encode_alias_path("cp_root", jt_cache_rel) if jt_cache_rel else None,
            "jt_annotation_path": encode_alias_path("cp_root", row["jt_annotation_path"]) if has_jt else None,
            "jt_target_path": encode_alias_path("cp_root", row["jt_target_path"]) if has_jt else None,
            "jt_valid_component_count": jt_valid_count,
            "jt_valid_annotation_ids": jt_annotation_ids,
            "jt_valid_classes": jt_valid_classes,
        }

        transform = {
            "op": "cp_precomputed_denoised_448",
            "native_geometry": native_geometry,
            "native_size": [orig_w, orig_h],
            "src_size": [src_w, src_h],
            "target_size": [tgt_w, tgt_h],
            "cache_schema": CACHE_SCHEMA,
            "cache_key": ckey,
            "bf_coordinate_audit_verified": has_bf,
            "jt_coordinate_audit_verified": has_jt,
        }

        provenance = {
            "manifest_index": manifest_idx,
            "original_path": encode_alias_path("cp_root", row["original_path"]),
            "original_md5": row["original_md5"],
            "font_folder": row["font_folder"],
            "type": row["type"],
            "annotation_path": encode_alias_path("cp_root", row["annotation_path"]),
            "bf_original_path": encode_alias_path("cp_root", row["bf_original_path"])
            if "bf_original_path" in row
            else None,
            "jt_original_path": encode_alias_path("cp_root", row["jt_original_path"])
            if "jt_original_path" in row
            else None,
            "source_records": _encode_source_records(row.get("source_records", [])),
            "target_ink_pixels": tgt_ink_px,
            "same_pool_diff_char_refs": diff_char_refs,
        }

        out_records.append(
            {
                "record_id": rid,
                "source": "cp",
                "split": "train",
                "character": ch,
                "unicode": unicode_codepoint(ch),
                "style_id": author,
                "src_path": encode_alias_path("cp_root", row["image_path"]),
                "target_path": encode_alias_path("cp_root", row["target_path"]),
                "raw_sha256": raw_sha,
                "target_sha256": target_sha,
                "has_bf": has_bf,
                "has_jt": has_jt,
                "is_replay": False,
                "pool_type": pool_type,
                "full_b0_eligible": full_b0_eligible,
                "full_b1_eligible": full_b1_eligible,
                "mask_ref": mask_ref,
                "transform": transform,
                "allowed_tasks": allowed_tasks,
                "allowed_tasks_b0": allowed_tasks_b0,
                "ref_eligible": True,
                "target_eligible": True,
                "quality_flags": quality_flags,
                "provenance": provenance,
            }
        )

        pool_counts[pool_type] += 1
        author_counts[author] += 1
        char_authors_b1[ch].add(author)
        if full_b0_eligible:
            author_b0_counts[author] += 1
            char_authors_b0[ch].add(author)

    # Sort stably by record_id
    out_records.sort(key=lambda r: r["record_id"])
    n_written, cp_jsonl_sha = write_jsonl(records_path, out_records)

    assert n_written == 1040
    assert pool_counts == Counter({"dual": 570, "bf_only": 276, "jt_only": 194})
    assert sum(r["full_b0_eligible"] for r in out_records) == 846
    assert sum(r["full_b1_eligible"] for r in out_records) == 1040

    summary = {
        "source": "cp",
        "counts": {
            "raw_total": 1040,
            "excluded_total": 0,
            "quarantined_total": 0,
            "ref_only_total": 0,
            "target_eligible_total": 1040,
            "pools": dict(pool_counts),
            "bf_eligible": 846,
            "jt_eligible": 764,
            "full_b0_eligible": 846,
            "full_b1_eligible": 1040,
            "unique_chars_b0": len(char_authors_b0),
            "unique_chars_b1": len(char_authors_b1),
            "multi_author_chars_b0": sum(len(v) >= 2 for v in char_authors_b0.values()),
            "multi_author_chars_b1": sum(len(v) >= 2 for v in char_authors_b1.values()),
            "single_author_chars_b0": sum(len(v) == 1 for v in char_authors_b0.values()),
            "single_author_chars_b1": sum(len(v) == 1 for v in char_authors_b1.values()),
            "cross_val_char_train_records_retained": cross_val_char_train_records,
            "by_author_b1": dict(sorted(author_counts.items())),
            "by_author_b0": dict(sorted(author_b0_counts.items())),
        },
        "verification": {
            "all_original_scans_decoded": True,
            "all_targets_448_non_empty": True,
            "all_bf_masks_verified_non_empty": True,
            "all_jt_components_verified_non_empty": True,
            "zero_overlap_with_val116_scans": True,
            "min_same_pool_diff_char_refs": int(min_ref_candidates),
            "bf_layers_min_median_max": [
                int(min(bf_layer_counts)),
                float(np.median(bf_layer_counts)),
                int(max(bf_layer_counts)),
            ],
            "jt_valid_components_min_median_max": [
                int(min(jt_valid_counts)),
                float(np.median(jt_valid_counts)),
                int(max(jt_valid_counts)),
            ],
            "bf_union_area_ratio_median": float(np.median(bf_mask_areas)),
        },
        "artifacts_sha256": {
            "records/cp.jsonl": cp_jsonl_sha,
        },
    }

    write_json(a1_audit_path, summary)
    save_shard_meta(out_dir, "a1_cp", a1_fp, summary, [records_path])
    return summary
