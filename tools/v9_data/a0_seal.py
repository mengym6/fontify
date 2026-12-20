"""A0: Seal CalliPhase no_leak_116 evaluation boundaries, blocked lists, and roots schema."""

from __future__ import annotations

import itertools
import math
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Set

from util.runb_data import DATA_PROFILES, fixed_counts, validation_files
from util.v9_paths import build_roots_example, encode_alias_path

from .common import (
    bundle_sha256,
    can_reuse_shard,
    portable_config_subset,
    read_json,
    save_shard_meta,
    sha256_file,
    sha256_json,
    sha256_text,
    unicode_codepoint,
    write_json,
    write_jsonl,
)


def _author_from_val_row(row: Mapping[str, Any]) -> str:
    folder = row["font_folder"]
    if not folder.endswith(("BF", "JT")):
        raise ValueError(f"Unexpected val font_folder: {folder}")
    return folder[:-2]


def _char_from_val_row(row: Mapping[str, Any]) -> str:
    ch = Path(row["image_path"]).stem
    if len(ch) != 1:
        raise ValueError(f"Unexpected single-char image_path stem: {row['image_path']}")
    return ch


def _mode_from_val_row(row: Mapping[str, Any]) -> str:
    folder = row["font_folder"]
    mode = folder[-2:]
    if mode not in ("BF", "JT"):
        raise ValueError(f"Unexpected val mode in {folder}")
    return mode


def _orig_scan_rel_from_target(target_path: str) -> str:
    if "/images_text_denoised/" not in target_path:
        raise ValueError(f"Unexpected denoised target path: {target_path}")
    return target_path.replace("/images_text_denoised/", "/images/")


def run_a0_seal(
    cfg: Mapping[str, Any],
    roots: Mapping[str, Path],
    out_dir: Path,
    audit_dir: Path,
    repo_commit: str,
    force: bool = False,
) -> Dict[str, Any]:
    """Validate no_leak_116 fingerprints/boundaries and write A0 sealed artifacts."""
    cp_root = roots["cp_root"]
    font_root = roots["font_root"]
    src_root = roots["src_root"]

    profile = DATA_PROFILES["no_leak_116"]
    train_json = cp_root / "train_json_dual_complete/train_dual.json"
    fixed_json = cp_root / "val_pairs_fixed_clean.json"
    val_files = validation_files(cp_root)
    cache_dir = cp_root / "dual_targets_complete"

    # 1. Strict fingerprint assertions via util/runb_data.py
    train_sha = sha256_file(train_json)
    assert train_sha == profile["train_sha256"], (
        f"train_dual.json SHA mismatch: {train_sha} != {profile['train_sha256']}"
    )
    fc = fixed_counts(fixed_json)
    assert fc == profile["fixed_counts"] == (62, 54), f"fixed_counts mismatch: {fc}"
    fixed_sha = sha256_file(fixed_json)
    val_sha = bundle_sha256(val_files)
    assert val_sha == profile["val_sha256"], (
        f"val_json_clean_v2 bundle SHA mismatch: {val_sha} != {profile['val_sha256']}"
    )
    cache_sha = bundle_sha256([cache_dir / "index.json", cache_dir / "metadata.json"])
    assert cache_sha == profile["cache_sha256"], (
        f"dual_targets_complete bundle SHA mismatch: {cache_sha} != {profile['cache_sha256']}"
    )

    # Check source glyph consistency between CP ttf and shared src_root (708 glyphs)
    src_chars = {e.name[:-4] for e in os.scandir(src_root) if e.name.endswith(".png") and e.is_file()}
    cp_ttf_dir = cp_root / "ttf/SourceHanSansSC-Regular"
    cp_ttf_files = sorted(p for p in cp_ttf_dir.glob("*.png") if p.stem in src_chars)
    assert len(cp_ttf_files) == 708, f"Expected 708 overlapping CP/src_root glyphs, got {len(cp_ttf_files)}"
    for p in cp_ttf_files:
        if p.read_bytes() != (src_root / p.name).read_bytes():
            raise ValueError(f"CP SourceHanSans glyph differs from src_root: {p.name}")

    # Collect D2 test_unknown_content raw candidate char set for deterministic A0 fingerprint
    uc_root = font_root / "test_unknown_content/chinese"
    uc_folders = sorted(p for p in uc_root.iterdir() if p.is_dir())
    uc_char_counts: Counter[str] = Counter()
    for folder in uc_folders:
        uc_char_counts.update(
            e.name[:-4] for e in os.scandir(folder) if e.name.endswith(".png") and e.is_file()
        )

    a0_fp = sha256_json(
        {
            "stage": "a0_v1",
            "repo_commit": repo_commit,
            "cfg": portable_config_subset(cfg),
            "train_sha256": train_sha,
            "val_sha256": val_sha,
            "fixed_sha256": fixed_sha,
            "cache_sha256": cache_sha,
            "src_char_count": len(src_chars),
            "uc_chars_sorted": sorted(uc_char_counts.keys()),
        }
    )

    eval_dir = out_dir / "eval"
    val116_path = eval_dir / "val116.jsonl"
    blocked_chars_path = eval_dir / "blocked_chars.txt"
    blocked_scans_path = eval_dir / "blocked_scans.txt"
    d2_blocked_path = eval_dir / "d2_blocked_content_chars.txt"
    roots_example_path = out_dir / "roots.example.json"
    a0_audit_path = audit_dir / "a0_seal_audit.json"

    cached = can_reuse_shard(
        out_dir,
        "a0_seal",
        a0_fp,
        [val116_path, blocked_chars_path, blocked_scans_path, d2_blocked_path, roots_example_path, a0_audit_path],
        force=force,
    )
    if cached is not None:
        return cached["summary"]

    # 2. Load train & val manifests and check exact 1040/116, 61/55, 47/8, D1 111, B1 1015, B0 740
    train_rows: List[Dict[str, Any]] = read_json(train_json)
    fixed_pairs: Dict[str, Dict[str, Any]] = read_json(fixed_json)
    assert len(train_rows) == 1040, f"Expected 1040 train rows, got {len(train_rows)}"
    assert len(fixed_pairs) == 116, f"Expected 116 fixed val pairs, got {len(fixed_pairs)}"
    pool_counts = Counter(r["pool_type"] for r in train_rows)
    assert dict(pool_counts) == profile["train_pools"], f"Train pool counts mismatch: {pool_counts}"
    assert sum(bool(r["has_bf"]) for r in train_rows) == 846
    assert sum(bool(r["has_jt"]) for r in train_rows) == 764

    # Ordered val rows (matches DualDataset order: sorted val_json_clean_v2 files)
    ordered_val_queries: List[Dict[str, Any]] = []
    val_rows_by_target: Dict[str, Dict[str, Any]] = {}
    for vf in val_files:
        for row in read_json(vf):
            tp = row["target_path"]
            if tp in val_rows_by_target:
                raise ValueError(f"Duplicate val target_path across val_json_clean_v2: {tp}")
            val_rows_by_target[tp] = row
            if tp in fixed_pairs:
                ordered_val_queries.append(row)

    assert len(ordered_val_queries) == 116
    assert set(fixed_pairs.keys()) == set(val_rows_by_target.keys()) == {
        v["target_path"] for v in fixed_pairs.values()
    }, "Fixed val pairs keys/values/val_rows must form exact 116 bijection"

    # Compute raw original scan SHA-256s
    train_raw_hashes: Set[str] = set()
    for r in train_rows:
        train_raw_hashes.add(sha256_file(cp_root / r["original_path"]))
    assert len(train_raw_hashes) == 1040, f"Expected 1040 unique train scans, got {len(train_raw_hashes)}"

    val_raw_hash_by_target: Dict[str, str] = {}
    val_gt_hash_by_target: Dict[str, str] = {}
    for tp in val_rows_by_target:
        orig_rel = _orig_scan_rel_from_target(tp)
        val_raw_hash_by_target[tp] = sha256_file(cp_root / orig_rel)
        val_gt_hash_by_target[tp] = sha256_file(cp_root / tp)

    val_raw_hashes = set(val_raw_hash_by_target.values())
    assert len(val_raw_hashes) == 116, f"Expected 116 unique val scans, got {len(val_raw_hashes)}"
    assert train_raw_hashes.isdisjoint(val_raw_hashes), "Train/val original scan SHA-256 leak detected!"

    train_author_char = {(r["calligrapher"], r["character"]) for r in train_rows}
    val_author_char = {(_author_from_val_row(r), _char_from_val_row(r)) for r in val_rows_by_target.values()}
    assert len(val_author_char) == 116
    assert train_author_char.isdisjoint(val_author_char), "Train/val (author, char) leak detected!"

    train_chars: Set[str] = {r["character"] for r in train_rows}
    bf_train_chars: Set[str] = {r["character"] for r in train_rows if r["has_bf"]}
    val_chars: Set[str] = {_char_from_val_row(r) for r in val_rows_by_target.values()}
    assert len(train_author_char) == 930
    assert len(train_chars) == 651
    assert len(bf_train_chars) == 552
    assert len(val_chars) == 107

    # Cross-author pairing space & D1 checks (Appendix A exact assertions)
    by_author: Dict[str, Set[str]] = defaultdict(set)
    by_val_char: Dict[str, Set[str]] = defaultdict(set)
    for a, c in train_author_char:
        by_author[a].add(c)
    for a, c in val_author_char:
        by_val_char[c].add(a)
    d1_pair_counts = [
        len(by_author[a] & by_author[b])
        for authors in by_val_char.values()
        for a, b in itertools.combinations(sorted(authors), 2)
    ]
    assert len(d1_pair_counts) == 10 and sum(d1_pair_counts) == 111

    for pool, expected in [
        (train_rows, (2966, 1015)),
        ([r for r in train_rows if r["has_bf"]], (1771, 740)),
    ]:
        p_map: Dict[str, Dict[str, Set[str]]] = defaultdict(lambda: defaultdict(set))
        for r in pool:
            p_map[r["calligrapher"]][r["character"]].add(r["pool_type"])
        total_comb = eligible_comb = 0
        for a, b in itertools.combinations(sorted(p_map), 2):
            shared = sorted(p_map[a].keys() & p_map[b].keys())
            total_comb += math.comb(len(shared), 2)
            eligible_comb += sum(
                bool(p_map[a][c1] & p_map[a][c2]) and bool(p_map[b][c1] & p_map[b][c2])
                for c1, c2 in itertools.combinations(shared, 2)
            )
        assert (total_comb, eligible_comb) == expected, f"Expected {expected}, got {(total_comb, eligible_comb)}"

    # 3. Build eval/val116.jsonl (preserving DualDataset exact direction: top=key=ref, bottom=value=target)
    val116_records: List[Dict[str, Any]] = []
    split_counts: Counter[str] = Counter()
    sub_counts: Counter[str] = Counter()
    mode_counts: Counter[str] = Counter()

    for idx, top_row in enumerate(ordered_val_queries):
        top_tp = top_row["target_path"]
        bottom_row = fixed_pairs[top_tp]
        bottom_tp = bottom_row["target_path"]

        ref_author = _author_from_val_row(top_row)
        tgt_author = _author_from_val_row(bottom_row)
        ref_char = _char_from_val_row(top_row)
        tgt_char = _char_from_val_row(bottom_row)
        mode = _mode_from_val_row(bottom_row)

        assert ref_author == tgt_author, f"Author mismatch in val pair {idx}"
        assert ref_char != tgt_char, f"Self-char pair in val pair {idx}"
        assert top_row["font_folder"] == bottom_row["font_folder"], f"Folder mismatch in val pair {idx}"

        if tgt_char not in train_chars:
            split_group = "unseen_61"
            sub_group = "unseen_61"
        else:
            split_group = "cross_author_55"
            sub_group = "jt_only_8" if tgt_char not in bf_train_chars else "cross_47"

        split_counts[split_group] += 1
        sub_counts[sub_group] += 1
        mode_counts[mode] += 1

        val116_records.append(
            {
                "index": idx,
                "calligrapher": tgt_author,
                "character": tgt_char,
                "unicode": unicode_codepoint(tgt_char),
                "mode": mode,
                "has_bf": mode == "BF",
                "has_jt": mode == "JT",
                "split_group": split_group,
                "sub_group": sub_group,
                "target_path": encode_alias_path("cp_root", bottom_tp),
                "target_src_path": encode_alias_path("cp_root", bottom_row["image_path"]),
                "target_original_path": encode_alias_path("cp_root", _orig_scan_rel_from_target(bottom_tp)),
                "target_raw_sha256": val_raw_hash_by_target[bottom_tp],
                "target_sha256": val_gt_hash_by_target[bottom_tp],
                "ref_character": ref_char,
                "ref_unicode": unicode_codepoint(ref_char),
                "ref_path": encode_alias_path("cp_root", top_tp),
                "ref_src_path": encode_alias_path("cp_root", top_row["image_path"]),
                "ref_original_path": encode_alias_path("cp_root", _orig_scan_rel_from_target(top_tp)),
                "ref_raw_sha256": val_raw_hash_by_target[top_tp],
                "ref_sha256": val_gt_hash_by_target[top_tp],
                "font_folder": bottom_row["font_folder"],
                "annotation_path": encode_alias_path("cp_root", bottom_row["annotation_path"]),
                "semantic_mask_path": encode_alias_path("cp_root", bottom_row["semantic_mask_path"]),
            }
        )

    assert split_counts == Counter({"unseen_61": 61, "cross_author_55": 55}), split_counts
    assert sub_counts == Counter({"unseen_61": 61, "cross_47": 47, "jt_only_8": 8}), sub_counts
    assert mode_counts == Counter({"BF": 62, "JT": 54}), mode_counts

    eval_dir.mkdir(parents=True, exist_ok=True)
    _, val116_sha = write_jsonl(val116_path, val116_records)

    # 4. Write eval/blocked_chars.txt (107 val chars sorted by Unicode codepoint)
    sorted_val_chars = sorted(val_chars, key=ord)
    blocked_chars_lines = [f"{unicode_codepoint(c)}\t{c}" for c in sorted_val_chars]
    blocked_chars_text = "\n".join(blocked_chars_lines) + "\n"
    blocked_chars_path.write_text(blocked_chars_text, encoding="utf-8")
    blocked_chars_sha = sha256_text(blocked_chars_text)

    # 5. Write eval/blocked_scans.txt (116 original scan SHA-256 sorted)
    sorted_val_scans = sorted(val_raw_hashes)
    blocked_scans_text = "\n".join(sorted_val_scans) + "\n"
    blocked_scans_path.write_text(blocked_scans_text, encoding="utf-8")
    blocked_scans_sha = sha256_text(blocked_scans_text)

    # 6. Write eval/d2_blocked_content_chars.txt (28 legal D2 test_unknown_content chars, annotate 孔/玉)
    uc_usable_chars = sorted((set(uc_char_counts.keys()) & src_chars) - val_chars, key=ord)
    uc_in_cp = sorted(set(uc_usable_chars) & train_chars, key=ord)
    assert len(uc_usable_chars) == 28, f"Expected 28 D2 usable content chars, got {len(uc_usable_chars)}"
    assert uc_in_cp == ["孔", "玉"], f"Expected D2 chars in CP to be ['孔', '玉'], got {uc_in_cp}"

    d2_lines = []
    for c in uc_usable_chars:
        note = "in_cp_train" if c in train_chars else "main_26"
        d2_lines.append(f"{unicode_codepoint(c)}\t{c}\t{note}")
    d2_blocked_text = "\n".join(d2_lines) + "\n"
    d2_blocked_path.write_text(d2_blocked_text, encoding="utf-8")
    d2_blocked_sha = sha256_text(d2_blocked_text)

    # 7. Write roots.example.json
    roots_example_sha = write_json(roots_example_path, build_roots_example())

    summary = {
        "profile": "no_leak_116",
        "manifests": {
            "train_dual_sha256": train_sha,
            "val_clean_bundle_sha256": val_sha,
            "val_pairs_fixed_sha256": fixed_sha,
            "dual_targets_cache_sha256": cache_sha,
        },
        "counts": {
            "cp_train_scans": 1040,
            "cp_train_pools": dict(pool_counts),
            "cp_train_has_bf": 846,
            "cp_train_has_jt": 764,
            "cp_train_chars": 651,
            "cp_train_bf_chars": 552,
            "cp_train_author_char_combos": 930,
            "val_pairs": 116,
            "val_unique_scans": 116,
            "val_unique_chars": 107,
            "val_modes": dict(mode_counts),
            "val_split_groups": dict(split_counts),
            "val_sub_groups": dict(sub_counts),
            "d1_author_pairs": 10,
            "d1_controlled_swaps": 111,
            "b1_cross_author_total": 2966,
            "b1_cross_author_same_pool": 1015,
            "b0_cross_author_total": 1771,
            "b0_cross_author_same_pool": 740,
            "src_root_glyphs": len(src_chars),
            "cp_src_overlap_identical": len(cp_ttf_files),
            "d2_blocked_content_chars": len(uc_usable_chars),
            "d2_content_main_26": len(uc_usable_chars) - len(uc_in_cp),
            "d2_content_in_cp": uc_in_cp,
        },
        "artifacts_sha256": {
            "eval/val116.jsonl": val116_sha,
            "eval/blocked_chars.txt": blocked_chars_sha,
            "eval/blocked_scans.txt": blocked_scans_sha,
            "eval/d2_blocked_content_chars.txt": d2_blocked_sha,
            "roots.example.json": roots_example_sha,
        },
        "blocked_chars": sorted_val_chars,
        "blocked_scans_count": len(sorted_val_scans),
        "d2_blocked_content_chars": uc_usable_chars,
        "cp_train_chars": sorted(train_chars, key=ord),
    }

    audit_dir.mkdir(parents=True, exist_ok=True)
    write_json(a0_audit_path, summary)
    save_shard_meta(
        out_dir,
        "a0_seal",
        a0_fp,
        summary,
        [val116_path, blocked_chars_path, blocked_scans_path, d2_blocked_path, roots_example_path],
    )
    return summary
