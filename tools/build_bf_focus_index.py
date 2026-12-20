"""Build zero-leakage P2 targeted BF stage focus index (`bf_focus_index.jsonl`) from training BF annotations only.

Implements Fontify v9 Quality v3 Spec §6.2:
  - Reads ONLY training BF records (`train_json_dual_complete/train_dual.json` where `has_bf=True`),
    their sealed NPY layer/annotation mapping in `dual_targets_complete/metadata.json`, training
    COCO BF annotations, and training 448x448 GT images.
  - NEVER reads validation targets, validation predictions, or failure rankings. If
    `val_pairs_fixed_clean.json` is present alongside the training data, runs a read-only
    disjointness assertion confirming zero overlap with the 116 validation scans.
  - Emits one JSONL row per training BF layer with:
      record_id / annotation_id / layer_id / stroke / stage / tags / rule_version
    plus layer skeleton/thin-stroke/adhesion diagnostics and a summary report with 20 deterministic
    audit examples per tag.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import random
import sys
from typing import Any, Mapping

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from util.calli_labels import BF_CLASSES, normalize_category
from util.runb_data import NO_LEAK_ROOT

RULE_VERSION = "p2_focus_v1"
FOCUS_TAGS = ("pie_na_end", "tip_hook_turn", "thin_stroke", "adhesion_risk")
DEFAULT_ACTIVE_FOCUS_TAGS = ("pie_na_end", "tip_hook_turn", "thin_stroke")
_CONN8 = np.ones((3, 3), dtype=np.int8)
_BEIJING_TZ = timezone(timedelta(hours=8))


def _load_coco_ann_categories(root: Path, ann_rel: str, cache: dict[str, dict[int, str]]) -> dict[int, str]:
    if ann_rel not in cache:
        raw = json.loads((root / ann_rel).read_text(encoding="utf-8"))
        cats = {int(c["id"]): normalize_category(str(c["name"])) for c in raw["categories"]}
        cache[ann_rel] = {int(a["id"]): cats[int(a["category_id"])] for a in raw["annotations"]}
    return cache[ann_rel]


def _classify_tags(
    stroke: str,
    stage: str,
    *,
    layer_thin_px: int,
    thin_frac: float,
    adhesion_gap_px: int,
    thin_min_px: int,
    thin_min_frac: float,
    adhesion_min_px: int,
) -> list[str]:
    tags: list[str] = []
    if stroke in ("撇", "捺") and stage == "收笔":
        tags.append("pie_na_end")
    elif stage in ("起笔", "收笔") or ("钩" in stroke) or ("折" in stroke):
        tags.append("tip_hook_turn")
    if layer_thin_px >= int(thin_min_px) and thin_frac >= float(thin_min_frac):
        tags.append("thin_stroke")
    if adhesion_gap_px >= int(adhesion_min_px):
        tags.append("adhesion_risk")
    return tags


def assert_zero_val_leakage(data_root: Path, indexed_records: list[Mapping[str, Any]]) -> dict[str, Any]:
    """Defensive read-only check verifying zero overlap with val_pairs_fixed_clean.json if present."""
    fixed_path = data_root / "val_pairs_fixed_clean.json"
    if not fixed_path.is_file():
        return {"checked": False, "reason": "val_pairs_fixed_clean.json_absent"}
    raw_val = json.loads(fixed_path.read_text(encoding="utf-8"))
    val_targets = set(raw_val.keys()) | {
        str(v["target_path"]) for v in raw_val.values() if isinstance(v, Mapping) and "target_path" in v
    }
    idx_targets = {str(r["target_path"]) for r in indexed_records}
    overlap = sorted(idx_targets & val_targets)
    if overlap:
        raise ValueError(f"Zero-leakage violation: {len(overlap)} validation targets in BF focus index: {overlap[:5]}")
    return {
        "checked": True,
        "n_val_targets_checked": len(val_targets),
        "overlap_count": 0,
    }


def build_bf_focus_index(
    data_root: Path | str,
    *,
    thin_width_px: float = 8.0,
    thin_min_px: int = 4,
    thin_min_frac: float = 0.10,
    adhesion_max_gap_px: float = 6.0,
    adhesion_min_px: int = 8,
    rule_version: str = RULE_VERSION,
    audit_sample_per_tag: int = 20,
    audit_seed: int = 20261212,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Derive per-layer BF focus index rows and audit summary strictly from training BF records."""
    from scipy import ndimage as ndi
    from skimage.morphology import skeletonize

    root = Path(data_root)
    train_path = root / "train_json_dual_complete/train_dual.json"
    meta_path = root / "dual_targets_complete/metadata.json"
    train_rows = json.loads(train_path.read_text(encoding="utf-8"))
    cache_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    audit_records = cache_meta["bf_coordinate_audit"]["records"]

    bf_rows = [r for r in train_rows if r.get("has_bf")]
    leakage_audit = assert_zero_val_leakage(root, bf_rows)

    coco_cache: dict[str, dict[int, str]] = {}
    out_rows: list[dict[str, Any]] = []

    tag_layer_counts: Counter[str] = Counter()
    tag_record_sets: dict[str, set[str]] = defaultdict(set)
    tag_by_author: dict[str, Counter[str]] = defaultdict(Counter)
    stroke_stage_counts: Counter[str] = Counter()

    for rec in bf_rows:
        rec_id = str(rec["record_id"])
        target_rel = str(rec["target_path"])
        mask_rel = str(rec["bf_semantic_mask_path"])
        ann_rel = str(rec.get("bf_annotation_path") or rec["annotation_path"])
        author = str(rec.get("calligrapher", ""))
        char = str(rec.get("character", ""))

        ann_map = _load_coco_ann_categories(root, ann_rel, coco_cache)
        ann_ids = list(audit_records[target_rel]["annotation_ids"])
        layers = np.load(root / mask_rel, allow_pickle=False)
        if layers.ndim != 3 or layers.shape[0] != len(ann_ids):
            raise ValueError(
                f"BF layer/annotation count mismatch for {rec_id}: layers={layers.shape}, ids={len(ann_ids)}"
            )

        with Image.open(root / target_rel) as im:
            gray = np.asarray(im.convert("L"))
        if gray.shape != layers.shape[1:]:
            raise ValueError(f"GT shape {gray.shape} differs from BF layers {layers.shape[1:]} for {rec_id}")
        gt_ink = gray < 128

        # Training GT skeleton & local diameter (exact same definition as util/v9_morphology.py).
        skel = skeletonize(gt_ink).astype(bool)
        diam = 2.0 * ndi.distance_transform_edt(gt_ink)
        thin_skel = skel & (diam < float(thin_width_px))

        # Connected components of GT ink so touching/intersecting/ligature strokes are strictly excluded
        # from `adhesion_risk` (only narrow white gaps between disconnected components qualify).
        comp_lab, n_comp = ndi.label(gt_ink, structure=_CONN8)

        for layer_id, ann_id in enumerate(ann_ids):
            if int(ann_id) not in ann_map:
                raise KeyError(f"Annotation ID {ann_id} missing in {ann_rel} for {rec_id}")
            cat = ann_map[int(ann_id)]
            if cat not in BF_CLASSES or "-" not in cat:
                raise ValueError(f"Unexpected BF category {cat!r} for {rec_id} ann={ann_id}")
            stroke, stage = cat.split("-", 1)
            stroke_stage_counts[cat] += 1

            lm = layers[layer_id] > 0
            layer_skel_px = int((skel & lm).sum())
            layer_thin_px = int((thin_skel & lm).sum())
            thin_frac = float(layer_thin_px / layer_skel_px) if layer_skel_px > 0 else 0.0

            adhesion_gap_px = 0
            if n_comp >= 2:
                layer_ink = gt_ink & lm
                if layer_ink.any():
                    my_comps = np.unique(comp_lab[layer_ink])
                    my_comps = my_comps[my_comps > 0]
                    if my_comps.size > 0 and my_comps.size < n_comp:
                        other_ink = gt_ink & ~np.isin(comp_lab, my_comps)
                        if other_ink.any():
                            d_other = ndi.distance_transform_edt(~other_ink)
                            adhesion_gap_px = int(
                                (layer_ink & (d_other > 1.0) & (d_other <= float(adhesion_max_gap_px))).sum()
                            )

            tags = _classify_tags(
                stroke,
                stage,
                layer_thin_px=layer_thin_px,
                thin_frac=thin_frac,
                adhesion_gap_px=adhesion_gap_px,
                thin_min_px=thin_min_px,
                thin_min_frac=thin_min_frac,
                adhesion_min_px=adhesion_min_px,
            )
            for t in tags:
                tag_layer_counts[t] += 1
                tag_record_sets[t].add(rec_id)
                tag_by_author[t][author] += 1

            out_rows.append(
                {
                    "record_id": rec_id,
                    "calligrapher": author,
                    "character": char,
                    "target_path": target_rel,
                    "annotation_id": int(ann_id),
                    "layer_id": int(layer_id),
                    "stroke": stroke,
                    "stage": stage,
                    "category": cat,
                    "tags": tags,
                    "layer_skel_px": layer_skel_px,
                    "thin_skel_px": layer_thin_px,
                    "thin_frac": round(thin_frac, 6),
                    "adhesion_gap_px": adhesion_gap_px,
                    "rule_version": str(rule_version),
                }
            )

    # Deterministic 20-example audit slices per tag (sorted by thin_frac desc for thin_stroke).
    rng = random.Random(int(audit_seed))
    audit_samples: dict[str, list[dict[str, Any]]] = {}
    for t in FOCUS_TAGS:
        matched = [r for r in out_rows if t in r["tags"]]
        if t == "thin_stroke":
            matched.sort(key=lambda r: (-r["thin_frac"], -r["thin_skel_px"], r["record_id"], r["layer_id"]))
            picked = matched[: int(audit_sample_per_tag)]
        else:
            if len(matched) <= int(audit_sample_per_tag):
                picked = matched
            else:
                idxs = sorted(rng.sample(range(len(matched)), int(audit_sample_per_tag)))
                picked = [matched[i] for i in idxs]
        audit_samples[t] = [
            {
                "record_id": r["record_id"],
                "calligrapher": r["calligrapher"],
                "character": r["character"],
                "target_path": r["target_path"],
                "annotation_id": r["annotation_id"],
                "layer_id": r["layer_id"],
                "category": r["category"],
                "tags": r["tags"],
                "thin_frac": r["thin_frac"],
                "thin_skel_px": r["thin_skel_px"],
                "adhesion_gap_px": r["adhesion_gap_px"],
            }
            for r in picked
        ]

    tagged_records = {r["record_id"] for r in out_rows if r["tags"]}
    active_default_records = {
        r["record_id"] for r in out_rows if any(t in DEFAULT_ACTIVE_FOCUS_TAGS for t in r["tags"])
    }
    summary = {
        "schema": "fontify-v9-bf-focus-index-summary-v1",
        "created_at_utc8": datetime.now(_BEIJING_TZ).strftime("%Y-%m-%d %H:%M:%S"),
        "rule_version": str(rule_version),
        "data_root": str(root.resolve()),
        "zero_leakage_audit": leakage_audit,
        "params": {
            "thin_width_px": float(thin_width_px),
            "thin_min_px": int(thin_min_px),
            "thin_min_frac": float(thin_min_frac),
            "adhesion_max_gap_px": float(adhesion_max_gap_px),
            "adhesion_min_px": int(adhesion_min_px),
            "default_active_tags": list(DEFAULT_ACTIVE_FOCUS_TAGS),
        },
        "counts": {
            "n_bf_train_records": len(bf_rows),
            "n_total_layers": len(out_rows),
            "n_layers_with_any_tag": sum(1 for r in out_rows if r["tags"]),
            "n_records_with_any_tag": len(tagged_records),
            "n_records_with_default_active_tags": len(active_default_records),
            "by_tag_layers": {t: int(tag_layer_counts[t]) for t in FOCUS_TAGS},
            "by_tag_records": {t: len(tag_record_sets[t]) for t in FOCUS_TAGS},
            "by_tag_author_layers": {
                t: dict(sorted(tag_by_author[t].items())) for t in FOCUS_TAGS
            },
        },
        "adhesion_note": (
            "adhesion_risk detects 1-6px narrow white gaps between disconnected GT ink components "
            "(strictly excluding intersecting/ligature strokes); enclosed internal gaps within one "
            "connected component are not flagged. Disabled in default --bf-focus-tags until 20-sample "
            "visual audit confirms gap precision."
        ),
        "audit_samples_per_tag": audit_samples,
    }
    return out_rows, summary


def load_bf_focus_index(
    path: Path | str,
    *,
    allowed_tags: tuple[str, ...] | list[str] | set[str] | None = DEFAULT_ACTIVE_FOCUS_TAGS,
) -> dict[str, dict[str, list[int]]]:
    """Load `bf_focus_index.jsonl` into `{record_id: {tag: [layer_id, ...]}}`."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"BF focus index not found: {p}")
    tag_filter = set(allowed_tags) if allowed_tags is not None else None
    mapping: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    seen_rec_layer: set[tuple[str, int]] = set()
    with p.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            rec_id = str(row["record_id"])
            layer_id = int(row["layer_id"])
            if (rec_id, layer_id) in seen_rec_layer:
                raise ValueError(f"Duplicate (record_id, layer_id)=({rec_id}, {layer_id}) at line {line_no}")
            seen_rec_layer.add((rec_id, layer_id))
            for tag in row.get("tags") or ():
                t = str(tag)
                if tag_filter is None or t in tag_filter:
                    if layer_id not in mapping[rec_id][t]:
                        mapping[rec_id][t].append(layer_id)
    return {rid: {t: sorted(lids) for t, lids in tmap.items() if lids} for rid, tmap in mapping.items() if tmap}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, default=NO_LEAK_ROOT)
    p.add_argument(
        "--output",
        type=Path,
        default=Path("codex_help/泛化实验/生成质量_v3/bf_focus_index.jsonl"),
        help="Output JSONL index path (kept outside sealed v9_0 release dir)",
    )
    p.add_argument(
        "--summary-output",
        type=Path,
        default=None,
        help="Optional summary JSON path (default: <output stem>_summary.json)",
    )
    p.add_argument("--thin-width-px", type=float, default=8.0)
    p.add_argument("--thin-min-px", type=int, default=4)
    p.add_argument("--thin-min-frac", type=float, default=0.10)
    p.add_argument("--adhesion-max-gap-px", type=float, default=6.0)
    p.add_argument("--adhesion-min-px", type=int, default=8)
    p.add_argument("--rule-version", type=str, default=RULE_VERSION)
    p.add_argument("--audit-sample-per-tag", type=int, default=20)
    p.add_argument("--audit-seed", type=int, default=20261212)
    return p.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    rows, summary = build_bf_focus_index(
        args.data_root,
        thin_width_px=args.thin_width_px,
        thin_min_px=args.thin_min_px,
        thin_min_frac=args.thin_min_frac,
        adhesion_max_gap_px=args.adhesion_max_gap_px,
        adhesion_min_px=args.adhesion_min_px,
        rule_version=args.rule_version,
        audit_sample_per_tag=args.audit_sample_per_tag,
        audit_seed=args.audit_seed,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n")
    sum_path = args.summary_output or args.output.with_name(args.output.stem + "_summary.json")
    sum_path.parent.mkdir(parents=True, exist_ok=True)
    sum_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(
        f"Built {args.output} ({len(rows)} layers across {summary['counts']['n_bf_train_records']} BF records); "
        f"tags={summary['counts']['by_tag_layers']}, records_by_tag={summary['counts']['by_tag_records']}, "
        f"zero_leakage={summary['zero_leakage_audit']}"
    )


if __name__ == "__main__":
    main()
