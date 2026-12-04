"""The published JSON fixes training membership and evaluation identities."""
import hashlib
import json
from pathlib import Path

import pytest

from util.runb_data import REVIEWED_ROOT, fixed_counts, validation_files


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / REVIEWED_ROOT


def test_fixed_split_and_ordered_manifest():
    fixed = DATA / "val_pairs_fixed_clean.json"
    pairs = json.loads(fixed.read_text())
    queries = [r["target_path"] for f in validation_files(DATA) for r in json.loads(f.read_text())]
    assert len(queries) == len(set(queries)) == len(pairs) == 229
    assert set(queries) == set(pairs)
    assert fixed_counts(fixed) == (133, 96)
    train = DATA / "train_json_dual_complete/train_dual.json"
    assert hashlib.sha256(train.read_bytes()).hexdigest() == (
        "1e50d03d4b47023c2671a0acba3329230a0d7319c0d586c6c2fb1810d839c43b"
    )


def test_referenced_coco_and_cache_json_are_present():
    rows = json.loads((DATA / "train_json_dual_complete/train_dual.json").read_text())
    coco = {value for row in rows for key, value in row.items()
            if key.endswith("annotation_path") and isinstance(value, str)}
    assert len(coco) == 18 and all((DATA / path).is_file() for path in coco)
    cache = DATA / "dual_targets_complete"
    meta = json.loads((cache / "metadata.json").read_text())
    assert meta["index_sha256"] == hashlib.sha256((cache / "index.json").read_bytes()).hexdigest()


def test_unregistered_subset_cannot_use_the_published_reference(tmp_path):
    f = tmp_path / "fixed.json"
    f.write_text("{}")
    with pytest.raises(ValueError, match="approved fixed validation split"):
        fixed_counts(f)
