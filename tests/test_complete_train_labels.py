"""Preserve the split and RGB targets while filling either missing annotation side."""
import json
from pathlib import Path

from test_dual_data import write_records
from tools.build_dual_manifest import merge_records
from tools.build_dual_targets import build_cache
from tools.complete_train_labels import complete
from util.dual_targets import load_cached_targets


def test_training_membership_and_donor_coco_names(tmp_path):
    # Equal scans with different BF/JT filenames. Neither donor is a new member.
    bf = write_records(tmp_path, "W", "BF", ["A", "B"])
    jt = write_records(tmp_path, "W", "JT", ["AliasA", "AliasB"])
    old, _ = merge_records([bf[0], jt[1]], tmp_path)
    # Remove optional text / denoised output on the JT donor of A. Its actual
    # component label survives, and A's BF target still provides native text.
    ann = tmp_path / jt[0]["annotation_path"]
    coco = json.loads(ann.read_text())
    text = next(c["id"] for c in coco["categories"] if c["name"] == "text")
    coco["annotations"] = [a for a in coco["annotations"] if not
                           (a["image_id"] == 1 and a["category_id"] == text)]
    ann.write_text(json.dumps(coco))
    (tmp_path / jt[0]["target_path"]).unlink()
    new = complete(tmp_path, old)
    assert [r["target_path"] for r in new] == [r["target_path"] for r in old]
    assert [r["image_path"] for r in new] == [r["image_path"] for r in old]
    assert all(r["pool_type"] == "dual" for r in new)
    assert all(a["pool_type"] != "dual" for a in old)
    a = next(r for r in new if r["target_path"] == bf[0]["target_path"])
    b = next(r for r in new if r["target_path"] == jt[1]["target_path"])
    assert Path(a["jt_target_path"]).name == "AliasA.png"
    assert a["jt_text_annotation_path"] == bf[0]["annotation_path"]
    assert Path(b["bf_original_path"]).name == "B.png"
    assert b["bf_semantic_mask_path"] == bf[1]["semantic_mask_path"]
    cache = tmp_path/"cache"
    build_cache(tmp_path, new, cache)
    assert "fallback" in json.loads((cache/"metadata.json").read_text())["text_source"]
    assert all(load_cached_targets(cache, r)["regions"].any() for r in new)
    assert complete(tmp_path,new)==new


def test_same_name_other_scan_is_not_a_match(tmp_path):
    bf = write_records(tmp_path,"W","BF",["A"])
    write_records(tmp_path,"W","JT",["A"])
    from PIL import Image
    q=tmp_path/"font/train/new/WJT/images/A.png"
    im=Image.open(q).convert("RGB")
    im.putpixel((0,0),(99,99,99));im.save(q)
    old,_ = merge_records(bf,tmp_path)
    assert complete(tmp_path,old)==old
