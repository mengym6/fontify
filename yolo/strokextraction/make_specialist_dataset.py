"""Mix all v9 training pairs with unique local edits, retaining the original test protocols."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory


def read_index(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def build(base, edits, output):
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        staged = Path(temporary) / output.name
        staged.mkdir()
        for path in (base / "images", base / "classes.json", base / "sources.jsonl",
                     base / "test.jsonl", edits / "edits", edits / "challenge.jsonl"):
            path = path.absolute()
            if not path.exists():
                raise FileNotFoundError(path)
            (staged / path.name).symlink_to(os.path.relpath(path, output.absolute()))
        test_ids, test_groups = set(), set()
        for name in ("test.jsonl", "challenge.jsonl"):
            source = base if name == "test.jsonl" else edits
            for row in read_index(source / name):
                if row["split"] != "test":
                    raise ValueError(f"Unexpected test split in {name}")
                test_ids.add(row["pair_id"])
                test_groups.add(row["provenance"]["source_group"])
        seen = {}
        replay = 0
        with (staged / "train.jsonl").open("w", encoding="utf-8") as stream:
            for source in (base, edits):
                for row in read_index(source / "train.jsonl"):
                    key = row["pair_id"]
                    if (row["split"] != "train" or key in test_ids or
                            row["provenance"]["source_group"] in test_groups):
                        raise ValueError(f"Train/test split conflict for {key}")
                    if key in seen:
                        if row != seen[key]:
                            raise ValueError(f"Conflicting annotations for {key}")
                        replay += 1
                        continue
                    seen[key] = row
                    for field in ("gt_image", "target_image"):
                        path = source / row["inputs"][field]
                        # The new root reuses the same images/ and edits/ namespaces.
                        new_path = (edits if row["inputs"][field].startswith("edits/") else base)
                        if not path.samefile(new_path / row["inputs"][field]):
                            raise ValueError(f"Incompatible image roots for {key}")
                    stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        staged.rename(output)
    return len(seen), replay


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--edits", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    unique, replay = build(args.base.resolve(), args.edits.resolve(), args.output.resolve())
    print(f"{unique} training rows; skipped {replay} identical replay rows")
