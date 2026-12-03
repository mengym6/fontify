"""Train only the v3 BF stage relocalizer using the frozen v2.2 pipeline."""

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import shutil
import time

import cv2
import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from calliphase_io import inputs, rows
from calliphase_metrics import accumulate, fixed_monitor, metrics
from calliphase_specialist import SpecialistPipeline, load_pipeline
from calliphase_v3 import ACCEPT, BASE_FILES, FILENAME, VERSION, RecoveryPipeline, base_hashes
from train_calliphase import digest, evaluate, groups, local_time, save_atomic


def write_json(path, obj):
    temp = path.with_suffix(".partial")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)


def identical(a, b):
    if isinstance(a, np.ndarray):
        return isinstance(b, np.ndarray) and np.array_equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(identical(v, b[k]) for k, v in a.items())
    if isinstance(a, list):
        return len(a) == len(b) and all(identical(x, y) for x, y in zip(a, b))
    return a == b


@torch.no_grad()
def paired_test(pipe, root, data):
    pipe.stage(-1)
    before, after = Counter(), Counter()
    for r in data:
        s = inputs(root, r["inputs"])
        original = pipe.base.predict(s, include_local_missing=True)
        result = pipe.predict(s, include_local_missing=True)
        for k in ("extras", "registered_regions", "missing_segments"):
            if not identical(original[k], result[k]):
                raise RuntimeError(f"{r['pair_id']}: v3 changed protected output {k}")
        for a, b in zip(original["by_ref"], result["by_ref"]):
            if "v3_review" in b:
                if not (a["status"] == "missing" and b["status"] == "matched"
                        and a["level"] == b["level"] == "BF" and a["gt_region_id"] == b["gt_region_id"]):
                    raise RuntimeError("v3 changed the wrong reference")
            elif not identical(a, b):
                raise RuntimeError("v3 changed an unrelated reference")
        accumulate(before, s, r["supervision"], original)
        accumulate(after, s, r["supervision"], result)
    return dict(pairs=len(data), frozen_v22=metrics(before), v3=metrics(after),
                identical_extra_and_local_missing_pairs=len(data))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("upstream", "base-run", "data", "hard-test", "output", "tb"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--extend-from", type=Path,
                   help="Completed v3 run; --epochs is the new cumulative total")
    a = p.parse_args()
    if min(a.epochs, a.batch, a.lr) <= 0 or not torch.cuda.is_available():
        p.error("Positive budgets and CUDA are required")
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.manual_seed(a.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    base_run = a.base_run.resolve()
    base_config = json.loads((base_run / "config.json").read_text())
    base_progress = json.loads((base_run / "progress.json").read_text())
    if base_progress["stage"] != "complete" or base_config["prediction_version"] != "v2":
        raise ValueError("Expected a completed v2 training run")
    hashes = {name: digest(a.data / name) for name in ("train.jsonl", "test.jsonl")}
    if any(v != base_config["sha256"][k] for k, v in hashes.items()):
        raise ValueError("The original train/test indexes differ from the v2 run")
    train, test = [rows(a.data / f) for f in ("train.jsonl", "test.jsonl")]
    hard = rows(a.hard_test / "test.jsonl")
    if not hard or any(r["split"] != "train" for r in train) or any(r["split"] != "test" for r in test + hard):
        raise ValueError("Invalid split")
    if {r["provenance"]["source_group"] for r in train} & {r["provenance"]["source_group"] for r in test + hard}:
        raise ValueError("Test source group leaked into training")
    ids = [r["pair_id"] for r in train + test + hard]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate or overlapping pair IDs")
    monitor = fixed_monitor(test, 60, a.seed)
    frozen = base_hashes(base_run / "weights")
    src = ("train_stage_recovery_v3.py", "calliphase_v3.py", "train_calliphase.py",
           "calliphase_io.py", "calliphase_metrics.py", "calliphase_model_io.py",
           "calliphase_correspondence.py", "calliphase_specialist.py")
    cfg = dict(version=VERSION, frozen_pipeline="v2.2", base_run=str(base_run), base_sha256=frozen,
               epochs=a.epochs, lr=a.lr, batch=a.batch, seed=a.seed, acceptance=ACCEPT,
               optimizer="Adam", lr_half_every=5, lr_floor_ratio=1/32, presence_weight=0.25, missing_class_weight=16,
               mask_loss="positive-only BCE + soft Dice", train_pairs=len(train), test_pairs=len(test),
               extra_test_pairs=len(hard), indexes=hashes, hard_test_sha256=digest(a.hard_test / "test.jsonl"),
               code={f: digest(Path(__file__).with_name(f)) for f in src},
               monitor_pair_ids=[r["pair_id"] for r in monitor], gpu=torch.cuda.get_device_name(0),
               torch=str(torch.__version__))
    weights = a.output / "weights"
    config = a.output / "config.json"
    parent_state = None
    if a.extend_from and not a.resume:
        parent = a.extend_from.resolve()
        prior = json.loads((parent / "config.json").read_text())
        finished = json.loads((parent / "progress.json").read_text())
        previous_epochs = prior.pop("epochs")
        prior.pop("continuation", None)
        if (finished["stage"] != "complete" or finished["epoch"] != previous_epochs
                or a.epochs <= previous_epochs or prior != {k: v for k, v in cfg.items() if k != "epochs"}):
            p.error("Extension requires a completed compatible v3 run and a larger cumulative epoch target")
        checkpoint = parent / "last.pt"
        parent_state = torch.load(checkpoint, map_location="cpu")
        if (parent_state["epoch"], parent_state["updates"]) != (previous_epochs, finished["updates"]):
            p.error("Parent checkpoint differs from its completion record")
        cfg["continuation"] = dict(parent=str(parent), epoch=previous_epochs, sha256=digest(checkpoint))
    a.output.mkdir(parents=True, exist_ok=a.resume)
    if a.resume:
        previous_config = json.loads(config.read_text())
        if "continuation" in previous_config:
            cfg["continuation"] = previous_config["continuation"]
        if a.extend_from and str(a.extend_from.resolve()) != cfg.get("continuation", {}).get("parent"):
            p.error("Requested parent differs from the saved run")
        if cfg != previous_config:
            raise ValueError("Cannot resume with changed inputs, source or parameters")
    else:
        weights.mkdir()
        for name in BASE_FILES:
            shutil.copyfile(base_run / "weights" / name, weights / name)
        write_json(config, cfg)
    if base_hashes(weights) != frozen:
        raise ValueError("Exported frozen weights do not match the base run")
    base = load_pipeline(a.upstream, base_run / "weights", "cuda")
    if not isinstance(base, SpecialistPipeline):
        raise ValueError("Expected v2 dual-head weights")
    pipe = RecoveryPipeline(base)
    optimizer = torch.optim.Adam(pipe.branch.parameters(), lr=a.lr)
    start = updates = 0
    if a.resume or parent_state is not None:
        state = torch.load(a.output / "last.pt", map_location="cpu") if a.resume else parent_state
        pipe.branch.load_state_dict(state["branch"])
        optimizer.load_state_dict(state["optimizer"])
        start, updates = state["epoch"], state["updates"]
    if not a.resume:
        save_atomic(dict(version=VERSION, base_sha256=frozen, branch=pipe.branch.state_dict(), epoch=start),
                    weights / FILENAME)
    status = a.output / "progress.json"
    cache = base_run / "registration_cache"
    with SummaryWriter(str(a.tb), flush_secs=5) as writer:
        if not start:
            write_json(status, dict(time=local_time(), stage="initial", epoch=0, updates=0))
            # Epoch zero reports the frozen comparator; the new branch is untrained.
            evaluate(base, a.data, monitor, writer, 0, "synthetic_monitor", 60)
        for epoch in range(start + 1, a.epochs + 1):
            began = time.monotonic()
            rng = random.Random(a.seed + epoch)
            order = train.copy()
            rng.shuffle(order)
            pipe.branch.train()
            lr = a.lr * max(1/32, 0.5 ** ((epoch - 1) // 5))
            for g in optimizer.param_groups:
                g["lr"] = lr
            total = units = queries = missing = difficult = seen = 0
            for batch in groups(order, a.batch):
                losses = []
                for row in batch:
                    fields = row["inputs"]
                    if row["supervision"]["coverage"]["BF"] == "absent":
                        continue
                    s = inputs(a.data, fields)
                    cached = cache / (row["pair_id"] + ".npz")
                    prior = None
                    if cached.exists():
                        with np.load(cached) as z:
                            prior = z["prior"]
                    item = pipe.training_loss(s, row["supervision"], rng, prior)
                    if item is not None:
                        loss, n, neg, hard_pos = item
                        losses.append(loss)
                        queries += n
                        missing += neg
                        difficult += hard_pos
                seen += len(batch)
                if not losses:
                    continue
                loss = torch.stack(losses).mean()
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite v3 loss at epoch {epoch}, row {seen}")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                updates += 1
                total += loss.item() * len(losses)
                units += len(losses)
                if updates == 1 or updates % 25 == 0:
                    writer.add_scalar("batch/v3_train_loss", total / units, updates)
                    writer.add_scalar("batch/learning_rate", lr, updates)
                    writer.flush()
                    write_json(status, dict(time=local_time(), stage="v3", epoch=epoch, pairs=seen,
                                            updates=updates, train_loss=total/units, queries=queries,
                                            missing_queries=missing, hard_positive_queries=difficult))
                    print(f"v3 {epoch}/{a.epochs} {seen}/{len(train)} updates={updates} loss={total/units:.5f}", flush=True)
            if not units:
                raise ValueError("No supervised BF queries")
            val = evaluate(pipe, a.data, monitor, writer, epoch, "synthetic_monitor", 60)
            writer.add_scalar("loss/v3_train", total / units, epoch)
            writer.flush()
            state = dict(version=VERSION, epoch=epoch, base_sha256=frozen, branch=pipe.branch.state_dict())
            save_atomic(state, weights / FILENAME)
            save_atomic(dict(state, optimizer=optimizer.state_dict(), updates=updates), a.output / "last.pt")
            rec = dict(stage="v3", epoch=epoch, updates=updates, train_loss=total/units, metrics=val,
                       duration_s=round(time.monotonic()-began, 2), queries=queries, missing_queries=missing,
                       hard_positive_queries=difficult)
            with (a.output / "epochs.jsonl").open("a") as stream:
                stream.write(json.dumps(rec) + "\n")
            write_json(status, dict(rec, time=local_time()))
        final = {}
        for domain in ("synthetic_gen", "real_gen", "new_hard"):
            part = hard if domain == "new_hard" else [r for r in test if r["domain"] == domain]
            final[domain] = paired_test(pipe, a.hard_test if domain == "new_hard" else a.data, part)
            for k, value in final[domain]["v3"].items():
                writer.add_scalar("final/"+domain+"/"+k, value, a.epochs)
        write_json(a.output / "final_test.json", final)
        write_json(status, dict(time=local_time(), stage="complete", epoch=a.epochs, updates=updates))
        print("Finished v3 training and paired original + hard tests", flush=True)


if __name__ == "__main__":
    main()
