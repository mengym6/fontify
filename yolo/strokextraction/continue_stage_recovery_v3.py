"""Continue the v3 branch and test at epochs 20/30/40 with validation-only early stopping."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import cv2
import torch
from torch.utils.tensorboard import SummaryWriter

from calliphase_io import rows
from calliphase_specialist import load_pipeline
from train_calliphase import digest, local_time
from train_stage_recovery_v3 import paired_test, write_json

NODES = (20, 30, 40)
PATIENCE = 2


def read(path):
    return json.loads(path.read_text())


def ranking(paired):
    # Pixelwise invariant violations fail paired_test. Protect genuinely missing IDs first.
    m = paired["v3"]
    return -m.get("v3/true_missing_reopened", 0), m.get("v3/restored_iou50", 0)


def checked_validation(a):
    validation = rows(a.validation / "validation.jsonl")
    training = rows(a.data / "train.jsonl")
    held_out = []
    for root, name in ((a.data, "test.jsonl"), (a.hard_test, "test.jsonl"), (a.data, "challenge.jsonl")):
        held_out.extend((root, r) for r in rows(root / name))
    occupied = {r["pair_id"] for r in training} | {r["pair_id"] for _, r in held_out}
    test_groups = {r["provenance"]["source_group"] for _, r in held_out}
    used_targets = {digest(p) for p in (
        {a.data / r["inputs"]["target_image"] for r in training}
        | {root / r["inputs"]["target_image"] for root, r in held_out})}
    for r in validation:
        img = digest(a.validation / r["inputs"]["target_image"])
        if (r["split"] != "train" or r["provenance"].get("augmentation_batch") != "20261203-hard"
                or r["pair_id"] in occupied or img in used_targets or r["provenance"]["source_group"] in test_groups):
            raise ValueError(f"Validation overlap or unexpected provenance: {r['pair_id']}")
        occupied.add(r["pair_id"])
        used_targets.add(img)
    if not validation:
        raise ValueError("Empty stopping set")
    return validation


def set_best(directory, run):
    link = directory / "best_weights"
    if link.exists() and not link.is_symlink():
        raise FileExistsError(link)
    tmp = directory / ".best_weights.tmp"
    tmp.unlink(missing_ok=True)
    tmp.symlink_to(os.path.relpath(run / "weights", directory), target_is_directory=True)
    os.replace(tmp, link)


def train_segment(a, parent, run, epoch):
    cmd = [sys.executable, str(Path(__file__).with_name("train_stage_recovery_v3.py")),
           "--upstream", str(a.upstream), "--base-run", str(a.base_run), "--data", str(a.data),
           "--hard-test", str(a.hard_test), "--output", str(run), "--tb", str(a.tb),
           "--extend-from", str(parent), "--epochs", str(epoch)]
    if run.exists():
        cfg = read(run / "config.json")
        if (cfg["epochs"] != epoch or cfg["continuation"]["sha256"] != digest(parent / "last.pt")
                or cfg["continuation"]["parent"] != str(parent.resolve())):
            raise ValueError("Existing segment has a different checkpoint lineage")
        if (run / "progress.json").is_file() and read(run / "progress.json")["stage"] == "complete":
            if not (run / "final_test.json").is_file():
                raise FileNotFoundError(run / "final_test.json")
            return
        if not (run / "last.pt").is_file():
            # Interrupted before the first new epoch: restart at the verified parent.
            tmp = run / "last.pt.partial"
            shutil.copyfile(parent / "last.pt", tmp)
            tmp.replace(run / "last.pt")
        cmd.append("--resume")
    subprocess.run(cmd, check=True)
    if read(run / "progress.json")["epoch"] != epoch:
        raise RuntimeError("Did not reach requested milestone")


def execute(a):
    parent_cfg = read(a.parent / "config.json")
    if (parent_cfg["epochs"] != 10 or read(a.parent / "progress.json")["stage"] != "complete"
            or parent_cfg["base_run"] != str(a.base_run.resolve())):
        raise ValueError("Expected the completed ten-epoch v3 parent")
    validation = checked_validation(a)
    policy = dict(nodes=list(NODES), patience=PATIENCE, parent=str(a.parent.resolve()),
                  parent_checkpoint=digest(a.parent / "last.pt"), validation_pairs=len(validation),
                  validation_sha256=digest(a.validation / "validation.jsonl"),
                  rank=["minimize true_missing_reopened", "maximize restored_iou50"],
                  code_sha256=digest(Path(__file__)), tb=str(a.tb.resolve()))
    plan = a.output / "policy.json"
    if plan.is_file() and read(plan) != policy:
        raise ValueError("Existing schedule has a different policy")
    write_json(plan, policy)
    history = []
    best_rank = None
    stale = 0
    parent = a.parent
    for epoch in (10, *NODES):
        run = a.parent if epoch == 10 else a.output / f"epoch_{epoch:03d}"
        if epoch != 10:
            write_json(a.output / "status.json", dict(stage="training", target_epoch=epoch, run=str(run),
                       best_epoch=best_epoch, stale=stale, history=history, time=local_time()))
            train_segment(a, parent, run, epoch)
            if not (run / "local_challenge.json").is_file():
                tmp = run / "local_challenge.partial.json"
                subprocess.run([sys.executable, str(Path(__file__).with_name("evaluate_local_edits.py")),
                                "--upstream", str(a.upstream), "--weights", str(run / "weights"),
                                "--data", str(a.data), "--out", str(tmp), "--registration-drift",
                                "--tb", str(a.tb), "--step", str(epoch)], check=True)
                tmp.replace(run / "local_challenge.json")
        report = a.output / f"validation_{epoch:03d}.json"
        checkpoint_sha = digest(run / "last.pt")
        write_json(a.output / "status.json", dict(stage="validation", target_epoch=epoch, history=history,
                                                   time=local_time()))
        if report.is_file():
            payload = read(report)
            if payload["checkpoint_sha256"] != checkpoint_sha or payload["validation_sha256"] != policy["validation_sha256"]:
                raise ValueError("Stale validation snapshot")
            scores = payload["scores"]
        else:
            pipe = load_pipeline(a.upstream, run / "weights", "cuda")
            scores = paired_test(pipe, a.validation, validation)
            del pipe
            write_json(report, dict(checkpoint_sha256=checkpoint_sha,
                                    validation_sha256=policy["validation_sha256"], scores=scores))
        score = ranking(scores)
        if best_rank is None or score > best_rank:
            best_rank, best_epoch, stale = score, epoch, 0
            set_best(a.output, run)
        else:
            stale += 1
        info = dict(epoch=epoch, false_reopen=-score[0], correct_localization=score[1],
                    best_epoch=best_epoch, stale=stale)
        history.append(info)
        print("Validation:", json.dumps(info), flush=True)
        with SummaryWriter(str(a.tb)) as writer:
            for key, value in info.items():
                if key != "epoch":
                    writer.add_scalar("early_stopping/" + key, value, epoch)
        if stale >= PATIENCE or epoch == NODES[-1]:
            stage = "early_stopped" if stale >= PATIENCE and epoch < NODES[-1] else "complete"
            write_json(a.output / "status.json", dict(stage=stage, last_epoch=epoch, best_epoch=best_epoch,
                       history=history, time=local_time()))
            return
        parent = run


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("upstream", "base-run", "parent", "data", "hard-test", "validation", "output", "tb"):
        p.add_argument("--" + key, type=Path, required=True)
    a = p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    a.output.mkdir(parents=True, exist_ok=True)
    with (a.output / ".controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute(a)
