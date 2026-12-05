"""Project completed v1 dashboard epochs into the v2 layout without editing any original event."""

import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import torch
from tensorboard.backend.event_processing.event_file_loader import RawEventFileLoader
from tensorboard.compat.proto.event_pb2 import Event
from torch.utils.data import default_collate
from torch.utils.tensorboard import SummaryWriter

from data.dual_dataset import DualDataset
from stroke_extraction import V3_TEACHER_SHA256, weight_files
from stroke_extraction.regions import FrozenStrokeRegions
from tools.dual_view_protocol import hash_files
from util.masking_generator import MaskingGenerator
from util.runb_data import validation_files
from util.v7_dashboard import DASHBOARD, TRAIN_SLOTS, TRAIN_TAG, HISTORICAL_L1, add_png
from util.v7_stroke_card import archived_prediction, validation_card


def read_history(logs, epochs):
    result = {ep: {"train": None, "val": {}} for ep in epochs}
    for f in sorted(Path(logs).glob("events.out.tfevents.*")):
        for record in RawEventFileLoader(str(f)).Load():
            ev = Event.FromString(record)
            for v in ev.summary.value:
                if not v.HasField("image"):
                    continue
                if v.tag == "train/sample" and ev.step in result:
                    result[ev.step]["train"] = (v.image.encoded_image_string, ev.wall_time)
                elif v.tag.startswith("epoch:") and v.tag.endswith("/validation"):
                    epoch = int(v.tag.split(":", 1)[1].split("/", 1)[0])
                    if epoch in result:
                        result[epoch]["val"][ev.step] = (v.image.encoded_image_string, ev.wall_time)
    return result


def worker_init(root, weights, threads):
    global DATA, TEACHER, ROWS
    torch.set_num_threads(threads)
    cv2.setNumThreads(1)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    DATA = DualDataset(
        root,
        validation_files(root),
        root / "dual_targets_complete",
        MaskingGenerator((56, 28), 784, max_num_patches=392),
        is_train=False,
        fixed_pair_path=root / "val_pairs_fixed_clean.json",
        stroke_references=True,
    )
    TEACHER = FrozenStrokeRegions(weights, root, bf_only=True)
    ROWS = {}


@torch.no_grad()
def write_epoch(work):
    epoch, saved, root, dest = work
    if saved["train"] is None or sorted(saved["val"]) != list(range(40)):
        raise ValueError(f"Incomplete original images for epoch {epoch}")
    report = json.loads((root / "epochs" / f"epoch-{epoch:03d}.json").read_text())
    name = f"events.out.tfevents.0000000000.history-{epoch:05d}"
    if (dest / name).is_file():
        return epoch
    # Publish closed files atomically. Their names sort before files of the resumed run.
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".v7-history-") as temp:
        with SummaryWriter(temp) as writer:
            blob, wall = saved["train"]
            writer.add_scalar("train/total", report["train_loss"], epoch, walltime=wall)
            writer.add_scalar(HISTORICAL_L1, report["validation"]["loss"], epoch, walltime=wall)
            add_png(writer, TRAIN_TAG, blob, epoch * TRAIN_SLOTS, wall)
            for step, (raw, when) in sorted(saved["val"].items()):
                if step not in ROWS:
                    ROWS[step] = default_collate([DATA[2 * step]])
                row = ROWS[step]
                pred = archived_prediction(raw, row)
                frame = validation_card(row, 0, pred, TEACHER, 16, epoch, archived=True)
                add_png(writer, f"epoch:{epoch:03d}/validation", frame, step, when)
        files = list(Path(temp).glob("events.out.tfevents.*"))
        if len(files) != 1:
            raise RuntimeError("expected a single history event file")
        files[0].replace(dest / name)
    print(
        f"historical epoch {epoch}: 1 original train image, 40 detailed validation cards",
        flush=True,
    )
    return epoch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--run-dir", type=Path, required=True, help="v7 directory with epochs/ and logs/"
    )
    p.add_argument("--data", type=Path, default=Path("fontdata_runb_reviewed"))
    p.add_argument("--teacher", type=Path, default=Path("stroke_extraction/weights_v3_ep30"))
    p.add_argument("--through", type=int, required=True, help="last zero-based legacy epoch")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--threads", type=int, default=2)
    args = p.parse_args()
    if hash_files(weight_files(args.teacher)) != V3_TEACHER_SHA256:
        raise ValueError("unexpected v3 teacher bundle")
    output = args.run_dir / DASHBOARD
    output.mkdir(exist_ok=True, parents=True)
    wanted = [
        e
        for e in range(args.through + 1)
        if not (output / f"events.out.tfevents.0000000000.history-{e:05d}").exists()
    ]
    if not wanted:
        return
    history = read_history(args.run_dir / "logs", wanted)
    jobs = [(ep, history[ep], args.run_dir, output) for ep in wanted]
    with mp.get_context("spawn").Pool(
        args.workers, worker_init, (args.data, args.teacher, args.threads)
    ) as pool:
        for _ in pool.imap_unordered(write_epoch, jobs, chunksize=1):
            pass


if __name__ == "__main__":
    main()
