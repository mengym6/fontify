"""Fine-tune reproduced SDNet, SegNet and ExtractNet sequentially on paired CalliPhase data."""

import argparse
from collections import Counter
from datetime import datetime, timezone, timedelta
import hashlib
import json
from pathlib import Path
import random
import shutil
import time

import cv2
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.tensorboard import SummaryWriter

from calliphase_io import inputs, novel_ink, preview, rows
from calliphase_metrics import accumulate, fixed_monitor, metrics
from calliphase_model_io import PairPipeline
from calliphase_specialist import FORMAT, SpecialistPipeline, load_pipeline

STAGES = ("SDNet", "SegNet", "ExtractNet")
FILES = ("sdnet_model.pth", "model.pth", "model_extract.pth")
DECAY = (10, 2, 5)


def local_time():
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def save_atomic(data, dest):
    temp = dest.with_suffix(".partial")
    torch.save(data, temp)
    temp.replace(dest)


def groups(items, size):
    # Avoid a singleton final image batch in the SegNet pooled BatchNorm layer.
    start = 0
    while start < len(items):
        stop = min(start + size, len(items))
        if len(items) - stop == 1:
            stop += 1
        yield items[start:stop]
        start = stop


def get_prior(pipe, sample, row, cache):
    if not len(sample["bf_indices"]):
        return sample["anchors"][:0].astype(np.float32)
    if cache is None:
        return pipe.priors(sample)
    path = cache / (row["pair_id"] + ".npz")
    if path.exists():
        with np.load(path) as f:
            return f["prior"]
    warped = pipe.priors(sample)
    tmp = path.with_suffix(".partial.npz")
    np.savez_compressed(tmp, prior=warped)
    tmp.replace(path)
    return warped


def losses(pipe, data, batch, stage, content, cache):
    if stage == 0:
        pairs = [(inputs(data, r["inputs"]), r["supervision"]) for r in batch]
        yield pipe.registration_loss(pairs, content), len(batch)
    elif stage == 1:
        pairs = []
        for r in batch:
            s = inputs(data, r["inputs"])
            pairs.append((s, r["supervision"], get_prior(pipe, s, r, cache)))
        loss = pipe.segmentation_loss(pairs)
        if loss is not None:
            yield loss, len(batch)
    else:
        for r in batch:
            s = inputs(data, r["inputs"])
            warped = get_prior(pipe, s, r, cache)
            if isinstance(pipe, SpecialistPipeline):
                yield from pipe.reference_losses(s, r["supervision"], warped)
                continue
            props = novel_ink(s)
            packed, cuts = pipe.extraction_inputs(s, warped, props)
            if packed is None:
                continue
            indices, target = pipe.extraction_targets(s, r["supervision"], cuts, props)
            for start in range(0, len(indices), 8):
                ids = indices[start : start + 8]
                pred = pipe.net.extract_net(*(v[ids] for v in packed))
                yield F.binary_cross_entropy_with_logits(pred, target[start : start + 8]), len(ids)


@torch.no_grad()
def evaluate(pipe, data, subset, writer, epoch, prefix, image_count=0):
    pipe.stage(-1)
    stats = Counter()
    for step, r in enumerate(subset):
        s = inputs(data, r["inputs"])
        pred = pipe.predict(s)
        accumulate(stats, s, r["supervision"], pred)
        if step < image_count:
            img = preview(s, pred, r["supervision"])
            writer.add_image(
                f"epoch:{epoch:03d}/synthetic_monitor", np.asarray(img), step, dataformats="HWC"
            )
    values = metrics(stats)
    for key, value in values.items():
        writer.add_scalar(f"{prefix}/{key}", value, epoch)
    writer.flush()
    return values


def mean_loss(pipe, data, subset, stage, content, cache, batch):
    total, count = 0.0, 0
    with torch.no_grad():
        for items in groups(subset, batch):
            for loss, weight in losses(pipe, data, items, stage, content, cache):
                total += loss.item() * weight
                count += weight
    return total / count


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("upstream", "data", "output", "tb"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--weights", type=Path)
    p.add_argument("--extend-from", type=Path, help="Continue a completed specialist run in a new output directory; --epochs sets cumulative stage totals")
    p.add_argument("--epochs", nargs=3, type=int)
    p.add_argument("--stroke-specialist", action="store_true",
                   help="Freeze SDNet, train a whole-glyph extra-ink head and per-BF presence head")
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    cfg_path = a.output / "config.json"
    saved = json.loads(cfg_path.read_text()) if a.resume else {}
    lineage = saved.get("continuation")
    independent = bool(lineage and (not a.extend_from or not a.extend_from.exists()))
    if independent:
        if a.weights or not a.stroke_specialist:
            p.error("Resume this specialist run using its own output weights and --stroke-specialist")
        if a.extend_from and str(a.extend_from.resolve()) != lineage["run"]:
            p.error("Requested parent differs from the recorded continuation")
        a.weights = a.output / "weights"
    elif a.extend_from:
        if a.weights or not a.stroke_specialist or not a.epochs:
            p.error("--extend-from supplies its own weights and requires --stroke-specialist and cumulative --epochs")
        a.weights = a.extend_from / "weights"
    if not a.weights:
        p.error("Supply --weights or --extend-from")
    if a.epochs is None:
        a.epochs = saved.get("epochs") or ([0, 2, 3] if a.stroke_specialist else [40, 10, 20])
    if a.stroke_specialist and (a.epochs[0] or min(a.epochs[1:]) < 1):
        p.error("Specialist training requires frozen SDNet and at least one epoch for each new head")
    if min(a.epochs) < 0 or sum(a.epochs) < 1 or a.batch < 2 or a.lr <= 0:
        p.error(
            "provide at least one training epoch, nonnegative stage budgets, positive learning rate and batch >= 2"
        )
    if not torch.cuda.is_available():
        p.error("CUDA is required for training")
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    random.seed(a.seed)
    files = [a.weights / k for k in FILES]
    sources = [
        Path(__file__).with_name(k)
        for k in (
            "calliphase_io.py",
            "calliphase_model_io.py",
            "calliphase_metrics.py",
            "train_calliphase.py",
            "calliphase_specialist.py",
        )
    ]
    sources += sorted((a.upstream / "model").glob("*.py"))
    aux = [
        a.upstream / "content_net_model/out/model_content.pth",
        a.upstream / "char_recognise/out_vgg_bn/model/model.pth",
    ]
    cfg = dict(
        geometry="BF/extra: native ink masks; JT: SDNet GT-to-GEN polygon vertices, full-area Dice supervision and 448px polygon IoU",
        prompts="neutral full GT plus BF colors; JT polygon query; independent BF/extra SegNet views",
        priors="float32 lossless, native training/inference crop inputs",
        epochs=a.epochs,
        batch=a.batch,
        extract_query_batch=8,
        lr=a.lr,
        seed=a.seed,
        torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name(0),
        data=str(a.data.resolve()),
        tb=str(a.tb.resolve()),
        sha256={
            v.name: digest(v)
            for v in [*files, *sources, aux[0], a.data / "train.jsonl", a.data / "test.jsonl"]
        },
        charnet_sha256=digest(aux[-1]),
    )
    if a.stroke_specialist:
        cfg.update(architecture=FORMAT, sdnet="frozen including BatchNorm",
                   prompts="partial BF priors; dense extra head also sees the complete GT and GEN",
                   loss="category BCE + balanced dense extra BCE; mask BCE + 0.1 presence BCE (missing weight 8)",
                   presence_threshold=0.5, extra_threshold=0.5, extra_min_pixels=5)
    train = rows(a.data / "train.jsonl")
    test = rows(a.data / "test.jsonl")
    if any(r["split"] != "train" for r in train) or any(r["split"] != "test" for r in test):
        raise ValueError("Manifest split mismatch")
    if {r["provenance"]["source_group"] for r in train} & {
        r["provenance"]["source_group"] for r in test
    }:
        raise ValueError("A source group appears in both splits")
    monitor = fixed_monitor(test, 60, a.seed)
    cfg["monitor_pair_ids"] = [r["pair_id"] for r in monitor]
    cfg["train_pairs"] = len(train)
    cfg["test_pairs"] = len(test)
    previous = [0, 0, 0]
    parent_updates = 0
    parent_optimizer = None
    parent_stage = None
    state = None
    if independent:
        previous = lineage["epochs"]
        parent_updates = lineage["updates"]
        inherited = STAGES.index(lineage["restored_adam_stage"])
        state = torch.load(a.output / "last.pt", map_location="cpu")
        boundary = sum(previous) + sum(a.epochs[:inherited]) - sum(previous[:inherited])
        if a.epochs[inherited] > previous[inherited] and state["epoch"] <= boundary:
            p.error("The inherited Adam state is still needed; supply the original --extend-from directory")
        cfg["continuation"] = lineage
        # These are provenance hashes for step zero. The current models will be
        # restored strictly from last.pt. The frozen SDNet file still matches step zero.
        for name in FILES[1:]:
            cfg["sha256"][name] = saved["sha256"][name]
    elif a.extend_from:
        parent = json.loads((a.extend_from / "config.json").read_text())
        finished = json.loads((a.extend_from / "progress.json").read_text())
        previous = parent["epochs"]
        if (parent.get("architecture") != FORMAT or finished["stage"] != "complete"
                or finished["epoch"] != sum(previous) or sum(previous) >= sum(a.epochs)
                or any(target < done for target, done in zip(a.epochs, previous))):
            p.error("A completed specialist run and increasing cumulative stage budgets are required")
        for key in ("train.jsonl", "test.jsonl", "sdnet_model.pth", "model_of_SDNet.py",
                    "calliphase_io.py", "calliphase_model_io.py", "calliphase_specialist.py"):
            if parent["sha256"][key] != cfg["sha256"][key]:
                p.error(f"Parent data, frozen registration or model definition differs: {key}")
        parent_file = a.extend_from / "last.pt"
        parent_state = torch.load(parent_file, map_location="cpu")
        if (parent_state["epoch"], parent_state["updates"]) != (finished["epoch"], finished["updates"]):
            p.error("Parent checkpoint does not match its completion record")
        parent_updates = parent_state["updates"]
        parent_optimizer = parent_state["optimizer"]
        del parent_state
        parent_stage = STAGES.index(rows(a.extend_from / "epochs.jsonl")[-1]["stage"])
        cfg["continuation"] = dict(run=str(a.extend_from.resolve()), epochs=previous, updates=parent_updates,
                                   checkpoint_sha256=digest(parent_file), restored_adam_stage=STAGES[parent_stage])
    remaining = [target - done for target, done in zip(a.epochs, previous)]
    first_epoch = sum(previous)
    a.output.mkdir(parents=True, exist_ok=a.resume)
    weights = a.output / "weights"
    cache = a.output / "registration_cache"
    if a.resume:
        # A running job can retain its original source identity and record the
        # exact verified recovery executable separately when retiring its parent.
        recovery_sha = saved.pop("resume_trainer_sha256", None)
        if recovery_sha == cfg["sha256"]["train_calliphase.py"]:
            saved["sha256"]["train_calliphase.py"] = recovery_sha
        if saved != cfg:
            raise ValueError("Cannot resume: training code, inputs or settings differ")
    else:
        weights.mkdir()
        cache.mkdir()
        if a.extend_from and (a.extend_from / "registration_cache").is_dir():
            shutil.copytree(a.extend_from / "registration_cache", cache, dirs_exist_ok=True)
        for path in files:
            shutil.copyfile(path, weights / path.name)
        cfg_path.write_text(json.dumps(cfg, indent=2) + "\n")
    if a.stroke_specialist:
        pipe = load_pipeline(a.upstream, a.weights, "cuda", initialize_heads=True)
        if not a.resume and not a.extend_from:
            for stage in (1, 2):
                save_atomic(pipe.checkpoint(stage, 0), weights / FILES[stage])
    else:
        pipe = PairPipeline(a.upstream, a.weights, "cuda")
    content = None
    if a.epochs[0]:
        from utils_loss_val import ContentLoss

        content = ContentLoss().eval().requires_grad_(False).cuda()
    completed, updates = first_epoch, parent_updates
    if a.resume:
        if state is None:
            state = torch.load(a.output / "last.pt", map_location="cpu")
        completed, updates = state["epoch"], state["updates"]
        for model, params in zip(pipe.models, state.pop("models")):
            model.load_state_dict(params)
    status = a.output / "progress.json"

    def progress(**values):
        tmp = status.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(time=local_time(), **values), indent=2) + "\n")
        tmp.replace(status)

    with SummaryWriter(str(a.tb), flush_secs=5) as writer:
        if not a.resume:
            progress(stage="initial weights", epoch=first_epoch, updates=updates)
            writer.add_text(
                "protocol/monitor",
                "BF/extra native Mask IoU; JT polygon area IoU at 448x448, including whitespace. 60 fixed synthetic pairs. Real GEN evaluated at the final epoch.",
                first_epoch,
            )
            start_metrics = evaluate(pipe, a.data, monitor, writer, first_epoch, "synthetic_monitor", 60)
            print(f"Initialized three networks; measured epoch {first_epoch}:", json.dumps(start_metrics), flush=True)
        for stage, count in enumerate(remaining):
            stage_start = first_epoch + sum(remaining[:stage])
            if completed >= stage_start + count:
                continue
            pipe.stage(stage)
            optim = torch.optim.Adam(
                [p for p in pipe.models[stage].parameters() if p.requires_grad],
                lr=a.lr,
                betas=(0.5, 0.999),
            )
            if state and completed > stage_start:
                optim.load_state_dict(state["optimizer"])
            elif stage == parent_stage:
                optim.load_state_dict(parent_optimizer)
            state = None
            for step in range(max(1, completed - stage_start + 1), count + 1):
                epoch = stage_start + step
                local = previous[stage] + step
                lr = a.lr * (0.5 ** ((local - 1) // DECAY[stage]))
                for group in optim.param_groups:
                    group["lr"] = lr
                pipe.stage(stage)
                order = list(train)
                random.Random(a.seed + epoch).shuffle(order)
                prior_cache = cache if stage > 0 else None
                total = units = pairs = 0
                began = time.monotonic()
                for i, items in enumerate(groups(order, a.batch)):
                    for loss, weight in losses(pipe, a.data, items, stage, content, prior_cache):
                        if not torch.isfinite(loss):
                            raise FloatingPointError(f"{STAGES[stage]} at epoch {epoch} batch {i}")
                        optim.zero_grad(set_to_none=True)
                        loss.backward()
                        optim.step()
                        updates += 1
                        total += loss.item() * weight
                        units += weight
                    pairs += len(items)
                    if units and (i == 0 or (i + 1) % 25 == 0):
                        current = total / units
                        writer.add_scalar(f"batch/{STAGES[stage]}_train_loss", current, updates)
                        writer.add_scalar("batch/learning_rate", lr, updates)
                        writer.flush()
                        progress(
                            stage=STAGES[stage],
                            epoch=epoch,
                            stage_epoch=local,
                            updates=updates,
                            pairs=pairs,
                            train_loss=current,
                        )
                        print(
                            f"{STAGES[stage]} {local}/{a.epochs[stage]} | {pairs}/{len(order)} pairs | "
                            f"updates={updates} loss={current:.6f}",
                            flush=True,
                        )
                scores = evaluate(pipe, a.data, monitor, writer, epoch, "synthetic_monitor", 60)
                monitored = mean_loss(pipe, a.data, monitor, stage, content, prior_cache, a.batch)
                for tag, value in (("train", total / units), ("synthetic_monitor", monitored)):
                    writer.add_scalar(f"loss/{STAGES[stage]}_{tag}", value, epoch)
                writer.add_scalar(f"learning_rate/{STAGES[stage]}", lr, epoch)
                writer.flush()
                checkpoint = (pipe.checkpoint(stage, local) if a.stroke_specialist else
                              dict(net=pipe.models[stage].state_dict(), start_epoch=local - 1))
                save_atomic(checkpoint, weights / FILES[stage])
                save_atomic(
                    dict(
                        epoch=epoch,
                        updates=updates,
                        optimizer=optim.state_dict(),
                        models=[m.state_dict() for m in pipe.models],
                    ),
                    a.output / "last.pt",
                )
                info = dict(
                    stage=STAGES[stage],
                    epoch=epoch,
                    stage_epoch=local,
                    updates=updates,
                    train_loss=total / units,
                    monitor_loss=monitored,
                    metrics=scores,
                    duration_s=round(time.monotonic() - began, 2),
                )
                with (a.output / "epochs.jsonl").open("a") as stream:
                    stream.write(json.dumps(info) + "\n")
                progress(**info)
                print(
                    f"Saved epoch {epoch}: {STAGES[stage]} train={total / units:.6f} monitor={monitored:.6f}",
                    flush=True,
                )
        final = {}
        for domain in ("synthetic_gen", "real_gen"):
            dataset = [r for r in test if r["domain"] == domain]
            final[domain] = evaluate(pipe, a.data, dataset, writer, sum(a.epochs), "final/" + domain)
            final[domain]["pairs"] = len(dataset)
        (a.output / "final_test.json").write_text(json.dumps(final, indent=2) + "\n")
        progress(stage="complete", epoch=sum(a.epochs), updates=updates)
        print("Finished SDNet, SegNet, ExtractNet and both test domains.", flush=True)


if __name__ == "__main__":
    main()
