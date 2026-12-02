"""Train the locked StrokeExtraction stages on the official archive splits."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
from subprocess import check_output
import sys
from zipfile import ZipFile

UPSTREAM_SHA = "2d273e0eaa1df448aa5354375bb1a0a9c131f66d"


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def select(paths, count, seed):
    paths = sorted(paths)
    random.Random(seed).shuffle(paths)
    return paths[:count] if count else paths


def source_files(archive, split):
    return [name for name in archive.namelist()
            if name.startswith(f"RHSEDB/{split}/") and name.endswith(".npz")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("upstream", "archive", "vgg", "content", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--train-count", type=int, default=0, help="0 uses the official split")
    parser.add_argument("--validation-count", type=int, default=0, help="0 uses the official split")
    parser.add_argument("--resume-after-sdnet", action="store_true",
                        help="Continue from the final SDNet checkpoint and regenerate prior caches")
    parser.add_argument("--epochs", type=int, nargs=3, default=[40, 10, 20])
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261130)
    args = parser.parse_args()
    import numpy as np
    import torch
    if (min(args.epochs) < 1 or args.batch_size < 2
            or min(args.train_count, args.validation_count) < 0):
        parser.error("positive epochs and batch size >= 2 required")
    upstream = args.upstream.resolve()
    sha = check_output(["git", "-C", upstream, "rev-parse", "HEAD"], text=True).strip()
    if sha != UPSTREAM_SHA:
        parser.error(f"expected upstream {UPSTREAM_SHA}, found {sha}")
    if not torch.cuda.is_available():
        parser.error("upstream training requires a CUDA GPU")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=args.resume_after_sdnet)
    with ZipFile(args.archive) as archive:
        subsets = {split: select(source_files(archive, split), count, args.seed)
                   for split, count in (("train", args.train_count),
                                        ("test", args.validation_count))}
        for split, sources in subsets.items():
            if len(sources) < args.batch_size:
                parser.error(f"{split} must contain at least one complete batch")
    inputs = {
        name: {"filename": path.name, "sha256": sha256_file(path)}
        for name, path in (("archive", args.archive), ("vgg", args.vgg), ("content", args.content))
    }
    configuration = dict(archive_path=str(args.archive.resolve()), upstream_sha=sha, torch=torch.__version__,
                         device=torch.cuda.get_device_name(0), python=sys.version,
                         seed=args.seed, inputs=inputs, splits=subsets,
                         epochs=args.epochs, batch_size=args.batch_size, lr=0.0001)
    manifest = output / "training.json"
    if args.resume_after_sdnet:
        old_configuration = json.loads(manifest.read_text())
        keys = ("inputs", "splits", "epochs", "batch_size", "lr", "seed", "upstream_sha")
        if any(old_configuration[key] != configuration[key] for key in keys):
            raise ValueError("The original training protocol must match when resuming")
    else:
        manifest.write_text(json.dumps(configuration, indent=2) + "\n")
    for source, relative in ((args.vgg, "char_recognise/out_vgg_bn/model/model.pth"),
                             (args.content, "content_net_model/out/model_content.pth")):
        link = upstream / relative
        link.parent.mkdir(parents=True, exist_ok=True)
        if link.exists():
            if link.resolve() != source.resolve():
                raise FileExistsError(link)
        else:
            link.symlink_to(source.resolve(strict=True))
    sys.path.insert(0, str(upstream))
    os.chdir(output)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    from train_SDNet import TrainSDNet
    from train_SegNet import TrainSegNet
    from train_ExtractNet import TrainExtractNet

    sdnet = TrainSDNet(save_path="out/SDNet", dataset="RHSEDB")
    sdnet.dataset = str(manifest)
    priors = "dataset_forSegNet_ExtractNet_RHSEDB"
    if args.resume_after_sdnet:
        checkpoint = torch.load(Path(sdnet.Model_path) / "sdnet_model.pth", map_location="cpu")
        if checkpoint["start_epoch"] + 1 != args.epochs[0]:
            raise ValueError("Only the final SDNet checkpoint can be used to continue")
        sdnet.sd_net.load_state_dict(checkpoint["net"])
        (Path(priors) / "qualitative_result.txt").unlink(missing_ok=True)
        print("Resuming from the final SDNet checkpoint", flush=True)
    else:
        print("Training SDNet", flush=True)
        sdnet.train_model(epochs=args.epochs[0], init_learning_rate=0.0001, batch_size=args.batch_size)
    print("Generating registration priors", flush=True)
    sdnet.calculate_prior_information_and_qualitative(priors)
    del sdnet
    print("Training SegNet", flush=True)
    segnet = TrainSegNet(save_path="out/SegNet_RHSEDB")
    segnet.train_model(epochs=args.epochs[1], init_learning_rate=0.0001,
                       batch_size=args.batch_size, dataset_path=priors)
    del segnet
    print("Training ExtractNet", flush=True)
    extractor = TrainExtractNet(save_path="out/ExtractNet_RHSEDB", segNet_save_path="out/SegNet_RHSEDB")
    extractor.train_model(epochs=args.epochs[2], init_learning_rate=0.0001,
                          batch_size=args.batch_size, dataset=priors)
    print("Finished all three stages", flush=True)


if __name__ == "__main__":
    main()
