"""V7 TensorBoard cards. Scalar series sharing a tag overlay on one native chart."""

from pathlib import Path
from io import BytesIO
from contextlib import ExitStack

from PIL import Image
from tensorboard.compat.proto.summary_pb2 import Summary
from torch.utils.tensorboard import SummaryWriter

PARTS = ("RGB", "VGG Style", "Edge", "Local BF", "Skeleton", "Content", "Tolerance", "Adversarial", "Terminal", "Spread", "Dice")
TRAIN_SLOTS = 128
TRAIN_TAG = "train_samples/sample"
HISTORICAL_L1 = "historical/L1"
DASHBOARD = "tensorboard-v2"
EXTRA_VAL_SCALARS = (
    ("FG_L1", "val/FG_L1"),
    ("BG_L1", "val/BG_L1"),
    ("IoU", "val/IoU"),
    ("BF_match_rate", "val/BF_match_rate"),
    ("ink_ratio", "val/ink_ratio"),
    ("mid_gray", "val/mid_gray"),
    ("G_score", "val/G_score"),
)


def train_slots(plan, world, limit=TRAIN_SLOTS, microbatch_size=1):
    """Proportionally sample rank zero's real BF/JT/FULL draws across the epoch."""
    if not 1 <= limit <= TRAIN_SLOTS:
        raise ValueError(f"train preview count must be between 1 and {TRAIN_SLOTS}")
    mb = max(1, int(microbatch_size))
    block = mb * world
    pools = {}
    for start in range(0, len(plan), block):
        for offset in range(min(mb, len(plan) - start)):
            index = start + offset
            pools.setdefault(plan[index].mode, []).append(index)
    n = sum(map(len, pools.values()))
    limit = min(limit, n)
    counts = {m: limit * len(p) // n for m, p in pools.items()}
    for m in sorted(pools, key=lambda k: -(limit * len(pools[k]) % n))[
        : limit - sum(counts.values())
    ]:
        counts[m] += 1
    if limit >= len(pools):
        for m in pools:
            if not counts[m]:
                donor = max(counts, key=counts.get)
                counts[donor] -= 1
                counts[m] += 1
    indices = sorted(
        pool[(2 * j + 1) * len(pool) // (2 * counts[m])]
        for m, pool in pools.items()
        for j in range(counts[m])
    )
    return {idx: slot for slot, idx in enumerate(indices)}


def parts_dict(values):
    return {k: float(x) for k, x in zip(PARTS, values, strict=True)}


def add_png(writer, tag, blob, step, walltime=None):
    """Keep the original encoded pixels. No RGB decode/re-encode during event I/O."""
    with Image.open(BytesIO(blob)) as im:
        width, height = im.size
        colors = len(im.getbands())
    image = Summary.Image(height=height, width=width, colorspace=colors, encoded_image_string=blob)
    writer.file_writer.add_summary(
        Summary(value=[Summary.Value(tag=tag, image=image)]), step, walltime
    )


class Dashboard:
    def __init__(self, directory):
        self._writers = ExitStack()
        self.primary = self._writers.enter_context(SummaryWriter(str(directory)))
        self.series = {
            k: self._writers.enter_context(SummaryWriter(str(Path(directory) / k))) for k in PARTS
        }

    def epoch(self, epoch, report, train_images, fixed_images):
        p = self.primary
        p.add_scalar("train/total", report["train_loss"], epoch)
        p.add_scalar("val/total", report["validation"]["objective"], epoch)
        p.add_scalar(HISTORICAL_L1, report["validation"]["loss"], epoch)
        for key, tag in EXTRA_VAL_SCALARS:
            if key in report["validation"]:
                p.add_scalar(tag, report["validation"][key], epoch)
        ema_val = report.get("ema_validation")
        if isinstance(ema_val, dict) and "G_score" in ema_val:
            p.add_scalar("val/G_score_ema", ema_val["G_score"], epoch)
        for k, writer in self.series.items():
            if report["train_components"] is not None:
                writer.add_scalar("train/components", report["train_components"][k], epoch)
            writer.add_scalar("val/components", report["validation"]["components"][k], epoch)
            writer.flush()
        for slot, blob in sorted(train_images.items()):
            add_png(p, TRAIN_TAG, blob, epoch * TRAIN_SLOTS + slot)
        for idx, blob in sorted(fixed_images.items()):
            add_png(p, f"epoch:{epoch:03d}/validation", blob, idx // 2)
        p.flush()

    def close(self):
        self._writers.close()
