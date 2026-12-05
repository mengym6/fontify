"""The v7 reconstruction row above the v6.3 per-instance StrokeExtraction section."""

from io import BytesIO

import numpy as np
from PIL import Image
import torch

from data.dual_dataset import MEAN, STD
from tools.stroke_tb_preview import display_references, stroke_layers, stroke_section
from util.stroke_rgb_validation import rgb01
from util.v7_loss import teacher_row
from util.v7_preview import card, font_path, png


def rgb_image(value):
    rgb = rgb01(value.detach())[0].permute(1, 2, 0).cpu().numpy()
    return Image.fromarray(np.rint(255 * rgb).astype(np.uint8))


@torch.no_grad()
def validation_card(batch, i, pred, teacher, patch_size, epoch, *, captured=None, archived=False):
    # Complementary annotations are allowed only for display after checking
    # the exact original scan bytes, just as in the v6.3 detailed renderer.
    row = teacher_row(batch, i)
    row["target_path"] = batch["target_path"][i : i + 1]
    refs, added = display_references(teacher, row)
    gt = batch["target"][i : i + 1].to(pred.device)
    side = gt.shape[-1]
    target = gt[:, :, side:]
    gen = pred[i : i + 1, :, side:]
    if captured and added is None:
        sample, result = captured[0]
    else:
        sample, result = teacher.predict_references(
            gen[0], target[0], refs, any(r["level"] == "BF" for r in refs)
        )
    layers, legend, missing = stroke_layers(teacher.pipeline, sample, result, added)
    provenance = (
        "来源：本轮已存 158 像素 GEN 预览重新识别，边界可能与原生输出不同。"
        if archived
        else "来源：本轮固定验证的原生 448 像素 GEN。"
    )
    font = font_path() or "DejaVuSans.ttf"
    strip = stroke_section(
        rgb_image(target), rgb_image(gen), layers, legend, provenance, font, **missing
    )
    top = Image.fromarray(
        card(batch, i, pred, None, patch_size, large=True, caption=f"Epoch {epoch + 1:02d}   |   ")
    )
    assert top.width == strip.width
    sheet = Image.new("RGB", (top.width, top.height + strip.height), "white")
    sheet.paste(top)
    sheet.paste(strip, (0, top.height))
    return png(np.asarray(sheet))


def archived_prediction(blob, batch):
    """Bind the historical frame to its exact pair and decode its original GEN tile."""
    with Image.open(BytesIO(blob)) as source:
        old = source.convert("RGB")
    if old.size not in ((674, 406), (674, 605)):
        raise ValueError(f"Unknown v7 historical card geometry {old.size}")

    def tile(j):
        x = 12 + j * 164
        return old.crop((x, 83, x + 158, 399))

    for j, key in ((0, "image"), (3, "target")):
        expected = rgb_image(batch[key]).resize((158, 316), Image.Resampling.LANCZOS)
        if not np.array_equal(np.asarray(expected), np.asarray(tile(j))):
            raise ValueError(f"Fixed record and original v7 preview disagree ({key})")
    both = tile(2)
    parts = [
        both.crop((0, j * 158, 158, (j + 1) * 158)).resize((448, 448), Image.Resampling.BICUBIC)
        for j in range(2)
    ]
    v = (
        torch.from_numpy(np.concatenate([np.asarray(im) for im in parts])).permute(2, 0, 1).float()
        / 255
    )
    return ((v - v.new_tensor(MEAN)[:, None, None]) / v.new_tensor(STD)[:, None, None])[None]
