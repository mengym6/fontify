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
    gt = batch["target"][i : i + 1].to(pred.device)
    side = gt.shape[-1]
    target, gen = gt[:, :, side:], pred[i : i + 1, :, side:]
    has_bf = bool(batch["has_bf"][i])
    layers, legend, missing = [[], [], [], []], [], {}
    added = None
    if captured and has_bf:
        sample, result = captured[0]
    else:
        row = teacher_row(batch, i)
        meta = row["stroke_reference"]
        refs = []
        if has_bf:
            refs = teacher._references(meta, 0, side)
        elif meta.get("JT_annotation", [""])[0]:
            # Legacy fixed pairs are single-label records. Preserve a genuine BF donor
            # only after the native scan identity check; this never enters validation loss.
            row["target_path"] = batch["target_path"][i : i + 1]
            refs, added = display_references(teacher, row)
        refs = [r for r in refs if r["level"] == "BF"]
        has_bf = bool(refs)
        if has_bf:
            sample, result = teacher.predict_references(gen[0], target[0], refs, True)
    if has_bf:
        layers, legend, missing = stroke_layers(
            teacher.pipeline, sample, result, added, bf_only=True
        )
    provenance = (
        "来源：本轮已存 158 像素 GEN 预览重新识别，边界可能与原生输出不同。"
        if archived
        else "来源：本轮固定验证的原生 448 像素 GEN。"
    )
    font = font_path() or "DejaVuSans.ttf"
    strip = stroke_section(
        rgb_image(target),
        rgb_image(gen),
        layers,
        legend,
        provenance if has_bf else "无 BF 标注，显示实际 GT 和 GEN 墨迹，未调用提取器。",
        font,
        bf_only=True,
        has_bf=has_bf,
        **missing,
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


@torch.no_grad()
def jt_training_card(batch, i, pred, teacher, patch_size, caption):
    """Independent display-only teacher pass on the real masked lower glyph."""
    from stroke_extraction.masked_preview import recognize_masked_bf
    from util.pen_loss import pixel_domain

    gt = batch["target"][i : i + 1]
    pixels = pixel_domain(batch["mask"][i : i + 1], gt, patch_size)
    side = gt.shape[-1]
    support = (
        (pixels & batch["valid"][i : i + 1].bool().all(1, keepdim=True))[0, 0, side:].cpu().numpy()
    )
    top = Image.fromarray(card(batch, i, pred, None, patch_size, large=True, caption=caption))
    if not support.any():
        return png(np.asarray(top))  # no in-scope pixels, no recognition
    target = gt[0, :, side:].to(pred.device)
    gen = pred[i, :, side:]
    has_label = bool(batch["has_bf"][i])
    layers, legend, missing = [[], [], [], []], [], {}
    has_bf = False
    if has_label:
        refs = teacher._references(teacher_row(batch, i)["stroke_reference"], 0, side)
        devices = [gen.device.index] if gen.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            sample, result = recognize_masked_bf(teacher, gen, target, support, refs)
        has_bf = bool(len(sample["bf_indices"]))
        if has_bf:
            layers, legend, missing = stroke_layers(teacher.pipeline, sample, result, bf_only=True)
    if has_bf:
        note = "只在实际遮盖内配对笔法 GT 与 GEN，仅用于展示。"
    elif has_label:
        note = "遮盖内没有可配对的 BF 墨迹，未运行笔法识别。"
    else:
        note = "此字无 BF 标注，显示遮盖内的实际 GT 和 GEN 墨迹，未调用提取器。"
    stencil = Image.fromarray(support.astype(np.uint8) * 255)

    def masked_image(t):
        picture = rgb_image(t[None])
        return Image.composite(picture, Image.new("RGB", picture.size, "white"), stencil)

    strip = stroke_section(
        masked_image(target),
        masked_image(gen),
        layers,
        legend,
        note,
        font_path() or "DejaVuSans.ttf",
        support=support,
        bf_only=True,
        has_bf=has_bf,
        **missing,
    )
    page = Image.new("RGB", (top.width, top.height + strip.height), "white")
    page.paste(top)
    page.paste(strip, (0, top.height))
    return png(np.asarray(page))
