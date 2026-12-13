"""Render actual v7 predictions and optional teacher regions without a model call."""

import os
from functools import lru_cache
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from util.pen_loss import pixel_domain
from util.stroke_rgb_validation import rgb01


@lru_cache(maxsize=2)
def font_path():
    requested = os.environ.get("FONTIFY_PREVIEW_FONT")
    if requested:
        if not Path(requested).is_file():
            raise FileNotFoundError(requested)
        return requested
    for path in (
        str(Path(__file__).resolve().parents[1] / "fonts" / "LXGWWenKai-Regular.ttf"),
        str(Path.home() / "Library/Fonts/LXGWWenKai-Regular.ttf"),
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/STHeiti Light.ttc",
    ):
        if Path(path).is_file():
            return path
    return None


@lru_cache(maxsize=8)
def _font(size):
    path = font_path()
    return (ImageFont.truetype(path, size), True) if path else (ImageFont.load_default(), False)


@torch.no_grad()
def card(batch, i, pred, domains, patch_size, *, caption="", large=False):
    def rgb(x):
        return np.rint(255 * rgb01(x[i : i + 1])[0].permute(1, 2, 0).cpu().numpy()).astype(np.uint8)

    image, gt, raw_gen = rgb(batch["image"]), rgb(batch["target"]), rgb(pred)
    area = (
        pixel_domain(batch["mask"][i : i + 1], batch["target"][i : i + 1], patch_size)[0, 0]
        .cpu()
        .numpy()
    )
    gen = np.where(area[..., None], raw_gen, gt)
    masked = gt.copy()
    masked[area] = (125, 145, 162)
    mode = batch.get("mode", ["FULL"] * len(pred))[i]
    glyph = Path(batch["target_path"][i]).stem
    ref = Path(batch["reference_path"][i]).stem
    has_bf, has_jt = bool(batch["has_bf"][i]), bool(batch["has_jt"][i])
    folder = Path(batch["target_path"][i]).parent.parent.name
    author = folder.removesuffix("BF").removesuffix("JT")
    identity = (
        f"pair {int(batch['fixed_index'][i])}"
        if "fixed_index" in batch
        else str(batch.get("sample_key", [""] * len(pred))[i]).split(":")[-1][:8]
    )
    component = (
        f"   |   JT {batch['component'][i]} #{int(batch['component_id'][i])}"
        if mode == "JT"
        else ""
    )
    side, margin, gap = (254, 13, 6) if large else (158, 12, 6)
    width = side * 4 + gap * 3 + margin * 2
    sheet = Image.new(
        "RGB", (width, 90 + side * 2 + (side + 41 if domains is not None else 0)), "#eff3f5"
    )
    draw = ImageDraw.Draw(sheet)

    def label(pos, msg, size=14, color="#20313c"):
        font, cjk = _font(size)
        if not cjk:
            msg = "".join(ch if ch.isascii() else f"U+{ord(ch):04X}" for ch in msg)
        draw.text(pos, msg, font=font, fill=color)

    draw.rectangle((0, 0, width, 55), fill="#1b3443")
    label((margin, 3), f"{caption}{mode}   |   {ref}  /  {glyph}{component}", 20, "white")
    pct = 100 * area[len(gt) // 2 :].mean()
    if mode == "BF" and "bf_selected_ids" in batch:
        if "bf_selected_lengths" in batch:
            selected = batch["bf_selected_lengths"][i].tolist()
        else:
            selected = (batch["bf_selected_ids"][i] >= 0).sum(1).tolist()
        available = batch["bf_available"][i].tolist()
        metadata = (
            f"{author} {identity}   |   BF regions  ref {selected[0]}/{available[0]}, "
            f"target {selected[1]}/{available[1]}   |   masked {pct:.1f}%"
        )
    else:
        metadata = (
            f"{author}  {identity}   |   BF {'yes' if has_bf else 'no'}   |   "
            f"JT {'yes' if has_jt else 'no'}   |   Lower target masked {pct:.1f}%"
        )
    label((margin, 32), metadata, 14, "#d2e7ea")

    def tile(n, name, x, y, h):
        left = margin + n * (side + gap)
        label((left, y), name)
        sheet.paste(Image.fromarray(x).resize((side, h), Image.Resampling.LANCZOS), (left, y + 22))

    mask_label = (
        "Actual pixel mask"
        if batch["mask"][i].numel() == gt.shape[0] * gt.shape[1]
        else "Actual patch mask"
    )
    for n, (name, x) in enumerate(
        zip(("Computer input", mask_label, "GEN", "GT"), (image, masked, gen, gt))
    ):
        tile(n, name, x, 61, side * 2)
    if domains is not None:
        half = len(gt) // 2
        analyzed = np.where(area[..., None], gen, gt)[half:] if mode == "JT" else gen[half:]
        y = 90 + side * 2
        tile(0, "Teacher input", analyzed, y, side)
        for n, (name, domain, base, color) in enumerate(
            (
                ("Matched on GEN", domains.bf_matched, analyzed, (28, 175, 134)),
                ("Extra on GEN", domains.bf_extra, analyzed, (224, 101, 29)),
                ("Missing on GT", domains.bf_missing, gt[half:], (135, 90, 213)),
            ),
            1,
        ):
            vis = base.copy()
            m = domain[0, 0].cpu().numpy().astype(bool)
            vis[m] = np.rint(0.42 * base[m] + 0.58 * np.asarray(color)).astype(np.uint8)
            tile(n, name, vis, y, side)
    return np.asarray(sheet)


def png(frame):
    stream = BytesIO()
    Image.fromarray(frame).save(stream, format="PNG")
    return stream.getvalue()


def write_images(writer, epoch, train_frame, fixed_png):
    """Legacy v1 event format for archived pre-training preview tools."""
    if train_frame is not None:
        writer.add_image("train/sample", train_frame, epoch, dataformats="HWC")
    for index, blob in sorted(fixed_png.items()):
        with Image.open(BytesIO(blob)) as im:
            writer.add_image(
                f"epoch:{epoch:03d}/validation", np.asarray(im), index // 2, dataformats="HWC"
            )


def write_losses(writer, epoch, train_loss, val_loss):
    """Legacy v1 event format. Live v7 uses v7_dashboard.Dashboard."""
    writer.add_scalar("train/loss", train_loss, epoch)
    writer.add_scalar("val/loss", val_loss, epoch)
