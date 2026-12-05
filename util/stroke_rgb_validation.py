"""Fixed-pair quality metrics and previews for the RGB Run B objective."""

from io import BytesIO

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw
from skimage.metrics import structural_similarity

from data.dual_dataset import MEAN, STD
from util.pen_loss import masked_mean, pixel_domain, region_pen_loss


class Metrics:
    """Keep numerator and denominator until all validation shards have finished."""

    names = ("R_global", "R_BF", "R_BF_extra", "R_BF_missing", "E_global", "S_global", "L_full",
             "R_global_extra", "R_global_missing", "R_BF_extra_boost", "R_BF_missing_boost",
             "R_pen", "E_pen", "S_pen", "L_pen", "F1_masked_L1",
             "F1_BF_masked_L1", "F1_random_masked_L1", "background_L1",
             "far_background_brightness", "BF_foreground_L1", "BF_background_L1",
             "SSIM", "IoU", "precision", "recall", "BF_match_coverage", "JT_match_coverage")

    def __init__(self, device):
        self.values = torch.zeros((len(self.names), 2), dtype=torch.float64, device=device)

    def add(self, name, numerator, denominator):
        row = self.values[self.names.index(name)]
        row[0] += numerator
        row[1] += denominator

    def result(self):
        if torch.distributed.is_initialized():
            torch.distributed.all_reduce(self.values)
        if not self.values.isfinite().all():
            raise FloatingPointError("Nonfinite RGB validation statistics")
        return {k: (s / n if n else None)
                for k, (s, n) in zip(self.names, self.values.tolist())}


def rgb01(x):
    x = x.float()
    return (x * x.new_tensor(STD)[None, :, None, None]
            + x.new_tensor(MEAN)[None, :, None, None]).clamp(0, 1)


def _gray(rgb):
    return rgb @ np.asarray((0.299, 0.587, 0.114), dtype=np.float32)


def collect_quality(metrics, pred, target, valid, domains, has_jt_parts):
    lower = pred.shape[2] // 2
    pred_rgb, gt_rgb = [rgb01(x[:, :, lower:]).permute(0, 2, 3, 1).cpu().numpy()
                        for x in (pred, target)]
    masks = valid[:, :, lower:].bool().all(1).cpu().numpy()
    for p, t, mask, bf in zip(pred_rgb, gt_rgb, masks, domains.bf_gt[:, 0].cpu().numpy()):
        if not mask.any():
            continue
        pg, tg = _gray(p), _gray(t)
        pi, ti = pg < 0.5, tg < 0.5
        error = np.abs(p - t).mean(axis=2)
        far = cv2.distanceTransform((~ti).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE) > 5
        for name, image, where in (
            ("background_L1", error, ~ti), ("BF_foreground_L1", error, bf & ti),
            ("BF_background_L1", error, bf & ~ti), ("far_background_brightness", pg * 255, far),
        ):
            region = mask & where
            if region.any():
                metrics.add(name, float(image[region].mean()), 1)
        # The fixed glyphs have full valid lower canvases. Score valid window centres.
        _, score = structural_similarity(t, p, data_range=1.0, channel_axis=-1, full=True)
        centers = cv2.erode(mask.astype(np.uint8), np.ones((7, 7), np.uint8),
                            borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
        if centers.any():
            metrics.add("SSIM", float(score[centers].mean()), 1)
        common = int((pi & ti & mask).sum())
        for name, denom in (("IoU", pi | ti), ("precision", pi), ("recall", ti)):
            metrics.add(name, common, int((denom & mask).sum()))
    bf_counts = domains.bf_counts.sum(0)
    metrics.add("BF_match_coverage", bf_counts[0], bf_counts[1])
    if has_jt_parts is not None:
        metrics.add("JT_match_coverage", (domains.matched & has_jt_parts).sum(), has_jt_parts.sum())


def validation_views(raw, batch, image, target, valid, epoch, metrics):
    device = image.device
    hp = batch["has_bf"].to(device).bool()
    pen_mask, random_mask = (batch[k].to(device).flatten(1) for k in ("pen_mask", "random_mask"))

    def predict(img, tgt, mask):
        return raw.forward_decoder(raw.forward_encoder(img, tgt, mask))

    pen_pred = predict(image, target, pen_mask)
    random_pred = pen_pred.clone()
    if hp.any():
        random_pred[hp] = predict(image[hp], target[hp], random_mask[hp])
    pen_area, random_area = (pixel_domain(m, target, raw.patch_size) for m in (pen_mask, random_mask))
    pen = region_pen_loss(raw, pen_pred, target, pen_area, valid, epoch)
    for key, term in (("R_pen", pen.pixel), ("E_pen", pen.edge), ("S_pen", pen.style), ("L_pen", pen.total)):
        metrics.add(key, term * len(image), len(image))
    for key, pred, area, selected in (("F1_masked_L1", pen_pred, pen_area, torch.ones_like(hp)),
                                      ("F1_BF_masked_L1", pen_pred, pen_area, hp),
                                      ("F1_random_masked_L1", random_pred, random_area, torch.ones_like(hp))):
        support = area & valid.bool().all(1, True)
        selected = selected & support.flatten(1).any(1)
        e = (rgb01(pred) - rgb01(target)).abs().mean(1, True)
        metrics.add(key, masked_mean(e, support)[selected].sum(), selected.sum())
    return pen_pred, pen_area, random_pred, random_area


def preview_png(index, image, target, pred, full_mask, has_bf, views, domains, *, f1_only=False):
    """Fixed layout. Top two rows show the stacked source/target canvases."""
    def panel(x):
        rgb = rgb01(x[index:index + 1])[0].permute(1, 2, 0).cpu().numpy()
        return np.rint(rgb * 255).astype(np.uint8)

    def masked(mask):
        out = panel(target)
        out[mask[index, 0].bool().cpu().numpy()] = 127
        return out

    def overlay(canvas, mask, color):
        out = canvas.copy()
        m = mask.cpu().numpy().astype(bool)
        out[m] = np.rint(out[m] * 0.45 + np.asarray(color) * 0.55).astype(np.uint8)
        return out

    pp, pm, rp, rm = views
    t, p = panel(target), panel(pred)
    bottom = t.shape[0] // 2
    tiles = [("Computer glyph", panel(image)), ("Full mask", masked(full_mask)),
             ("Forward 1 full mask" if f1_only else "Forward 2 RGB", p), ("GT", t), ("BF mask" if has_bf else "No BF label", masked(pm) if has_bf else None),
             ("Forward 1 BF" if has_bf else "No BF label", panel(pp) if has_bf else None),
             ("Random mask", masked(rm)), ("Forward 1 random", panel(rp)),
             ("GT BF annotation", overlay(t[bottom:], domains.bf_gt[index, 0], (20, 185, 85))),
             ("BF loss union on GEN", overlay(p[bottom:], domains.bf[index, 0], (235, 75, 35))),
             ("GT matched JT", overlay(t[bottom:], (domains.gt_parts[index] & domains.matched[index, :, None, None]).any(0), (40, 125, 255))),
             ("GEN matched JT", overlay(p[bottom:], domains.gen_parts[index].any(0), (40, 125, 255)))]
    side, label = 224, 19
    sheet = Image.new("RGB", (4 * side, 5 * side + 3 * label), "white")
    draw = ImageDraw.Draw(sheet)
    for n, (name, tile) in enumerate(tiles):
        row, col = divmod(n, 4)
        x, y = side * col, (2 * side + label) * row
        if tile is not None:
            sheet.paste(Image.fromarray(tile).resize((side, side if row == 2 else 2 * side),
                                                     Image.Resampling.LANCZOS), (x, y + label))
        draw.text((x + 3, y + 2), name, fill="black")
    stream = BytesIO()
    sheet.save(stream, format="PNG")
    return stream.getvalue()


def write_previews(local, writer, args, epoch):
    # Select the same global indices 0,2,...,78 regardless of rank count.
    # With the formal two-card sampler all 40 are already on rank zero.
    dist = torch.distributed
    if dist.is_initialized() and dist.get_world_size() not in (1, 2):
        gathered = [None] * dist.get_world_size() if dist.get_rank() == 0 else None
        dist.gather_object(local, gathered, dst=0)
        if gathered is not None:
            local = {i: frame for shard in gathered for i, frame in shard.items()}
    if dist.is_initialized() and dist.get_rank() != 0:
        return
    from pathlib import Path

    grid = []
    for i, data in sorted(local.items()):
        frame = np.asarray(Image.open(BytesIO(data)))
        if writer is not None:
            writer.add_image(f"epoch:{epoch:03d}/validation", frame, i // 2, dataformats="HWC")
        if len(grid) < 4:
            grid.append(frame)
    if grid and getattr(args, "vis_every_epoch", False):
        output = Path(args.output_dir) / "vis"
        output.mkdir(exist_ok=True, parents=True)
        Image.fromarray(np.concatenate(grid)).save(output / f"epoch_{epoch:03d}.png")
