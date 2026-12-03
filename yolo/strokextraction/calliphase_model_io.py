"""Adapt paired inputs and partial supervision around the three original networks."""

from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

from calliphase_io import (
    EXTRA_PROMPT,
    annotation_mask,
    SIZE,
    extra_target_masks,
    decode,
    mask_iou,
    novel_ink,
    supervision,
)


class PairPipeline:
    def __init__(self, upstream, weights, device):
        sys.path.insert(0, str(Path(upstream).resolve()))
        from extraction_stroke_application_for_single_character_ import ExtractStroke
        from utils import seg_label_to7

        self.net = ExtractStroke(
            weights / "sdnet_model.pth", weights / "model.pth", weights / "model_extract.pth", device
        )
        self.device = torch.device(device)
        self.channel = seg_label_to7
        self.models = [self.net.sd_net, self.net.seg_net, self.net.extract_net]

    def tensor(self, x):
        return torch.as_tensor(x, device=self.device, dtype=torch.float32)

    def stage(self, index):
        for j, model in enumerate(self.models):
            model.requires_grad_(j == index)
            model.train(j == index)
        # CharNet is a fixed perceptual feature provider in the original SDNet.
        self.net.sd_net.unet_model.char_net.requires_grad_(False).eval()

    def reference(self, s):
        indices = s["bf_indices"]
        anchors = s["anchors"][indices]
        color, native_centers = self.net.get_reference_data(anchors, s["bf_types"])
        # Neutral GT ink supplies whole-character context. BF colors have priority wherever
        # a phase is annotated, irrespective of any overlapping JT polygon or its input order.
        uncolored = ~anchors.any(axis=0)
        color[:, uncolored] = s["gt"][uncolored]
        centers = np.full((len(s["refs"]), 2), 127.5)
        centers[indices] = native_centers[: len(indices)]
        return color, centers

    def jt_polygons(self, s, grid):
        """Map GT boundary points to GEN via SDNet's GT-indexed sampling grid."""
        polygons = {}
        wh = np.asarray(s["wh"], dtype=np.float32)
        axis = torch.linspace(-1, 1, SIZE, device=grid.device, dtype=grid.dtype)
        yy, xx = torch.meshgrid(axis, axis, indexing="ij")
        offsets = (grid - torch.stack((xx, yy), dim=-1)).permute(0, 3, 1, 2)
        for ref in s["refs"]:
            if ref["level"] != "JT":
                continue
            xy = np.asarray(ref["polygon"], dtype=np.float32)
            points = []
            for start, end in zip(xy, np.roll(xy, -1, axis=0)):
                steps = max(1, int(np.ceil(np.linalg.norm((end - start) * SIZE / wh) / 8)))
                points.extend(start + np.arange(steps)[:, None] / steps * (end - start))
            points = np.asarray(points, dtype=np.float32)
            coords = (self.tensor(points / wh * SIZE - 0.5) / (SIZE - 1) * 2 - 1)[None, None]
            displacement = F.grid_sample(offsets, coords, align_corners=True, padding_mode="border")
            delta = displacement[0, :, 0].T.detach().cpu().numpy() * ((SIZE - 1) / 2) * wh / SIZE
            polygons[ref["id"]] = np.clip(points + delta, 0, wh).tolist()
        return polygons

    def jt_alignment_loss(self, s, labels, grid):
        """Align the full annotated footprints, including the white pixels inside each boundary."""
        if labels["coverage"]["JT"] == "absent":
            return None
        by_id = {v["gt_region_id"]: v for v in labels["by_ref"]}
        gt_regions, gen_regions = [], []
        for ref, region in zip(s["refs"], s["regions"]):
            v = by_id[ref["id"]]
            if ref["level"] == "JT" and v["state_valid"] and v["status"] == "matched" and v["box_valid"]:
                gt_regions.append(region)
                gen_regions.append(annotation_mask(v, s["wh"]))
        if not gt_regions:
            return None
        gt = self.tensor(np.stack(gt_regions))[:, None]
        gen = self.tensor(np.stack(gen_regions))[:, None]
        registered = F.grid_sample(gen, grid.expand(len(gt), -1, -1, -1), align_corners=True)
        dims = (1, 2, 3)
        return (
            1 - (2 * (gt * registered).sum(dims) + 1e-6) / (gt.sum(dims) + registered.sum(dims) + 1e-6)
        ).mean()

    def registration_loss(self, batch, content):
        from utils_loss_val import gradient_loss

        colors, centers = zip(*(self.reference(s) for s, _ in batch))
        gt = self.tensor(np.stack([s["gt"] for s, _ in batch]))[:, None]
        gen = self.tensor(np.stack([s["gen"] for s, _ in batch]))[:, None]
        transformed, flow, grid = self.net.sd_net.get_two_registration_field(
            self.tensor(np.stack(colors)), gen
        )
        global_loss = content(transformed, gt)
        local, jt_losses = [], []
        for i, (s, labels) in enumerate(batch):
            jt = self.jt_alignment_loss(s, labels, grid[i : i + 1])
            if jt is not None:
                jt_losses.append(jt)
            masks, valid = supervision(s, labels)
            ink = masks & (s["gen"] > 0.5)
            ids = np.flatnonzero(valid & ink.any(axis=(1, 2)) & s["anchors"].any(axis=(1, 2)))
            if not len(ids):
                continue
            part = grid.new_zeros(())
            for start in range(0, len(ids), 8):
                take = ids[start : start + 8]
                anchor = self.tensor(s["anchors"][take])[:, None]
                warp = self.net.sd_net.get_linear_estimation(
                    anchor, grid[i : i + 1].expand(len(take), -1, -1, -1), self.tensor(centers[i][take])
                )
                moved = F.grid_sample(self.tensor(ink[take])[:, None], warp, align_corners=False)
                part = part + content(moved, anchor) * (len(take) / len(ids))
            local.append(part)
        local_loss = torch.stack(local).mean() if local else grid.new_zeros(())
        smooth = gradient_loss(flow)
        jt_loss = torch.stack(jt_losses).mean() if jt_losses else grid.new_zeros(())
        return 0.5 * local_loss + global_loss + 5 * smooth + jt_loss

    @torch.no_grad()
    def registration_grid(self, s):
        color, centers = self.reference(s)
        _, _, grid = self.net.sd_net.get_two_registration_field(
            self.tensor(color)[None], self.tensor(s["gen"])[None, None]
        )
        return grid, centers

    @torch.no_grad()
    def priors(self, s, field=None):
        grid, centers = self.registration_grid(s) if field is None else field
        warped = []
        for i in s["bf_indices"]:
            mask, center = s["anchors"][i], centers[i]
            anchor = self.tensor(mask)[None, None]
            try:
                warp = self.net.sd_net.get_linear_estimation(
                    anchor, grid, self.tensor(center), inverse=True
                )
                moved = F.grid_sample(anchor, warp, align_corners=False)[0, 0]
                warped.append(moved.cpu().numpy())
            except np.linalg.LinAlgError:
                # A singular local fit has no inverse; retain that reference prior.
                warped.append(mask)
        return np.asarray(warped, np.float32).reshape(-1, SIZE, SIZE)

    def seg_inputs(self, s, masks, ids):
        color = self.net._ExtractStroke__get_color_image(masks, ids)
        gen_rgb = self.tensor(s["gen"])[None, None].repeat(1, 3, 1, 1)
        return gen_rgb, color

    def category_targets(self, s, labels):
        masks, valid = supervision(s, labels)
        target = np.zeros((7, SIZE, SIZE), np.uint8)
        for k, stroke_type in zip(s["bf_indices"], s["bf_types"]):
            if valid[k]:
                target[self.channel(stroke_type)] |= masks[k]
        # Unannotated ink in a partially labeled glyph has no known category.
        weight = ((target > 0) | (s["gen"] <= 0.5)) & valid[s["bf_indices"]].any()
        return target, weight

    def segmentation_loss(self, batch):
        images, colors, targets, weights = [], [], [], []
        extra_channel = self.channel(EXTRA_PROMPT)
        for s, labels, warped in batch:
            target, weight = self.category_targets(s, labels)
            rgb, color = self.seg_inputs(s, warped, s["bf_types"])
            images.append(rgb)
            colors.append(color)
            targets.append(target)
            weights.append(weight)

            proposals = novel_ink(s)
            if not proposals:
                continue
            extra_ids = np.full(len(proposals), EXTRA_PROMPT, np.int64)
            rgb, color = self.seg_inputs(s, np.asarray(proposals), extra_ids)
            extra_target = np.zeros_like(target)
            for positive in extra_target_masks(s, labels):
                extra_target[extra_channel] |= positive
            extra_weight = np.zeros_like(weight)
            if labels["extra_negatives"] == "ignore_unverified":
                extra_weight[extra_channel] = extra_target[extra_channel] > 0
            else:
                extra_weight[extra_channel] = True
            images.append(rgb)
            colors.append(color)
            targets.append(extra_target)
            weights.append(extra_weight)

        count = sum(int(w.sum()) for w in weights)
        if not count:
            return None
        logits, _ = self.net.seg_net(torch.cat(images), torch.cat(colors))
        return (
            F.binary_cross_entropy_with_logits(
                logits,
                self.tensor(np.stack(targets)),
                weight=self.tensor(np.stack(weights)),
                reduction="sum",
            )
            / count
        )

    @torch.no_grad()
    def extraction_inputs(self, s, warped, proposals, *, extras_only=False):
        """Run normal and extra queries in separate native seven-group contexts."""
        batches = []
        if not extras_only and len(warped):
            batches.append((warped, s["bf_types"]))
        if proposals:
            batches.append((np.asarray(proposals), np.full(len(proposals), EXTRA_PROMPT, np.int64)))
        packed, cuts = [], []
        for masks, ids in batches:
            rgb, color = self.seg_inputs(s, masks, ids)
            logits, features = self.net.seg_net(rgb, color)
            batch_inputs, windows = self.crop_queries(masks, ids, rgb, logits, features)
            packed.append(batch_inputs)
            cuts.extend(windows)
        return (tuple(torch.cat(v) for v in zip(*packed)) if packed else None), cuts

    def crop_queries(self, masks, ids, rgb, logits, features):
        groups = self.net.get_seg_image(masks, ids)
        target, prompt, seg, prior, feat, windows = self.net._ExtractStroke__get_training_data_of_ExtarctNet(
            self.tensor(masks), torch.as_tensor(ids, device=self.device),
            logits, self.tensor(groups)[None], rgb, features,
        )
        return (prompt, prior, seg, target, feat), windows

    def extraction_targets(self, s, labels, cuts, proposals):
        masks, valid = supervision(s, labels)
        targets = list(masks[s["bf_indices"]])
        valid = list(valid[s["bf_indices"]])
        extra_masks = extra_target_masks(s, labels)
        for prop in proposals:
            scores = [mask_iou(prop, mask) for mask in extra_masks]
            k = int(np.argmax(scores)) if scores else None
            score = scores[k] if k is not None else 0
            if score >= 0.30:
                targets.append(extra_masks[k])
                valid.append(True)
            else:
                targets.append(np.zeros_like(prop))
                valid.append(score < 0.05 and labels["extra_negatives"] != "ignore_unverified")
        selected = np.flatnonzero(valid)
        cropped = []
        for k in selected:
            y0, y1, x0, x1 = cuts[k]
            target = self.tensor(targets[k][y0:y1, x0:x1])[None, None]
            cropped.append(F.interpolate(target, (SIZE, SIZE), mode="nearest"))
        return selected, torch.cat(cropped) if cropped else None

    @torch.no_grad()
    def missing_segments(self, s):
        """Query GT-only ink by reversing the images; results live on the GT canvas."""
        reverse = dict(
            s,
            gt=s["gen"],
            gen=s["gt"],
            refs=[],
            regions=s["regions"][:0],
            anchors=s["anchors"][:0],
            bf_indices=s["bf_indices"][:0],
            bf_types=s["bf_types"][:0],
        )
        result = self.predict(reverse)["extras"]
        return [self.missing_item(s, item, item["target_mask"]) for item in result]

    @staticmethod
    def missing_item(s, item, mask):
        min_overlap = 0.25 * mask.sum()
        ids = [s["refs"][i]["id"] for i in s["bf_indices"]
               if np.count_nonzero(mask & s["anchors"][i]) >= min_overlap]
        return dict(item, status="missing_segment", target_mask=mask, gt_region_ids=ids)

    @torch.no_grad()
    def predict(self, s, warped=None, *, include_local_missing=False):
        # Forward every ordinary reference through the public reproduced method verbatim.
        indices = s["bf_indices"]
        masks = np.zeros_like(s["anchors"], dtype=bool)
        if len(indices):
            color, centers = self.reference(s)
            masks[indices] = self.net.get_extract_strokes(
                {
                    "reference_single_image": s["anchors"][indices],
                    "stroke_label": s["bf_types"],
                    "reference_color_image": color,
                    "reference_single_centroid": centers[indices],
                    "target_image": s["gen"][None],
                }
            )
        field = None
        polygons = {}
        if any(ref["level"] == "JT" for ref in s["refs"]):
            field = self.registration_grid(s)
            polygons = self.jt_polygons(s, field[0])
        proposals = novel_ink(s)
        extra_masks = []
        if proposals:
            if warped is None:
                warped = self.priors(s, field)
            packed, cuts = self.extraction_inputs(s, warped, proposals, extras_only=True)
            logits = torch.cat(
                [self.net.extract_net(*(x[n : n + 8] for x in packed)) for n in range(0, len(cuts), 8)]
            )
            extra_masks = self.net._ExtractStroke__to_original_stroke(logits.sigmoid() > 0.5, cuts)
        result = decode(s, masks, proposals, extra_masks, polygons)
        if include_local_missing:
            result["missing_segments"] = self.missing_segments(s)
        return result
