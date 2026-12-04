"""Adapt paired inputs and partial supervision around the three original networks."""


import numpy as np
import torch
from torch.nn import functional as F

from .calliphase_io import (
    EXTRA_PROMPT,
    SIZE,
    decode,
    mask_iou,
    novel_ink,
)


class PairPipeline:
    def __init__(self, upstream, weights, device):
        from ..networks.inference import ExtractStroke
        from ..networks.utils import seg_label_to7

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
