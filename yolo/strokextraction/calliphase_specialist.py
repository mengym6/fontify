"""Reference presence and dense extra-ink prediction for paired CalliPhase glyphs."""

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from calliphase_correspondence import missing_residuals, reconcile_registered_ink, review_missing_stages
from calliphase_io import SIZE, decode, extra_target_masks, matched_ink_geometry, supervision
from calliphase_model_io import PairPipeline


# State dict layout is shared by both inference versions.
FORMAT = "calliphase_presence_extra_v1"
PREDICTION_VERSION = "v2.2"
LOCAL_MISSING_VERSION = "v2.1"
HEAD_NAMES = ("extra_head", "presence_head")
PRESENCE_LOSS_WEIGHT = 0.1
POSITIVE_MASK_LOSS_WEIGHT = 1.0
MISSING_STATE_WEIGHT = 8.0


def load_pipeline(upstream, weights, device, *, initialize_heads=False):
    """Old weights keep the original prediction path. A trained pair of heads loads together."""
    checkpoints = [torch.load(weights / name, map_location="cpu")
                   for name in ("model.pth", "model_extract.pth")]
    formats = [ckpt.get("calliphase_format") for ckpt in checkpoints]
    if formats == [None, None] and not initialize_heads:
        return PairPipeline(upstream, weights, device)
    if formats not in ([None, None], [FORMAT, FORMAT]):
        raise ValueError(f"Incompatible SegNet and ExtractNet checkpoint formats: {formats}")
    pipe = SpecialistPipeline(upstream, weights, device)
    if formats[0] == FORMAT:
        for model, name, ckpt in zip(pipe.models[1:], HEAD_NAMES, checkpoints):
            getattr(model, name).load_state_dict(ckpt[name], strict=True)
    if not initialize_heads and (weights / "stage_relocalizer_v3.pth").is_file():
        from calliphase_v3 import RecoveryPipeline

        return RecoveryPipeline.restore(pipe, weights)
    return pipe


def extra_components(logits, visible):
    mask = (logits.detach().cpu().numpy() > 0) & visible
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    return [dict(gt_region_id=None, status="extra", target_mask=labels == i)
            for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= 5]


class SpecialistPipeline(PairPipeline):
    def __init__(self, upstream, weights, device):
        super().__init__(upstream, weights, device)
        # Decode at full canvas resolution using shared 128px features plus both raw
        # glyphs. The full GT is observable even when its BF list is incomplete or empty.
        extra_head = nn.Sequential(
            nn.Conv2d(18, 24, 3, padding=1), nn.ReLU(),
            nn.Conv2d(24, 16, 3, padding=2, dilation=2), nn.ReLU(),
            nn.Conv2d(16, 1, 1),
        )
        nn.init.constant_(extra_head[-1].bias, -3.0)
        self.net.seg_net.extra_head = extra_head.to(self.device)
        presence_head = nn.Sequential(nn.Linear(512, 64), nn.ReLU(), nn.Linear(64, 1))
        nn.init.constant_(presence_head[-1].bias, 2.0)
        self.net.extract_net.presence_head = presence_head.to(self.device)
        self.stage(-1)

    def checkpoint(self, stage, stage_epoch):
        model = self.models[stage]
        if stage == 0:
            return {"net": model.state_dict(), "start_epoch": stage_epoch - 1}
        name = HEAD_NAMES[stage - 1]
        original = {k: v for k, v in model.state_dict().items() if not k.startswith(name + ".")}
        return {"net": original, "start_epoch": stage_epoch - 1, "calliphase_format": FORMAT,
                "prediction_version": PREDICTION_VERSION,
                name: getattr(model, name).state_dict()}

    def extra_logits(self, features, gt, gen):
        context = F.interpolate(features["out_128_16"], size=gen.shape[-2:],
                                mode="bilinear", align_corners=False)
        return self.net.seg_net.extra_head(torch.cat((context, gt, gen), dim=1))

    def segmentation_loss(self, batch):
        images, colors, gt, targets, weights, positive, negative = [], [], [], [], [], [], []
        for s, labels, warped in batch:
            rgb, color = self.seg_inputs(s, warped, s["bf_types"])
            images.append(rgb)
            colors.append(color)
            gt.append(s["gt"])
            target, weight = self.category_targets(s, labels)
            targets.append(target)
            weights.append(weight)
            extra = np.zeros((SIZE, SIZE), np.uint8)
            for region in extra_target_masks(s, labels):
                extra |= region
            positive.append(extra)
            # A verified edit owns the visible insertion. In partial real labels only
            # the annotated positives are known; all other ink is excluded here.
            negative.append((s["gen"] > 0.5) & (extra == 0) &
                            (labels["extra_negatives"] != "ignore_unverified"))
        gen = torch.cat(images)
        category, features = self.net.seg_net(gen, torch.cat(colors))
        weight = self.tensor(np.stack(weights))
        category_loss = F.binary_cross_entropy_with_logits(
            category, self.tensor(np.stack(targets)), weight=weight, reduction="sum"
        ) / weight.sum().clamp_min(1)
        extra = self.extra_logits(features, self.tensor(np.stack(gt))[:, None], gen[:, :1])[:, 0]
        pos, neg = self.tensor(np.stack(positive)), self.tensor(np.stack(negative))
        # Average each sign over its known pixels per glyph; sparse insertions receive
        # supervision even when the canvas contains tens of thousands of background pixels.
        pos_count, neg_count = pos.sum((1, 2)), neg.sum((1, 2))
        pos_loss = (F.softplus(-extra) * pos).sum((1, 2)) / pos_count.clamp_min(1)
        neg_loss = (F.softplus(extra) * neg).sum((1, 2)) / neg_count.clamp_min(1)
        extra_loss = (pos_loss + neg_loss).sum() / ((pos_count + neg_count) > 0).sum().clamp_min(1)
        return category_loss + extra_loss

    def extract(self, packed):
        mask, fused = self.net.extract_net(*packed, return_fused=True)
        pooled = torch.cat((fused.mean((2, 3)), fused.amax((2, 3))), dim=1)
        return mask, self.net.extract_net.presence_head(pooled).flatten()

    def reference_losses(self, s, labels, warped):
        if labels["coverage"]["BF"] == "absent" or not len(warped):
            return
        by_id = {v["gt_region_id"]: v for v in labels["by_ref"]}
        queries = [by_id[s["refs"][i]["id"]] for i in s["bf_indices"]]
        known = [k for k, v in enumerate(queries)
                 if v["state_valid"] and v["status"] in ("matched", "missing")]
        if not known:
            return
        packed, cuts = self.extraction_inputs(s, warped, [])
        masks, mask_valid = supervision(s, labels)
        for start in range(0, len(known), 8):
            ids = known[start:start + 8]
            logits, exists = self.extract(tuple(v[ids] for v in packed))
            missing = self.tensor([queries[k]["status"] == "missing" for k in ids])
            # Missing queries are rare. The target comes from the status label, even
            # when a matched instance has no usable mask or falls outside its crop.
            state_loss = F.binary_cross_entropy_with_logits(
                -exists, missing, pos_weight=exists.new_tensor(MISSING_STATE_WEIGHT)
            )
            mask_targets, mask_indices = [], []
            for j, k in enumerate(ids):
                ref = s["bf_indices"][k]
                if queries[k]["status"] == "matched" and mask_valid[ref]:
                    y0, y1, x0, x1 = cuts[k]
                    visible = masks[ref, y0:y1, x0:x1]
                    if not visible.any():
                        continue
                    target = self.tensor(visible)[None, None]
                    mask_targets.append(F.interpolate(target, (SIZE, SIZE), mode="nearest"))
                    mask_indices.append(j)
            loss = PRESENCE_LOSS_WEIGHT * state_loss
            if mask_targets:
                mask_loss = F.binary_cross_entropy_with_logits(logits[mask_indices], torch.cat(mask_targets))
                loss = loss + POSITIVE_MASK_LOSS_WEIGHT * mask_loss
            yield loss, len(ids)

    @torch.no_grad()
    def predict(self, s, warped=None, *, include_local_missing=False):
        result, _, _ = self.predict_with_features(s, warped, include_local_missing=include_local_missing)
        return result

    @torch.no_grad()
    def predict_with_features(self, s, warped=None, *, include_local_missing=False):
        """Return the finalized v2.2 output, query priors and detached whole-glyph features."""
        indices = s["bf_indices"]
        field = self.registration_grid(s) if s["refs"] else None
        if warped is None:
            warped = self.priors(s, field) if len(indices) else s["anchors"][:0]
        rgb, color = self.seg_inputs(s, warped, s["bf_types"])
        category, features = self.net.seg_net(rgb, color)
        extra = self.extra_logits(features, self.tensor(s["gt"])[None, None], rgb[:, :1])
        masks = np.zeros_like(s["anchors"], dtype=bool)
        presence = [None] * len(s["refs"])
        if len(indices):
            packed, cuts = self.crop_queries(warped, s["bf_types"], rgb, category, features)
            for start in range(0, len(cuts), 8):
                selection = slice(start, start + 8)
                logits, exists = self.extract(tuple(v[selection] for v in packed))
                masks[indices[selection]] = self.net._ExtractStroke__to_original_stroke(
                    logits > 0, cuts[selection]
                )
                for i, prob in zip(indices[selection], exists.sigmoid().cpu().tolist()):
                    presence[i] = prob
        polygons = self.jt_polygons(s, field[0]) if field is not None else {}
        result = decode(s, masks, [], [], polygons, presence)
        extras = extra_components(extra[0, 0], s["gen"] > 0.5)
        registered = []
        if field is not None and extras:
            # SDNet's grid is indexed by GT. Its values are sampling positions in GEN.
            grid_xy = ((field[0][0] + 1) * ((SIZE - 1) / 2)).cpu().numpy()
            matched_jt = {v["gt_region_id"]: v["target_polygons"][0] for v in result["by_ref"]
                          if v["level"] == "JT" and v["status"] == "matched"}
            updated, extras, registered = reconcile_registered_ink(s, grid_xy, masks, presence, extras, matched_jt)
            repaired_ids = {v["gt_region_id"] for v in registered if v["level"] == "BF"}
            for i in indices:
                item = result["by_ref"][i]
                if item["gt_region_id"] in repaired_ids:
                    item.update(matched_ink_geometry(updated[i], s["anchors"][i], s["wh"]))
        result.update(prediction_version=PREDICTION_VERSION, extras=extras, registered_regions=registered)
        if include_local_missing:
            candidates = super().missing_segments(s)
            result["local_missing_version"] = LOCAL_MISSING_VERSION
            result["missing_segments"] = []
            if candidates:
                if field is None:
                    field = self.registration_grid(s)
                grid_xy = ((field[0][0] + 1) * ((SIZE - 1) / 2)).cpu().numpy()
                result["missing_segments"] = [
                    self.missing_item(s, item, patch)
                    for item, patch in missing_residuals(s, grid_xy, result["by_ref"], candidates)
                ]
        # Only amend rejected by_ref entries. The v2 extra and v2.1 gap decisions
        # have already consumed the original states and cannot be changed here.
        review_missing_stages(s, warped, masks, result["by_ref"], result["extras"])
        return result, warped, (features["out_64_32"].detach(), category.detach())

    @torch.no_grad()
    def missing_segments(self, s):
        return self.predict(s, include_local_missing=True)["missing_segments"]
