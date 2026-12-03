"""Independent local BF relocalization over a frozen v2.2 extractor."""

import hashlib

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from calliphase_io import SIZE, mask_iou, matched_ink_geometry, supervision

VERSION = "v3"
FILENAME = "stage_relocalizer_v3.pth"
ROI = 64
BASE_FILES = ("sdnet_model.pth", "model.pth", "model_extract.pth")
ACCEPT = 0.80


def base_hashes(directory):
    hashes = {}
    for name in BASE_FILES:
        h = hashlib.sha256()
        with (directory / name).open("rb") as f:
            for block in iter(lambda: f.read(1024 * 1024), b""):
                h.update(block)
        hashes[name] = h.hexdigest()
    return hashes


def window(prior):
    y, x = np.nonzero(prior > 0.5)
    if not len(x):
        return None
    side = min(SIZE, max(32, 2 * max(int(np.ptp(x)), int(np.ptp(y))) + 16))
    x0 = int(np.clip((x.min() + x.max() + 1 - side) // 2, 0, SIZE - side))
    y0 = int(np.clip((y.min() + y.max() + 1 - side) // 2, 0, SIZE - side))
    return y0, y0 + side, x0, x0 + side


def sample_grid(boxes, device, size=ROI):
    bounds = torch.tensor(boxes, dtype=torch.float32, device=device)
    y0, y1, x0, x1 = bounds.unbind(1)
    t = (torch.arange(size, device=device) + 0.5) / size
    x = (x0[:, None] + (x1 - x0)[:, None] * t) * (2 / SIZE) - 1
    y = (y0[:, None] + (y1 - y0)[:, None] * t) * (2 / SIZE) - 1
    return torch.stack((x[:, None, :].expand(-1, size, -1), y[:, :, None].expand(-1, -1, size)), -1)


def aligned_patch(x, grid):
    return F.grid_sample(x, grid, align_corners=False, padding_mode="border")


class StageRelocalizer(nn.Module):
    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(nn.Conv2d(51, 32, 3, padding=1), nn.GroupNorm(4, 32), nn.SiLU())
        self.context = nn.Sequential(nn.Conv2d(32, 48, 3, stride=2, padding=1), nn.GroupNorm(6, 48),
                                     nn.SiLU(), nn.Conv2d(48, 48, 3, padding=1), nn.SiLU())
        self.mask_head = nn.Sequential(nn.Conv2d(80, 24, 3, padding=1), nn.SiLU(), nn.Conv2d(24, 1, 1))
        self.presence_head = nn.Sequential(nn.Linear(144, 48), nn.SiLU(), nn.Linear(48, 1))

    def forward(self, frozen_features, gen, own, others):
        high = self.local(torch.cat((frozen_features, gen, own, others), dim=1))
        low = self.context(high)
        prompt = F.avg_pool2d(own, 2)
        local_mean = (low * prompt).sum((2, 3)) / prompt.sum((2, 3)).clamp_min(1e-6)
        scores = self.presence_head(torch.cat((local_mean, low.mean((2, 3)), low.amax((2, 3))), dim=1))
        up = F.interpolate(low, size=high.shape[-2:], mode="bilinear", align_corners=False)
        return self.mask_head(torch.cat((high, up), 1)), scores.flatten()


class RecoveryPipeline:
    def __init__(self, base):
        self.base = base
        self.base.stage(-1)
        self.branch = StageRelocalizer().to(base.device).eval()

    @classmethod
    def restore(cls, base, weights):
        ck = torch.load(weights / FILENAME, map_location="cpu")
        if ck["version"] != VERSION or ck["base_sha256"] != base_hashes(weights):
            raise ValueError("v3 branch and frozen base weights do not match")
        pipe = cls(base)
        pipe.branch.load_state_dict(ck["branch"])
        return pipe

    def stage(self, index):
        if index != -1:
            raise ValueError("Train only the separate v3 branch")
        self.branch.eval()

    def _queries(self, s, priors, features, ks, boxes):
        shared, category = features
        grid = sample_grid(boxes, self.base.device)
        own = self.base.tensor(priors[ks])[:, None]
        cover = self.base.tensor((priors > 0.5).sum(axis=0))[None, None]
        others = (cover - (own > 0.5).float()).clamp(0, 1)
        gen = self.base.tensor(s["gen"])[None, None].expand(len(ks), -1, -1, -1)
        with torch.no_grad():
            native = sample_grid(boxes, self.base.device, SIZE)
            groups = [self.base.channel(s["bf_types"][k]) for k in ks]
            seg = aligned_patch(category[0, groups].sigmoid()[:, None], native)
            gray = aligned_patch(gen, native).expand(-1, 3, -1, -1)
            local_target = self.base.net.extract_net.conv1(torch.cat((seg, gray), dim=1))
            context = aligned_patch(shared.expand(len(ks), -1, -1, -1), grid)
            frozen = torch.cat((context, local_target), dim=1)
        return self.branch(frozen,
                           aligned_patch(gen, grid), aligned_patch(own, grid), aligned_patch(others, grid))

    def training_loss(self, s, labels, rng, cached_priors=None):
        if not len(s["bf_indices"]) or labels["coverage"]["BF"] == "absent":
            return None
        pred, priors, features = self.base.predict_with_features(s, cached_priors)
        masks, valid = supervision(s, labels)
        by_id = {v["gt_region_id"]: v for v in labels["by_ref"]}
        positives, difficult, missing = [], [], []
        for k, i in enumerate(s["bf_indices"]):
            ref = pred["by_ref"][i]
            label = by_id[ref["gt_region_id"]]
            if not label["state_valid"] or label["status"] not in ("missing", "matched"):
                continue
            if label["status"] == "missing":
                missing.append(k)
            elif ref["status"] != "matched" or (valid[i] and mask_iou(ref["target_mask"], masks[i]) < 0.5):
                difficult.append(k)
            else:
                positives.append(k)
        # Reserve one support example for a small starting/ending phase, when available.
        endpoints = [k for k in positives if s["refs"][s["bf_indices"][k]].get("phase") in ("起笔", "收笔")]
        normal = []
        if endpoints:
            endpoints.sort(key=lambda k: np.count_nonzero(priors[k] > 0.5))
            normal.append(rng.choice(endpoints[:(len(endpoints) + 1) // 2]))
            positives.remove(normal[0])
        normal.extend(rng.sample(positives, min(4 - len(normal), len(positives))))
        selected = missing + difficult + normal
        queries = [(k, window(priors[k])) for k in selected]
        kept = [(k, b) for k, b in queries if b is not None]
        if not kept:
            return None
        ks, boxes = zip(*kept)
        ks = list(ks)
        logits, state = self._queries(s, priors, features, ks, boxes)
        ids = s["bf_indices"][ks]
        absent = self.base.tensor([k in missing for k in ks])
        state_loss = F.binary_cross_entropy_with_logits(-state, absent, pos_weight=state.new_tensor(16.0))
        target = self.base.tensor(masks[ids])[:, None]
        target = F.grid_sample(target, sample_grid(boxes, self.base.device), mode="nearest", align_corners=False)
        use = (absent == 0) & self.base.tensor(valid[ids]).bool() & (target.sum((1, 2, 3)) > 0)
        mask_loss = state.new_zeros(())
        if use.any():
            t = target[use]
            l = logits[use]
            prob = l.sigmoid()
            dice = (2 * (prob * t).sum((1, 2, 3)) + 1) / ((prob + t).sum((1, 2, 3)) + 1)
            mask_loss = F.binary_cross_entropy_with_logits(l, t) + 1 - dice.mean()
        return 0.25 * state_loss + mask_loss, len(ks), int(absent.sum().item()), len(difficult)

    @torch.no_grad()
    def predict(self, s, warped=None, *, include_local_missing=False):
        frozen, priors, features = self.base.predict_with_features(s, warped, include_local_missing=include_local_missing)
        result = dict(frozen, prediction_version=VERSION, by_ref=list(frozen["by_ref"]))
        requested = [(k, window(priors[k])) for k, i in enumerate(s["bf_indices"])
                     if result["by_ref"][i]["status"] == "missing"]
        kept = [(k, box) for k, box in requested if box is not None]
        if not kept:
            return result
        reserved = np.zeros_like(s["gen"], dtype=bool)
        for extra in result["extras"]:
            reserved |= extra["target_mask"]
        ks, boxes = zip(*kept)
        masks, exists = self._queries(s, priors, features, list(ks), boxes)
        for k, box, logit, probability in zip(ks, boxes, masks[:, 0], exists.sigmoid().tolist()):
            if probability < ACCEPT:
                continue
            y0, y1, x0, x1 = box
            candidate = np.zeros_like(reserved)
            candidate[y0:y1, x0:x1] = cv2.resize(logit.cpu().numpy(), (x1-x0, y1-y0)) > 0
            area = np.count_nonzero(candidate)
            visible = candidate & (s["gen"] > 0.5)
            if not area or np.count_nonzero(visible) < 0.8 * area or (candidate & reserved).any():
                continue
            own = mask_iou(visible, priors[k] > 0.5)
            rival = max((mask_iou(visible, p > 0.5) for j, p in enumerate(priors) if j != k), default=0.0)
            if own <= rival:
                continue
            i = s["bf_indices"][k]
            item = dict(result["by_ref"][i])
            item.pop("expected_polygon", None)
            item.update(matched_ink_geometry(visible, s["anchors"][i], s["wh"]), status="matched",
                        v3_review=dict(previous_status="missing", probability=probability,
                                       own_prior_iou=own, best_other_prior_iou=rival))
            result["by_ref"][i] = item
        return result

    def missing_segments(self, s):
        return self.base.missing_segments(s)

    def registration_grid(self, s):
        return self.base.registration_grid(s)
