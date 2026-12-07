from collections import Counter
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from PIL import Image
import torch

from data.v7_sampler import Draw
from util.v7_dashboard import PARTS
from test_runb_v7_loss import layout, meta, model_and_teacher
from util.v7_dashboard import train_slots
from util.v7_preview import card, png
from util.v7_stroke_card import archived_prediction


def test_gallery_has_128_chronological_real_samples_from_all_modes():
    seq = ["BF"] * 8 + ["JT", "FULL"]
    plan = [Draw(i, seq[(i // 2) % 10], i) for i in range(1088)]
    slots = train_slots(plan, 2)
    assert len(slots) == 128 and all(i % 2 == 0 for i in slots)
    assert list(slots.values()) == list(range(128)) and list(slots) == sorted(slots)
    assert slots == train_slots(plan, 2)
    counts = Counter(plan[i].mode for i in slots)
    assert all(v > 0 for v in counts.values()) and len(counts) == 3
    assert abs(counts["BF"] - 102) <= 2
    assert max(slots) - min(slots) > 1000


@pytest.mark.parametrize("modes", [["BF", "BF", "BF"], ["BF", "JT", "FULL"], ["JT"]])
def test_detached_loss_components_leave_original_value_gradients_and_forward_calls_unchanged(modes):
    raw, teacher = model_and_teacher()
    reference, _ = model_and_teacher()
    reference.load_state_dict(raw.state_dict())
    im, gt, mask, valid = layout(modes)
    flags = [False] if modes == ["JT"] else [True] * len(modes)
    with patch.object(raw, "forward_encoder", wraps=raw.forward_encoder) as enc:
        actual, _, _, parts = raw(
            im,
            gt,
            mask,
            valid,
            epoch=30,
            no_gan=True,
            v7_batch=dict(**meta(modes, flags), report_loss_parts=True),
        )
    expected, _, _ = reference(
        im, gt, mask, valid, epoch=30, no_gan=True, v7_batch=meta(modes, flags)
    )
    assert enc.call_count == 1 and teacher.call_count == sum(
        m != "BF" and b for m, b in zip(modes, flags)
    )
    assert not parts.requires_grad and parts.shape == (len(PARTS),)
    torch.testing.assert_close(parts.sum(), actual.double(), rtol=2e-6, atol=1e-7)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    actual.backward()
    expected.backward()
    for a, b in zip(raw.parameters(), reference.parameters()):
        if a.grad is not None:
            torch.testing.assert_close(a.grad, b.grad, rtol=0, atol=0)


def test_archived_card_requires_matching_real_source_and_gt():
    from test_runb_v7_runtime import TinyRecords
    from torch.utils.data import default_collate

    b = default_collate([TinyRecords(True)[0]])
    # Simulate a real 448px canvas to exercise its 158px legacy projection.
    for key in ("image", "target", "valid"):
        b[key] = torch.nn.functional.interpolate(b[key], (896, 448), mode="nearest")
    b["mask"] = torch.zeros((1, 56, 28), dtype=torch.bool)
    b["mask"][:, 28:] = True
    p = b["target"] * 0.7
    raw = png(card(b, 0, p, None, 16))
    replay = archived_prediction(raw, b)
    assert replay.shape == p.shape
    b["target"] = 1 - b["target"]
    with pytest.raises(ValueError, match="disagree"):
        archived_prediction(raw, b)


def test_v63_strip_pixel_matches_original_renderer(monkeypatch):
    """Compare section against the frozen original v6.3 code, including missing overlays."""
    import subprocess
    from util.v7_preview import font_path
    from tools.stroke_tb_preview import stroke_section

    font = font_path() or "DejaVuSans.ttf"
    root = Path(__file__).resolve().parents[1]
    source = subprocess.check_output(
        ["git", "show", "c9e4806d:tools/stroke_tb_preview.py"], cwd=root, text=True
    )
    oldmod = {"__name__": "frozen_v63_preview"}
    exec(compile(source, "v6.3/tools/stroke_tb_preview.py", "exec"), oldmod)
    old = Image.new("RGB", (896, 1177), "white")
    gen = Image.new("RGB", (224, 224), (217, 217, 217))
    region = np.zeros((224, 224), bool)
    region[22:45, 35:57] = True
    matched = np.zeros_like(region)
    matched[30:38, 32:36] = True
    y, x = np.indices(region.shape)
    grid = np.stack((x + 3, y - 1), -1)
    colors = [(20, 150, 100), (224, 58, 42)]
    layers = [[(region, colors[0])], [(matched, colors[0]), (region, colors[1])], [], []]
    legend = [(colors[0], "1 横-起"), (colors[1], "额外墨迹")]
    kwargs = dict(
        missing_stages=[(2, region)],
        missing_segments=[region],
        gt_to_gen_xy=grid,
        matched_bf=matched,
    )
    oldpng = oldmod["layout"](
        old, ("A", "B"), True, gen, layers, legend, "source", font, 1, **kwargs
    )
    ref = Image.open(BytesIO(oldpng))
    strip = stroke_section(
        Image.new("RGB", (224, 224), "white"), gen, layers, legend, "source", font, **kwargs
    )
    np.testing.assert_array_equal(np.asarray(ref)[567:], np.asarray(strip))
