import numpy as np
import torch

from util.pen_loss import terminal_detail_loss, terminal_region
from util.v7_loss import hard_sample_weights


def _canvas():
    ink = np.zeros((64, 64), bool)
    ink[30:34, 8:56] = True  # one horizontal stroke: 2 terminals
    ink[10:13, 30:33] = True  # a dot (small component)
    return ink


def test_terminal_region_covers_ends_and_dot_not_middle():
    r = terminal_region(_canvas(), radius=6)
    assert r[32, 9] and r[32, 54]
    assert r[11, 31]
    assert not r[32, 32]


def _norm(gray):
    rgb = torch.from_numpy(gray).float()[None, None].repeat(1, 3, 1, 1)
    mean = torch.tensor((0.485, 0.456, 0.406))[None, :, None, None]
    std = torch.tensor((0.229, 0.224, 0.225))[None, :, None, None]
    return (rgb - mean) / std


def test_terminal_loss_penalizes_truncated_tail_and_missing_dot():
    ink = _canvas()
    gt = _norm(np.where(ink, 0.0, 1.0))
    sup = torch.ones(1, 1, 64, 64, dtype=torch.bool)
    good = terminal_detail_loss(gt.clone(), gt, sup, min_pixels=1)
    bad_ink = ink.copy()
    bad_ink[30:34, 46:56] = False
    bad_ink[10:13, 30:33] = False
    bad = terminal_detail_loss(_norm(np.where(bad_ink, 0.0, 1.0)), gt, sup, min_pixels=1)
    assert good.item() < 1e-6 < bad.item()


def test_spread_loss_zero_for_shift_positive_for_shrink():
    from util.pen_loss import ink_spread_loss

    ink = _canvas()
    gt = _norm(np.where(ink, 0.0, 1.0))
    sup = torch.ones(1, 1, 64, 64, dtype=torch.bool)
    shifted = _norm(np.where(np.roll(ink, (3, 2), (0, 1)), 0.0, 1.0))
    small = np.zeros_like(ink)
    small[30:34, 16:48] = True
    small[14:17, 30:33] = True
    assert ink_spread_loss(shifted, gt, sup, min_mass=1).item() < 1e-4
    assert ink_spread_loss(_norm(np.where(small, 0.0, 1.0)), gt, sup, min_mass=1).item() > 0.1


def test_hard_weights_upweight_high_loss_record():
    class M:
        hard_gamma = 1.0
    m = M()
    assert hard_sample_weights(m, ["a", "b"], ["FULL", "FULL"], torch.tensor([0.2, 0.6])).tolist() == [1.0, 1.0]
    w = hard_sample_weights(m, ["a", "b"], ["FULL", "FULL"], torch.tensor([0.2, 0.6])).tolist()
    assert w[0] == 0.5 and 1.4 < w[1] <= 2.0
    m.hard_gamma = 0.0
    assert hard_sample_weights(m, ["a"], ["FULL"], torch.tensor([0.2])) is None
