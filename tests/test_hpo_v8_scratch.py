"""CPU tests for from-scratch ep14 Option-A HPO switches, gradient scale probe, and wave planner."""

import json
from pathlib import Path
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
SCRATCH_DIR = ROOT / "tools/hpo_v8_scratch"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SCRATCH_DIR))

import train_runb_v7 as train
from test_runb_v7_loss import layout, meta, model_and_teacher
from test_runb_v7_runtime import TinyRecords, shim, tiny_generator
import grad_probe
import scratch_hpo as sh
from util.v7_loss import adv_schedule, bf_local_weight


class _TinyPatchDisc(torch.nn.Module):
    """Minimal 1x1 PatchGAN stub compatible with 2x4 / 8x8 unit-test canvases."""

    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(2, 1, kernel_size=1)

    def forward(self, condition_gray, glyph_gray):
        x = torch.cat((condition_gray, glyph_gray), 1) * 2.0 - 1.0
        return self.conv(x)


def test_disc_start_epoch_and_warmup_switches_runtime(tmp_path, monkeypatch):
    sentinel = object()
    # Default behavior matches legacy adv_start_epoch - 1.
    assert [ep for ep in range(10) if train.disc_is_active(sentinel, ep, 8)] == [7, 8, 9]
    # Explicit disc_start_epoch=0 activates D from ep0 even when adv starts at ep8.
    assert [ep for ep in range(10) if train.disc_is_active(sentinel, ep, 8, 0)] == list(range(10))
    assert train.disc_is_active(None, 0, 8, 0) is False

    # Verify custom warmup curves on a real model stub.
    model, _ = model_and_teacher()
    model.edge_warmup_epochs, model.loss_warmup_duration, model.edge_weight_final = 6, 8, 0.8
    model.bf_warmup_epochs, model.bf_warmup_duration, model.bf_weight_final = 5, 5, 0.5
    model.adv_weight, model.adv_start_epoch, model.adv_ramp_epochs = 0.2, 8, 8
    from util.v7_gan import PatchDiscriminator, attach_discriminator

    attach_discriminator(model, PatchDiscriminator())
    assert [bf_local_weight(model, e) for e in (0, 4, 5, 6, 10)] == pytest.approx([0.0, 0.0, 0.0, 0.1, 0.5])
    assert [adv_schedule(model, e) for e in (0, 7, 8, 11, 15, 20)] == pytest.approx(
        [0.0, 0.0, 0.025, 0.1, 0.2, 0.2]
    )

    # Full 1-epoch CPU training verifying D trains at ep0 when --disc-start-epoch 0 and adv starts at ep8.
    monkeypatch.setattr(train, "generator", tiny_generator)
    monkeypatch.setattr(train, "PatchDiscriminator", _TinyPatchDisc)
    monkeypatch.setattr(train, "check_inputs", shim)
    monkeypatch.setattr(train, "datasets", lambda *unused: (TinyRecords(), TinyRecords(True)))
    monkeypatch.setattr(train, "validation_card", lambda *a, **kw: b"x")

    out_dir = tmp_path / "run_disc_ep0"
    args = train.parser().parse_args(
        [
            "--device", "cpu",
            "--output", str(out_dir),
            "--epochs", "1",
            "--workers", "0",
            "--batch-size", "8",
            "--effective-batch", "32",
            "--mode-cycle", "full40",
            "--warmup-epochs", "10",
            "--edge-start-epoch", "6",
            "--edge-ramp-epochs", "8",
            "--bf-start-epoch", "5",
            "--bf-ramp-epochs", "5",
            "--adv-weight", "0.1",
            "--adv-start-epoch", "8",
            "--adv-ramp-epochs", "8",
            "--disc-start-epoch", "0",
            "--disc-accum", "2",
            "--train-preview-count", "0",
            "--no-val-cards",
            "--no-save-last",
        ]
    )
    train.fit(args, 0, 1, torch.device("cpu"))
    hparams = json.loads((out_dir / "hparams.json").read_text(encoding="utf-8"))
    assert hparams["edge_warmup_epochs"] == 6
    assert hparams["edge_warmup_duration"] == 8
    assert hparams["bf_warmup_epochs"] == 5
    assert hparams["bf_warmup_duration"] == 5
    assert hparams["adv_start_epoch"] == 8
    assert hparams["adv_ramp_epochs"] == 8
    assert hparams["disc_start_epoch"] == 0

    ep0 = json.loads((out_dir / "epochs/epoch-000.json").read_text(encoding="utf-8"))
    assert ep0["gan"]["d_steps"] > 0
    assert ep0["gan"]["adv_weight"] == 0.0


def test_grad_probe_normalizes_tiny_scale_loss_accurately():
    torch.manual_seed(0)
    model, teacher = model_and_teacher(min_support=4)
    modes = ["BF", "JT", "FULL"]
    im, gt, mask, valid = layout(modes, pixel=True)
    batch = {
        "image": im,
        "target": gt,
        "mask": mask,
        "valid": valid,
        **meta(modes),
    }

    # Add a small trainable head weight that pred depends on, matching ProgressiveDecoder.head behavior.
    head = torch.nn.Conv2d(3, 3, kernel_size=1)
    with torch.no_grad():
        head.weight.copy_(torch.eye(3).view(3, 3, 1, 1))
        head.bias.zero_()
    model.decoder_pred = torch.nn.Sequential(head)
    model.forward_encoder = lambda i, t, m: i
    model.forward_decoder = lambda z: model.decoder_pred(z)
    model.vgg_loss.vgg = lambda x: [x, x * 0.5]
    model.vgg_loss.weights = [1.0, 0.5]
    model.skeleton_min_pixels = 1
    # Ensure lower half of GT contains dark ink stroke pixels so skeleton_recall_loss is active.
    gt[:, :, gt.shape[2] // 2 + 2 : gt.shape[2] - 2, 2 : gt.shape[3] - 2] = -2.0

    # First probe at nominal VGG scale.
    disc = _TinyPatchDisc()
    rep1 = grad_probe.probe_gradient_scales(
        model, [batch], torch.device("cpu"), disc=disc, disc_warmup_steps=1, max_batches=1
    )
    for k in grad_probe.SCALED_KEYS:
        assert rep1["scale_factors"][k] > 0 and torch.isfinite(torch.tensor(rep1["scale_factors"][k]))
    assert rep1["terms"]["rgb"]["cos_with_rgb_mean"] == pytest.approx(1.0, abs=1e-5)

    # Now shrink raw VGG style output by 20x -> s_style MUST scale up by exactly 20x!
    orig_vgg = model.vgg_loss.forward
    model.vgg_loss.forward = lambda *a, **kw: orig_vgg(*a, **kw) * 0.05
    rep2 = grad_probe.probe_gradient_scales(
        model, [batch], torch.device("cpu"), disc=disc, disc_warmup_steps=0, max_batches=1
    )
    ratio = rep2["scale_factors"]["style"] / rep1["scale_factors"]["style"]
    assert ratio == pytest.approx(20.0, rel=1e-3)


def test_dual_kill_switch_gates_ep12_and_ep16():
    space = json.loads((SCRATCH_DIR / "search_space_scratch.json").read_text(encoding="utf-8"))
    g12, g16 = space["kill_switches"]

    ok12 = {
        "train_loss": 0.9,
        "validation": {"loss": 0.55, "IoU": 0.42, "mid_gray": 0.025, "ink_ratio": 0.99},
        "gan": {"d_loss": 1.6, "d_steps": 50},
    }
    kill, reasons = sh.check_kill_switch_gate(ok12, g12)
    assert not kill and not reasons

    bad12 = {
        "train_loss": 1.1,
        "validation": {"loss": 0.85, "IoU": 0.12, "mid_gray": 0.11, "ink_ratio": 1.0},
        "gan": {"d_loss": 0.05, "d_steps": 50},
    }
    kill, reasons = sh.check_kill_switch_gate(bad12, g12)
    assert kill and len(reasons) == 3

    bad16 = {
        "train_loss": 1.0,
        "validation": {"loss": 0.65, "IoU": 0.45, "mid_gray": 0.06, "ink_ratio": 1.22},
        "gan": {"d_loss": 1.5, "d_steps": 50},
    }
    kill, reasons = sh.check_kill_switch_gate(bad16, g16, control_val_l1=0.50)
    assert kill and len(reasons) == 3


def test_end_to_end_scratch_hpo_stage0_to_wave3_dry_run(tmp_path):
    space_path = SCRATCH_DIR / "search_space_scratch.json"
    space = json.loads(space_path.read_text(encoding="utf-8"))
    work = tmp_path / "scratch_run1"
    for d in ("configs", "results", "logs"):
        (work / d).mkdir(parents=True, exist_ok=True)

    # Stage 0
    s0 = sh.plan_stage0(work, space, space_path, work_rel="codex_help/hpo_v8_scratch/run1")
    assert s0["trial_ids"] == ["s0_anchor_30ep"]
    dry0 = sh.run_trial(work / "configs/s0_anchor_30ep.json", space_path, dry_run=True)
    assert dry0["status"] == "dry_run_ok"
    assert "--init-from" not in dry0["cmd"]
    assert "--disc-start-epoch" in dry0["cmd"] and dry0["cmd"][dry0["cmd"].index("--disc-start-epoch") + 1] == "0"
    assert dry0["cmd"][dry0["cmd"].index("--edge-start-epoch") + 1] == "6"
    assert dry0["cmd"][dry0["cmd"].index("--edge-ramp-epochs") + 1] == "8"
    assert dry0["cmd"][dry0["cmd"].index("--adv-start-epoch") + 1] == "8"
    assert dry0["cmd"][dry0["cmd"].index("--adv-ramp-epochs") + 1] == "8"
    assert dry0["cmd"][dry0["cmd"].index("--bf-start-epoch") + 1] == "5"
    assert dry0["cmd"][dry0["cmd"].index("--bf-ramp-epochs") + 1] == "5"

    # Mock Stage 0 gradient scale probe output -> Wave 1
    scales = {
        "style": 18.5,
        "edge": 0.9,
        "bf": 0.6,
        "skeleton": 0.8,
        "content": 1.2,
        "tolerance": 1.5,
        "adv": 0.25,
    }
    w1 = sh.plan_wave1(work, space, space_path, scales, work_rel="codex_help/hpo_v8_scratch/run1")
    assert len(w1["trial_ids"]) == 16
    seen_style = []
    for tid in w1["trial_ids"]:
        cfg_p = work / "configs" / f"{tid}.json"
        dry = sh.run_trial(cfg_p, space_path, dry_run=True)
        assert dry["status"] == "dry_run_ok"
        assert "--init-from" not in dry["cmd"]
        sp = dry["search_params"]
        for k in space["alpha_to_cli_map"]:
            assert 0.0 <= sp[k] <= 1.0
        assert 0.0 <= sp["bf_extra_k"] <= 4.0
        assert 0.0 <= sp["bf_missing_k"] <= 8.0
        seen_style.append(dry["cli_params"]["style_weight"])
    # Option A auto-rescales style_weight up to ~18.5 rather than capping at 1.0!
    assert max(seen_style) > 10.0

    # Mock Wave 1 results (force alpha_skeleton near upper boundary 1.0 on top trials -> verify auto-expand)
    for idx, tid in enumerate(w1["trial_ids"]):
        cfg = json.loads((work / "configs" / f"{tid}.json").read_text(encoding="utf-8"))
        sp = dict(cfg["search_params"])
        j = 0.50 + 0.002 * idx
        if idx >= 13:
            sp["alpha_skeleton"] = 0.96
            j = 0.54 + 0.001 * idx
        res = {
            "trial_id": tid,
            "wave": "wave1",
            "status": "completed",
            "search_params": sp,
            "cli_params": cfg["cli_params"],
            "score": {
                "feasible": idx != 0,
                "select": {"j_hpo": j, "iou@0.5": 0.55 + 0.002 * idx, "bF@2": 0.34 + 0.001 * idx},
            },
        }
        (work / "results" / f"{tid}.json").write_text(json.dumps(res), encoding="utf-8")

    # Wave 2 TPE + automatic boundary expansion
    w2 = sh.plan_wave2(work, space, space_path, scales, work_rel="codex_help/hpo_v8_scratch/run1")
    assert len(w2["trial_ids"]) == 10
    assert "alpha_skeleton" in w2["expanded_params"]
    for tid in w2["trial_ids"]:
        dry = sh.run_trial(work / "configs" / f"{tid}.json", space_path, dry_run=True)
        assert dry["status"] == "dry_run_ok"

    # Wave 3 Top-3 + S0_80ep with lockbox reveal
    w3 = sh.plan_wave3(work, space, space_path, work_rel="codex_help/hpo_v8_scratch/run1")
    assert len(w3["trial_ids"]) == 4
    assert w3["trial_ids"][0] == "w3_s0_anchor_80ep"
    for tid in w3["trial_ids"]:
        cfg = json.loads((work / "configs" / f"{tid}.json").read_text(encoding="utf-8"))
        assert cfg["epochs"] == 80 and cfg["reveal_lockbox"] is True
        dry = sh.run_trial(work / "configs" / f"{tid}.json", space_path, dry_run=True)
        assert dry["status"] == "dry_run_ok"
