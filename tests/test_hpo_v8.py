"""Tests for Scheme B CLI extensions in train_runb_v7.py and tools/hpo_v8/ HPO suite."""

import json
from pathlib import Path
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
HPO_DIR = ROOT / "tools/hpo_v8"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HPO_DIR))

import train_runb_v7 as train
from test_runb_v7_runtime import TinyRecords, shim, tiny_generator
import analyze_hpo
import hpo_controller as ctrl
import score_trial as st
import trial_wrapper as tw


def test_scheme_b_mode_cycles_and_effective_batch_runtime(tmp_path, monkeypatch):
    assert train.mode_ratios(train.MODE_CYCLES["full50"]) == pytest.approx(
        {"BF": 0.3, "JT": 0.2, "FULL": 0.5}
    )
    assert train.mode_ratios(train.MODE_CYCLES["full60"]) == pytest.approx(
        {"BF": 0.2, "JT": 0.2, "FULL": 0.6}
    )

    monkeypatch.setattr(train, "generator", tiny_generator)
    monkeypatch.setattr(train, "check_inputs", shim)
    monkeypatch.setattr(train, "datasets", lambda *unused: (TinyRecords(), TinyRecords(True)))
    val_cards_called = [0]
    monkeypatch.setattr(
        train,
        "validation_card",
        lambda *a, **kw: val_cards_called.__setitem__(0, val_cards_called[0] + 1) or b"x",
    )

    out_dir = tmp_path / "run_eb32"
    args = train.parser().parse_args(
        [
            "--device",
            "cpu",
            "--output",
            str(out_dir),
            "--epochs",
            "1",
            "--workers",
            "0",
            "--batch-size",
            "8",
            "--effective-batch",
            "32",
            "--mode-cycle",
            "full50",
            "--weight-decay",
            "0.05",
            "--layer-decay",
            "0.75",
            "--clip-grad",
            "2.0",
            "--style-weight",
            "10.0",
            "--edge-weight",
            "0.4",
            "--bf-weight",
            "0.25",
            "--train-preview-count",
            "0",
            "--no-val-cards",
            "--no-save-last",
            "--snapshot-every",
            "1",
        ]
    )
    train.fit(args, 0, 1, torch.device("cpu"))

    assert val_cards_called[0] == 0
    assert not (out_dir / "checkpoint-last.pth").exists()
    assert (out_dir / "checkpoint-epoch-000.pth").is_file()
    assert (out_dir / "checkpoint-best-val-l1.pth").is_file()
    hparams = json.loads((out_dir / "hparams.json").read_text(encoding="utf-8"))
    assert hparams["effective_batch"] == 32
    assert hparams["weight_decay"] == pytest.approx(0.05)
    assert hparams["layer_decay"] == pytest.approx(0.75)
    assert hparams["clip_grad"] == pytest.approx(2.0)
    assert hparams["style_weight"] == pytest.approx(10.0)
    assert hparams["edge_weight_final"] == pytest.approx(0.4)
    assert hparams["bf_weight_final"] == pytest.approx(0.25)
    ep0 = json.loads((out_dir / "epochs/epoch-000.json").read_text(encoding="utf-8"))
    assert ep0["optimizer_updates"] == ep0["train_samples"] // 32 == 4
    assert ep0["train_image_count"] == 0


def test_scheme_b_rejects_incompatible_no_save_last_and_bad_effective_batch(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "check_inputs", shim)
    args = train.parser().parse_args(
        ["--device", "cpu", "--output", str(tmp_path / "bad1"), "--no-save-last", "--resume"]
    )
    with pytest.raises(ValueError, match="--no-save-last"):
        train.fit(args, 0, 1, torch.device("cpu"))

    args2 = train.parser().parse_args(
        ["--device", "cpu", "--output", str(tmp_path / "bad2"), "--batch-size", "4", "--effective-batch", "10"]
    )
    with pytest.raises(ValueError, match="invalid"):
        train.fit(args2, 0, 1, torch.device("cpu"))


def test_val_split_148_81_is_leak_free_and_stratified():
    split = json.loads((HPO_DIR / "val_split_148_81.json").read_text(encoding="utf-8"))
    assert split["n_total"] == 229
    assert split["n_select"] == 148 and split["n_lockbox"] == 81
    assert split["shared_target_paths"] == 0
    sel, lock = set(split["select_indices"]), set(split["lockbox_indices"])
    assert not (sel & lock) and (sel | lock) == set(range(229))
    paths = split["expected_target_paths"]
    assert not ({paths[i] for i in sel} & {paths[i] for i in lock})
    assert len(split["by_author"]) == 9
    assert all(v["select"] > 0 and v["lockbox"] > 0 for v in split["by_author"].values())


def test_score_trial_reproduces_real_v8_cont50_and_enforces_hard_constraints(tmp_path):
    space = json.loads((HPO_DIR / "search_space.json").read_text(encoding="utf-8"))
    split = json.loads((HPO_DIR / "val_split_148_81.json").read_text(encoding="utf-8"))
    ps_c50 = ROOT / "codex_help/diag-v8-cont50/out_best/v8c50_best_ep49_per_sample.json"
    ps_ep79 = ROOT / "codex_help/diag-v8/out_ep79/v8_ep79_per_sample.json"

    sc_sealed = st.score_per_sample(ps_c50, space, split, reveal_lockbox=False)
    assert sc_sealed["feasible"] is True
    assert "lockbox" not in sc_sealed and "sealed" in sc_sealed
    assert sc_sealed["select"]["j_hpo"] == pytest.approx(0.5354, abs=5e-4)

    sc_open = st.score_per_sample(ps_c50, space, split, reveal_lockbox=True)
    assert sc_open["all229"]["iou@0.5"] == pytest.approx(0.61324, abs=1e-4)
    assert sc_open["all229"]["macro9_iou"] == pytest.approx(0.63214, abs=1e-4)
    assert sc_open["all229"]["bF@2"] == pytest.approx(0.43208, abs=1e-4)
    assert sc_open["all229"]["j_hpo"] == pytest.approx(0.5567, abs=5e-4)
    assert sc_open["lockbox"]["j_hpo"] == pytest.approx(0.5955, abs=5e-4)

    # v8_cont50 strictly beats v8_ep79 on select, lockbox, and all229.
    sc_79 = st.score_per_sample(ps_ep79, space, split, reveal_lockbox=True)
    assert sc_open["select"]["j_hpo"] > sc_79["select"]["j_hpo"] + 0.03
    assert sc_open["lockbox"]["j_hpo"] > sc_79["lockbox"]["j_hpo"] + 0.04

    # Synthetic ink bloating (inkR=1.045, like v9-t1) MUST fail hard constraint.
    bloated = json.loads(ps_c50.read_text(encoding="utf-8"))
    for row in bloated["val"]:
        row["inkR"] = 1.045
    bloated_path = tmp_path / "bloated.json"
    bloated_path.write_text(json.dumps(bloated), encoding="utf-8")
    sc_bad = st.score_per_sample(bloated_path, space, split, reveal_lockbox=False)
    assert sc_bad["feasible"] is False
    assert any("inkR=" in v for v in sc_bad["violations"])

    # Short-horizon (15ep) mid_gray gate allows v8-cont50 ep14 level (~0.0145 <= 0.018), while 50ep requires <= 0.013.
    ok14, v14 = st.check_constraints(sc_open["select"], {"epoch": 14, "mid_gray": 0.0145}, space["constraints"])
    assert ok14 and not v14
    ok14_bad, v14_bad = st.check_constraints(sc_open["select"], {"epoch": 14, "mid_gray": 0.019}, space["constraints"])
    assert not ok14_bad and any("mid_gray=" in v for v in v14_bad)
    ok49_bad, v49_bad = st.check_constraints(sc_open["select"], {"epoch": 49, "mid_gray": 0.0145}, space["constraints"])
    assert not ok49_bad and any("mid_gray=" in v for v in v49_bad)


def test_ep4_kill_switch_catches_instability_and_passes_healthy_run():
    space = json.loads((HPO_DIR / "search_space.json").read_text(encoding="utf-8"))
    ks = space["ep4_kill_switch"]
    healthy = {
        "train_loss": 0.9,
        "validation": {"loss": 0.44, "mid_gray": 0.009, "ink_ratio": 0.99},
        "gan": {"d_loss": 1.88, "d_real": -0.35, "d_fake": -0.50, "d_steps": 60, "adv_weight": 0.1},
    }
    kill, reasons = tw.check_ep4_kill_switch(healthy, ks, control_ep4_l1=0.44)
    assert not kill and not reasons

    bad = {
        "train_loss": 1.2,
        "validation": {"loss": 0.55, "mid_gray": 0.05, "ink_ratio": 1.18},
        "gan": {"d_loss": 0.10, "d_real": 0.9, "d_fake": -0.9, "d_steps": 60, "adv_weight": 0.1},
    }
    kill2, reasons2 = tw.check_ep4_kill_switch(bad, ks, control_ep4_l1=0.44)
    assert kill2 and len(reasons2) == 4


def test_end_to_end_hpo_controller_waves_dry_run_and_report(tmp_path):
    space = json.loads((HPO_DIR / "search_space.json").read_text(encoding="utf-8"))
    work = tmp_path / "hpo_run1"
    for d in ("configs", "results", "logs"):
        (work / d).mkdir(parents=True, exist_ok=True)

    # Stage 0 plan & dry-run CLI validation
    s0 = ctrl.plan_wave(work, "stage0", space, work_rel="codex_help/hpo_v8/hpo_run1")
    assert s0["trial_ids"] == ["s0_smoke_2ep", "s0_anchor_15ep"]
    for tid in s0["trial_ids"]:
        res = tw.run_trial(work / "configs" / f"{tid}.json", HPO_DIR / "search_space.json", dry_run=True)
        assert res["status"] == "dry_run_ok"

    # Simulate Stage 0 completion -> plan Wave 1A
    def fake_result(tid, wave, params, j_sel, iou_sel, bf_sel, m9_sel, feasible=True, reveal=False, seed=0):
        score = {
            "feasible": feasible,
            "violations": [] if feasible else ["inkR=1.05"],
            "lockbox_revealed": reveal,
            "select": {
                "j_hpo": j_sel,
                "iou@0.5": iou_sel,
                "macro9_iou": m9_sel,
                "bF@2": bf_sel,
                "skRecall_w0-8": 0.44,
                "inkR": 1.00 if feasible else 1.05,
                "by_author": {"Caoqb": {"iou@0.5": m9_sel}},
            },
        }
        if reveal:
            score["feasible_all229"] = feasible
            score["lockbox"] = {
                **score["select"],
                "j_hpo": j_sel + 0.04,
                "iou@0.5": iou_sel + 0.04,
            }
            score["all229"] = {
                **score["select"],
                "j_hpo": j_sel + 0.015,
                "iou@0.5": iou_sel + 0.015,
            }
            score["train_val_iou_gap_all229"] = 0.17
        payload = {
            "trial_id": tid,
            "wave": wave,
            "seed": seed,
            "status": "completed",
            "elapsed_sec": 5400.0,
            "params": {**space["defaults"], **params},
            "ep4_val_l1": 0.44,
            "score": score,
        }
        (work / "results" / f"{tid}_result.json").write_text(json.dumps(payload), encoding="utf-8")

    fake_result("s0_anchor_15ep", "stage0", {}, 0.515, 0.570, 0.380, 0.585)

    w1a = ctrl.plan_wave(work, "wave1a", space, work_rel="codex_help/hpo_v8/hpo_run1")
    assert w1a["n_trials"] == 10
    # Verify balanced stratification across effective_batch [16, 32, 64, 128] -> [2, 3, 3, 2]
    eb_counts = {}
    for tid in w1a["trial_ids"]:
        c = json.loads((work / "configs" / f"{tid}.json").read_text(encoding="utf-8"))
        eb = c["params"]["effective_batch"]
        eb_counts[eb] = eb_counts.get(eb, 0) + 1
        tw.run_trial(work / "configs" / f"{tid}.json", HPO_DIR / "search_space.json", dry_run=True)
    assert eb_counts == {16: 2, 32: 3, 64: 3, 128: 2}

    # Verify ARIS manifest schema
    m1a = json.loads((work / "manifest_wave1a.json").read_text(encoding="utf-8"))
    assert m1a["max_parallel"] == 2 and m1a["gpus"] == [0, 1]
    assert len(m1a["phases"][0]["jobs"]) == 10

    # Simulate Wave 1A completions (preferring eb=32) -> plan Wave 1B LHS then TPE
    for idx, tid in enumerate(w1a["trial_ids"]):
        c = json.loads((work / "configs" / f"{tid}.json").read_text(encoding="utf-8"))
        bonus = 0.015 if c["params"]["effective_batch"] == 32 else 0.0
        fake_result(tid, "wave1a", c["params"], 0.515 + bonus + 0.001 * idx, 0.57 + bonus, 0.38 + 0.002 * idx, 0.59 + bonus)

    w1b_lhs = ctrl.plan_wave(work, "wave1b", space, work_rel="codex_help/hpo_v8/hpo_run1")
    assert w1b_lhs["n_trials"] == 8
    for idx, tid in enumerate(w1b_lhs["trial_ids"]):
        c = json.loads((work / "configs" / f"{tid}.json").read_text(encoding="utf-8"))
        assert c["params"]["effective_batch"] == 32  # inherited Wave 1A winner
        tw.run_trial(work / "configs" / f"{tid}.json", HPO_DIR / "search_space.json", dry_run=True)
        fake_result(tid, "wave1b", c["params"], 0.530 + 0.002 * idx, 0.585 + 0.001 * idx, 0.405 + 0.003 * idx, 0.600 + 0.001 * idx, feasible=(idx != 0))

    # Second call to plan-wave wave1b should switch to TPE (+ optional boundary expansion)
    w1b_tpe = ctrl.plan_wave(work, "wave1b", space, work_rel="codex_help/hpo_v8/hpo_run1")
    assert w1b_tpe["n_trials"] >= 6
    for tid in w1b_tpe["trial_ids"]:
        tw.run_trial(work / "configs" / f"{tid}.json", HPO_DIR / "search_space.json", dry_run=True)

    # Wave 2 diverse Top-4 promotion (DDP2)
    w2 = ctrl.plan_wave(work, "wave2", space, work_rel="codex_help/hpo_v8/hpo_run1")
    assert w2["n_trials"] == 4
    m2 = json.loads((work / "manifest_wave2.json").read_text(encoding="utf-8"))
    assert m2["max_parallel"] == 1 and m2["gpus"] == [0]
    for idx, tid in enumerate(w2["trial_ids"]):
        c = json.loads((work / "configs" / f"{tid}.json").read_text(encoding="utf-8"))
        assert c["exec_mode"] == "ddp2" and c["reveal_lockbox"] is True and c["cuda_visible_devices"] == "0,1"
        tw.run_trial(work / "configs" / f"{tid}.json", HPO_DIR / "search_space.json", dry_run=True)
        fake_result(tid, "wave2", c["params"], 0.545 + 0.002 * idx, 0.600 + 0.002 * idx, 0.425, 0.620, reveal=True)

    # Wave 3 multi-seed confirmation
    w3 = ctrl.plan_wave(work, "wave3", space, work_rel="codex_help/hpo_v8/hpo_run1")
    assert w3["n_trials"] == 2
    for idx, tid in enumerate(w3["trial_ids"]):
        c = json.loads((work / "configs" / f"{tid}.json").read_text(encoding="utf-8"))
        tw.run_trial(work / "configs" / f"{tid}.json", HPO_DIR / "search_space.json", dry_run=True)
        fake_result(tid, "wave3", c["params"], 0.550 + 0.001 * idx, 0.604, 0.428, 0.622, reveal=True, seed=c["seed"])

    # Ingest + Analyze report
    state, _ = ctrl.ingest_results(work, space)
    assert state["completed"] >= 20 and state["feasible"] >= 19
    report = analyze_hpo.generate_report(work, space)
    assert "Feasible Leaderboard" in report
    assert "Parameter Sensitivity" in report
    assert "Lockbox (81) & Canonical Full (229)" in report
    assert "Multi-Seed Reproducibility" in report


def test_s0_w1a_chained_manifest_has_depends_on_and_control_result_json(tmp_path):
    space = json.loads((HPO_DIR / "search_space.json").read_text(encoding="utf-8"))
    work = tmp_path / "chained"
    for d in ("configs", "results", "logs"):
        (work / d).mkdir(parents=True, exist_ok=True)
    summary = ctrl.plan_s0_w1a_chained(work, space, work_rel="codex_help/hpo_v8/chained")
    assert summary["n_trials"] == 11
    m = json.loads((work / "manifest_s0_w1a.json").read_text(encoding="utf-8"))
    assert [p["name"] for p in m["phases"]] == ["stage0_anchor", "wave1a"]
    assert m["phases"][1]["depends_on"] == ["stage0_anchor"]
    assert len(m["phases"][1]["jobs"]) == 10
    first_w1a = json.loads((work / "configs" / f"{summary['trial_ids'][1]}.json").read_text(encoding="utf-8"))
    assert first_w1a["control_result_json"].endswith("s0_anchor_15ep_result.json")
    tw.run_trial(work / "configs" / f"{summary['trial_ids'][1]}.json", HPO_DIR / "search_space.json", dry_run=True)

