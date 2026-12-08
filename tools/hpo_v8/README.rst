Run B v8 超参搜索套件（tools/hpo_v8）
=====================================

从 ``v8 ep79``（``models/fontify-stroke-v8/checkpoint-best-val-l1.pth``）出发，在同等 50 轮总预算内对标定版 ``v8-cont50 ep49``。套件融合 ARIS（``experiment-plan`` / ``dse-loop`` / ``experiment-queue`` / ``analyze-results`` / ``experiment-audit``）与 AI Research Skills（``ml-training-recipes`` / Sweeps）方法论。

文件说明
--------

* ``search_space.json``：锚点、冻结项、Wave 1A/1B/2/3 搜索空间（含 ``effective_batch ∈ {16, 32, 64, 128}``）、目标权重 ``J_HPO``、硬约束阈值与 ep4 灾难熔断门。
* ``val_split_148_81.json``：按 9 书家分层且按 partner ``target_path`` 严格分组的零泄漏切分（``val_select`` 148 对 + 盲测 ``val_lockbox`` 81 对 = 229 对，共享目标字形 = 0）。
* ``score_trial.py``：复用 ``codex_help/diag-v7.6-arch/diag_capacity.py`` 原生 448px 指标，输出 ``select(148)``、封存/解封 ``lockbox(81)`` 与 ``all(229)`` 指标及硬约束判定。
* ``trial_wrapper.py``：单试执行器（单卡 screening / 双卡 DDP2 晋级、ep4 熔断、自动评测、清理 ``checkpoint-last.pth``、``--dry-run`` CLI 校验）。
* ``hpo_controller.py``：状态机与采样主控（Stage 0 → Wave 1A 分层 LHS → Wave 1B LHS+TPE+触边扩界 → Wave 2 多样性 Top-4 DDP2 → Wave 3 多 seed 复核），直接生成 ARIS ``experiment-queue`` 兼容 ``manifest_<wave>.json``。
* ``analyze_hpo.py``：生成 ``HPO_REPORT.md``（可行榜单、Spearman 参数敏感性、Lockbox 盲测审计、多 seed 统计）。

标准工作流（获用户逐波授权后才在远端启动 GPU）
------------------------------------------------

.. code-block:: bash

    # 1. 本地初始化工作目录并生成 Stage 0 计划
    WORK=codex_help/hpo_v8/run1
    python tools/hpo_v8/hpo_controller.py init --work-dir "$WORK"
    python tools/hpo_v8/hpo_controller.py plan-wave --work-dir "$WORK" --wave stage0 --work-rel "$WORK"

    # 2. 本地干跑校验生成的 CLI（零 GPU 消耗）
    python tools/hpo_v8/trial_wrapper.py --config "$WORK/configs/s0_anchor_15ep.json" --dry-run

    # 3. 获授权后同步至远端，交由 ARIS experiment-queue 的 queue_manager.py 调度执行
    #    nohup python3 "$HOME/.aris_queue/queue_manager.py" \
    #      --manifest "$WORK/manifest_stage0.json" \
    #      --state "$WORK/queue_state_stage0.json" \
    #      --log-dir "$WORK/queue_logs_stage0" > "$WORK/queue_mgr_stage0.log" 2>&1 &

    # 4. 每波结束后汇总结果与敏感性分析，再生成下一波 manifest
    python tools/hpo_v8/hpo_controller.py ingest --work-dir "$WORK"
    python tools/hpo_v8/analyze_hpo.py --work-dir "$WORK"
    python tools/hpo_v8/hpo_controller.py plan-wave --work-dir "$WORK" --wave wave1a --work-rel "$WORK"
