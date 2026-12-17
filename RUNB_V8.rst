Run B v8 最终版（主锚点：v8-130-best）
======================================

2026-12-17 用户正式确认将 ``v8-130-best``（``v8_w304_cont50_ep49``）晋升为 Run B v8 新一代 **130ep 最终主锚点**（取代旧 ``v8-cont50 ep49``），不重复重评。原 ``v8 ep79`` 与 ``v8-cont50 ep49`` 保留为历史锚点与核心 8 组单因子消融基线。协议与损失细节见 ``RUNB_V7.rst``，统一审核数据见 ``RUNB_DATA.rst``，云端一键拉回见 ``CLOUD_ARCHIVE_MAP.md``。

当前主锚点：v8-130-best（v8_w304_cont50_ep49）
----------------------------------------------

* **权重身份**：``v8_w304_cont50_ep49.pth``（433 MB，``epoch=49``，累计 130 轮），SHA-256 ``10e9b4a92c7204199a4aab5a2f9c30cae07d70824ce5db1fe4816615a35ad6e6``。
  * 服务器路径：``/root/autodl-tmp/fontify-stroke-v7/models/fontify-stroke-v8-w304-cont50/checkpoint-best-val-l1.pth``
  * 云端归档：Google Drive ``Fontify_Archive`` 条目 ``model/v8_130_best``（本机执行 ``python3 tools/restore_from_gdrive.py --get model/v8_130_best`` 一键拉回）
  * 桌面交付包：``~/Desktop/v8-130-best/``（含 229 对生成图、对比图、9 书家展示图与 ``metrics_summary.json``）；项目核验档案：``codex_help/v8_w304_cont50/``；项目验收图：``outputs/v8_130_best_eval/``。
* **两段配方（2× RTX 4090 DDP，``batch_size=2``，有效批 64，``ProgressiveDecoder``，``mode_cycle=full40``）**：
  1. 80ep 起点（``w3_04_cur07_histy ep079``，SHA-256 ``a9f283a7b9a4877f...``，云端条目 ``model/hpo/w3_04_cur07_histy``）：由无先验损失权重搜索（Scratch-HPO）从原 ``checkpoint-14.pth`` 起训 80 轮定版。
  2. 50ep 稳健续训（``2026-12-14 11:02:55 → 13:28:47``，``codex/runb @ e6c3a620``，exit=0）：``--init-from w3_04_cur07_histy/checkpoint-epoch-079.pth --epochs 50 --lr 2.0e-4 --warmup-epochs 3 --min-lr 1e-5 --weight-decay 0.1 --layer-decay 0.8 --clip-grad 3.0 --seed 0``，原配 8 项损失权重 ``rgb=1.0 / style=10.0 / edge=6.0(smooth_ms) / bf=0.30(ex=2.0, mi=4.5, weights_v3_ep30) / skeleton=0.55 / content=0.15 / tolerance=1.2 / adv=0.04(adv_start=1, ramp=2, disc_start=0, disc_lr=1e-4, disc_accum=4)``。
* **固定 229 对 448px 验收结果（9/9 书家全胜旧 ``v8-cont50``）**：
  * ``IoU@0.5 = 0.6266 (+0.0134)``、``Macro9 = 0.6447 (+0.0126)``、``bF@2 = 0.4446 (+0.0125)``、``sk<8 = 0.4880 (+4.16pp)``
  * ``MAE = 0.0915 (-0.0030)``、``LPIPS_VGG = 0.1508 (-0.0025)``、``PSNR = 12.58 dB (+0.23 dB)``、``SSIM = 0.8247 (+0.0034)``
  * ``mid_gray = 0.82%``、``BF_match = 96.10% (漏阶段 105)``、``inkR = 1.0089``；零泄漏 ``lockbox(81) IoU = 0.6783 / Macro9 = 0.6999``。

历史主锚点（旧版手工权重）：v8 / v8-cont50
------------------------------------------

2026-12-08 原定版主锚点，现保留为历史基线与核心 8 组单因子消融对照组。

v9 探索（未采纳）：``d3180534`` / ``cb2d11a5`` 新增的末端细节损失、在线难样本重加权与墨迹尺寸/倾斜损失均默认关闭，关闭时目标函数与 ``a9a7293e`` 一致，不影响复现。

权重身份
--------

服务器根目录 ``/root/autodl-tmp/fontify-stroke-v7/``：

* **v8-cont50 ep49（主锚点）**：``models/fontify-stroke-v8-cont50/checkpoint-best-val-l1.pth``（433M，epoch=49），SHA-256 ``143280c8c4f7740520865f3325412d4d4802afa4c34db5c66833fd8f730def44``。
* v8 ep79（上一锚点，保留）：``models/fontify-stroke-v8/checkpoint-best-val-l1.pth``（433M，epoch=79），SHA-256 ``e84be6a08955bbe1d9c36a0c576e40c06a1780c345b71a1d3f5f625a7743c80f``。
* ``v8-cont50`` 的 ``checkpoint-epoch-024/049.pth`` 与 ``checkpoint-last.pth`` 已于 2026-12-08 按用户授权删除。

* 代码：``codex/runb`` @ ``a9a7293e``；checkpoint 协议 ``runb-v7.7-full-budget-9``，sampler v2。
* 结构：``vit_base_patch16_input896x448_win_dec64_8glb_sl1``，``dual_view=False``，``decoder_type=progressive``（4 级 PixelShuffle + ResBlock，FP32 头）。``window_block_indexes`` 保持原值。
* 签名摘要（hparams.json）：train ``1e50d03d…``、val ``5a21de10…``、fixed ``314068d4…``、target cache ``8798820c…``、teacher（StrokeExtraction v3 ep30）``191deb19…``、parent（``models/vit_base_font/checkpoint-14.pth``）``339ae978…``。
* 数据：``fontdata_runb_reviewed/`` @ ``8ac368d4363c3f8127a5171d0d55d65b1a01246f``，1,073 训练 / 固定 229 验证（133 BF + 96 JT，9 书家）。
* 推理：``util.checkpoint.read_rgb_checkpoint`` 读取，按 ``args.decoder_type`` 构造，``strict=True``，``fp32_decoder_pred=True``，bf16 autocast，``model.predict_full(image, target)``。

训练配方（2× RTX 4090 DDP，``batch_size=2``，有效批 64）
-------------------------------------------------------

公共参数（两段一致）::

  --data-path fontdata_runb_reviewed --parent models/vit_base_font/checkpoint-14.pth
  --teacher stroke_extraction/weights_v3_ep30 --batch-size 2 --decoder progressive --mode-cycle full40
  --skeleton-weight 0.3 --skeleton-tube-radius 1 --author-balance-power 0.0
  --content-weight 0.6 --tolerance-weight 0.8 --adv-weight 0.10 --disc-lr 2e-4 --disc-accum 4

损失（8 项）：RGB 逐样本均匀 Smooth L1（β=0.01）1.0、VGG Style 14.73、Edge 0.50、Local BF 0.32（extra 1.0 / missing 4.0）、Skeleton Recall 0.30（r=1）、VGG Content 0.60（conv1_2–conv4_2）、模糊金字塔容差 0.80（7/15/31）、条件纯 SN-PatchGAN hinge 0.10。模式配比 ``full40``：BF 40% / JT 20% / FULL 40%。优化器 AdamW（betas 0.9/0.999，wd 0.1，layer decay 0.8，clip 3.0）。

1. **v8**（``2026-12-08 01:17:58 → 06:12:32``，exit=0）：从原 RGB 预训练 ``checkpoint-14.pth`` 起训 80 轮，
   ``--epochs 80 --lr 1.0e-3 --warmup-epochs 8 --min-lr 1e-5 --adv-start-epoch 40 --adv-ramp-epochs 5``，最佳 ``ep79``。
2. **v8-cont50**（``2026-12-08 10:08:48 → 13:15:25``，exit=0）：
   ``--init-from models/fontify-stroke-v8/checkpoint-best-val-l1.pth --epochs 50 --lr 2.0e-4 --warmup-epochs 3 --min-lr 1e-5 --adv-start-epoch 1 --adv-ramp-epochs 2 --snapshot-every 25``，
   最佳 ``ep49``（终轮），累计 130 轮。``--init-from`` 只迁移生成器，优化器与采样器重新开始，D 于 ep00 预热 1 轮。

服务器启动脚本：``codex_help/formal-v8/run.sh``、``codex_help/formal-v8-cont50/run.sh``（``torch.distributed.run --nproc_per_node=2``）。

验收结果（审核版 229 对）
-------------------------

``tools/evaluate_runb_v7.py`` 的旧标定基于审核前拆分，对 229 对触发 ``validate_reference`` 属预期，不得绕过。统一采用以下三口径：

``v8 ep79 → v8-cont50 ep49``：

* 训练日志 val L1 / IoU：0.4484 / 0.5596 → **0.4183 / 0.5817**
* 448px val IoU@0.5（``codex_help/diag-v7.6-arch/diag_capacity.py``）：0.5830 → **0.6132**
* 9 书家宏均 IoU：0.5992 → **0.6321**
* bF@2 / perim：0.3596 / 0.925 → **0.4321 / 0.943**
* 细笔 <8px 骨架召回：0.405 → **0.446**
* train(229) IoU：0.754 → 0.811

书家 IoU（cont50）：Caoqb 0.573、Zhangqb 0.633、Longmen 0.666、Dongqc 0.733、Liugq 0.626、Ouyx 0.653、Sushi 0.637、Yanzq 0.500、Zhaomf 0.667。12 字实图 ``outputs/v8_cont50_eval/``，各书家最佳字 ``outputs/v8_cont50_showcase/``。

已知不足：隶书类（Caoqb / Zhangqb / Longmen）末端出锋与小点（如「相」木撇、「供」横尾、「部」点）仍弱；Yanzq 几乎不随续训提升；train-val IoU 差 0.197。
