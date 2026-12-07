Run B v7 单前向混合遮盖训练
===========================

本分支从 v6.3 的 ``c9e4806daef8108575abc8ee0d114c7ae851de4c`` 开发。一个混合训练批只调用一次原 Fontify 编码器和一次 RGB 解码器。生成器在三种模式间共享参数，保留原 ViT 双输入流与 0.5 融合。生成器不构建结体头、J/H 或布局注入，不启用 GAN、前 30 轮阶段切换、F1 额外全遮抽签或第二次生成。

数据与目标
----------

沿用 ``RUNB_DATA.rst`` 和数据提交 ``8ac368d4363c3f8127a5171d0d55d65b1a01246f``。启动时核对原 RGB ep14、冻结 v3 epoch-30 四件权重、训练清单、固定配对、验证清单与目标缓存的摘要。新工作树需能读取清单引用的图像、掩模与 NPZ。训练集保留 1,073 条原始合并记录，含双标 617 条、仅 BF 263 条、仅 JT 193 条。每次抽取使用清单中同一条记录的生成 GT，上半参考沿用同书家、同数据池的配对规则。

* **BF，70%。** 参考字和目标字分别从同一字的真实 BF 标注区域无放回选 11 个，不足 11 个时全部选取。880 个可用字中，794 个至少有 11 个区域，86 个只有 3–10 个。每行保存实际选中的 COCO 实例 ID。图卡注明抽取数/可用数。默认采用原始 **patch 级遮盖**（``56×28`` 布尔掩模，每个 16×16 patch 覆盖率超过 0.1 即遮盖，不做背景并集；可用 ``--pixel-masking`` 切至 ``896×448`` 像素级遮盖对照）。BF 不调用提取器。独立几何增强仅作用于此模式，平移最多 22 像素，等比缩放 0.90–1.10。同一组图、GT 和语义掩模共享变换，掩模采用最近邻，变换后再转 patch。无翻转、随机裁剪或长条二次裁剪。默认关闭颜色扰动。
* **JT，20%。** 从查询字有效构件中选一个，默认采用原始 patch 级遮盖（参考行全可见，下半目标行仅遮盖该构件覆盖率超过 0.1 的 16×16 patch，不做背景并集）。设 M 为该 patch 掩模在像素上的展开。冻结教师读取 M 内为 GEN、M 外为 GT 的完整混合画布以保证全字配准；RGB、Edge 与局部 BF 仅在 M 内回传梯度。VGG Style 沿用原 Fontify 作者（YingXu124）设置，直接比较原始 ``896×448`` GEN 与 GT 画布（三模式完全一致）。JT-only 保留 RGB、Style、Edge 三项，跳过提取器，局部 BF 项为零。
* **FULL，10%。** 默认从有 BF 的记录抽取，参考行全可见，下半幅 28×28 patch 全遮。整字预测没有布局残差。

多模式混合损失与归一化（v7.6，2026-12-07）
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

v7.7 续训选项（协议 ``runb-v7.7-full-budget-9``）
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

默认参数下 v7.7 与 v7.6 的目标函数逐位一致。新增选项：

* ``--init-from CKPT``：从已完成的 v7 检查点热启动生成器（优化器与采样器重新开始），同时关闭 Local BF 与 Edge 的预热。
* ``--mode-cycle {bf70,full40}``：``full40`` 把 BF 已饱和的预算移给整字，配比 BF 40% / JT 20% / FULL 40%，模式权重随之调整。
* ``--skeleton-weight W``：在 JT/FULL 下排加入 Skeleton Recall。GT 骨架由 GPU 形态学计算，膨胀 1px 成管状区域，在其上求预测灰度均值；每段笔画按长度等权，不受笔画宽度影响。
* ``--content-weight W``：在 JT/FULL 下排做原分辨率 VGG19 conv1_2–conv4_2 特征 L1。输入为遮盖内取预测、遮盖外取 GT 的拼接图。
* ``--tolerance-weight W``：在 JT/FULL 下排做多尺度重叠均值模糊金字塔（7/15/31）灰度 Smooth L1，容忍数像素级小位移。
* ``--adv-weight W``（配套 ``--adv-start-epoch / --adv-ramp-epochs / --disc-lr / --disc-accum``）：单进程条件下排纯 SN-PatchGAN（无 GroupNorm）hinge 对抗项。
* ``--decoder {linear,progressive}``：默认 ``linear`` 保持原结构；``progressive`` 改用 4 级 2× PixelShuffle + ResidualBlock 逐级上采样解码器（约 9.5M 参数，末端保留 FP32 头），热启动线性检查点时自动迁移全部编码器权重。
* ``--lr / --warmup-epochs / --min-lr``：续训学习率。

当前 checkpoint 协议为 ``runb-v7.6-clean-recall-8``。离线评测同时兼容历史 ``runb-v7.5-sharp-balanced-7``、``runb-v7.4-patch-balanced-6``、``runb-v7.3-pixel-balanced-5``、``runb-v7.2-anti-smudge-4``、``runb-v7-rgb-symmetric-3`` 与 ``runb-v7-rgb-local-batch-2``。

* **全局 RGB（每样本均匀 Smooth L1）**：不再跨样本或跨模式共享通道分母，也不对前景/背景做不等权缩放（避免降低黑墨贝叶斯判决阈值造成 ``JT/FULL`` 笔画膨胀多墨）。每个样本在自身有效遮盖域内计算对称均匀 Smooth L1（``beta=0.01``，多墨与少墨等权 1:1）。
* **VGG Style（原作者全画布口径）**：三种模式统一输入原始 ``896×448`` GEN 与 GT（双线性抗锯齿缩至 ``224×224``，五层 Gram 矩阵 L1，单次 ImageNet 归一化），权重保留 ``14.73``。
* **平移不变多尺度平滑 Edge（``smooth_multiscale_edge_loss``）**：FP32 线性 ``[0, 1]`` 灰度，在 ``1×1``、``3×3``、``5×5`` 三个 ``stride=1`` 重叠平滑尺度上计算相邻一阶差分 ``(dx, dy)`` 的 Smooth L1（``beta=0.02``，尺度权重 ``0.35/0.35/0.30``），**彻底移除全局均值/RMS 锐度守恒项**（根除 ``v7.5`` 的 1–3px 边缘锯齿毛刺，同时消除 Sobel 2px 棋盘零空间与 ``stride=2/4`` 网格）。采用 ``5+5`` 线性 warmup（ep0–4 为 0，ep5–9 升至终值 ``0.50``）。
* **非对称全图分母局部 BF（定向补笔、不触灰块断崖）**：仅保留冻结 v3 教师在 ``JT/FULL``（``has_bf=True``）上的原生匹配/多笔/少笔并集，分母采用与全局 RGB 同口径的整字有效通道数（``bf_norm_mode="full"``），加 ``min_support_pixels=64`` 保护与 ``5+5`` 线性 warmup（ep0–4 为 0，ep5–9 升至 ``0.32``）。多笔域保持温和 ``extra_defect_k=1.0``（避免在教师 ``gray=0.50`` 阈值形成断崖诱发灰块），少笔/漏笔域定向强化 ``missing_defect_k=4.0``（锚定 GT 真笔画，专攻细笔/短横/点画召回而不膨胀白底）。
* **窗口等价加权与 DDP 累积**：每个 64 样本有效更新窗口按 ``BF 70% / JT 20% / FULL 10%`` 固定模式权重组合基础项（RGB/Style/Edge），局部 BF 按窗口内有效 BF 样本数条件平均；每个微批自带 ``world_size × w_m / win_mode_count`` 与 ``world_size × bf_weight / win_bf_active_count`` 系数，直接反传不再额外除以 ``accum``，从而在任意卡数、微批大小与累积步数组合下保持严格一致的窗口梯度。

采样与计算量
------------

``data/v7_sampler.py``（``SAMPLER_VERSION=2``）先在全局构造确定性的**同模式微批窗口**，再按整微批分给各 rank。每个 64 样本更新窗口（``batch_size=2`` 时为 32 个微批）严格按 ``7 BF / 2 JT / 1 FULL`` 周期分配微批，每 5 次更新精确收敛至 70%/20%/10%；同时将 ``JT`` 拆分为独立的 ``JT_DUAL``（617 条）与 ``JT_ONLY``（193 条）无放回子池，按 Bresenham 比例在每个窗口精确混合，彻底消除旧版每约 7.6 轮出现 ``jt_only`` 扎堆的问题，并将每窗口有效局部 BF 样本数锁定在 15–19。窗口内随机交错不同模式的微批，同时保持每个子池内部严格 FIFO 无放回轮转顺序。

1,073 条记录无法整除有效 batch 64。启动入口将**累计**计划抽取数取到最近的整批，每轮有 16 或 17 次更新，即 1,024 或 1,088 次有效抽取。分卡后没有重复填充或丢弃尾批。51 轮默认计划共 54,720 个样本、855 个完整优化窗口。实际成功更新数、生成器处理的样本数、各 rank 的生成器 batch 调用次数之和、验证调用次数分开记账。相同 epoch 数不等于与 v6.3 相同计算量。

每轮 ``epochs/epoch-NNN.json`` 记录配额、各书家和数据池的使用与覆盖、重复数、每个 record_id 的累计次数及最小/最大/平均值。JT-only 只能在 JT 配额中出现。每个子池独立无放回，也意味着总体不能做到每条记录等频或每轮遍历全库。

本地使用
--------

需要能够导入项目依赖的 PyTorch 环境、``vgg19/vgg19-dcbb9e9d.pth``、RGB ep14 与 v3 四件权重。可用 ``PYTHON``、``DATA_PATH``、``PARENT_CHECKPOINT`` 和 ``STROKE_REGION_WEIGHTS`` 指定本机位置。以下是训练入口，代码交付本身不会启动训练。

.. code-block:: bash

    OUTPUT_DIR=models/fontify-stroke-v7.6 bash finetune_stroke_regions_v7.sh
    # 关闭 BF 增强作回归对照
    OUTPUT_DIR=models/fontify-stroke-v7.6-noaug bash finetune_stroke_regions_v7.sh --no-bf-augment

默认双卡、每卡 batch 2、累积 16、51 epochs。原 AdamW、betas 0.9/0.999、权重衰减 0.1、分层衰减 0.8（``mask_token``、``segment_token_x``、``segment_token_y`` 与 ``patch_embed``/``pos_embed`` 同归第 0 层）、梯度裁剪 3.0 均保留；沿用原学习率配置 ``lr=0.00195699``、10 轮学习率 warmup（窗口中点 ``(cursor + 32) / size`` 避免第 0 步 ``lr=0``）+ 半余弦衰减。CUDA 训练主干使用 bf16（禁用冗余 FP16 ``GradScaler``，保留梯度裁剪与范数记录），解码器末端 ``decoder_pred``（含 ``LayerNorm2D``）固定在 FP32 执行，将纯白区间 ``decoder_pred.3`` 的 ``BF16`` 相对误差压至 ``< 0.1%``。初始化直接严格载入原 RGB ep14。旧标定、checkpoint 与输出目录均无需改写。

新运行使用不存在的输出目录，默认 ``models/fontify-stroke-v7.6/``。中断后对同一输出目录传 ``--resume``。默认每轮原子保存恢复点，也可用 ``--save-every-updates N`` 启用轮内恢复点。只按已完成的累积窗口提交采样游标，DataLoader 预取不推进游标。恢复检查数据/权重身份及分布式配置，保存生成器、优化器、AMP、各 rank 的随机态、部分统计、各队列和计划。相同软件与设备配置下可重放抽样。CUDA 数值确定性取决于所用算子。

固定验证与图卡
--------------

按旧清单顺序计算 229 个固定配对（133 BF、96 JT），上半是原 query，下半是固定 partner。验证不做增强，不补重复样本。每个验证样本只做一次整字全遮生成。

Time Series 的 ``train/total``、``val/total`` 分别表示混合训练目标与整字全遮验证目标。``train/components``、``val/components`` 各在一张原生折线图里比较四条实际加权贡献，分别为 RGB（逐样本均匀 Smooth L1）、VGG Style（×14.73）、Edge（stride=1 多尺度相邻差分，5+5 warmup 终值 0.50）和局部 BF（非对称整字面积分母，extra 1.0 / missing 4.0，5+5 warmup 终值 0.32，按有效 BF 样本数条件平均）。每张图的四项相加应与对应总损失一致。同时在主运行记录 ``val/FG_L1``、``val/BG_L1``、``val/IoU``、``val/BF_match_rate``、``val/ink_ratio`` 与 ``val/mid_gray`` 诊断指标。原固定集未加权 RGB L1 保留在单独的 ``historical/L1``，继续用于最低 L1 选模。逐轮 JSON 的 ``validation.loss`` 保持这一历史含义，``validation.objective`` 存新的验证总损失。

``train_samples/sample`` 是独立的训练图卡组。默认每轮从真实 rank 0 抽样序列按三种模式的实际占比择取 128 个点，覆盖轮初至轮末，来自已经执行的前向。全程共用一个滑条，Step 为零基 epoch × 128 + 本轮零基样本序号。图头标注轮次、样本序号、模式与字形。可用 ``--train-preview-count`` 减少每轮数量。轮末一次发布，轮内恢复保留已采集的预览和分项累计值。

``epoch:NNN/validation`` 每轮一张图卡，Step 0–39 对应原固定索引 0、2、…、78。上方保留实际输入、遮盖、GEN 和 GT。下方只显示 GT 笔法标注及对应的 GEN 笔法识别，保留 v6.3 的同色编号、额外墨迹、缺失阶段和局部缺损图例。已有 BF 监督的固定全遮验证样本直接复用本次损失计算的识别结果。固定验证原清单只有 JT 的记录，若能逐字节核对到同一扫描的真实 BF 标注，则仅为展示补充这组 BF。没有可用 BF 标注时展示 GT 和 GEN 墨迹，并标明未作笔法识别。图卡不触发结体识别或额外的生成器前向。

JT 训练图卡单独对**实际被移除的下半字 patch**做笔法识别。原生 GT、GEN 在掩模外均置白，教师分辨率下再次限制同一掩模，保留与域内 GT 墨迹相交的 BF 实例。匹配、多笔与少笔的投影也限在域内，GT 和 GEN 用相同范围放大显示。有 BF 标注且域内有可查询笔法时，只有被选入训练图库的样本才做这次独立的冻结教师识别。没有 BF 标注或域内没有对应实例时直接显示局部 GT/GEN 墨迹，不运行提取器。JT GT 继续用于构件选择，v7 不推断 GEN 结体，也不统计结体匹配覆盖率。用于优化的 JT 局部 BF 损失仍依据完整混合字配准、仅在实际遮盖内计分。

图卡优先使用 ``FONTIFY_PREVIEW_FONT``，也支持项目内 ``fonts/LXGWWenKai-Regular.ttf`` 或系统中文字体。

事件存入 ``models/fontify-stroke-v7/tensorboard-v2/``。分项各有一个同名标量的子目录，TensorBoard 由此在同一图内叠加四条线。查看时勾选主运行和其四个分项。服务须保留足够的图像事件，默认 51 轮可用以下入口。

.. code-block:: bash

    python tools/serve_tensorboard.py --run-name fontify-stroke-v7 \
      --run-dir models/fontify-stroke-v7/tensorboard-v2 --image-retention 10000 --port 16017

对旧 v7 事件，``tools/migrate_v7_events.py --run-dir models/fontify-stroke-v7 --through N`` 从第 0 至第 N 轮迁移已保存的图片与标量，原 ``logs/`` 保持不动。历史轮次每轮只有一张真实训练图。详细验证图根据本轮已保存的 158 像素 GEN 预览重新识别，先核对固定配对像素，在图中标注来源。旧版未记录的分项留空，不以当前模型的结果冒充历史训练损失。

实时最低 L1 的模型单独命名 ``checkpoint-best-val-l1.pth``。如需按历史 S 对**全部**轮次离线排序，用 ``--snapshot-every 1`` 保存逐轮候选（默认每 10 轮另存一份模型快照）。离线入口严格检查审核版评价标定及 S 分母，使用历史独立 J、旧 BF/JT 分组与质量指标，只写指定 JSON，不向训练图或 TensorBoard 注入 J。

.. code-block:: bash

    python tools/evaluate_runb_v7.py --checkpoint models/fontify-stroke-v7/checkpoint-last.pth \
      --eval-coef models/dual_view_reviewed/eval_coef.json \
      --s-baseline models/dual_view_reviewed/s_baseline_dual.json \
      --device cuda --output v7-fixed-metrics.json

自动化核验
----------

.. code-block:: bash

    python -m pytest -q tests/test_runb_v7_data.py tests/test_runb_v7_loss.py tests/test_runb_v7_runtime.py
    RUNB_V7_REAL=1 python -m pytest -q tests/test_runb_v7_real.py

数据测试覆盖双标单记录、JT 选一个构件、BF 图像与最近邻标签对齐、轮转、配额、分卡与恢复。损失测试显式禁止 F1-only 的 ``forward_loss``，核对 BF 的原 Fontify RGB 分母、每卡混合模式的数值和梯度、JT-only 遮盖内外及原 v6.3 局部 BF 的逐字并集与方向权重。运行时测试包含两个真实 CPU Gloo rank、轮内中断续跑、优化器状态与事件文件回读。可选的真实资产测试使用原始 ep14、VGG 和冻结 v3，检查四条有/无 BF 的实际样本路径及原始像素梯度。不做优化更新。
