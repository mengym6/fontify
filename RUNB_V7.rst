Run B v7 单前向混合遮盖训练
===========================

本分支从 v6.3 的 ``c9e4806daef8108575abc8ee0d114c7ae851de4c`` 开发。一个混合训练批只调用一次原 Fontify 编码器和一次 RGB 解码器。生成器在三种模式间共享参数，保留原 ViT 双输入流与 0.5 融合。生成器不构建结体头、J/H 或布局注入，不启用 GAN、前 30 轮阶段切换、F1 额外全遮抽签或第二次生成。

数据与目标
----------

沿用 ``RUNB_DATA.rst`` 和数据提交 ``8ac368d4363c3f8127a5171d0d55d65b1a01246f``。启动时核对原 RGB ep14、冻结 v3 epoch-30 四件权重、训练清单、固定配对、验证清单与目标缓存的摘要。新工作树需能读取清单引用的图像、掩模与 NPZ。训练集保留 1,073 条原始合并记录，含双标 617 条、仅 BF 263 条、仅 JT 193 条。每次抽取使用清单中同一条记录的生成 GT，上半参考沿用同书家、同数据池的配对规则。

* **BF，50%。** 参考字和目标字分别从同一字的真实 BF 标注区域无放回选 11 个，不足 11 个时全部选取。880 个可用字中，794 个至少有 11 个区域，86 个只有 3–10 个。每行保存实际选中的 COCO 实例 ID。图卡注明抽取数/可用数。11 指笔法语义区域，转为 patch 后，遮盖的 patch 数和连通区域数均可不同。每个 16×16 patch 的覆盖率超过 0.1 才遮盖。默认开启 ``mask_background_patches``（可用 ``--no-mask-background-patches`` 关闭对照）：在几何增强之后、颜色扰动之前，将两行目标图中不含前景像素（灰度 ``< 230``）的纯背景 16×16 patch 与语义遮盖取并集，避免仅遮笔画轮廓造成高墨密度捷径。BF 的 RGB 在实际遮盖内对有效通道累计，两个误差方向的权重均为 1。Edge 沿用 v6.3 第 31 轮起的遮盖内逐字归一化，从遮盖处用 GEN 填回的图像提取。VGG Style 比较整个 GEN 画布与 GT。BF 不调用提取器。独立几何增强仅作用于此模式，平移最多 22 像素，等比缩放 0.90–1.10。同一组图、GT 和语义掩模共享变换，掩模采用最近邻，变换后再转 patch。无翻转、随机裁剪或长条二次裁剪。默认关闭颜色扰动。
* **JT，10%。** 从查询字有效构件中选一个，依据原生区域转为实际 patch 遮盖，默认与下半目标字的纯背景 patch（无灰度 ``< 230`` 像素）取并集，参考行保持全可见。设 M 为该 patch 遮盖在像素上的展开。提取器和 Style 读取 M 内为 GEN、M 外为 GT 的完整混合画布。RGB Smooth L1 计入 M 内所有有效 RGB 通道，包括白色背景，并参与本卡本次前向的公共分母。Edge 使用混合重建的下半幅，在有效遮盖区归一化。JT-only 保留这三项，跳过提取器，局部 BF 项为零。
* **FULL，40%。** 默认从有 BF 的记录抽取，参考行全可见，下半幅所有 patch 全遮。整幅下半字所有有效 RGB 通道均参与公共分母，包括背景。Edge 和全画布 VGG Style 沿用 v6.3 F2。整字预测没有布局残差。

JT/FULL 每个字直接复用 ``full_glyph_loss``。全局 RGB Smooth L1 对较黑和较白的 GEN 均使用权重 1。局部 BF 使用原有 GT、GEN 匹配、多笔与少笔并集，保留注册消重后的少笔残差；同时针对冻结教师 ``gen > 0.5``（灰度 ``< 0.5``）的阈值盲区，将 GT 纯白背景（灰度 ``>= 230/255``）上预测灰度落入 ``[0.50, 0.88)`` 的灰糊像素并入局部 BF 的 ``union`` 与 ``bf_extra_domain``（仅 ``has_bf=True`` 生效，不修改教师原始识别与预览卡，也不干扰教师对 ``< 0.50`` 已匹配笔画的判定）。FULL 取并集与有效域的交集，JT 再与实际 M 相交，使用同一并集面积逐字归一，空并集贡献为零。多笔域只提高多墨方向，少笔域只提高少墨方向，独立重叠策略下对应方向各为 1.5，任何单通道误差只提高一次。冻结教师在梯度图外工作，损失取自可微的 RGB 预测。局部 BF、Edge、VGG Style 在混合批中仍按字等权平均。

RGB 归一化（2026-12-06 修订）
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

每张卡每次前向独立计算 RGB Smooth L1（beta=0.01）。将本卡两个样本各自有效域内的逐通道误差求和，除以两者**未加权的有效 RGB 通道总数加 0.01**。一批只加一次 0.01。BF 使用原遮盖区域（可以含参考行），JT 使用目标构件实际遮盖的下半区域，FULL 使用整个有效下半幅。三种模式的全局 RGB 均对多墨和少墨等权。只有局部 BF 项按多笔、少笔区域及对应误差方向加权。

例如 BF 的 1 个有效像素与 FULL 的 9 个有效像素共有 30 个有效 RGB 通道，假设三个通道均有效。两项的误差和共享分母 30.01。不同模式不再各算一个 RGB 均值再按字平均。分布式训练仍对各卡的梯度取平均，并按原规则累积 16 次。两卡四个样本或一次更新的 64 个样本都不共享这个分母。验证总损失与图卡 RGB 分项采用同一单卡前向口径，最优模型的历史 L1 指标维持原定义。

当前 checkpoint 协议为 ``runb-v7.2-anti-smudge-4``。离线评测同时兼容历史 ``runb-v7-rgb-symmetric-3`` 与 ``runb-v7-rgb-local-batch-2``（后者复现此前 51 轮模型的全局多墨权重 1.5）。

Style 权重为 14.73。Edge 沿用原第 10 个零基 epoch 开始的八轮线性 warmup，最终权重 0.2。局部 BF 同步采用第 10 个零基 epoch 开始的八轮线性 warmup，最终权重 0.5（前 10 轮为 0，避免早期峰值学习率阶段主导编码器梯度）。v6.3 的 ``dual_lambda_full`` 不进入 v7。

采样与计算量
------------

``data/v7_sampler.py`` 先确定全局配额，再分给各 rank。以连续十次抽取的 5/1/4 定额累计（BF 50%、JT 10%、FULL 40%），单轮的整数舍入不随 GPU 数量漂移。三种模式各有独立无放回队列，耗尽才续一轮。队列内优先挑本轮未使用过、累计使用较少的记录。并列时沿用原书家与数据池的采样权重生成随机排列。BF/FULL 先预留记录，再安排 JT，实际训练顺序打散，同时保持每个模式的轮转顺序。

1,073 条记录无法整除有效 batch 64。启动入口将**累计**计划抽取数取到最近的整批，每轮有 16 或 17 次更新，即 1,024 或 1,088 次有效抽取。分卡后没有重复填充或丢弃尾批。51 轮默认计划共 54,720 个样本、855 个完整优化窗口，其中 BF 27,360、JT 5,472、FULL 21,888。实际成功更新数、生成器处理的样本数、各 rank 的生成器 batch 调用次数之和、验证调用次数分开记账。相同 epoch 数不等于与 v6.3 相同计算量。

每轮 ``epochs/epoch-NNN.json`` 记录配额、各书家和数据池的使用与覆盖、重复数、每个 record_id 的累计次数及最小/最大/平均值。默认种子 0 的计划首轮覆盖 989 个不同 ID，前两轮合计覆盖全部 1,073 个。JT-only 只能在 JT 配额中出现。每个模式独立无放回，也意味着总体不能做到每条记录等频或每轮遍历全库。

本地使用
--------

需要能够导入项目依赖的 PyTorch 环境、``vgg19/vgg19-dcbb9e9d.pth``、RGB ep14 与 v3 四件权重。可用 ``PYTHON``、``DATA_PATH``、``PARENT_CHECKPOINT`` 和 ``STROKE_REGION_WEIGHTS`` 指定本机位置。以下是训练入口，代码交付本身不会启动训练。

.. code-block:: bash

    bash finetune_stroke_regions_v7.sh
    # 关闭 BF 增强作回归对照
    OUTPUT_DIR=models/fontify-stroke-v7-noaug bash finetune_stroke_regions_v7.sh --no-bf-augment

默认双卡、每卡 batch 2、累积 16、51 epochs。原 AdamW、betas 0.9/0.999、权重衰减 0.1、分层衰减 0.8（``mask_token``、``segment_token_x``、``segment_token_y`` 与 ``patch_embed``/``pos_embed`` 同归第 0 层）、学习率 0.00195699、十轮学习率 warmup + 半余弦及梯度裁剪 3.0 均保留。CUDA 训练主干使用 bf16，解码器末端 ``decoder_pred``（含 ``LayerNorm2D``）固定在 FP32 执行，避免纯白归一化区间的 bf16 量化步长压垮 Smooth L1（beta=0.01）梯度并引发偏绿。初始化直接严格载入原 RGB ep14。v6.3 预热只改了 v7 已移除的双视图模块。旧标定、checkpoint 与输出目录均无需改写。

新运行使用不存在的输出目录，默认 ``models/fontify-stroke-v7/``。中断后对同一输出目录传 ``--resume``。默认每轮原子保存恢复点，也可用 ``--save-every-updates N`` 启用轮内恢复点。只按已完成的累积窗口提交采样游标，DataLoader 预取不推进游标。恢复检查数据/权重身份及分布式配置，保存生成器、优化器、AMP、各 rank 的随机态、部分统计、各队列和计划。相同软件与设备配置下可重放抽样。CUDA 数值确定性取决于所用算子。

固定验证与图卡
--------------

按旧清单顺序计算 229 个固定配对（133 BF、96 JT），上半是原 query，下半是固定 partner。验证不做增强，不补重复样本。每个验证样本只做一次整字全遮生成。

Time Series 的 ``train/total``、``val/total`` 分别表示混合训练目标与整字全遮验证目标。``train/components``、``val/components`` 各在一张原生折线图里比较四条实际加权贡献，分别为 RGB Smooth L1、VGG Style（×14.73）、Edge（乘本轮 warmup 权重）和局部 BF（乘本轮 warmup 权重，最终 0.5）。每张图的四项相加应与对应总损失一致。验证中无 BF 标注的记录仍计入分母，其局部 BF 为零。原固定集未加权 RGB L1 保留在单独的 ``historical/L1``，继续用于最低 L1 选模。逐轮 JSON 的 ``validation.loss`` 保持这一历史含义，``validation.objective`` 存新的验证总损失。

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
