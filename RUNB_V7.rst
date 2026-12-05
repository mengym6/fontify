Run B v7 单前向混合遮盖训练
===========================

本分支从 v6.3 的 ``c9e4806daef8108575abc8ee0d114c7ae851de4c`` 开发。一个混合训练批只调用一次原 Fontify 编码器和一次 RGB 解码器。生成器在三种模式间共享参数，保留原 ViT 双输入流与 0.5 融合。生成器不构建结体头、J/H 或布局注入，不启用 GAN、前 30 轮阶段切换、F1 额外全遮抽签或第二次生成。

数据与目标
----------

沿用 ``RUNB_DATA.rst`` 和数据提交 ``8ac368d4363c3f8127a5171d0d55d65b1a01246f``。启动时核对原 RGB ep14、冻结 v3 epoch-30 四件权重、训练清单、固定配对、验证清单与目标缓存的摘要。新工作树需能读取清单引用的图像、掩模与 NPZ。训练集保留 1,073 条原始合并记录，含双标 617 条、仅 BF 263 条、仅 JT 193 条。每次抽取使用清单中同一条记录的生成 GT，上半参考沿用同书家、同数据池的配对规则。

* **BF，80%。** 上下两行分别按原规则抽取至多 11 层 BF 语义掩模。每个 16×16 patch 的覆盖率超过 0.1 才遮盖。直接调用 v6.3 第 31 轮起的 ``region_pen_loss``。Smooth L1 与 Edge 各自按每个字的有效遮盖面积归一化，Edge 从遮盖处用 GEN 填回的图像提取，VGG Style 比较整个 GEN 画布与 GT。BF 不调用提取器。独立几何增强仅作用于此模式，平移最多 22 像素，等比缩放 0.90–1.10。同一组图、GT 和语义掩模共享变换，掩模采用最近邻，变换后再转 patch。无翻转、随机裁剪或长条二次裁剪。默认关闭颜色扰动。
* **JT，10%。** 从查询字有效构件中选一个，依据原生区域转为实际 patch 遮盖，参考行可见。设 M 为该 patch 遮盖在像素上的展开。提取器和 Style 读取 M 内为 GEN、M 外为 GT 的完整混合画布。RGB Smooth L1 计入 M 内所有有效 RGB 通道，包括白色背景，分母为这些通道数加 0.01。Edge 使用混合重建的下半幅，在有效遮盖区归一化。JT-only 保留这三项，跳过提取器，局部 BF 项为零。
* **FULL，10%。** 默认从有 BF 的记录抽取，参考行全可见，下半幅所有 patch 全遮。RGB Smooth L1 的分母为整幅下半字所有有效 RGB 通道数加 0.01。包括背景，Edge 和全画布 VGG Style 沿用 v6.3 F2。整字预测没有布局残差。

JT/FULL 每个字直接复用 ``full_glyph_loss``。RGB 误差按通道判定，较黑的 GEN 乘 1.5，较白方向乘 1。局部 BF 使用原有 GT、GEN 匹配、多笔与少笔并集，保留注册消重后的少笔残差。FULL 取并集与有效域的交集，JT 再与实际 M 相交，使用同一并集面积逐字归一，空并集贡献为零。多笔域只提高多墨方向，少笔域只提高少墨方向，独立重叠策略下对应方向各为 1.5，任何单通道误差只提高一次。冻结教师在梯度图外工作，损失取自可微的 RGB 预测。最后对混合批中的字等权平均。

Smooth L1 的 beta 为 0.01，Style 权重为 14.73，局部 BF 权重为 1。Edge 沿用原第 10 个零基 epoch 开始的八轮线性 warmup，最终权重 0.2。v6.3 的 ``dual_lambda_full`` 不进入 v7。

采样与计算量
------------

``data/v7_sampler.py`` 先确定全局配额，再分给各 rank。以连续十次抽取的 8/1/1 定额累计，单轮的整数舍入不随 GPU 数量漂移。三种模式各有独立无放回队列，耗尽才续一轮。队列内优先挑本轮未使用过、累计使用较少的记录。并列时沿用原书家与数据池的采样权重生成随机排列。BF/FULL 先预留记录，再安排 JT，实际训练顺序打散，同时保持每个模式的轮转顺序。

1,073 条记录无法整除有效 batch 64。启动入口将**累计**计划抽取数取到最近的整批，每轮有 16 或 17 次更新，即 1,024 或 1,088 次有效抽取。分卡后没有重复填充或丢弃尾批。51 轮默认计划共 54,720 个样本、855 个完整优化窗口，其中 BF 43,776、JT 5,472、FULL 5,472。实际成功更新数、生成器处理的样本数、各 rank 的生成器 batch 调用次数之和、验证调用次数分开记账。相同 epoch 数不等于与 v6.3 相同计算量。

每轮 ``epochs/epoch-NNN.json`` 记录配额、各书家和数据池的使用与覆盖、重复数、每个 record_id 的累计次数及最小/最大/平均值。默认种子 0 的计划首轮覆盖 989 个不同 ID，前两轮合计覆盖全部 1,073 个。JT-only 只能在 JT 配额中出现。每个模式独立无放回，也意味着总体不能做到每条记录等频或每轮遍历全库。

本地使用
--------

需要能够导入项目依赖的 PyTorch 环境、``vgg19/vgg19-dcbb9e9d.pth``、RGB ep14 与 v3 四件权重。可用 ``PYTHON``、``DATA_PATH``、``PARENT_CHECKPOINT`` 和 ``STROKE_REGION_WEIGHTS`` 指定本机位置。以下是训练入口，代码交付本身不会启动训练。

.. code-block:: bash

    bash finetune_stroke_regions_v7.sh
    # 关闭 BF 增强作回归对照
    OUTPUT_DIR=models/fontify-stroke-v7-noaug bash finetune_stroke_regions_v7.sh --no-bf-augment

默认双卡、每卡 batch 2、累积 16、51 epochs。原 AdamW、betas 0.9/0.999、权重衰减 0.1、分层衰减 0.8、学习率 0.00195699、十轮学习率 warmup + 半余弦及梯度裁剪 3.0 均保留。CUDA 训练使用 bf16。初始化直接严格载入原 RGB ep14。v6.3 预热只改了 v7 已移除的双视图模块。旧标定、checkpoint 与输出目录均无需改写。

新运行使用不存在的输出目录，默认 ``models/fontify-stroke-v7/``。中断后对同一输出目录传 ``--resume``。默认每轮原子保存恢复点，也可用 ``--save-every-updates N`` 启用轮内恢复点。只按已完成的累积窗口提交采样游标，DataLoader 预取不推进游标。恢复检查数据/权重身份及分布式配置，保存生成器、优化器、AMP、各 rank 的随机态、部分统计、各队列和计划。相同软件与设备配置下可重放抽样。CUDA 数值确定性取决于所用算子。

固定验证与图卡
--------------

按旧验证清单顺序运行 ``val_pairs_fixed_clean.json`` 的 229 个固定配对（133 BF、96 JT），上半原 query、下半固定 partner。无增强、无 DDP 补样。仅 TensorBoard 标量 ``train/loss`` 与 ``val/loss``。前者是混合训练目标，后者是历史 fp32 下半全遮、逐字归一的未加权 RGB L1，两者绝对值不能作同一目标相减。每轮普通日志另存两个子集的 L1。

``train/sample`` 只有一个标签，逐轮轮换优先展示的模式，从当前真实训练前向取图。``epoch:NNN/validation`` 的 Step 0–39 固定对应旧图卡的全局样本索引 0、2、…、78。各卡展示参考/目标、电脑字、实际遮盖、GEN、GT 与模式信息。实际执行教师时才增加教师输入、匹配 GEN、多笔 GEN、少笔 GT。JT 的识别以混合图为底图。图卡渲染不再调用生成器。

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

数据测试覆盖双标单记录、JT 选一个构件、BF 图像与最近邻标签对齐、轮转、配额、分卡与恢复。损失测试显式禁止 F1-only 的 ``forward_loss``，逐项检查 BF/FULL 对 v6.3 的数值和梯度、JT-only 遮盖内外、多笔/少笔/重叠及批内逐字权重。运行时测试包含两个真实 CPU Gloo rank、轮内中断续跑、优化器状态与事件文件回读。可选的真实资产测试使用原始 ep14、VGG 和冻结 v3，检查四条有/无 BF 的实际样本路径及原始像素梯度。不做优化更新。
