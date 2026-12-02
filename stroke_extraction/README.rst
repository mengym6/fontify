Run B 区域监督
==============

提取器使用 CalliPhase 第 70 轮正式基线 ``calliphase_v9_bf_jt``。将
``sdnet_model.pth``、``model.pth`` 和 ``model_extract.pth`` 放到同级
``weights/``。三网依次对应 SDNet、SegNet、ExtractNet。模型定义来自
Meng 等人的 StrokeExtraction（上游提交
``2d273e0eaa1df448aa5354375bb1a0a9c131f66d``）及本项目已验证的推理适配。
上游地址为 https://github.com/MengLi-l1/StrokeExtraction 。CharNet 包含在 SDNet 权重中。
训练时冻结提取器，Fontify 生成字图后再定位区域。独立生成只需 Fontify 权重。

``finetune_stroke_regions_runb.sh`` 启用新目标。可通过 ``STROKE_REGION_WEIGHTS``
指定权重目录。双卡训练准备好后使用 ``NPROC=2 BATCH_SIZE=2 bash finetune_stroke_regions_runb.sh``。
预热按已有 Run B 协议单独训练结体头。随后给 ``tools/dual_view_protocol.py calibrate``
的原有参数增加 ``--stroke-region-weights stroke_extraction/weights``，将新标定写入
``models/dual_view/train_coef_stroke_regions.json``。Pixel 遮盖实验在标定时
加 ``--dual-pixel-mask``，训练时设置 ``DUAL_PIXEL_MASK=1``。ep49 使用原 patch 遮盖。
预检会匹配本次标定的遮盖方式和三份教师权重的文件摘要。

笔法遮盖与随机遮盖的笔法项使用实际输入掩模。整字全遮的笔法项使用
原画布 GT 阶段墨迹、同 ID 的 GEN 阶段墨迹、独立多笔和局部缺损的并集。
重叠位置计一次。三项笔法损失均按各字有效面积统计。像素项沿用模型设置
（ep49 默认 SmoothL1，beta=0.01）。边缘使用原滤波及调度，VGG19 使用五层
Gram 风格项。邻域特征由真实图像提供域外上下文，域外预测像素梯度为零。
有效笔法面积为零的字，该项为零。

整字全遮时，SDNet 映射的 GEN 构件与相同 GT 标注 ID 的完整构件（均含白边）
分别取软墨迹，计算原相对质心、对数尺度、归一化形状及低墨量保护。
有 JT 标注且有效匹配的构件参与 J。原结体头的中间监督在全遮路径按 JT 标注计算。
验证记录另报 ``stroke_region_J``、``stroke_region_pen`` 及各分项。历史全图 L1、
Voronoi J 和固定验证选模分数继续用于跨版本比较。
