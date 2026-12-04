Run B 实验 B · 连续 RGB 整字重建与笔法局部监督
============================================

当前版本为 ``fontify-stroke-v5``。F2 整字 RGB 重建按每个 batch 的有效面积加权，
BF 局部重建仍按字归一化。训练入口默认将本版结果写入 ``models/fontify-stroke-v5``。
v5 沿用 v4 的冻结 v3 第 30 轮提取器，默认读取 ``fontdata_runb_reviewed/``
中的 1,073 个训练样本及 229 对固定验证样本。新损失和配对须采用匹配的标定。

实验 B 最初以 ``fontify-stroke-v2`` 发布，基于接入 StrokeExtraction 的 RGB 提交
``b2478074399a5e4687d0e8a2b0b9739b1e7db82a``。保留原 ViT、RGB Decoder、
结体 Head、残差 Fusion 和双前向。单独生成时无需区域提取器。

训练目标
--------

* Forward 1 沿用 BF 语义 patch 遮盖，只有 JT 的字使用原随机遮盖。
  Smooth L1 和 Edge 保留实际遮盖域，Edge 的域外上下文来自 GT。
  五层 Gram VGG19 改为直接比较原始预测与 GT 的完整 896×448 画布，
  两张画布均从原有 ImageNet 归一化尺度缩放到 224×224。
* Forward 2 遮住完整下半字，每个样本都计算有效下半字的 RGB Smooth L1、
  下半字 Edge，以及一次完整画布 VGG。局部增强仅使用 Smooth L1。
  所有像素重建项使用 ``beta=0.01``。
* BF 增强按真实 ``has_bf`` 门控。完整 GT 阶段多边形（含白底和灰度过渡）、
  对应 GEN 掩模、额外墨迹及反向检测的缺失片段在同一 448×448 画布取并集。
  与有效像素相交后重叠只算一次。匹配仍使用原来的 GT 墨迹锚点。
  有标注但无匹配时仍监督完整 GT 区域，区域为空或无 BF 时局部项为零。
* F2 整字项在每张卡的当前 batch 中汇总有效 RGB 通道的误差，
  再除以有效通道权重之和加 0.01，与原版 Fontify 的像素归一化一致。
  BF 局部项先对 RGB 取均值，再在各字的 BF 区域内取均值，最后对 batch 取均值（含局部零项）。
  ``R_global + 1.0 × R_BF`` 只加一次。原动态 Edge 权重和风格权重 14.73 保持。
  外层总损失沿用 ``L_pen + lambda_full × L_full + w_j × J + w_h × H``。
* 有 JT 时，J 继续在各自独立的 GEN、GT 对应部件上提取可导墨迹，
  H 独立使用真实标签。仅 BF 的样本保留布局推理和 Fusion 梯度，布局进
  Fusion 前 detach。冻结的三网只负责识别。实验 C 尚未实现。

权重、标定与启动
----------------

将第 70 轮正式基线（本地归档目录 ``calliphase_v9_bf_jt_baseline/weights/``）的 ``sdnet_model.pth``、
``model.pth``、``model_extract.pth`` 放在 ``stroke_extraction/weights/``。
依次为 SDNet（含 CharNet）、SegNet 和 ExtractNet，上游 StrokeExtraction
提交为 ``2d273e0eaa1df448aa5354375bb1a0a9c131f66d``。三网始终冻结并处于
推理模式。标定和正式训练预检核验三网组合 SHA256、RGB 父权重和数据几何。

复用原 Run B 的 1,092 个训练字形、历史 240 对固定验证、pad_square 缓存和固定
标定样本。父权重为原 ``models/vit_base_font/checkpoint-14.pth``。先按
``tools/dual_view_protocol.py warmup`` 生成或核对从此父权重得到的同一份结体
预热头。固定该文件供后续独立对照使用。输入检查点须使用原始三通道 RGB 输出头。

沿用原 ``tools/dual_view_protocol.py calibrate`` 参数，加入
``--stroke-region-weights stroke_extraction/weights``，输出选
``models/dual_view/train_coef_stroke_rgb_b.json``。默认先以 B 的梯度复测
旧 RGB 系数（lambda_full 0.5、w_j 1.36754、w_h 4.30204）。符合原标定比值时
保留全部旧系数，否则按原规则在 B 上重新标定一次，随后用固定批次独立复测。
新的训练系数文件绑定父权重、预热头、提取器、数据清单和 B 的损失定义。
后续实验 C 应复用 B 的最终系数。历史评测系数与 S 分母保持不变。

正式环境备齐输入并获准运行后，从仓库根目录启动::

    bash finetune_stroke_regions_runb.sh

默认两卡、每卡 batch 2、累积 16 次、有效 batch 64、seed 0、51 轮，
AdamW、学习率 0.00195699、warmup 10 轮。训练输出默认在
``models/fontify-stroke-v2/``，禁止复用旧输出目录。
``tools/dual_gradient_probe.py`` 可用同一标定文件和教师参数复核参数组梯度。

固定验证与诊断
--------------

保留历史归一化整字 L1、Voronoi J 和 S。对应部件 J 单列为
``stroke_region_J``。每轮另记下半字 Edge、全图 VGG、整字与 BF 独立重建。
``R_BF`` 使用该次预测得到的监督并集。可比较的 ``BF_foreground_L1``、
``BF_background_L1`` 始终只使用固定 GT 多边形。

背景与 BF 子区域 L1 使用反归一化、裁至 [0,1] 的 RGB 并按有效字平均。
灰度小于 0.5 视为墨迹，距 GT 墨迹超过 5 像素的背景亮度按 0–255 记录。
SSIM 在 RGB 上逐字计算，使用有效的 7×7 窗口。IoU、Precision、Recall
按验证集累计像素交并计数。BF 和 JT 分别记录匹配数除以有效参考数。
空分母记为 null。上述划分只用于评测。

Forward 1 分列固定遮盖域、BF 语义遮盖域和随机遮盖域的 RGB L1。每轮首批还
分别记录两条前向对同一 RGB 输出卷积权重的梯度范数和余弦（逐卡测量后取平均）。它可与固定
Forward 1 曲线对照，单批梯度不能单独判定质量退化。TensorBoard 的训练、
验证标量分开。每轮在同一张卡展示原双卡 rank 0 的固定索引 0、2、…、78，
涵盖整字、语义遮盖、随机遮盖及冻结提取器识别的区域。仅 JT 的样本标明缺少 BF。

无需启动训练即可单独复测完整 240 对，输出定量 JSON、TensorBoard 和预览。
该入口与逐轮验证共用同一套计算函数和历史 S 定义。从原始 RGB 父权重开始时，
取 seed 0 初始化结体头、保持融合投影为零，结果标为训练前起点。正式权重则从
checkpoint 恢复双前向配置和内部 J 系数。从项目根目录执行，例如::

    python tools/evaluate_stroke_rgb_b.py \
        --checkpoint models/vit_base_font/checkpoint-14.pth \
        --val-json fontdata_example/val_json_clean_v2/*.json \
        --eval-coef models/dual_view/eval_coef.json \
        --s-baseline models/dual_view/s_baseline_dual.json \
        --output outputs/rgb_b_parent_validation

数据在其他位置时可传 ``--data-path``、``--target-cache`` 和 ``--fixed-pairs``。

TensorBoard 四块预览
-------------------

在实验根目录运行原有的 ``tools/serve_tensorboard.py``，保留原有
``--run-dir``、``--run-name`` 和 ``--port``，另加
``--stroke-preview-root "$PWD" --preview-font <支持中文的字体文件>``。
看板进程使用 CPU。训练进程、原始事件文件、标量与固定 40 个样本的步号均保持不变。

标题标明参考字与目标字。输入四宫格左列为两行电脑字，右上为参考风格字，
右下保持全遮。Forward 1 和 Forward 2 分别显示目标字的遮盖输入、GEN 和 GT。
Forward 1 有 BF 时展示笔法遮盖，仅 JT 时展示其实际随机遮盖。
区域图分别展示 GT 的 BF 标注、GEN 的 BF 匹配、GT 的 JT 标注和 GEN 的 JT 匹配；
同一配对内对应区域同色，额外墨迹单独标红。没有对应区域时保留字图。

历史事件仅保存 224 像素的显示图。可取得同轮 checkpoint 时，在 CPU 上回放
448 像素预测并与原事件核对；无同轮权重时，对该轮实际保存的预览重做识别。
每张图注明数据来源。预览重识别的边界不能作为训练时原分辨率掩模的证据。

保持原划分的完整训练标注
------------------------

复现历史 ``fontify-stroke-v2`` 使用其原 Git 标签和原清单。修正版命名为 ``fontify-stroke-v3``。
Run B 入口默认使用 ``train_json_dual_complete/train_dual.json`` 与
``dual_targets_complete``（均在数据根目录），预热头和标定使用
``models/dual_view_complete/``，新输出使用 ``models/fontify-stroke-v3/``。
从原清单生成新增的训练输入::

    python tools/complete_train_labels.py --input fontdata_example/train_json_dual_v1/train_dual.json \
        --output fontdata_example/train_json_dual_complete/train_dual.json
    python -m tools.build_dual_targets --data-path fontdata_example \
        --json-paths fontdata_example/train_json_dual_complete/train_dual.json fontdata_example/val_json_clean_v2 \
        --fixed-pair-path fontdata_example/val_pairs_fixed_clean.json --native-geometry pad_square \
        --output-dir fontdata_example/dual_targets_complete

1,092 个成员、顺序、电脑字与目标 GT 均不变化。按书家和原始扫描逐字节 SHA256
从原始 COCO 补齐另一侧的真实阶段或构件。允许同一原扫描在两个标注目录里文件名不同。
训练的去噪 RGB 目标仍取原记录；无 JT 整字 text 的补标只借同扫描上训练 GT
已有的整字 text 来构造墨迹支持，部件多边形和类别仍取真实 JT 标注。
去噪图缺失不会生成替代目标图。

补齐后的池为 633 双标、265 仅 BF、194 仅 JT。按原有书家/监督池加权采样，
同池配参考；成员数不变，标签变化会改变所属池和各字的采样概率。
Forward 1 不增加结体损失。双标字在 Forward 2 获得 BF 局部项、有有效对应时的 J
以及真实结体头监督 H。无 BF 的训练目标仍使用随机遮盖。固定验证继续沿用原 240 对、
原先的标签口径与 S；训练/验证共享原扫描，不能据此宣称严格未见字形泛化。
新的探针、预热、训练系数必须对应修正后的训练清单；勿续用旧运行的优化器或旧标定文件。

fontify-stroke-v4
-----------------

与 v3 共用完整标注的 1,092 个训练字、240 个固定验证配对、原 RGB ep14
和已验证的同一份预热头。唯一主动替换的模型为冻结提取器：
``stroke_extraction/weights_v3_ep30/`` 下的三份 v2 基座权重（含专用头）
和选中的 ``stage_relocalizer_v3.pth``（SHA256 以 0aa4ba37 开头）。
四文件组合 SHA256 为
``191deb19c9c4a11e5345dcf787ffa39148ba128f446c67e1905dff6a1a9195cf``。
独立提取器来源为 yolo 提交 274c5aa。v4 保留其 v2.2 配准、存在性、
多笔归属与局部缺损筛选，并启用 v3 的同 ID 阶段重定位。
BF 的 GEN 掩模取最终重定位输出，反向缺损取此次识别已筛选的结果。
仅 JT 时保留原部件配准和解码，跳过 BF 查询。四网不进入 Fontify 优化器。

训练入口 ``finetune_stroke_regions_runb.sh`` 默认输出
``models/fontify-stroke-v4/``。预检和标定均绑定新权重身份；
用相同固定批次优先复测上一版 v3 的系数，必要时按既有标准重标。
独立评价和 Time Series 看板必须使用相同的四文件权重。数据、F1/F2
损失定义、双卡有效 batch 64、51 轮与选模规则保持不变。v3 的复现使用其原标签。

多版本看板
----------

使用 ``tools/serve_tensorboard.py`` 的 ``--compare-run 名称 事件目录`` 可反复加入
原生 Run，Time Series 左栏可独立勾选。需要四区 RGB 预览的历史版本另传
``--compare-stroke 名称 该版本项目根目录``，使标签、缓存、提取器和回放权重随
所选版本切换。历史 ep49、Pixel ep66 和 baseline ep50 的日志回放只展示有记录的
逐轮指标和实际归档的选模图片，不重建缺失的逐轮图。各运行的无关标签不会互相填充。
