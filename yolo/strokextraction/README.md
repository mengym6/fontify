# StrokeExtraction · RHSEDB 复现与 CalliPhase 双图提取

按论文公开 RHSEDB 的 90% / 10% 划分训练。三阶段为 SDNet、SegNet、ExtractNet。训练轮数 40 / 10 / 20，入口批大小均为 8，初始学习率 0.0001，分别每 10 / 2 / 5 轮乘 0.5。ExtractNet 每次读取一张字图，按上游笔画数据池每 8 笔更新。使用原损失，包括 ExtractNet 的普通 BCE。全量训练使用 25,272 张官方训练字图，测试使用 2,808 张官方测试字图。论文在 RHSEDB 上的固定 ID mIoU 参照为 0.917。 [论文预印本](https://arxiv.org/abs/2307.04341) · [论文 DOI](https://doi.org/10.1609/aaai.v37i1.25220) · [作者代码](https://github.com/MengLi-l1/StrokeExtraction/tree/2d273e0eaa1df448aa5354375bb1a0a9c131f66d)

## 准备接入 Fontify

本模块接收 GT、GEN 和 GT 参考区域，在 GEN 上定位已标注的起笔、中笔、收笔及结体构件。推理入口为 [predict_calliphase.py](predict_calliphase.py)。输入的 `ref_regions` 提供参考区域 ID、类别、多边形及 BF 笔画类型。输出的 `by_ref` 按 GT ID 对应，`extras` 给出 GEN 多笔，启用 `--local-missing` 时 `missing_segments` 给出 GT 上的局部缺损候选。模型的目标定位能力按部分标注区域评估。

| 真实 GEN 测试（27 对） | 第 70 轮正式基线 | 局部缺损续训 3 轮 |
|---|---:|---:|
| BF 阶段命中（IoU ≥ 0.5） | 397/440 | 407/440 |
| BF 墨迹平均 IoU | 0.7542 | 0.7705 |
| JT 构件命中及平均 IoU | 36/36，0.9328 | 36/36，0.9328 |
| BF 少笔命中及误报 | 6/9，误报 4 | 3/9，误报 1 |
| GEN 已标多笔命中 | 4/9 | 4/9 |

另有 100 对局部缺陷合成测试，加训前后贴笔、重影和错接合计命中 1/60 → 43/60，局部缺损命中 8/40 → 28/40。60 对无新增缺陷的对照图中，多笔误报从 0 增至 15 处，局部缺损误报从 1 增至 32 处。后续代码比较以 `calliphase_v9_bf_jt_baseline` 第 70 轮为正式基线。

本地已有数据和权重时，从本目录验证续训版本：

```bash
python predict_calliphase.py --upstream upstream --device cpu \
  --weights runs/calliphase_local_edits_加训/weights --data calliphase_v9_pairs \
  --input calliphase_v9_pairs/test.jsonl --pair-id r8a3c12743566ee04d611289b \
  --local-missing --output /tmp/calliphase_prediction.json
```

该目录下的三份推理权重依次为 `sdnet_model.pth`（SDNet）、`model.pth`（SegNet）和 `model_extract.pth`（ExtractNet）。新检出需要另备权重、数据及下述固定版本上游源码。CalliPhase 的数据与评测另用 pycocotools，训练及专项评测写入 TensorBoard。

## CalliPhase v9 双图基线

BF 笔法对应继续使用原版逐笔像素输出，多笔返回同格式的 GEN 墨迹掩膜。少笔在 GT 对应位置画橙色虚线。JT 结体以构件的完整多边形为目标，包含笔画之间与外沿标注以内的白色区域。输出保留 GT 区域 ID 与类别。

- BF 与多笔的 JSON 提供 256 × 256 无损 COCO RLE 及映射至 448 × 448 画布的轮廓环。评测采用墨迹 Mask IoU。
- JT 的 JSON 直接在 `target_polygons` 提供 GEN 原画布坐标。SDNet 已有配准场将 GT 多边形边界映射到 GEN，边长每最多 8 个网络像素采样一点以表达非刚性形变。匹配成功的 JT 只导出多边形几何；缺失状态返回 `expected_polygon`。多边形内的墨迹量用于判断构件是否存在。GT、标注与预测在预览下排均画外轮廓，白色区域保留原图底色。
- SDNet 用有效 JT 对应的完整区域 Dice 损失学习配准；SegNet、ExtractNet 在后两阶段微调墨迹任务。JT 分数按原始 448 × 448 画布计算两个多边形完整区域的交并比。BF 与 JT 分别使用对应几何的 IoU ≥ 0.5，固定 60 对合成样本逐轮监测。真实多笔按已标正例统计召回。

SDNet 的三通道参考图保留整字中性的灰度上下文，BF 锚点使用原笔画类型颜色。JT 多边形单独读取配准场。SegNet 使用同一套七通道权重分别处理普通 BF 和多笔候选提示，按各自有效的位置计算 BCE。ExtractNet 的训练缓存保留原配准先验的 float32 值。看板同时记录原位复制 GT 的基线与显著形变子集的平均 IoU。

在 48310 服务器的复现根目录执行，`PAIR_ID` 取双图索引中的配对 ID。也可直接提供没有监督字段、含双图及 GT 参考区的 JSON。本地详细记录位于 `task_md/20261201_101657_strokeextraction_calliphase_baseline.md`。

```bash
python calliphase_adapter/predict_calliphase.py --data calliphase_v9_pairs --upstream source_full \
  --weights runs/calliphase_v9_bf_jt_baseline/weights \
  --input calliphase_v9_pairs/test.jsonl --pair-id "$PAIR_ID" \
  --output /tmp/calliphase_prediction.json --overlay /tmp/calliphase_prediction.png --device cpu
```

## 贴笔、错接与局部缺损续训

`make_local_edits.py --source calliphase_v9_pairs --out calliphase_local_edits` 从原分组构造五类带像素标签的编辑。训练目录通过相对链接复用原 GT、原图路径和正式测试索引，使用时与 `calliphase_v9_pairs/` 并列存放。贴附墨迹与保留下来的 BF 各自有独立监督。仍有残存墨迹的参考阶段保留 matched；局部缺损另外记录在 `missing_segments`。

新模型从正式基线最终权重初始化。服务器代码目录 `local_edit_adapter/`，输出 `runs/calliphase_local_edits_加训/`。推理时可向 `predict_calliphase.py` 加 `--local-missing`，从 GT 方向返回缺损候选的 `expected_mask` 和 `expected_polygons`。原整阶段缺失结果位于 `by_ref`。本地续训结果及交接入口位于 `task_md/20261202_095617_calliphase_local_stroke_edits.md`。

## 多笔、少笔特调

`calliphase_stroke_specialist_70_v1` 使用第一版 RHSEDB 三份复现权重和 5,975 对混合训练数据。先训练 SDNet 40 轮，再固定配准模型，连续训练 SegNet 10 轮；最后固定前两网，连续训练 ExtractNet 20 轮。各阶段的 Adam、学习率衰减、固定监测样本与末轮分域评测沿用 CalliPhase 第 70 轮基线协议。

SegNet 的整字分支预测额外墨迹。ExtractNet 用全部状态已知的 BF 查询训练存在性头，只有有对应且带可见真值的查询参与掩膜 BCE。掩膜 BCE 按参与的正例求均值，权重为 1；存在性 BCE 权重为 0.1，缺失类权重为 8。推理保留存在分数达到 0.5 的查询掩膜；缺失查询返回空观测和 GT 预期位置。输出接口和字段见上文，服务器路径见[任务手册](../../task_md/20261202_154759_多笔少笔双头特调.md)。

```bash
python train_calliphase.py --stroke-specialist --weights weights --epochs 40 10 20 --upstream upstream \
  --data calliphase_stroke_mix --output runs/calliphase_stroke_specialist_v2_70 \
  --tb runs/tensorboard/calliphase_stroke_specialist_v2_70
```

上例为 v2 的运行参数。使用启动时的代码与相同参数加 `--resume` 可恢复最近一个完整轮次。已完成的 v1 末轮权重在 `runs/calliphase_stroke_specialist_70_v1/weights/`。

### v2 对应定位

v2 引入多笔配准归属，后续版本继续沿用其推理命令与权重布局。读入已训练的双头权重后，先按 GT 参考提取 BF 和 JT，再用 SDNet 的 GT→GEN 坐标核对额外墨迹。一个候选至少有 80% 的像素距离映射后的 GT 墨迹不超过 2 个网络像素时，逐像素判断归属。BF 的补回要求唯一的参考阶段支持，并与同 ID 已提取的 GEN 墨迹重叠或相接。有 JT 证据时只赋予构件身份。未解释的凸出部分仍可作为额外墨迹，分离后的短尾也保留。

- `by_ref` 给出 GT ID 和对应的 GEN 区域，BF 包含实际补回的像素。
- `registered_regions` 给出本次重分的候选像素、来源序号及 BF/JT 归属。`status="unresolved"` 表示有整字配准支持但语义身份待定，其 `gt_region_id` 为空。
- `extras` 保留独立新增或剩余墨迹。评测同时报告有标签可核对的归属像素落入同 ID 真值的比例。

运行 `python -m unittest test_calliphase_correspondence` 可检查身份、局部补回和像素保留。当前服务器 70 轮训练和随附评测仍按开跑时的版本执行。

### v2.1 局部缺损

`--local-missing` 先通过反向查询在 GT 上提出缺损候选，再沿正向 SDNet 配准场检查该段在 GEN 中的位置。BF 锚点覆盖的像素要求有唯一参考和同 ID 的可见墨迹支持。候选至少有 80% 的像素能在映射位置 2 像素内找到支持，且过半映射中心实际落在 GEN 墨迹上，才去除已由位移解释的部分。如果原位置确有墨迹消失，还要求在候选映射位置附近能看到新出现的墨迹，以降低配准借用邻笔的风险。剩余区域按至少 5 个网络像素的连通块在 GT 原坐标输出，重新计算相交的参考 ID。

启用该查询时额外写出 `local_missing_version="v2.1"`。Python 入口为 `model.predict(sample, include_local_missing=True)`，一次调用复用正向配准场。原 `missing_segments(sample)` 接口也可单独使用。

### v2.2 整阶段缺失复核

双头推理默认返回 `prediction_version="v2.2"`。v2 多笔归属和可选的 v2.1 局部缺损结果确定后，仅复核存在性头已判缺失的 BF。门控前掩膜至少 80% 落在 GEN 可见墨迹上、与自身配准先验的 IoU 至少 0.5 且严格高于其他 BF 先验、同时与已输出多笔无像素重叠时，按原 GT ID 恢复该掩膜。下游按 `by_ref.status` 读取最终状态。放行项的 `presence_probability` 仍是原始网络分数，`presence_review` 记录初判及复核依据。此步骤复用 v2 权重。

### v3 冻结基座与阶段重定位

v3 复用 v2 第 70 轮的三个权重以及 v2.2 推理。对最终仍为 missing 的 BF 查询，新分支在配准先验周围取带上下文的窗口，融合冻结 SegNet 特征、ExtractNet 目标编码特征、GEN 灰度、本阶段和竞争阶段的先验。它输出独立的存在分数和 GEN 局部掩膜。仅更新通过复核的原 GT ID；多笔、配准归属、局部缺损及原本已匹配的区域沿用冻结结果。局部存在分数至少 0.8，掩膜的大部分须落在实际墨迹上，与自己的先验比其他先验更吻合，且不得覆盖已确认的多笔。

使用 v2 原始 5,975 条训练清单。额外难例目录应只提供测试索引 `test.jsonl` 和其引用的图像。在模块目录中启动新运行：

```sh
python train_stage_recovery_v3.py --upstream upstream --base-run runs/calliphase_stroke_specialist_v2_70 \
  --data calliphase_stroke_mix --hard-test hard_test --epochs 10 --output runs/calliphase_stage_recovery_v3 \
  --tb runs/tensorboard/calliphase_stage_recovery_v3
```

输入原运行目录需含服务器训练配置、完成状态和权重。v3 输出目录的 `weights/` 包含三个冻结权重及 `stage_relocalizer_v3.pth`，可直接交给 `predict_calliphase.py`。末轮报告分别列出冻结 v2.2 与 v3 的配对指标和多笔保持检查。中断可加 `--resume`；补训用 `--extend-from <已完成的v3运行>`，另设输出和 TB 目录，并用 `--epochs` 给出累计轮数。运行实例见[v3 手册](../../task_md/20261204_002516_StrokeExtraction_v3阶段重定位训练.md)。

从已完成的第 10 轮连续补训到最多 40 轮，可使用 `continue_stage_recovery_v3.py`。它依次运行累计 20、30、40 轮的配对测试和局部缺损专项，并由单独的验证清单决定早停。训练入口和优化器状态沿用首批。断点、各节点报告和 `best_weights` 的位置见[v3 任务手册](../../task_md/20261204_002516_StrokeExtraction_v3阶段重定位训练.md#累计-40-轮与早停)。

## 最终结果

SDNet、SegNet、ExtractNet 完成 40 / 10 / 20 轮。最终权重在 RHSEDB 官方测试集 2,808 张字图、31,259 笔上取得固定 ID mIoU **0.8148**、忽略 ID mIoU **0.8260**。固定 ID 指标距离论文报告值 0.917 为 **10.2 个百分点**。 本地指标位于 `verification/test/metrics.json`，对应权重位于 `weights/`。

## 目录

- `upstream/` 是固定在 `2d273e0eaa1df448aa5354375bb1a0a9c131f66d` 的本地作者代码。改动由 `upstream.patch` 记录。
- `assets/` 有公开 RHSEDB 归档及官方 CharNet/VGG、ContentNet 辅助权重。
- `train.py` 执行作者三阶段，`infer.py` 按参考完整笔画顺序推理，`test_rhsedb.py` 按完整官方 test 测试。
- `weights/` 用于最终三个主检查点。交付验收要求分别是 `sdnet_model.pth` 第 40 轮、`model.pth` 第 10 轮、`model_extract.pth` 第 20 轮。
- `verification/` 保留训练配置、日志、测试 mIoU、逐字图指标和完整性校验。最终验收通过并收集后写入 `verification/COMPLETE`。
- `baseline/` 单独评估把 CalliPhase BF 阶段标注原位应用到真实 Run B GEN，没有对作者模型做 Fontify 适配。

## 训练和测试

实际服务器环境为 Python 3.10.8、PyTorch 2.1.2+cu121、torchvision 0.16.2+cu121、NumPy 1.26.3、OpenCV 4.11.0、Pillow 10.2.0、Matplotlib 3.8.2、SciPy，设备为 RTX 4090。训练时直接读取官方 ZIP 内的 NPZ。将阶段间先验数值无损压缩，关闭批次 BMP 预览和每批主动清 GPU 缓存。数据读取、检查点路径和兼容修复见补丁。保留作者网络、训练数据、损失、学习率计划、阈值和测试身份。变换后空笔画的配准框 IoU 记 0，质心距离按有效项统计。空墨迹先验保留在原位置的实例顺序中。 [上游空先验讨论](https://github.com/MengLi-l1/StrokeExtraction/issues/8)

如果在新目录复现上游代码，请在本目录运行以下命令。

```bash
git clone https://github.com/MengLi-l1/StrokeExtraction.git upstream
git -C upstream checkout 2d273e0eaa1df448aa5354375bb1a0a9c131f66d
git -C upstream apply "$PWD/upstream.patch"
```

从本目录执行完整训练。输出应指定可用的新路径。

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MPLBACKEND=Agg python train.py \
  --upstream upstream --archive assets/RHSEDB.zip --vgg assets/vgg.pth \
  --content assets/content.pth --output verification/train_full
```

测试阶段使用最终三权重。逐字图按固定 ID 算 IoU，再对字图平均。另报告与预测相交像素最多的目标掩膜对应的 mIoU。预测只接收目标整字和参考整笔掩膜、参考类别，逐笔目标标注仅用于测试计分。

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MPLBACKEND=Agg python test_rhsedb.py \
  --upstream upstream --weights weights --archive assets/RHSEDB.zip \
  --device cuda --output verification/retest
```

单对推理输入为 NPZ。字段为 `target_image`（256×256，1 为墨迹）、`reference_single_image`（N×256×256）、`stroke_label`（N 个作者完整笔画类别 ID）。可选 `stroke_id` 用于保存原 ID，编号允许不连续。输出为顺序一致的二值 `stroke_mask` 及 `stroke_id`。

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MPLBACKEND=Agg python infer.py \
  --upstream upstream --weights weights --input verification/test/2726_input.npz \
  --output verification/wang_prediction.npz
```

重新评估 Run B 原位阶段基线。从本目录执行，预览需要中文时可额外传入 `--font`。

```bash
python fontify_phase_baseline.py \
  --pairs ../dataset_v9/runb_ep49_full_annotation_r1/pairs_v9.json --output baseline
```
