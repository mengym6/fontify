# CalliPhase YOLO

使用 YOLO26s 对书法字图像做笔法阶段（BF）与结体区域（JT）分割。单图基线输出 50 类 BF 和 20 类 JT 的实例轮廓。双图 v9 输入同字的参考图（GT）、生成图（GEN）和 GT 区域标注，按 GT 区域 ID 返回 GEN 匹配轮廓或拒绝结果。

## 目录

| 路径 | 用途 |
| --- | --- |
| `dataset_v9/` | 现用的 Run B ep49 GT–GEN 数据、标注及复核台 |
| `dataset_before_v9/` | 单图 BF/JT 基线所需的全量数据 |
| `correspondence_v9/` | GT 引导的双图对应模型、训练、预测与评价 |
| `pairing/` | v8 联合双图模型与数据准备 |
| `build_dataset.py`、`build_full_dataset.py` | Calli 原始标注转换与数据划分 |
| `train.py`、`start_train.sh` | 单图训练与 TensorBoard |
| `predict.py`、`evaluate_regions.py` | 单图实例预测与评价 |
| `tests/` | 数据、模型、损失、指标及入口测试 |

源码和使用说明由 Git 管理。图像、标注、复核台构建、模型权重和训练输出作为本地资产保存。下方路径均相对于 Fontify 仓库根目录，命令也从该目录运行。

## 数据

### 当前 v9

| 本地路径（相对于 `yolo/dataset_v9/`） | 内容 |
| --- | --- |
| `runb_ep49_full_annotation_r1/pairs_v9.json` | 当前全量清单。1290 对图，使用同目录的 `gt/`、`gen/`；保留待复核标签 |
| `runb_ep49_full_annotation_r1/index.html` | 全量标注与复核入口，支持调整多边形、标记缺笔和手动画出多笔 |
| `runb_ep49_full_annotation_r1/pairs.json` | 同批图像的标注与整笔评估清单，包含已标注的 GEN 多笔 |
| `runb_ep49_full_annotation_r1/review_site/dist/index.html` | 支持导入和导出复核 JSON 的本地标注台，共用本数据集图像 |

全量清单内按 `split` 分为 1161 对训练和 129 对验证。历史 240 对样本可在现用清单中按配对 ID 筛选，ID 以 `BF_` 或 `JT_` 开头。此子集使用现用标注。

浏览器的未导出复核意见保存在原页面地址关联的本地存储中。继续既有复核时使用 `yolo/pair_data/runb_ep49_full_annotation_r1/index.html` 或 `yolo/pair_data/calliphase-gen-review-site/dist/index.html`。

本地标注台可运行 `python yolo/dataset_v9/runb_ep49_full_annotation_r1/review_site/build_static.py` 更新。打包到独立输出路径时，通过 `--dist` 指定新目录。

### 单图基线

`yolo/dataset_before_v9/` 直接包含 `data.yaml`、`images/`、`labels/` 和标注可用性清单。固定划分有 1093 张训练图和 122 张验证图。

## 安装与检查

使用 Python 3.10 或更新版本及与目标设备匹配的 PyTorch。

```bash
python -m pip install -r yolo/requirements.txt
python -m unittest discover -s yolo/tests
```

使用历史 AutoDL 环境时可追加 `-c yolo/autodl_constraints.txt`。

## 单图实例分割

全量单图训练依赖 Calli 标注、对应的 Fontify 去噪图和固定 train/val 划分。首次构建时可用以下命令，输出路径须尚不存在。

```bash
python yolo/build_full_dataset.py \
  --source-root fontdata_example/font/train/new \
  --output yolo/dataset_before_v9
```

检查数据和当前基线参数：

```bash
PYTHON_BIN="$(command -v python)" bash yolo/start_train.sh --dry-run
```

用同样的环境变量运行 `bash yolo/start_train.sh` 即开始训练。默认全程联合监督 BF/JT。只有一类标注的样本会屏蔽未知任务的负例和语义监督。选模沿用 Ultralytics 的官方 fitness，TensorBoard 另报告 BF/JT 指标。

```bash
python yolo/predict.py --weights path/to/best.pt \
  --classes yolo/dataset_before_v9/classes.json \
  --source yolo/dataset_before_v9/images/val
python yolo/evaluate_regions.py --weights path/to/best.pt \
  --data yolo/dataset_before_v9/data.yaml --split val \
  --output yolo/runs/evaluation_full
```

## v9 双图对应

v9 依据 GT 区域 ID 监督 GEN mask 与可对应性。未复核的可对应状态在损失中保持未知。现有推理头会输出匹配或拒绝，GEN 独有多笔可以通过复核台标注，自动多笔输出待接入。

先检查全量清单：

```bash
python -m yolo.correspondence_v9.train --check-only \
  --manifest yolo/dataset_v9/runb_ep49_full_annotation_r1/pairs_v9.json \
  --init path/to/calli_init.pt --output yolo/runs/v9
```

新训练使用实际初始化权重路径，去掉 `--check-only`，并对弱标注显式传入 `--allow-weak-labels`。评价按 GT 区域 ID 报告匹配查准率、召回率、拒绝和重复冲突等指标。验证划分缺少某类支持时，该项为 `null`。

```bash
python -m yolo.correspondence_v9.predict \
  --checkpoint yolo/runs/v9/best.pt \
  --manifest yolo/dataset_v9/runb_ep49_full_annotation_r1/pairs_v9.json \
  --output yolo/predictions/v9.json
python -m yolo.correspondence_v9.evaluate \
  --checkpoint yolo/runs/v9/best.pt \
  --manifest yolo/dataset_v9/runb_ep49_full_annotation_r1/pairs_v9.json \
  --output yolo/runs/v9/evaluation.json
```
