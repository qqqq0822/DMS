# DMS 目标检测训练

## 手机、水杯、水瓶

在项目目录和 DMS 虚拟环境中运行以下命令。准备脚本从 Ultralytics 发布的 COCO 2017 标签中筛选手机（67）、杯子（41）和瓶子（39），从 COCO 的 S3 存储下载相应图片，保留原始训练集和验证集的划分。每个单类别数据集各有 48 张训练图和 16 张验证图，包含负样本。杯子和瓶子类别不限于盛水容器。

```bash
python tools/prepare_objects.py
for kind in phone cup bottle; do
  python tools/train_smoke.py --prefix "$kind" --mode both --model yolo11n.pt --epochs 12 --batch 8 --imgsz 416 --device 0
done
```

训练页从 `data/runs/<类别>_<方案>/results.csv` 读取结果。按最高 mAP50 所在轮次汇总，F1 使用同一轮的精确率与召回率计算。三组小样本实验用于验证训练流程，不能代表车内场景的检测效果。实时检测仍使用原有权重。重新运行同名实验前请备份原结果。

## 数据集

| 项 | 内容 |
|---|---|
| 名称 | LibreYOLO/smoke-uvylj |
| 来源 | Roboflow 100 `smoke-uvylj`，HF 镜像 `LibreYOLO/smoke-uvylj` |
| 规模 | 746 张（522 train / 148 valid / 76 test） |
| 类别 | `smoke`（单类） |
| 原始标注 | YOLO 多边形（烟雾区域） |
| 本 demo 处理 | 多边形取外接矩形，转成 YOLO bbox |
| 许可 | CC-BY-4.0 |

准备命令：

```bash
~/.venvs/dms/bin/python tools/prepare_smoke_dataset.py
```

脚本会通过 HF `resolve` 接口下载原图，并把 `data/datasets/smoke/*/labels/*.txt` 的多边形转成 `class cx cy w h`。

> 注意：该数据集标注的是**烟雾区域**，不是香烟本体。对 DMS 来说可以作为“疑似吸烟”的视觉证据；细长香烟本体用下面的 CigDet。

## CigDet（香烟本体）

| 项 | 内容 |
|---|---|
| 名称 | CigDet (Cigarette Detection) Dataset |
| 来源 | Mendeley Data，DOI 10.17632/6hyrr8typ7.1 |
| 规模 | 557 张（446 train / 111 test），250×250 |
| 类别 | `cigarette`（单类） |
| 标注 | YOLO bbox（`0 cx cy w h`） |
| 许可 | CC BY 4.0 |

准备：

```bash
~/.venvs/dms/bin/python tools/prepare_cigdet.py
```

输出 `data/datasets/cigdet/{train,val}/{images,labels}` + `data.yaml`。

训练三组对比：

```bash
~/.venvs/dms/bin/python tools/train_smoke.py \
  --data data/datasets/cigdet/data.yaml \
  --prefix cigdet --mode all \
  --epochs 50 --imgsz 640 --batch 16 --device 0
```

- `cigdet_baseline`：无增强，640
- `cigdet_aug`：强增强，640
- `cigdet_small`：强增强 + **960 输入**（batch 减半），针对小目标

前端训练对比面板右上角可切换 `cigdet` / `smoke` 数据集。

### CigDet 结果

| run | best mAP50 | best mAP50-95 | best P | best R |
|---|---|---|---|---|
| baseline（640，无增强） | 0.6175 | 0.2789 | 0.840 | 0.609 |
| **aug（640，强增强）** | **0.8113** | **0.3737** | **0.877** | **0.766** |
| small（960，强增强） | 0.7533 | 0.3611 | 0.796 | 0.699 |

- 强增强把 mAP50 提升 **+19.4 点**，mAP50-95 提升 **+9.5 点**，召回从 0.61 到 0.77。
- 960 版没有超过 640 增强版，训练时间约 10 倍；当前数据 250×250、烟盒相对较大，高分辨率收益有限。
- 选用 `cigdet_aug/weights/best.pt` 作为 DMS 的香烟模型。
- 全链路测试：`smoking_0196.jpg` 人脸检出，香烟框 conf 0.655，行为输出“疑似抽烟”。
- 推理端采用人脸+手部 ROI 放大（SAHI 思路），这才是当前小目标的主要收益来源；P2/NWD 留作后续。

## 数据增强

`tools/train_smoke.py` 提供两组配置：

| 参数 | baseline | augmented |
|---|---|---|
| HSV | 0 | 0.015 / 0.70 / 0.40 |
| 旋转 | 0 | 10° |
| 平移 | 0 | 0.10 |
| 缩放 | 0 | 0.50 |
| 剪切 | 0 | 2.0 |
| 透视 | 0 | 0.0005 |
| 水平翻转 | 0 | 0.5 |
| Mosaic | 0 | 1.0 |
| MixUp | 0 | 0.10 |
| Erasing | 0 | 0.40 |
| close_mosaic | - | 最后 10 epoch |

增强预览：

```bash
~/.venvs/dms/bin/python tools/augment_preview.py
```

输出 `data/aug_preview/aug_grid.png`，前端“数据增强预览”面板直接展示。

## 小目标适配

当前实现了两层：

1. **训练端**：强增强 + 640 输入；如果目标很小，可把 `--imgsz` 提到 960/1280。
2. **推理端（SAHI 思路）**：自定义烟雾/香烟模型只在“人脸 + 手部”ROI 上推理，并把 ROI 放大到至少 640 宽，再把框映射回原图。等价于对驾驶员局部做切片放大，能显著提升小目标占用的像素数。

可选进一步方案（论文里常见）：

- **P2 检测头**：在 stride-4 特征图上加检测头，专门接小目标；需要改 YOLO11 YAML 并从预训练权重部分加载。
- **NWD 损失**：归一化高斯 Wasserstein 距离，对极小目标比 IoU 更稳定。
- **注意力模块**：CBAM / ECA 加在 neck，提升小目标特征响应。

当前数据集烟雾框偏大，P2 的收益不如香烟框明显；等接入 CigDet 后再做 P2 对比更合适。

## 训练

```bash
~/.venvs/dms/bin/python tools/train_smoke.py \
  --data data/datasets/smoke/data.yaml \
  --prefix smoke --mode both --epochs 50 --imgsz 640 --batch 16 --device 0
```

输出：

- `data/runs/smoke_baseline/`（无增强）
- `data/runs/smoke_aug/`（增强）
- 每个目录下有 `results.csv`、`weights/best.pt`、`results.png`

对比图：

```bash
~/.venvs/dms/bin/python tools/plot_training.py
```

输出 `data/runs/training_compare.png`，包含 mAP、P/R、train/val loss 四条对比曲线。

## 接入 DMS

训练完成后把 `config.py` 的：

```python
"custom_model": "weights/cigdet_aug_best.pt",
"custom_conf": 0.35,
```

填上即可。`ObjectAnalyzer` 会自动做 ROI 放大推理，`cigarette` / `smoke` 类别都会映射为吸烟证据；`BehaviorEstimator` 在框与人脸扩展区域重叠时判为“疑似抽烟”，并在检测到香烟时抑制“打电话”误判。

## 评估口径

- mAP50 / mAP50-95 / precision / recall 由 Ultralytics 验证集给出。
- 对 DMS 更关注 **小目标 recall** 和 **误报/小时**；拿到真实驾驶视频后需要单独统计。
- 当前数据集的“烟雾”与 DMS 的“手持香烟”存在域差，指标只能作为参考，不能直接当作车载准确率。
