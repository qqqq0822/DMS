# 车载 DMS Demo

本机可运行的驾驶员监控系统（DMS）：人脸与眼部状态、哈欠/点头、疲劳指数、分心、接打电话、抽烟/喝水、心率检测、突发无反应报警，配套实时 HUD 和 Web 仪表盘。

## 功能

单人摄像头演示请看[真人动作验收与本地回放](docs/WEBCAM.md)。CLI 和 Web 共用 DMSRunner，支持上半身姿态、持续侧倾提示、贴耳通话和其他手机入镜场景的区分。

- 人脸检测、关键点、头姿
- 眼部状态：EAR、连续闭眼、PERCLOS、眨眼
- 脸部状态：哈欠、点头
- 疲劳指数：多信号融合 0–100
- 分心检测：转头、视线
- 接打电话
- 抽烟 / 喝水
- 心率检测（rPPG，实验性）
- 突发无反应报警
- HUD、事件日志、Web 仪表盘

## 系统架构

![系统总体架构](docs/figures/system_architecture.png)

- **感知**：MediaPipe FaceMesh / Hands + YOLO 双模型
- **判定**：疲劳、分心、行为、心率、突发
- **告警**：三级、优先级仲裁、证据链
- **输出**：HUD、CSV 日志、截图、Web

## 快速开始

要求：Python 3.10+，MediaPipe 必须使用 `0.10.21`（1.x 已移除本项目使用的 legacy solutions）。

```bash
git clone https://github.com/qqqq0822/DMS.git
cd DMS
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

模型：

- `weights/cigdet_aug_best.pt`：已包含的香烟检测模型（YOLO11s，mAP50 0.811）
- `yolo11n.pt`：首次运行时由 Ultralytics 自动下载

数据：

- `data/` 不纳入仓库。把演示视频放到 `data/demo.mp4`，或使用摄像头 `--source 0`。
- 数据集与训练方法见 `docs/TRAINING.md`。

运行 CLI：

```bash
python main.py --source data/demo.mp4 --no-show
```

输出：

- 标注视频：`data/output/annotated.mp4`
- 事件日志：`data/logs/events_*.csv`
- 告警截图：`data/snapshots/`

运行 Web 仪表盘：

```bash
python web_app.py --source data/demo.mp4
```

浏览器打开 **http://localhost:8000**。

> WSL/GPU 注意：项目在 WSL 下踩过 MediaPipe EGL 与 PyTorch CUDA 的冲突，`runner.py` 已固定为“先加载 YOLO 并预热，再初始化 MediaPipe”，不要随意调换顺序。

## 训练

数据准备：

```bash
# CigDet：先从 Mendeley 下载 zip，解压到 data/datasets/cigdet/CigDet_dataset
python tools/prepare_cigdet.py

# smoke-uvylj：先 clone HF 数据集到 /tmp/smoke_clone
python tools/prepare_smoke_dataset.py
```

训练（强增强）：

```bash
python tools/train_smoke.py \
  --data data/datasets/cigdet/data.yaml \
  --prefix cigdet --mode aug \
  --epochs 50 --imgsz 640 --batch 8 --device 0
```

对比结果：

| 模型 | mAP50 | mAP50-95 |
|---|---|---|
| CigDet baseline 640 | 0.618 | 0.279 |
| **CigDet 增强 640** | **0.811** | **0.374** |
| CigDet 960 | 0.753 | 0.361 |
| smoke baseline 640 | 0.873 | 0.562 |
| smoke 增强 640 | 0.936 | 0.558 |

详细说明见 `docs/TRAINING.md`。

## 项目结构

```
DMS/
├─ main.py                 # CLI 入口
├─ runner.py               # CLI/Web 共用管线
├─ web_app.py              # FastAPI 服务
├─ config.py               # 阈值与模型路径
├─ perception/             # 人脸、手部、环境光、YOLO、rPPG
├─ logic/                  # 疲劳、分心、行为、突发、告警
├─ dms_io/                 # 输入源、录制、日志
├─ ui/hud.py               # OpenCV HUD
├─ web/                    # 前端页面
├─ weights/                # 香烟检测权重
├─ tools/                  # 数据、训练、测试脚本
├─ tests/test_logic.py     # 逻辑自测
├─ docs/                   # 说明、训练、设计文档
└─ data/                   # 运行时数据（gitignore）
```

## 效果

![Web 仪表盘](docs/figures/web_dashboard.png)

全链路测试：香烟框置信度 0.655，行为输出“疑似抽烟”；逻辑测试 6 项全部通过。

## 文档

- `docs/DMS_TECH_FRAMEWORK.md`：2 页项目说明
- `docs/DMS_SYSTEM_DESIGN.md`：详细设计
- `docs/TRAINING.md`：数据与训练

## 许可证与第三方声明

本项目使用 Ultralytics YOLO11，仓库整体采用 **AGPL-3.0**（见 `LICENSE`）。如需闭源商用，需要 Ultralytics 商业许可。

- MediaPipe：Apache-2.0
- CigDet：CC BY 4.0（DOI 10.17632/6hyrr8typ7.1）
- smoke-uvylj：CC BY 4.0（Roboflow 100）

详见 `NOTICE`。
