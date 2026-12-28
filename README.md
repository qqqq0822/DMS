# 车载驾驶员监测系统（DMS）

基于计算机视觉的驾驶员状态与危险行为监测系统。以 **Web 实时仪表盘**为主入口，同时保留 OpenCV 命令行模式；支持视频文件、RTSP/本地摄像头以及**浏览器摄像头**（远程访问页面时，采集浏览器所在电脑的摄像头画面进行后端检测）。

## 功能特性

### 驾驶状态与疲劳
- **人脸与眼部**：MediaPipe FaceMesh（468 点）提取关键点，计算 EAR、连续闭眼时长、PERCLOS（近 30 秒窗口）、眨眼频率。
- **脸部与头部疲劳信号**：MAR 迟滞滑窗哈欠检测（界面显示累计次数，疲劳计分使用近 60 秒次数）；自适应中立位 pitch 点头检测（累计次数）。
- **疲劳指数与基线校准**：多项信号加权融合为 0–100 疲劳指数并分级告警；启动前 3 秒自动采集个人睁眼 EAR 与头姿中立位基线，降低个体差异误报。
- **环境光自适应**：画面亮度/过曝/欠曝/对比度评估与 CLAHE + Gamma 增强；人脸 ROI 质量过低（<30）时挂起疲劳、分心和突发判定。

### 注意力与行为识别
- **行为识别面板（7 类标签）**：打电话、玩手机、喝水、抽烟、左右看、离位、无反应。
  - **打电话 / 玩手机细分**：YOLO 手机检测（`yolo11n.pt`）结合双手关键点与指尖位置；手机被手持且不在耳边判为「玩手机」，贴耳或有手耳佐证判为「打电话」，两者独立判定且互斥。
  - **抽烟检测**：内置 CigDet 增强香烟模型 + 人脸/手部 ROI 放大复检 + 口周烟支线索；结合唇缝开合度/MAR 门控抑制张嘴说话造成的误报，无香烟框但烟支线索明确时给出「疑似抽烟」标注。
  - **喝水检测**：水杯/水瓶目标与手到嘴距离、手腕姿态联合判断。
- **左右看与分心**：融合头部 yaw/pitch 与基线校正后的虹膜偏移（驾驶员自身左右视角），转头或眼球左右瞟均可触发；持续超时升级告警，并识别「频繁左右张望」、累计左右看次数；单独统计分心时长。
- **注意力热力图**：Web 面板实时绘制最近 60 秒视线高斯热区、当前注视点与近 4 秒注视轨迹，并统计前方、两侧、仪表/中控区域的注视占比。
- **异常姿态与无反应**：结合上半身肩线持续倾斜、静止时长与风险信号综合判断，正常静坐不单独触发；突发无反应报警仅在「行驶中」状态生效（支持一键切换行驶/停车）。

### 心率估算（实验性）
- 基于额头与双颊肤色过滤 ROI 的非接触 rPPG，采用 POS / CHROM 滑窗算法，带多通道共识、跨区冲突否决与信号质量（SQI）评估，质量差时显示 `--`。
- Web 驾驶状态卡片内置**实时 rPPG 脉搏波形图**（有效信号红色、中断保持琥珀色）。颜色信号始终使用未做光照增强的原始帧。

### 驾驶员档案、行程记录与身份识别
- **档案与人脸特征**：支持访客模式或指定驾驶员检测；使用 OpenCV YuNet（`face_detection_yunet_2023mar.onnx`）+ SFace（`face_recognition_sface_2021dec.onnx`）进行人脸特征提取与比对。人脸只保存特征向量、不保存照片；可通过上传照片或摄像头录入人脸，开启「自动识别驾驶员」后自动匹配档案。
- **完整行程记录**：一次连续驾驶对应一条行程记录（换人重校准会归档前一段并开启新行程，重播/中途结束也会正确收尾），合并各时段事件，避免拆成碎片记录或残留永久「未完成」。进行中的行程置顶标记「进行中」。
- **本地存储与隐私**：档案、人脸特征与行程索引保存在本地 SQLite（`data/drivers/profiles.sqlite3`），行程事件 CSV 归档在 `data/drivers/trips/` 下。Web 摄像头检测仅保存事件日志，不保存摄像头录像或截图，也不采集声音。
- **管理后台**：独立页面 `/admin` 用于驾驶员档案与历史检测记录管理。

### 本地大模型 AI 总结（可选）
- 使用本地 **Qwen2.5-3B-Instruct** 离线推理，以「驾驶安全教练」口吻输出「总体情况 / 重点时段 / 驾驶建议」三段评价和可执行的安全建议，而非罗列日志或复盘核对。
- 有告警时聚焦真实风险并禁止夸大；全程未触发主告警时只肯定平稳表现并给通用好习惯建议，不编造未发生的风险。生成结果按输入内容哈希缓存，支持本次行程与历史行程调用。
- 采用独立子进程运行（`tools/qwen_summary.py`），只接收结构化告警简报；未配置模型或环境时不影响任何视频检测功能，仅在点击总结时给出提示。

### Web 交互与模型训练页
- 三级告警横幅与配色、语音播报（支持开关与试听）、实时指标趋势图（最近 30 秒疲劳指数 / PERCLOS / 心率）、事件日志、暂停/重播、重新校准、「我没事」确认、全屏查看。
- 支持导入 MP4 / MOV / AVI / MKV / WebM 视频片段检测。
- 「模型训练」标签页支持切换香烟、烟雾、手机、水杯、水瓶五类任务，展示 baseline / 强增强训练的 mAP、Precision/Recall/F1 与各项损失曲线及数据增强预览图（读取 `data/runs/<类别>_<方案>/results.csv`）。

## 界面效果

当前 Web 监测中心（浅色界面）包含监测画面与实时检测框、驾驶状态与心率波形、7 类行为识别、注意力热力图和指标趋势：

![Web 监测中心](docs/figures/web_dashboard.png)

## 系统架构

![系统总体架构](docs/figures/system_architecture.png)

主处理链路（`runner.py` 中 CLI 与 Web 共用）：

```
输入（视频文件 / 本地摄像头 / RTSP / 浏览器推流帧）
  → 光照质量评估与图像预处理（rPPG 使用原始帧）
  → 感知层（MediaPipe FaceMesh / Hands / Pose、YuNet + SFace 身份、YOLO 手机/杯/瓶、CigDet 香烟、rPPG）
  → 逻辑判定（疲劳、分心/左右看、行为、心率、突发）
  → 三级告警仲裁（优先级、迟滞与恢复宽限、冷却、证据链）
  → 输出（Web MJPEG/状态接口、语音播报、事件 CSV、SQLite 行程档案、OpenCV HUD、本地 Qwen 总结）
```

> 推理顺序注意：在 WSL/GPU 下先加载并预热 YOLO，再初始化 MediaPipe，避免 MediaPipe EGL 与 PyTorch CUDA 上下文冲突；`runner.py` 已固定此顺序。

## 快速开始

### 1. 环境依赖

要求 Python **3.10+**，安装依赖：

```bash
pip install -r requirements.txt
```

- MediaPipe 必须保持 `mediapipe==0.10.21`（1.x 已移除本项目使用的 legacy solutions）。
- 纯 CPU 环境也可运行，但需将 `config.py` 中 `objects.device` 由 `"0"` 改为 `"cpu"`（GPU 默认使用第 0 号显卡）。

### 2. 模型权重

| 模型 | 文件 | 说明 |
|---|---|---|
| CigDet 香烟检测 | `weights/cigdet_aug_best.pt` | **已随仓库提供**（YOLO11s 强增强版，验证集 mAP50 0.811） |
| 人脸检测 YuNet | `weights/face_detection_yunet_2023mar.onnx` | **已随仓库提供**，用于人脸框与身份特征对齐 |
| 人脸识别 SFace | `weights/face_recognition_sface_2021dec.onnx` | **已随仓库提供**，用于档案人脸特征提取与比对 |
| COCO 通用目标 | `yolo11n.pt` | 首次运行由 Ultralytics **自动下载**，检测手机（67）、水杯（41）、水瓶（39） |
| 细节复检模型（可选） | 根目录 `yolo11s.pt` | 仅当该文件存在于项目根目录时才加载，不存在则自动跳过 |

香烟模型路径也可通过环境变量 `DMS_CUSTOM_MODEL` 覆盖。

### 3. 运行 Web 系统（推荐）

准备一段演示视频（例如放到 `data/` 下，视频文件已被 `.gitignore` 忽略），然后启动：

```bash
# 指定演示视频启动（默认 127.0.0.1:8000）
python web_app.py --source data/demo_scenario.mp4 --port 8000

# 不指定 --source 时使用 config.py 的默认输入源
python web_app.py
```

常用启动参数：
- `--source`：视频路径、摄像头编号（如 `0`）或 RTSP 地址
- `--port` / `--host`：监听端口与地址（局域网或远程访问可将 `--host` 设为 `0.0.0.0`）
- `--no-loop`：视频播放一次后停止，不循环

浏览器打开 **http://localhost:8000**：
- **开启摄像头**：弹窗预览并调用**当前浏览器所在电脑**的摄像头检测，适合远程页面采集笔记本摄像头（远程访问建议通过 Tailscale Serve 或 HTTPS 反向代理访问，浏览器摄像头 API 要求 `localhost` 或 HTTPS 安全上下文）。
- **导入视频**：上传本地视频文件在线检测。

Windows 下也可直接双击或在终端运行一键脚本（自动通过 WSL 启动并打开浏览器）：

```bat
start_dms.bat
start_dms.bat --check
start_dms.bat --no-browser
```
（分别为：启动并打开浏览器、仅检查服务状态、启动但不自动打开浏览器。）

### 4. 命令行离线模式（CLI）

```bash
# 处理视频并保存标注视频与事件日志
python main.py --source data/demo_scenario.mp4 --no-show --output data/output/annotated.mp4

# 本机摄像头 + OpenCV 实时窗口
python main.py --source 0 --show
```

常用参数：`--output`（默认 `data/output/annotated.mp4`）、`--no-loop`、`--width` / `--height`、`--max-frames`、`--start-parked`。CLI 输出事件 CSV 到 `data/logs/events_*.csv`，告警截图到 `data/snapshots/`。

## AI 总结配置（可选）

AI 总结默认在 WSL 下通过独立的 Python 解释器离线加载本地模型目录，换机器部署时用以下环境变量指定：

| 环境变量 | 作用 | 示例 |
|---|---|---|
| `DMS_QWEN_PYTHON` | 安装了 `torch`、`transformers`（含 `safetensors`）的 Python 解释器路径 | `~/.venvs/qwen/bin/python` |
| `DMS_QWEN_MODEL` | 本地 Qwen2.5-3B-Instruct 模型目录（含 `config.json` 与 safetensors 权重） | `/path/to/qwen-2.5-3b` |
| `DMS_QWEN_RUNTIME`（可选） | 运行时目录（用于读取本地加速包缓存 `wsl_packages` 等） | `/path/to/.runtime` |

## 训练与数据增强

训练脚本为 `tools/train_smoke.py`（基于 Ultralytics YOLO11s），支持 `baseline`（无强增强）、`aug`（HSV/旋转/透视/MixUp/Erasing 等强增强）与 `small`（高分辨率 960）配置：

```bash
# 香烟：默认读取 data/datasets/cigdet/data.yaml
python tools/train_smoke.py --prefix cigdet --mode aug --epochs 50 --imgsz 640 --batch 8 --device 0

# 烟雾：默认读取 data/datasets/smoke/data.yaml
python tools/train_smoke.py --prefix smoke --mode both --epochs 80 --imgsz 640
```

- `--prefix` 可选 `cigdet`、`smoke`、`phone`、`cup`、`bottle`；`--data` 不传时默认取 `data/datasets/<prefix>/data.yaml`；`--mode` 可选 `baseline` / `aug` / `both` / `small` / `all`。
- 训练结果写入 `data/runs/<prefix>_<mode>/`，在 Web「模型训练」页直接查看动态曲线与多指标对比，无需在文档中维护静态数字表。
- 香烟、烟雾与手机/水杯/水瓶小样本实验的数据来源、增强参数和结论详见 [`docs/TRAINING.md`](docs/TRAINING.md)。部分小样本实验（如 12 轮手机/杯瓶训练）仅用于验证训练流程，不能代表真实车内场景精度。
- 数据集准备脚本：`tools/prepare_cigdet.py`、`tools/prepare_smoke_dataset.py`、`tools/prepare_objects.py`；增强预览图生成脚本：`tools/augment_preview.py`。

## 项目结构

```
DMS/
├─ web_app.py                # FastAPI 服务（页面、MJPEG 视频流、状态、档案/行程、AI 总结、摄像头、训练接口）
├─ main.py                   # CLI 入口（OpenCV 实时窗口或离线视频导出）
├─ runner.py                 # CLI 与 Web 共用的核心处理管线 DMSRunner
├─ start_dms.bat             # Windows 一键启动脚本（通过 WSL 启动并检测就绪）
├─ config.py                 # 集中管理模型路径、ROI 与各项检测阈值
├─ perception/               # face、hands、pose、identity、objects、smoke_cue、rppg、quality
├─ logic/                    # fatigue、vitals、metrics、distraction、behavior、emergency、alert_manager、summary
├─ dms_io/                   # source、browser_camera（浏览器推流接收）、drivers（SQLite 档案与完整行程）、日志
├─ ui/hud.py                 # OpenCV HUD 叠加绘制
├─ web/                      # 监测中心 index.html、管理后台 admin.html 及 camera/voice/summary/registration JS
├─ weights/                  # CigDet 香烟权重、YuNet/SFace ONNX 模型（详见 weights/README.md）
├─ tools/                    # 数据准备、训练、评估、验收与 Qwen 离线推理脚本
├─ tests/                    # Python 单元/回放测试与 JS 测试
├─ docs/                     # 功能清单、设计文档、训练说明、摄像头验收文档及配图
└─ data/                     # 运行时生成：SQLite 库、行程事件、AI 总结缓存、训练结果、导入视频（gitignore）
```

## 测试

核心自测脚本（在仓库根目录运行，建议带 `PYTHONPATH=.`）：

```bash
PYTHONPATH=. python tests/test_logic.py          # 疲劳、分心、行为与告警仲裁逻辑
PYTHONPATH=. python tests/test_summary.py        # AI 总结简报构建与输出护栏
PYTHONPATH=. python tests/test_identity.py       # 人脸特征匹配与身份识别
PYTHONPATH=. python tests/test_browser_camera.py # 浏览器推流会话与接口
PYTHONPATH=. python tests/test_drivers.py        # 档案隔离与行程回放（使用仓库上级目录 test1.mp4）
node tests/test_voice.js                         # 语音提醒前端逻辑
node tests/test_camera_network.js                # 摄像头网络请求处理
```

## 文档

- [`docs/FEATURES.md`](docs/FEATURES.md)：功能实现清单与关键设计说明
- [`docs/WEBCAM.md`](docs/WEBCAM.md)：浏览器摄像头、远程访问与真人动作验收指南
- [`docs/TRAINING.md`](docs/TRAINING.md)：数据集来源、增强配置与训练实验记录
- [`docs/DMS_SYSTEM_DESIGN.md`](docs/DMS_SYSTEM_DESIGN.md)：详细系统设计
- [`docs/DMS_TECH_FRAMEWORK.md`](docs/DMS_TECH_FRAMEWORK.md)：项目技术框架说明

## 许可证与第三方声明

本项目使用 Ultralytics YOLO11，仓库整体采用 **AGPL-3.0**（见 [`LICENSE`](LICENSE)）。如需闭源商用，需另行获取 Ultralytics 商业许可。

- MediaPipe：Apache-2.0
- Chart.js（前端图表）：MIT（见 `web/chart.LICENSE.md`）
- CigDet：CC BY 4.0（DOI 10.17632/6hyrr8typ7.1）
- smoke-uvylj：CC BY 4.0（Roboflow 100）
- YuNet / SFace 模型（OpenCV Zoo）：Apache-2.0

详见 [`NOTICE`](NOTICE)。
