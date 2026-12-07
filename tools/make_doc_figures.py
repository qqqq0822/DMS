"""Generate system architecture and YOLO improvement figures for the Word doc."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

FONTS = [
    "/mnt/c/Windows/Fonts/msyh.ttc",
    "/mnt/c/Windows/Fonts/simhei.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]


def setup_font() -> None:
    for path in FONTS:
        if Path(path).exists():
            try:
                font_manager.fontManager.addfont(path)
                name = font_manager.FontProperties(fname=path).get_name()
                plt.rcParams["font.family"] = name
                break
            except Exception:
                continue
    plt.rcParams["axes.unicode_minus"] = False


def box(ax, x, y, w, h, title, body="", face="#DBEAFE", edge="#2563EB", ts=13, bs=9):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.06,rounding_size=0.16",
        linewidth=1.8, edgecolor=edge, facecolor=face,
    )
    ax.add_patch(patch)
    if body:
        ax.text(x + w / 2, y + h * 0.68, title, ha="center", va="center",
                fontsize=ts, fontweight="bold", color="#0F172A")
        ax.text(x + w / 2, y + h * 0.30, body, ha="center", va="center",
                fontsize=bs, color="#334155", linespacing=1.35)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=ts, fontweight="bold", color="#0F172A")


def arrow(ax, x1, y1, x2, y2, dashed=False, color="#334155", rad=0.0):
    ax.annotate(
        "",
        xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(
            arrowstyle="-|>", lw=2.0, color=color,
            linestyle="--" if dashed else "-",
            mutation_scale=16,
            connectionstyle=f"arc3,rad={rad}",
        ),
    )


def system_figure() -> Path:
    fig, ax = plt.subplots(figsize=(18, 10))
    ax.set_xlim(0, 18)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.text(9, 9.5, "DMS 系统总体架构", ha="center", va="center",
            fontsize=22, fontweight="bold", color="#0F172A")

    main = [
        (0.4, 6.0, 2.4, 1.7, "输入", "摄像头 / 视频 / RTSP", "#DBEAFE", "#2563EB"),
        (3.2, 6.0, 2.4, 1.7, "预处理", "环境光评估\n质量分 Q / 增强回退", "#DCFCE7", "#16A34A"),
        (6.2, 6.0, 2.8, 1.7, "感知", "FaceMesh / Hands\nYOLO11n + YOLO11s", "#FFEDD5", "#EA580C"),
        (9.4, 6.0, 2.8, 1.7, "判定", "疲劳 / 分心 / 行为\n心率 / 无反应", "#F3E8FF", "#7C3AED"),
        (12.6, 6.0, 2.4, 1.7, "告警融合", "优先级 / 迟滞\n冷却 / 质量门控", "#FEE2E2", "#DC2626"),
        (15.4, 6.0, 2.2, 1.7, "输出", "HUD / Web\nCSV / 截图", "#E0F2FE", "#0284C7"),
    ]
    for item in main:
        box(ax, *item)
    for i in range(len(main) - 1):
        x1 = main[i][0] + main[i][2]
        x2 = main[i + 1][0]
        arrow(ax, x1 + 0.05, 6.85, x2 - 0.05, 6.85)

    # ROI cigarette branch
    box(ax, 6.2, 3.7, 2.8, 1.3, "ROI 香烟分支",
        "人脸+手部裁剪放大\nYOLO11s (best.pt)", "#FEF3C7", "#D97706", ts=12, bs=8)
    arrow(ax, 7.6, 5.0, 7.6, 5.95, dashed=True, color="#D97706")

    # Training pipeline
    train = [
        (0.4, 1.3, 2.5, 1.4, "训练数据", "CigDet / smoke", "#FEF3C7", "#D97706"),
        (3.3, 1.3, 2.7, 1.4, "预处理 + 增强", "多边形→bbox\nMosaic / MixUp / HSV", "#FEF3C7", "#D97706"),
        (6.4, 1.3, 2.6, 1.4, "训练", "YOLO11s @640\nbaseline / 增强 / 960", "#FEF3C7", "#D97706"),
        (9.4, 1.3, 2.6, 1.4, "权重", "best.pt\ncigdet_aug", "#FEF3C7", "#D97706"),
    ]
    for item in train:
        box(ax, *item)
    for i in range(len(train) - 1):
        x1 = train[i][0] + train[i][2]
        x2 = train[i + 1][0]
        arrow(ax, x1 + 0.05, 2.0, x2 - 0.05, 2.0)

    arrow(ax, 11.9, 2.05, 9.0, 4.05, dashed=True, color="#D97706", rad=-0.2)
    ax.text(0.4, 3.1, "训练侧", fontsize=14, fontweight="bold", color="#D97706")
    ax.text(0.4, 5.3, "推理侧", fontsize=14, fontweight="bold", color="#EA580C")

    ax.text(16.4, 1.0, "YOLO/CUDA 预热先于 MediaPipe", ha="right",
            fontsize=9, color="#94A3B8")
    fig.savefig(OUT / "system_architecture.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return OUT / "system_architecture.png"


def yolo_figure() -> Path:
    fig, ax = plt.subplots(figsize=(16, 9))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9)
    ax.axis("off")
    ax.text(8, 8.55, "YOLO11 结构与本系统改进", ha="center", va="center",
            fontsize=20, fontweight="bold", color="#0F172A")

    # Left: standard YOLO11
    ax.text(3.9, 7.95, "标准 YOLO11", ha="center", fontsize=15,
            fontweight="bold", color="#2563EB")
    left = [
        (1.2, 7.0, 5.4, 0.8, "Input 640×640", "", "#DBEAFE", "#2563EB"),
        (1.2, 5.9, 5.4, 0.9, "Backbone", "Conv / C3k2 / SPPF / C2PSA", "#DBEAFE", "#2563EB"),
        (1.2, 4.8, 5.4, 0.8, "P3 / P4 / P5 多尺度特征", "", "#DBEAFE", "#2563EB"),
        (1.2, 3.7, 5.4, 0.8, "Neck: PAN-FPN", "", "#DBEAFE", "#2563EB"),
        (1.2, 2.6, 5.4, 0.8, "Head: Cls + Reg (DFL)", "", "#DBEAFE", "#2563EB"),
        (1.2, 1.5, 5.4, 0.8, "NMS → 检测结果", "", "#DBEAFE", "#2563EB"),
    ]
    for item in left:
        box(ax, *item, ts=12, bs=9)
    for i in range(len(left) - 1):
        y1 = left[i][1]
        y2 = left[i + 1][1] + left[i + 1][3]
        arrow(ax, 3.9, y1 - 0.05, 3.9, y2 + 0.05)

    # Right: our improvements
    ax.text(12.2, 7.95, "本系统改进", ha="center", fontsize=15,
            fontweight="bold", color="#D97706")
    ax.text(8.75, 7.2, "训练侧", fontsize=12, fontweight="bold", color="#D97706")
    train = [
        (8.7, 6.1, 1.65, 0.9, "CigDet/smoke", "", "#FEF3C7", "#D97706"),
        (10.5, 6.1, 1.65, 0.9, "强增强", "", "#FEF3C7", "#D97706"),
        (12.3, 6.1, 1.65, 0.9, "YOLO11s", "", "#FEF3C7", "#D97706"),
        (14.1, 6.1, 1.65, 0.9, "best.pt", "", "#FEF3C7", "#D97706"),
    ]
    for item in train:
        box(ax, *item, ts=10)
    for i in range(len(train) - 1):
        arrow(ax, train[i][0] + train[i][2] + 0.03, 6.55,
              train[i + 1][0] - 0.03, 6.55, color="#D97706")

    ax.text(8.75, 4.85, "推理侧", fontsize=12, fontweight="bold", color="#7C3AED")
    infer = [
        (8.7, 3.6, 1.65, 0.9, "视频帧", "", "#F3E8FF", "#7C3AED"),
        (10.5, 3.6, 1.65, 0.9, "ROI 放大", "", "#F3E8FF", "#7C3AED"),
        (12.3, 3.6, 1.65, 0.9, "YOLO11s", "", "#F3E8FF", "#7C3AED"),
        (14.1, 3.6, 1.65, 0.9, "框映射+融合", "", "#F3E8FF", "#7C3AED"),
    ]
    for item in infer:
        box(ax, *item, ts=10)
    for i in range(len(infer) - 1):
        arrow(ax, infer[i][0] + infer[i][2] + 0.03, 4.05,
              infer[i + 1][0] - 0.03, 4.05, color="#7C3AED")

    arrow(ax, 14.9, 6.05, 12.7, 4.55, dashed=True, color="#D97706", rad=-0.2)
    ax.text(9.0, 2.8, "ROI 放大 = SAHI 思路；框映射回原图后做行为融合",
            fontsize=10, color="#64748B")
    ax.text(9.0, 5.5, "强增强：Mosaic / MixUp / HSV / 旋转 / 缩放 / 透视 / 翻转",
            fontsize=9, color="#64748B")

    fig.savefig(OUT / "yolo_pipeline.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return OUT / "yolo_pipeline.png"


def main() -> int:
    setup_font()
    p1 = system_figure()
    p2 = yolo_figure()
    print("wrote", p1)
    print("wrote", p2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
