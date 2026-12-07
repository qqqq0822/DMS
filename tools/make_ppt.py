"""Generate a 12-slide technical framework deck for the DMS project."""

from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "DMS_TECH_FRAMEWORK.pptx"

TEXT = RGBColor(0x0F, 0x17, 0x2A)
MUTED = RGBColor(0x64, 0x74, 0x8B)
BLUE = RGBColor(0x25, 0x63, 0xEB)
LIGHT_BLUE = RGBColor(0xDB, 0xEA, 0xFE)
ORANGE = RGBColor(0xEA, 0x58, 0x0C)
LIGHT_ORANGE = RGBColor(0xFF, 0xED, 0xD5)
GREEN = RGBColor(0x16, 0xA3, 0x4A)
LIGHT_GREEN = RGBColor(0xDC, 0xFC, 0xE7)
PURPLE = RGBColor(0x7C, 0x3A, 0xED)
LIGHT_PURPLE = RGBColor(0xF3, 0xE8, 0xFF)
RED = RGBColor(0xDC, 0x26, 0x26)
LIGHT_RED = RGBColor(0xFE, 0xE2, 0xE2)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
BG = RGBColor(0xF8, 0xFA, 0xFC)


def add_text(slide, text, left, top, width, height, size=16, bold=False,
             color=TEXT, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP):
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = 0
    tf.margin_right = 0
    tf.margin_top = 0
    tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    p = tf.paragraphs[0]
    p.text = text
    p.alignment = align
    p.font.name = "Microsoft YaHei"
    p.font.size = Pt(size)
    p.font.bold = bold
    p.font.color.rgb = color
    return box


def add_bullets(slide, items, left, top, width, height, size=17, color=TEXT):
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = 0
    tf.margin_right = 0
    tf.margin_top = 0
    tf.margin_bottom = 0
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = f"•  {item}"
        p.font.name = "Microsoft YaHei"
        p.font.size = Pt(size)
        p.font.color.rgb = color
        p.space_after = Pt(8)
        p.line_spacing = 1.15
    return box


def add_title(slide, title, subtitle=""):
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(13.333), Inches(0.1))
    bar.fill.solid()
    bar.fill.fore_color.rgb = BLUE
    bar.line.fill.background()
    add_text(slide, title, 0.55, 0.38, 12.2, 0.6, 26, bold=True)
    if subtitle:
        add_text(slide, subtitle, 0.57, 1.0, 12.2, 0.4, 13, color=MUTED)


def add_footer(slide, idx):
    add_text(slide, "车载 DMS 系统 · 技术框架", 0.55, 7.12, 6, 0.3, 10, color=MUTED)
    add_text(slide, str(idx), 12.4, 7.12, 0.5, 0.3, 10, color=MUTED, align=PP_ALIGN.RIGHT)


def add_image(slide, rel_path, left, top, width=None, height=None):
    path = ROOT / rel_path
    if not path.exists():
        print("missing image:", path)
        return None
    kwargs = {}
    if width:
        kwargs["width"] = Inches(width)
    if height:
        kwargs["height"] = Inches(height)
    return slide.shapes.add_picture(str(path), Inches(left), Inches(top), **kwargs)


def content_slide(prs, title, subtitle="", notes=""):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = BG
    add_title(slide, title, subtitle)
    add_footer(slide, len(prs.slides))
    if notes:
        slide.notes_slide.notes_text_frame.text = notes
    return slide


def card(slide, left, top, width, height, title, body, face, edge):
    shape = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE,
        Inches(left), Inches(top), Inches(width), Inches(height),
    )
    shape.fill.solid()
    shape.fill.fore_color.rgb = face
    shape.line.color.rgb = edge
    shape.line.width = Pt(1.2)
    add_text(slide, title, left + 0.18, top + 0.15, width - 0.36, 0.4,
             15, bold=True, color=edge)
    add_text(slide, body, left + 0.18, top + 0.65, width - 0.36, height - 0.8,
             12, color=TEXT)


def cover(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = WHITE
    left = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(0.28), Inches(7.5))
    left.fill.solid()
    left.fill.fore_color.rgb = BLUE
    left.line.fill.background()
    accent = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(1.0), Inches(4.15), Inches(4.8), Inches(0.06)
    )
    accent.fill.solid()
    accent.fill.fore_color.rgb = ORANGE
    accent.line.fill.background()

    add_text(slide, "车载 DMS 系统", 1.0, 2.15, 10.5, 1.1, 44, bold=True)
    add_text(slide, "驾驶员状态监测与行为识别 · 技术框架", 1.0, 3.35, 10.5, 0.6, 22, color=MUTED)
    add_text(slide, "2026.12 · 项目汇报", 1.0, 4.4, 6.0, 0.4, 14, color=MUTED)
    add_text(slide, "监测  →  理解  →  融合  →  告警", 1.0, 5.6, 10.5, 0.5, 18, color=BLUE)
    slide.notes_slide.notes_text_frame.text = (
        "本次汇报介绍项目的总体思路、系统结构、关键技术和验证结果。"
    )


def slide_goals(prs):
    s = content_slide(
        prs,
        "项目目标",
        "本机可运行的 DMS 原型，验证 10 项核心能力",
        "目标是打通从摄像头输入到告警输出的完整链路，而不是做量产件。",
    )
    add_bullets(s, [
        "人脸检测、关键点、头姿",
        "眼部状态：闭眼、PERCLOS、眨眼",
        "脸部状态：哈欠、点头",
        "疲劳指数：多信号融合 0–100",
        "分心检测：转头、视线",
    ], 0.65, 1.65, 5.8, 4.6, size=17)
    add_bullets(s, [
        "接打电话",
        "抽烟 / 喝水",
        "心率检测（rPPG，实验性）",
        "突发无反应报警",
        "HUD、事件日志、Web 仪表盘",
    ], 6.8, 1.65, 5.9, 4.6, size=17)
    add_text(s, "边界：非量产、非车规；不做安全带、夜视、医疗诊断。",
             0.65, 6.35, 12.0, 0.4, 12, color=MUTED)


def slide_idea(prs):
    s = content_slide(
        prs,
        "总体思路",
        "从“看见”到“理解”，再到“告警”",
        "核心不是单个模型，而是把多源信号组织成可解释的状态。",
    )
    labels = [
        ("监测", "多源感知", BLUE, LIGHT_BLUE),
        ("理解", "状态判定", ORANGE, LIGHT_ORANGE),
        ("融合", "告警仲裁", PURPLE, LIGHT_PURPLE),
        ("告警", "HUD 与记录", GREEN, LIGHT_GREEN),
    ]
    x = 0.85
    for i, (title, sub, edge, face) in enumerate(labels):
        shape = s.shapes.add_shape(
            MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(2.45),
            Inches(2.6), Inches(1.15),
        )
        shape.fill.solid()
        shape.fill.fore_color.rgb = face
        shape.line.color.rgb = edge
        shape.line.width = Pt(1.3)
        tf = shape.text_frame
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = tf.paragraphs[0]
        p.text = title
        p.alignment = PP_ALIGN.CENTER
        p.font.name = "Microsoft YaHei"
        p.font.size = Pt(24)
        p.font.bold = True
        p.font.color.rgb = edge
        add_text(s, sub, x, 3.8, 2.6, 0.4, 14, color=MUTED, align=PP_ALIGN.CENTER)
        if i < 3:
            arrow = s.shapes.add_shape(
                MSO_SHAPE.RIGHT_ARROW, Inches(x + 2.7), Inches(2.85),
                Inches(0.3), Inches(0.35),
            )
            arrow.fill.solid()
            arrow.fill.fore_color.rgb = RGBColor(0x94, 0xA3, 0xB8)
            arrow.line.fill.background()
        x += 3.05

    add_text(s, "多信号：视觉 + 行为 + 生理（rPPG）", 0.85, 4.75, 6.0, 0.4, 15, color=TEXT)
    add_text(s, "判定：规则 + 状态机 + 质量门控", 0.85, 5.2, 6.0, 0.4, 15, color=TEXT)
    add_text(s, "输出：HUD、事件日志、截图、Web 仪表盘", 0.85, 5.65, 8.0, 0.4, 15, color=TEXT)


def slide_arch(prs):
    s = content_slide(
        prs,
        "系统总体架构",
        "分层解耦：预处理 → 感知 → 判定 → 告警 → 输出",
        "总体架构图。下方是训练侧，上方是推理侧，ROI 香烟分支单独标出。",
    )
    add_image(s, "docs/figures/system_architecture.png", 1.67, 1.12, width=10.0)
    add_text(s, "双模型：全帧 YOLO11n + ROI YOLO11s；环境光与质量门控贯穿全链路。",
             0.6, 6.82, 12.1, 0.3, 11, color=MUTED)


def slide_perception(prs):
    s = content_slide(
        prs,
        "感知层：人脸、手部与环境",
        "用轻量模型拿到稳定的结构化指标",
        "感知层只输出指标，不做最终判断；所有判断交给状态机。",
    )
    add_bullets(s, [
        "FaceMesh 468/478 点：EAR、MAR、头姿、视线",
        "Hands 21 点：手到耳、手到嘴",
        "启动 3 秒校准：个人睁眼 EAR 与头姿基线",
        "环境光评分：亮度、过曝、欠曝、对比度",
        "原始帧优先，检测失败才用增强帧回退",
    ], 0.7, 1.75, 11.8, 4.6, size=19)
    add_text(s, "原则：单帧只出指标，不直接报警。", 0.7, 6.25, 10.0, 0.4, 15, bold=True, color=BLUE)


def slide_states(prs):
    s = content_slide(
        prs,
        "状态判定：多信号状态机",
        "每个状态都有进入/退出阈值与最短持续时间",
        "四类状态并行判定，最后交给告警仲裁。",
    )
    items = [
        ("疲劳", "PERCLOS / 闭眼 / 哈欠 / 点头\n→ 0–100 疲劳指数", ORANGE, LIGHT_ORANGE),
        ("分心", "头姿 yaw / pitch + 视线\n+ 持续时长", PURPLE, LIGHT_PURPLE),
        ("行为", "打电话 / 抽烟 / 喝水\n基于手部、脸部和检测框", GREEN, LIGHT_GREEN),
        ("突发", "静止 + 多风险信号\n+ 行驶状态门控 → 三级", RED, LIGHT_RED),
    ]
    x = 0.55
    for title, body, edge, face in items:
        card(s, x, 2.0, 2.95, 2.4, title, body, face, edge)
        x += 3.15
    add_text(s, "心率 rPPG：15 秒窗口，POS + FFT + 信号质量门控，实验性展示。",
             0.6, 5.55, 12.0, 0.4, 14, color=MUTED)
    add_text(s, "所有判定共享同一套时间窗与迟滞机制，避免单帧误报。",
             0.6, 6.05, 12.0, 0.4, 14, color=MUTED)


def slide_yolo(prs):
    s = content_slide(
        prs,
        "目标检测：双模型 + ROI",
        "网络结构沿用 YOLO11，改进在数据、推理和融合层",
        "左边是标准 YOLO11 结构，右边是我们的训练侧和推理侧改进。",
    )
    add_image(s, "docs/figures/yolo_pipeline.png", 0.45, 1.35, width=8.0)
    add_bullets(s, [
        "全帧：YOLO11n → 手机 / 杯 / 瓶",
        "ROI：人脸+手部裁剪放大 → YOLO11s 香烟",
        "框映射回原图 → 行为融合",
        "训练：强增强 + baseline/增强/960 对比",
    ], 8.75, 1.55, 4.2, 4.6, size=14)
    add_text(s, "ROI 放大（SAHI 思路）是当前小目标的主要收益来源。",
             0.6, 6.45, 12.0, 0.4, 12, color=MUTED)


def slide_results(prs):
    s = content_slide(
        prs,
        "训练结果：增强有效，ROI 是关键",
        "CigDet 香烟检测，YOLO11s",
        "增强把 mAP50 从 0.618 提升到 0.811；960 输入没有超过 640 增强。",
    )
    add_image(s, "data/runs/training_compare_cigdet.png", 0.45, 1.35, width=7.6)
    add_bullets(s, [
        "mAP50：0.618 → 0.811（+19.4）",
        "mAP50-95：0.279 → 0.374",
        "960 输入：0.753，未超过 640 增强",
        "smoke：0.873 → 0.936（+6.3）",
        "结论：增强提升召回；ROI 放大小目标",
    ], 8.4, 1.55, 4.5, 4.8, size=14)
    add_text(s, "数据：CigDet 557 张；smoke-uvylj 746 张；均 CC BY 4.0。",
             0.6, 6.55, 12.0, 0.4, 11, color=MUTED)


def slide_alert(prs):
    s = content_slide(
        prs,
        "告警与交互：分级、仲裁、可解释",
        "不是所有事件都同等重要",
        "三级告警，按优先级仲裁；每条告警都带证据。",
    )
    add_bullets(s, [
        "三级：L1 注意（黄）/ L2 警告（橙）/ L3 严重（红）",
        "优先级仲裁 + 迟滞 + 冷却 + 质量门控",
        "证据链：EAR、PERCLOS、闭眼时长、哈欠、香烟框",
        "交互：行驶/停车、校准、我没事、暂停",
        "输出：HUD、事件 CSV、截图、Web 仪表盘",
    ], 0.7, 1.7, 11.8, 4.6, size=18)
    add_text(s, "示例：L2 疲劳警告 — 闭眼 1.6s，PERCLOS 35%，指数 55。",
             0.7, 6.15, 11.5, 0.4, 14, bold=True, color=ORANGE)


def slide_web(prs):
    s = content_slide(
        prs,
        "Web 仪表盘：一屏看清状态",
        "实时画面、指标、事件和训练曲线",
        "前端是 FastAPI + MJPEG + Chart.js，浏览器直接访问。",
    )
    add_image(s, "data/web_screenshot.png", 0.45, 1.3, height=5.35)
    add_bullets(s, [
        "实时 MJPEG 画面 + 告警横幅",
        "疲劳 / PERCLOS / EAR / 心率 / 行为标签",
        "事件日志 + 实时曲线",
        "训练对比 + 数据增强预览",
        "FastAPI + Chart.js，浏览器直接访问",
    ], 6.2, 1.55, 6.6, 4.8, size=14)
    add_text(s, "http://localhost:8000", 6.2, 6.45, 6.0, 0.4, 14, bold=True, color=BLUE)


def slide_validation(prs):
    s = content_slide(
        prs,
        "验证：从检测到行为",
        "不只验证模型，也验证整条链路",
        "全链路上香烟框 0.655，行为输出疑似抽烟；逻辑测试全部通过。",
    )
    add_image(s, "data/hud_cigdet2.png", 0.5, 1.45, width=5.5)
    add_bullets(s, [
        "全链路：香烟框 0.655 → “疑似抽烟”",
        "检测到香烟时抑制电话误判",
        "逻辑测试 6 项全部通过",
        "疲劳事件 L2 / L3 可复现",
        "局限：CigDet 非车内域，需真实数据微调",
    ], 6.4, 1.55, 6.3, 4.8, size=14)


def slide_future(prs):
    s = content_slide(
        prs,
        "创新点与后续工作",
        "做对了什么，下一步做什么",
        "创新点集中在 ROI 小目标、双模型融合和可解释告警。",
    )
    cols = [
        ("创新点", BLUE, [
            "ROI / SAHI 小目标推理",
            "全帧 + ROI 双模型融合",
            "可解释证据链",
            "Web 实时可视化",
        ]),
        ("当前局限", ORANGE, [
            "车内域数据不足",
            "喝水判定为近似",
            "rPPG 易受运动影响",
            "未实现 P2 / NWD",
        ]),
        ("后续工作", GREEN, [
            "真实驾驶数据微调",
            "P2 头 / NWD 损失",
            "AI 总结与数据推送",
            "RKNN 嵌入式移植",
        ]),
    ]
    x = 0.6
    for title, color, items in cols:
        add_text(s, title, x, 1.7, 3.8, 0.5, 20, bold=True, color=color)
        add_bullets(s, items, x, 2.35, 3.8, 3.6, size=14)
        x += 4.1
    add_text(s, "谢谢 / Q&A", 0.6, 6.45, 12.0, 0.5, 24, bold=True, color=TEXT, align=PP_ALIGN.CENTER)


def main() -> int:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    cover(prs)
    slide_goals(prs)
    slide_idea(prs)
    slide_arch(prs)
    slide_perception(prs)
    slide_states(prs)
    slide_yolo(prs)
    slide_results(prs)
    slide_alert(prs)
    slide_web(prs)
    slide_validation(prs)
    slide_future(prs)

    prs.save(OUT)
    print("wrote", OUT, f"{OUT.stat().st_size / 1024:.0f} KB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
