"""OpenCV + PIL HUD.

OpenCV draws geometry; PIL draws text so Chinese labels render correctly
(the Microsoft YaHei font is available through /mnt/c/Windows/Fonts).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from logic.alert_manager import AlertState
from logic.behavior import BehaviorState
from logic.distraction import DistractionState
from logic.emergency import EmergencyState
from logic.fatigue import FatigueState
from logic.vitals import VitalsState
from perception.face import (
    LEFT_EYE,
    MOUTH_BOTTOM,
    MOUTH_TOP,
    RIGHT_EYE,
    FaceResult,
)
from perception.hands import HandResult
from perception.objects import ObjectResult
from perception.quality import QualityResult

WHITE = (245, 245, 245)
GRAY = (170, 170, 170)
GREEN = (0, 200, 0)
YELLOW = (0, 215, 255)
ORANGE = (0, 140, 255)
RED = (0, 0, 255)
BLUE = (255, 160, 0)
CYAN = (255, 220, 0)
DARK = (15, 15, 15)

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


@dataclass
class HudContext:
    face: FaceResult
    hand: HandResult
    objects: ObjectResult
    quality: QualityResult
    fatigue: FatigueState
    distraction: DistractionState
    behavior: BehaviorState
    vitals: VitalsState
    emergency: EmergencyState
    alerts: AlertState
    fps: float
    driving: bool
    calibrating: bool = False


class HUD:
    def __init__(self) -> None:
        self.font_path = self._find_font()
        self.fonts: dict = {}

    @staticmethod
    def _find_font() -> str:
        candidates = [
            "/mnt/c/Windows/Fonts/msyh.ttc",
            "/mnt/c/Windows/Fonts/simhei.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
        for path in candidates:
            if Path(path).exists():
                return path
        return ""

    def _font(self, size: int):
        if size not in self.fonts:
            try:
                self.fonts[size] = ImageFont.truetype(self.font_path, size)
            except Exception:
                self.fonts[size] = ImageFont.load_default()
        return self.fonts[size]

    @staticmethod
    def _level_color(level: int):
        if level >= 3:
            return RED
        if level == 2:
            return ORANGE
        if level == 1:
            return YELLOW
        return GREEN

    @staticmethod
    def _bar(
        frame: np.ndarray,
        x: int,
        y: int,
        w: int,
        h: int,
        value: float,
        max_value: float,
        color,
    ) -> None:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (65, 65, 65), -1)
        ratio = max(0.0, min(1.0, value / max(max_value, 1e-6)))
        cv2.rectangle(frame, (x, y), (x + int(w * ratio), y + h), color, -1)

    def draw(self, frame: np.ndarray, ctx: HudContext) -> np.ndarray:
        h, w = frame.shape[:2]
        texts: List[Tuple[int, int, str, tuple, int]] = []

        # --- face geometry ---
        if ctx.face.detected and ctx.face.landmarks is not None:
            lm = ctx.face.landmarks
            color = self._level_color(ctx.alerts.top.level) if ctx.alerts.top else GREEN
            if ctx.face.bbox:
                x1, y1, x2, y2 = ctx.face.bbox
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                texts.append(
                    (
                        x1,
                        min(h - 16, y2 + 4),
                        f"yaw {ctx.face.yaw:.0f}  pitch {ctx.face.pitch:.0f}",
                        GRAY,
                        12,
                    )
                )

            for idx in RIGHT_EYE + LEFT_EYE:
                p = lm[idx]
                cv2.circle(frame, (int(p[0]), int(p[1])), 1, (0, 255, 0), -1)
            if lm.shape[0] >= 478:
                for idx in range(468, 478):
                    p = lm[idx]
                    cv2.circle(frame, (int(p[0]), int(p[1])), 1, CYAN, -1)
            for idx in (MOUTH_TOP, MOUTH_BOTTOM, 61, 291):
                p = lm[idx]
                cv2.circle(frame, (int(p[0]), int(p[1])), 1, ORANGE, -1)

        # --- hand geometry ---
        if ctx.hand.detected and ctx.hand.landmarks is not None:
            lm = ctx.hand.landmarks
            for a, b in HAND_CONNECTIONS:
                p1, p2 = lm[a], lm[b]
                cv2.line(
                    frame,
                    (int(p1[0]), int(p1[1])),
                    (int(p2[0]), int(p2[1])),
                    (0, 180, 180),
                    1,
                )
            for p in lm:
                cv2.circle(frame, (int(p[0]), int(p[1])), 2, CYAN, -1)

        # --- object boxes ---
        for obj in ctx.objects.objects:
            x1, y1, x2, y2 = [int(v) for v in obj.box]
            cv2.rectangle(frame, (x1, y1), (x2, y2), BLUE, 2)
            texts.append(
                (x1, max(0, y1 - 16), f"{obj.name} {obj.conf:.2f}", BLUE, 11)
            )

        # --- top bar ---
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 34), DARK, -1)
        cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)
        drive_text = "行驶中" if ctx.driving else "停车"
        texts.append(
            (
                10,
                7,
                f"DMS DEMO   FPS {ctx.fps:4.1f}   {drive_text}   光照 {ctx.quality.score:.0f}",
                WHITE,
                14,
            )
        )
        if ctx.vitals.valid:
            hr_text = f"心率 {ctx.vitals.hr:.0f} bpm  SQI {ctx.vitals.sqi:.2f}"
        else:
            hr_text = "心率 --"
        texts.append((w - 205, 7, hr_text, WHITE, 13))

        # --- alert banner ---
        top = ctx.alerts.top
        if top is not None:
            color = self._level_color(top.level)
            cv2.rectangle(frame, (20, 44), (w - 20, 86), color, -1)
            texts.append((30, 50, f"L{top.level}  {top.message}", (10, 10, 10), 20))
        else:
            cv2.rectangle(frame, (20, 44), (w - 20, 86), (0, 110, 0), -1)
            texts.append((30, 54, "正常", WHITE, 18))

        # --- calibration banner ---
        if ctx.calibrating:
            cv2.rectangle(frame, (20, 100), (w - 20, 128), (0, 120, 160), -1)
            texts.append((30, 104, "校准中：请正视前方 3 秒", WHITE, 15))

        # --- bottom-left metrics panel ---
        px, py, pw, ph = 10, 298, 320, 174
        overlay = frame.copy()
        cv2.rectangle(overlay, (px, py), (px + pw, py + ph), DARK, -1)
        cv2.addWeighted(overlay, 0.62, frame, 0.38, 0, frame)

        texts.append((px + 10, py + 6, "疲劳指数", WHITE, 13))
        texts.append((px + 250, py + 6, f"{ctx.fatigue.score:.0f}", WHITE, 13))
        self._bar(
            frame,
            px + 10,
            py + 26,
            300,
            8,
            ctx.fatigue.score,
            100.0,
            self._level_color(ctx.fatigue.level),
        )

        texts.append((px + 10, py + 40, "PERCLOS", WHITE, 13))
        texts.append((px + 250, py + 40, f"{ctx.fatigue.perclos:.0%}", WHITE, 13))
        self._bar(frame, px + 10, py + 60, 300, 8, ctx.fatigue.perclos, 1.0, YELLOW)

        texts.append(
            (
                px + 10,
                py + 76,
                f"EAR {ctx.face.ear:.2f}   MAR {ctx.face.mar:.2f}   眨眼 {ctx.fatigue.blink_count}",
                WHITE,
                12,
            )
        )
        texts.append(
            (
                px + 10,
                py + 96,
                f"哈欠 {ctx.fatigue.yawn_count}   点头 {ctx.fatigue.nod_count}   闭眼 {ctx.fatigue.closed_duration:.1f}s",
                WHITE,
                12,
            )
        )
        vitals_text = (
            f"心率 {ctx.vitals.hr:.0f} bpm（实验性）"
            if ctx.vitals.valid
            else "心率 --（实验性）"
        )
        texts.append((px + 10, py + 116, vitals_text, WHITE, 12))
        behavior_text = ctx.behavior.message or "行为正常"
        texts.append((px + 10, py + 136, f"行为：{behavior_text}", WHITE, 12))
        texts.append(
            (
                px + 10,
                py + 154,
                f"视线 {ctx.face.gaze_zone}   分心 {ctx.distraction.duration:.1f}s",
                GRAY,
                11,
            )
        )

        # --- system warnings ---
        if ctx.alerts.system:
            sy = 298
            overlay = frame.copy()
            cv2.rectangle(overlay, (340, sy), (630, sy + 44), DARK, -1)
            cv2.addWeighted(overlay, 0.62, frame, 0.38, 0, frame)
            for i, event in enumerate(ctx.alerts.system[:2]):
                texts.append(
                    (348, sy + 4 + i * 20, f"系统：{event.message}", ORANGE, 12)
                )

        # --- draw all text in one PIL pass ---
        if texts:
            img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            draw = ImageDraw.Draw(img)
            for x, y, text, color, size in texts:
                draw.text(
                    (x, y),
                    text,
                    font=self._font(size),
                    fill=(color[2], color[1], color[0]),
                )
            frame = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

        return frame
