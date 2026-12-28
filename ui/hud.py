"""OpenCV + PIL HUD.

OpenCV draws geometry; PIL draws text so Chinese labels render correctly
(the Microsoft YaHei font is available through /mnt/c/Windows/Fonts).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from logic.alert_manager import AlertState
from logic.behavior import BehaviorState, box_distance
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
BLUE = (255, 176, 48)
CYAN = (255, 244, 25)
LIME = (80, 255, 95)
GOLD = (20, 202, 255)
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

    def visible_objects(self):
        # Keep raw candidates for inference, but show only the selected cigarette.
        for obj in self.objects.objects:
            name = obj.name.lower()
            if obj is self.objects.cigarette:
                if self.behavior.smoke_suspected:
                    yield obj
            elif "cig" not in name and "smok" not in name:
                yield obj

    def object_label(self, obj):
        if obj is self.objects.cigarette and self.behavior.smoke_suspected:
            return "疑似抽烟", True
        if obj is self.objects.phone and self.behavior.phone_level:
            name = "玩手机" if self.behavior.playing_phone else "打电话"
            return f"{name} {obj.conf:.2f}", True
        if obj is self.objects.cup or obj is self.objects.bottle:
            if self.behavior.drink_suspected and self.face.landmarks is not None:
                mouth = self.face.landmarks[[13, 14]].mean(axis=0)
                if box_distance(obj, mouth) < .2 * self.face.face_width:
                    return f"疑似喝水 {obj.conf:.2f}", True
            return f"杯瓶 {obj.conf:.2f}", False
        return f"{obj.name} {obj.conf:.2f}", False


class HUD:
    def __init__(self) -> None:
        self.font_path = self._find_font()
        self.fonts: dict = {}
        self.preview = None
        self.capture_preview = False
        self.mirror_preview = False
        self._mask = lru_cache(maxsize=384)(self._render_text)

    def _render_text(self, text, size):
        font = self._font(size)
        left, top, right, bottom = font.getbbox(text)
        mask = Image.new("L", (right - left, bottom - top))
        ImageDraw.Draw(mask).text((-left, -top), text, font=font, fill=255)
        return mask, left, top

    @staticmethod
    def _shade(frame, x, y, width, height, opacity):
        region = frame[max(y, 0):y + height, max(x, 0):x + width]
        if region.size:
            cv2.addWeighted(region, 1 - opacity, region, 0, DARK[0] * opacity, region)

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

    @staticmethod
    def _point(frame, point, color, radius):
        center = tuple(np.rint(point[:2]).astype(int))
        cv2.circle(frame, center, radius + 1, DARK, -1, cv2.LINE_AA)
        cv2.circle(frame, center, radius, color, -1, cv2.LINE_AA)

    @staticmethod
    def remote_overlay(ctx, seq):
        """Return geometry for the exact capture frame retained in the browser."""
        result = {"seq": seq, "hands": [], "objects": []}
        face = ctx.face
        if face.detected and face.landmarks is not None:
            lm = face.landmarks
            if face.bbox:
                result["box"] = list(map(int, face.bbox))
            result["level"] = int(ctx.alerts.top.level) if ctx.alerts.top else 0
            ids = [*RIGHT_EYE, *LEFT_EYE, MOUTH_TOP, MOUTH_BOTTOM, 61, 291]
            result["face"] = np.rint(lm[ids, :2]).astype(int).tolist()
        for hand in (ctx.hand, ctx.hand.second):
            if hand and hand.detected and hand.landmarks is not None:
                result["hands"].append(np.rint(hand.landmarks[:, :2]).astype(int).tolist())
        for obj in ctx.visible_objects():
            label, _ = ctx.object_label(obj)
            result["objects"].append([*map(int, obj.box), label])
        if ctx.objects.smoke_prop is not None and ctx.behavior.smoke_suspected:
            result["prop"] = np.rint(ctx.objects.smoke_prop).astype(int).tolist()
        smoke_box = HUD._smoke_box(ctx)
        if smoke_box is not None:
            result["smoke_box"] = [*map(int, smoke_box), "疑似抽烟"]
        return result

    @staticmethod
    def _smoke_box(ctx):
        """Bounding box for smoking evidence that has no YOLO cigarette box.

        Smoking can be confirmed from a slender prop segment corroborated by
        fingertips / a second model pass, or held for 1.5s while fingers hide the
        cigarette. Neither case yields a normal object box.
        """
        if not ctx.behavior.smoke_suspected or ctx.objects.cigarette is not None:
            return None
        prop = ctx.objects.smoke_prop
        if prop is not None:
            a, b = np.asarray(prop[0], dtype=float), np.asarray(prop[1], dtype=float)
            span = float(np.linalg.norm(b - a))
            pad = max(12.0, 0.45 * span)
            lo = np.minimum(a, b) - pad
            hi = np.maximum(a, b) + pad
            return (float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1]))
        face = ctx.face
        if face.detected and face.landmarks is not None and len(face.landmarks) > 291:
            lm = face.landmarks
            mouth = (lm[13, :2] + lm[14, :2]) * .5
            fw = max(float(face.face_width), 40.0)
            return (float(mouth[0] - .34 * fw), float(mouth[1] - .26 * fw),
                    float(mouth[0] + .34 * fw), float(mouth[1] + .26 * fw))
        return None

    def draw(self, frame: np.ndarray, ctx: HudContext) -> np.ndarray:
        h, w = frame.shape[:2]
        texts: List[Tuple[int, int, str, tuple, int]] = []
        # Portrait video is scaled down more in the dashboard.
        radius = max(2, round(max(w, h) / 320))

        # --- face geometry ---
        if ctx.face.detected and ctx.face.landmarks is not None:
            lm = ctx.face.landmarks
            color = self._level_color(ctx.alerts.top.level) if ctx.alerts.top else GREEN
            if ctx.face.bbox:
                x1, y1, x2, y2 = ctx.face.bbox
                cv2.rectangle(frame, (x1, y1), (x2, y2), DARK, radius + 2)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, radius)
                texts.append(
                    (
                        x1,
                        min(h - 16, y2 + 4),
                        f"yaw {ctx.face.yaw:.0f}  pitch {ctx.face.pitch:.0f}",
                        GRAY,
                        12,
                    )
                )

            for eye in (RIGHT_EYE, LEFT_EYE):
                eye_width = np.linalg.norm(lm[eye[0]] - lm[eye[3]])
                eye_r = min(radius, max(1, round(eye_width / 14)))
                for idx in eye:
                    self._point(frame, lm[idx], LIME, eye_r)
            if lm.shape[0] >= 478:
                for idx in (468, 473):
                    self._point(frame, lm[idx], CYAN, radius)
            for idx in (MOUTH_TOP, MOUTH_BOTTOM, 61, 291):
                self._point(frame, lm[idx], GOLD, radius + 1)

        # --- hand geometry ---
        for hand in (ctx.hand, ctx.hand.second):
            if hand is None or not hand.detected or hand.landmarks is None:
                continue
            lm = hand.landmarks
            points = np.rint(lm[:, :2]).astype(np.int32)
            segments = points[np.asarray(HAND_CONNECTIONS)]
            overlay = frame.copy()
            for color, thickness in ((DARK, radius + 1), (CYAN, max(1, radius - 1))):
                cv2.polylines(overlay, segments, False, color, thickness, cv2.LINE_AA)
            cv2.addWeighted(overlay, 0.58, frame, 0.42, 0, frame)
            for i, p in enumerate(points):
                tip = i in (4, 8, 12, 16, 20)
                self._point(frame, p, GOLD if tip else WHITE, radius + (3 if tip else 1))

        # --- object boxes ---
        if ctx.objects.smoke_prop is not None and ctx.behavior.smoke_suspected:
            a, b = np.rint(ctx.objects.smoke_prop).astype(int)
            cv2.line(frame, a, b, CYAN, 2, cv2.LINE_AA)
            self._point(frame, b, CYAN, radius)
        extra_smoke_box = self._smoke_box(ctx)
        extra_smoke_item = (
            (int(extra_smoke_box[0]), int(extra_smoke_box[1]),
             int(extra_smoke_box[2]), int(extra_smoke_box[3]), "疑似抽烟", True)
            if extra_smoke_box is not None else None
        )
        first_object_label = len(texts)
        items = []
        for obj in ctx.visible_objects():
            label, highlight = ctx.object_label(obj)
            items.append((*[int(v) for v in obj.box], label, highlight))
        if extra_smoke_item is not None:
            items.append(extra_smoke_item)
        for x1, y1, x2, y2, label, highlight in items:
            is_smoke = label == "疑似抽烟"
            box_color = RED if is_smoke else (ORANGE if highlight else BLUE)
            cv2.rectangle(frame, (x1, y1), (x2, y2), DARK, radius + 2)
            cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, radius + (1 if highlight else 0))
            size = 12 + radius
            left = max(0, min(x1, w - int(self._font(size).getlength(label)) - 12))
            y = max(0, y1 - size - 10)
            cv2.rectangle(frame, (left, y), (left + int(self._font(size).getlength(label)) + 10, y + size + 8), DARK, -1)
            texts.append(
                (left + 5, y + 2, label, RED if is_smoke else (ORANGE if highlight else CYAN), size)
            )

        # The dashboard supplies its own metrics and playback controls.
        self.preview = None
        if self.capture_preview:
            self.preview = cv2.flip(frame, 1) if self.mirror_preview else frame.copy()
        if self.preview is not None and first_object_label < len(texts):
            # Draw object labels on the preview with PIL so Chinese labels render.
            pimg = Image.fromarray(self.preview)
            for x, y, label, color, size in texts[first_object_label:]:
                if self.mirror_preview:
                    x = max(0, w - x - int(self._font(size).getlength(label)))
                mask, dx, dy = self._mask(label, size)
                pimg.paste(color, (x + dx, y + dy, x + dx + mask.width, y + dy + mask.height), mask)
            self.preview = np.asarray(pimg)
        # --- top bar ---
        self._shade(frame, 0, 0, w, 35, 0.65)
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
            hr_text = f"心率 · {ctx.vitals.message}"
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
        px, py, pw, ph = 10, h - 182, 320, 174
        self._shade(frame, px, py, pw + 1, ph + 1, 0.62)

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
            else f"心率 · {ctx.vitals.message}（实验性）"
        )
        texts.append((px + 10, py + 116, vitals_text, WHITE, 12))
        behavior_text = ctx.behavior.message or "行为正常"
        texts.append((px + 10, py + 136, f"行为：{behavior_text}", WHITE, 12))
        gaze_cn = {"front": "前方", "left": "左", "right": "右", "down": "下方"}.get(
            ctx.face.gaze_zone, ctx.face.gaze_zone
        )
        texts.append(
            (
                px + 10,
                py + 154,
                f"视线 {gaze_cn}   分心 {ctx.distraction.duration:.1f}s",
                GRAY,
                11,
            )
        )

        # --- system warnings ---
        if ctx.alerts.system:
            sy = 132
            self._shade(frame, 20, sy, w-40, 22*len(ctx.alerts.system), 0.78)
            for i, event in enumerate(ctx.alerts.system[:2]):
                texts.append(
                    (28, sy + 2 + i * 22, event.message, YELLOW, 15)
                )

        # --- draw all text in one PIL pass ---
        if texts:
            # Masks carry no color information. Keep OpenCV's channel order.
            img = Image.fromarray(frame)
            for x, y, text, color, size in texts:
                mask, dx, dy = self._mask(text, size)
                img.paste(color, (x + dx, y + dy, x + dx + mask.width, y + dy + mask.height), mask)
            frame = np.asarray(img)

        return frame
