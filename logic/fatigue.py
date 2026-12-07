"""Fatigue estimation: eye state, PERCLOS, yawns, nods and a fused index."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from logic.metrics import BlinkDetector, NodDetector, SlidingWindow, YawnDetector
from perception.face import FaceResult
from perception.quality import QualityResult


@dataclass
class FatigueState:
    level: int = 0
    score: float = 0.0
    perclos: float = 0.0
    closed_duration: float = 0.0
    blink_count: int = 0
    yawn_count: int = 0
    nod_count: int = 0
    evidence: str = ""
    message: str = ""


class FatigueEstimator:
    def __init__(self, cfg: dict) -> None:
        self.cfg = cfg
        self.window = SlidingWindow(cfg["perclos_window_sec"])
        self.blink = BlinkDetector(cfg["blink_min_ms"], cfg["blink_max_ms"])
        self.yawn = YawnDetector(cfg["mar_yawn"], cfg["yawn_min_sec"], cfg["yawn_window_sec"])
        self.nod = NodDetector(pitch_thresh=15.0)
        self.ear_threshold = 0.18
        self.score = 0.0
        self.state = FatigueState()
        # Auto-calibrate the driver's open-eye EAR during the first seconds.
        self.calibrating = True
        self.calib_start = None
        self.calib_values = []

    def start_calibration(self) -> None:
        self.calibrating = True
        self.calib_start = None
        self.calib_values = []
        self.window = SlidingWindow(self.cfg["perclos_window_sec"])
        self.blink = BlinkDetector(self.cfg["blink_min_ms"], self.cfg["blink_max_ms"])
        self.yawn = YawnDetector(
            self.cfg["mar_yawn"],
            self.cfg["yawn_min_sec"],
            self.cfg["yawn_window_sec"],
        )
        self.nod = NodDetector(pitch_thresh=15.0)
        self.score = 0.0
        self.state = FatigueState(message="校准中")

    def _update_calibration(self, t: float, ear: float) -> None:
        if self.calib_start is None:
            self.calib_start = t
        self.calib_values.append(ear)
        elapsed = t - self.calib_start
        if elapsed >= 3.0 and len(self.calib_values) >= 10:
            baseline = float(np.median(self.calib_values))
            self.ear_threshold = float(np.clip(baseline * 0.78, 0.13, 0.23))
            self.calibrating = False
            print(
                f"[calibration] EAR baseline={baseline:.3f}, "
                f"closed threshold={self.ear_threshold:.3f}"
            )

    def update(
        self, t: float, face: FaceResult, quality: QualityResult
    ) -> FatigueState:
        if not face.detected or quality.score < self.cfg.get("suspend_below", 30):
            return self.state

        if self.calibrating:
            self._update_calibration(t, face.ear)
            if self.calibrating:
                self.state = FatigueState(
                    level=0,
                    score=0.0,
                    evidence=f"校准中 EAR {face.ear:.2f}",
                    message="校准中",
                )
                return self.state

        closed = face.ear < self.ear_threshold
        self.window.add(t, closed)
        # Do not trust PERCLOS until the window has enough history.
        perclos = (
            self.window.fraction(lambda v: bool(v))
            if self.window.span() >= 5.0
            else 0.0
        )
        blink_count, closed_duration = self.blink.update(t, closed)
        yawn_count = self.yawn.update(t, face.mar)
        nod_count = self.nod.update(t, face.pitch)

        perclos_term = 40.0 * min(perclos / 0.5, 1.0)
        closed_term = 30.0 * min(closed_duration / 3.0, 1.0)
        yawn_term = 20.0 * min(yawn_count / 3.0, 1.0)
        nod_term = 10.0 * min(nod_count / 5.0, 1.0)
        raw = perclos_term + closed_term + yawn_term + nod_term
        self.score = 0.8 * self.score + 0.2 * raw

        level = 0
        if closed_duration >= 3.0 or perclos >= 0.5:
            level = 3
        elif closed_duration >= 1.5 or self.score >= 60:
            level = 2
        elif perclos >= 0.35 or self.score >= 40 or yawn_count >= 3:
            level = 1

        messages = {
            0: "正常",
            1: "轻度疲劳",
            2: "疲劳警告",
            3: "严重疲劳 / 微睡眠",
        }
        evidence = (
            f"EAR {face.ear:.2f} | PERCLOS {perclos:.0%} | "
            f"闭眼 {closed_duration:.1f}s | 哈欠 {yawn_count}/min | "
            f"点头 {nod_count}/min | 指数 {self.score:.0f}"
        )
        self.state = FatigueState(
            level=level,
            score=float(self.score),
            perclos=float(perclos),
            closed_duration=float(closed_duration),
            blink_count=int(blink_count),
            yawn_count=int(yawn_count),
            nod_count=int(nod_count),
            evidence=evidence,
            message=messages[level],
        )
        return self.state
