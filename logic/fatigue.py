"""Fatigue estimation: eye state, PERCLOS, yawns, nods and a fused index."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from logic.metrics import BlinkDetector, EyeWindow, NodDetector, YawnDetector
from perception.face import FaceResult
from perception.quality import QualityResult


@dataclass
class FatigueState:
    level: int = 0
    score: float = 0.0
    perclos: float = 0.0
    closed_duration: float = 0.0
    blink_count: int = 0
    yawn_count: int = 0       # cumulative session yawns (UI 哈欠次数)
    nod_count: int = 0        # cumulative session nods  (UI 点头次数)
    yawn_recent: int = 0      # yawns in the last yawn_window_sec (scoring)
    nod_recent: int = 0       # nods in the last 60 s (scoring)
    evidence: str = ""
    message: str = ""


class FatigueEstimator:
    def __init__(self, cfg: dict) -> None:
        self.cfg = cfg
        self.window = EyeWindow(cfg["perclos_window_sec"])
        self.blink = BlinkDetector(cfg["blink_min_ms"], cfg["blink_max_ms"])
        self.yawn = YawnDetector(cfg["mar_yawn"], cfg["yawn_min_sec"], cfg["yawn_window_sec"])
        self.nod = NodDetector(**cfg.get("nod", {}))
        self.ear_threshold = 0.18
        self.score = 0.0
        self.state = FatigueState()
        # Auto-calibrate the driver's open-eye EAR during the first seconds.
        self.calibrating = True
        self.calib_start = None
        self.calib_values = []

    def start_calibration(self) -> None:
        # Re-calibrate open-eye EAR / windowed rates, but keep cumulative counters
        # for the ongoing session so manual calibration never zeroes them.
        yawn_total = self.yawn.total
        self.calibrating = True
        self.calib_start = None
        self.calib_values = []
        self.window = EyeWindow(self.cfg["perclos_window_sec"])
        self.blink = BlinkDetector(self.cfg["blink_min_ms"], self.cfg["blink_max_ms"])
        self.yawn = YawnDetector(
            self.cfg["mar_yawn"],
            self.cfg["yawn_min_sec"],
            self.cfg["yawn_window_sec"],
        )
        self.yawn.total = yawn_total
        self.nod.interrupt()
        self.nod.events.clear()
        self.nod.holding = False
        self.nod.baseline = None
        self.score = 0.0
        self.state = FatigueState(
            nod_count=self.nod.total, yawn_count=self.yawn.total, message="校准中"
        )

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
        self, t: float, face: FaceResult, quality: QualityResult, *, pose_ready=True, eye_ear=None
    ) -> FatigueState:
        valid = face.detected and quality.score >= self.cfg.get("suspend_below", 30)
        previous = self.window.previous
        if not valid or (previous and t - previous[0] > self.cfg.get("max_sample_gap_sec", 0.5)):
            # Missing observations cannot complete a blink, yawn or nod.
            # Cumulative yawn/nod totals are preserved so UI counters never blink to 0.
            self.window.previous = None
            self.blink.closed_since = None
            self.yawn.interrupt()
            self.nod.interrupt()
            self.score = 0.0
            if not valid:
                self.state = FatigueState(
                    nod_count=self.nod.total, yawn_count=self.yawn.total, message="暂无法判断"
                )
                return self.state

        if self.calibrating:
            self._update_calibration(t, face.ear)
            if self.calibrating:
                self.state = FatigueState(
                    level=0,
                    score=0.0,
                    evidence=f"校准中 EAR {face.ear:.2f}",
                    nod_count=self.nod.total,
                    yawn_count=self.yawn.total,
                    message="校准中",
                )
                return self.state

        closed = (face.ear if eye_ear is None else eye_ear) < self.ear_threshold
        observed, ratio = self.window.update(t, closed)
        perclos = ratio if observed >= 5.0 else 0.0
        blink_count, closed_duration = self.blink.update(t, closed)
        yawn_recent = self.yawn.update(t, face.mar)
        recent_nods = self.nod.update(t, face.pitch, face.yaw, face.roll, pose_ready)

        perclos_term = 40.0 * min(perclos / 0.5, 1.0)
        closed_term = 30.0 * min(closed_duration / 3.0, 1.0)
        yawn_term = 20.0 * min(yawn_recent / 3.0, 1.0)
        nod_term = 10.0 * min(recent_nods / 5.0, 1.0)
        raw = perclos_term + closed_term + yawn_term + nod_term
        self.score = 0.8 * self.score + 0.2 * raw

        level = 0
        severe_ratio = perclos >= 0.5 and observed >= self.cfg.get("perclos_severe_min_sec", 15.0)
        yawn_alert_n = int(self.cfg.get("yawn_count_alert", 3))
        if closed_duration >= 3.0 or severe_ratio:
            level = 3
        elif closed_duration >= self.cfg.get("closed_alert_sec", 1.5) or self.score >= 60:
            level = 2
        elif perclos >= self.cfg.get("perclos_alert", 0.35) or self.score >= 40 or yawn_recent >= yawn_alert_n:
            level = 1

        messages = {
            0: "正常",
            1: "轻度疲劳",
            2: "疲劳警告",
            3: "持续闭眼 / 严重疲劳" if closed_duration >= 3.0 else "严重疲劳风险（闭眼占比高）",
        }
        evidence = (
            f"EAR {face.ear:.2f} | PERCLOS {perclos:.0%} | "
            f"闭眼 {closed_duration:.1f}s | 哈欠 累计{self.yawn.total}次/近1分{yawn_recent}次 | "
            f"点头 {self.nod.total} 次 | 指数 {self.score:.0f}"
        )
        self.state = FatigueState(
            level=level,
            score=float(self.score),
            perclos=float(perclos),
            closed_duration=float(closed_duration),
            blink_count=int(blink_count),
            yawn_count=int(self.yawn.total),
            nod_count=self.nod.total,
            yawn_recent=int(yawn_recent),
            nod_recent=int(recent_nods),
            evidence=evidence,
            message=messages[level],
        )
        return self.state
