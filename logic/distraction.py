"""Distraction estimation from head pose and approximate gaze zone."""

from __future__ import annotations

from dataclasses import dataclass

from perception.face import FaceResult
from perception.quality import QualityResult


@dataclass
class DistractionState:
    level: int = 0
    duration: float = 0.0
    yaw: float = 0.0
    pitch: float = 0.0
    gaze_zone: str = "front"
    evidence: str = ""
    message: str = ""


class DistractionEstimator:
    def __init__(self, cfg: dict) -> None:
        self.cfg = cfg
        self.away_since = None
        self.state = DistractionState()

    def update(
        self, t: float, face: FaceResult, quality: QualityResult
    ) -> DistractionState:
        if not face.detected or quality.score < self.cfg.get("suspend_below", 30):
            self.away_since = None
            self.state = DistractionState()
            return self.state

        head_away = (
            abs(face.yaw) > self.cfg["yaw_distract_deg"]
            or abs(face.pitch) > self.cfg["pitch_down_deg"]
        )
        gaze_away = face.gaze_zone in ("left", "right", "down") and abs(face.yaw) > 15.0
        away = head_away or gaze_away

        if away:
            if self.away_since is None:
                self.away_since = t
            duration = t - self.away_since
        else:
            self.away_since = None
            duration = 0.0

        level = 0
        if duration >= 5.0:
            level = 3
        elif duration >= 3.0:
            level = 2
        elif duration >= 1.5:
            level = 1

        messages = {
            0: "正常",
            1: "注意力分散",
            2: "持续分心",
            3: "严重分心",
        }
        evidence = (
            f"yaw {face.yaw:.0f}° | pitch {face.pitch:.0f}° | "
            f"视线 {face.gaze_zone} | 持续 {duration:.1f}s"
        )
        self.state = DistractionState(
            level=level,
            duration=float(duration),
            yaw=float(face.yaw),
            pitch=float(face.pitch),
            gaze_zone=face.gaze_zone,
            evidence=evidence,
            message=messages[level],
        )
        return self.state
