"""Driver presence / face-loss monitor."""

from __future__ import annotations

from dataclasses import dataclass

from perception.face import FaceResult
from perception.quality import QualityResult


@dataclass
class PresenceState:
    level: int = 0
    duration: float = 0.0
    message: str = ""


class PresenceMonitor:
    def __init__(self, cfg: dict) -> None:
        self.cfg = cfg
        self.since = None
        self.state = PresenceState()

    def update(self, t: float, face: FaceResult, quality: QualityResult) -> PresenceState:
        if face.detected:
            self.since = None
            self.state = PresenceState()
            return self.state
        if quality.score < 30.0:
            # Dark / unusable frame: report a system warning, not "driver left".
            self.since = None
            self.state = PresenceState()
            return self.state

        if self.since is None:
            self.since = t
        duration = t - self.since
        level = 2 if duration >= self.cfg["face_lost_sec"] else 0
        self.state = PresenceState(
            level=level,
            duration=float(duration),
            message="驾驶员离位 / 人脸丢失" if level else "",
        )
        return self.state
