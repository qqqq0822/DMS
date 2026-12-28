"""Upper body cues from the bundled MediaPipe full pose model."""
from dataclasses import dataclass
from math import atan2, degrees

import cv2
import mediapipe as mp


@dataclass
class UpperBody:
    wrists: tuple = ()
    shoulder_tilt: float | None = None


class PoseAnalyzer:
    def __init__(self, interval: int):
        self.interval = max(1, interval)
        self.model = mp.solutions.pose.Pose(model_complexity=1) if interval else None
        self.last = UpperBody()
        self.last_t = -1.0

    def process(self, frame, idx, t):
        if self.model is None or (idx % self.interval and t - self.last_t < 0.25):
            return self.last
        self.last_t = t
        self.last = UpperBody()
        pose = self.model.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).pose_landmarks
        if pose is None:
            return self.last
        h, w = frame.shape[:2]
        pts = pose.landmark
        self.last.wrists = tuple(
            (pts[i].x * w, pts[i].y * h) for i in (15, 16)
            if pts[i].visibility >= 0.6 and 0 <= pts[i].x <= 1 and 0 <= pts[i].y <= 1
        )
        a, b = pts[11], pts[12]
        dx, dy = abs(a.x - b.x) * w, abs(a.y - b.y) * h
        if min(a.visibility, b.visibility) >= 0.65 and dx > w * 0.12:
            self.last.shoulder_tilt = degrees(atan2(dy, dx))
        return self.last

    def close(self):
        if self.model:
            self.model.close()
