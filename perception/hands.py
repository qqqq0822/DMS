"""Hand detection and 21-point hand landmarks via MediaPipe Hands."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np


@dataclass
class HandResult:
    detected: bool = False
    landmarks: Optional[np.ndarray] = None
    center: Optional[np.ndarray] = None
    wrist: Optional[np.ndarray] = None
    index_tip: Optional[np.ndarray] = None
    middle_tip: Optional[np.ndarray] = None


class HandAnalyzer:
    def __init__(self) -> None:
        self.hands = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            model_complexity=0,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

    def process(self, frame_bgr: np.ndarray) -> HandResult:
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        result = self.hands.process(rgb)
        if not result.multi_hand_landmarks:
            return HandResult(detected=False)

        lm = np.array(
            [(p.x * w, p.y * h) for p in result.multi_hand_landmarks[0].landmark],
            dtype=np.float32,
        )
        return HandResult(
            detected=True,
            landmarks=lm,
            center=lm.mean(axis=0),
            wrist=lm[0],
            index_tip=lm[8],
            middle_tip=lm[12],
        )

    def close(self) -> None:
        self.hands.close()
