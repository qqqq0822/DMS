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
    second: Optional[HandResult] = None

    @property
    def count(self):
        return int(self.detected) + int(self.second is not None and self.second.detected)


class HandAnalyzer:
    def __init__(self) -> None:
        self.hands = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            model_complexity=0,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

    def process(self, frame_bgr: np.ndarray, face=None) -> HandResult:
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        result = self.hands.process(rgb)
        if not result.multi_hand_landmarks:
            return HandResult(detected=False)

        hands = [self._hand(np.array([(p.x*w, p.y*h) for p in item.landmark],
                                     dtype=np.float32)) for item in result.multi_hand_landmarks]
        if face is not None and face.detected and face.bbox is not None:
            hands = [hand for hand in hands if not self._inside_face(hand, face.bbox)]
            if not hands:
                return HandResult()
        if len(hands) == 2:
            # Keep the hand nearest a lip or ear as the primary gesture hand.
            if face is not None and face.detected and face.landmarks is not None:
                targets = face.landmarks[[13, 234, 454]]
                hands.sort(key=lambda hand: np.linalg.norm(
                    hand.landmarks[[8, 12], None, :] - targets, axis=2).min())
            if self._distinct(hands[0], hands[1], face):
                hands[0].second = hands[1]
        return hands[0]

    @staticmethod
    def _inside_face(hand, bbox):
        # A profile can be mistaken for a palm with fingers along the nose
        # and lips. Keep hands reaching in from outside the face.
        x1, y1, x2, y2 = bbox
        x, y = hand.landmarks.T
        inside = (x >= x1) & (x <= x2) & (y >= y1) & (y <= y2)
        return inside[0] and inside.sum() >= 19

    @staticmethod
    def _distinct(first, second, face=None):
        # Finger poses can change quickly. Compare the wrist and palm joints.
        a, b = (hand.landmarks[[0, 5, 9, 13, 17]] for hand in (first, second))
        scale = max(np.linalg.norm(p[0]-p[2]) for p in (a,b))
        # Two tracks of one edge-on hand may disagree on finger order and
        # extrapolate different wrists below the frame. Compare the knuckle
        # clusters independently of joint order as well.
        knuckles = np.linalg.norm(a[1:].mean(axis=0) - b[1:].mean(axis=0))
        if knuckles < .35*scale and np.linalg.norm(a[0]-b[0]) < 1.25*scale:
            return False
        if face is not None and face.detected and face.landmarks is not None:
            # A partly hidden grip can produce a second, much shorter hand.
            # Require spatial separation if both tracks crowd the same ear.
            fw = face.face_width
            centers = np.array([first.center, second.center])
            if np.linalg.norm(centers[0]-centers[1]) < .38*fw and knuckles < .5*fw:
                for ear in face.landmarks[[234, 454]]:
                    if np.linalg.norm(centers-ear, axis=1).max() < .75*fw:
                        return False
        return (scale > 0 and np.linalg.norm(a.mean(axis=0)-b.mean(axis=0)) > .45*scale
                and np.median(np.linalg.norm(a-b, axis=1)) > .55*scale)

    @staticmethod
    def _hand(lm):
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
