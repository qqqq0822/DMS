"""Phone / drinking / smoking behaviour heuristics.

Phone: hand near the ear (or a detected cell phone near the ear).
Drinking: hand near the mouth with a bottle/cup, or sustained hand-to-mouth.
Smoking: an optional custom cigarette detector, or repeated short hand-to-mouth
contacts. The latter two are deliberately labelled "suspected": a single RGB
camera cannot reliably distinguish them from eating, scratching, etc.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from perception.face import FaceResult
from perception.hands import HandResult
from perception.objects import ObjectResult
from perception.quality import QualityResult

RIGHT_EAR = 234
LEFT_EAR = 454
MOUTH_TOP = 13
MOUTH_BOTTOM = 14


@dataclass
class BehaviorState:
    phone_level: int = 0
    phone_duration: float = 0.0
    drink_suspected: bool = False
    drink_duration: float = 0.0
    smoke_suspected: bool = False
    smoke_contacts: int = 0
    evidence: str = ""
    message: str = ""


class BehaviorEstimator:
    def __init__(self, cfg: dict) -> None:
        self.phone_cfg = cfg["phone"]
        self.beh_cfg = cfg["behavior"]
        self.suspend_below = cfg.get("suspend_below", 30)
        self.phone_since = None
        self.drink_since = None
        self.mouth_contact = False
        self.contact_times: deque = deque()
        self.state = BehaviorState()

    def update(
        self,
        t: float,
        face: FaceResult,
        hand: HandResult,
        objects: ObjectResult,
        quality: QualityResult,
    ) -> BehaviorState:
        if not face.detected or face.landmarks is None or quality.score < self.suspend_below:
            self._reset()
            return self.state

        lm = face.landmarks
        fw = max(float(face.face_width), 1.0)
        bbox = face.bbox or (0, 0, 1, 1)
        face_cx = (bbox[0] + bbox[2]) / 2.0
        mouth = (lm[MOUTH_TOP] + lm[MOUTH_BOTTOM]) / 2.0

        d_ear = 999.0
        d_mouth = 999.0
        if hand.detected and hand.landmarks is not None and hand.wrist is not None:
            ear_idx = RIGHT_EAR if hand.wrist[0] < face_cx else LEFT_EAR
            ear = lm[ear_idx]
            pts = [hand.wrist, hand.index_tip, hand.middle_tip]
            d_ear = min(float(np.linalg.norm(p - ear)) for p in pts) / fw
            d_mouth = min(float(np.linalg.norm(p - mouth)) for p in pts) / fw

        phone_near_ear = False
        if objects.phone is not None:
            ear = lm[RIGHT_EAR] if objects.phone.center[0] < face_cx else lm[LEFT_EAR]
            phone_near_ear = (
                float(np.linalg.norm(objects.phone.center - ear)) / fw < 0.9
            )

        cup_near_mouth = False
        for obj in (objects.cup, objects.bottle):
            if obj is None:
                continue
            if float(np.linalg.norm(obj.center - mouth)) / fw < 0.7:
                cup_near_mouth = True
                break

        cig_near_mouth = False
        if objects.cigarette is not None:
            # A smoke plume box can be large: accept it if its centre is inside
            # an expanded face region or it overlaps the face/hand area.
            cig_near_mouth = self._near_face(objects.cigarette, face, fw)

        # --- phone ---
        # A hand holding a cigarette near the mouth/ear looks like a phone
        # posture; suppress the phone label when a cigarette is detected.
        phone_cond = (
            d_ear < self.phone_cfg["hand_ear_dist"] or phone_near_ear
        ) and not cig_near_mouth
        if phone_cond:
            if self.phone_since is None:
                self.phone_since = t
            phone_duration = t - self.phone_since
        else:
            self.phone_since = None
            phone_duration = 0.0

        if phone_duration >= self.phone_cfg["duration_sec"]:
            phone_level = 2
        elif phone_duration >= 1.0:
            phone_level = 1
        else:
            phone_level = 0

        # --- hand-to-mouth contacts ---
        mouth_cond = d_mouth < self.beh_cfg["mouth_dist"]
        if mouth_cond and not self.mouth_contact:
            self.contact_times.append(t)
        self.mouth_contact = mouth_cond

        while self.contact_times and self.contact_times[0] < t - self.beh_cfg["smoke_window_sec"]:
            self.contact_times.popleft()
        smoke_contacts = len(self.contact_times)

        if mouth_cond:
            if self.drink_since is None:
                self.drink_since = t
            drink_duration = t - self.drink_since
        else:
            self.drink_since = None
            drink_duration = 0.0

        smoke_suspected = bool(
            cig_near_mouth
            or (smoke_contacts >= self.beh_cfg["smoke_contacts"] and not cup_near_mouth)
        )
        drink_suspected = bool(
            drink_duration >= self.beh_cfg["drink_sec"]
            and (cup_near_mouth or not smoke_suspected)
        )

        message = ""
        if phone_level > 0:
            message = "打电话"
        elif drink_suspected:
            message = "疑似喝水"
        elif smoke_suspected:
            message = "疑似抽烟"

        evidence = (
            f"手-耳 {d_ear:.2f} | 手-嘴 {d_mouth:.2f} | "
            f"手机 {'Y' if phone_near_ear else 'N'} | "
            f"杯瓶 {'Y' if cup_near_mouth else 'N'} | "
            f"香烟 {'Y' if cig_near_mouth else 'N'}"
        )
        self.state = BehaviorState(
            phone_level=phone_level,
            phone_duration=float(phone_duration),
            drink_suspected=drink_suspected,
            drink_duration=float(drink_duration),
            smoke_suspected=smoke_suspected,
            smoke_contacts=int(smoke_contacts),
            evidence=evidence,
            message=message,
        )
        return self.state

    @staticmethod
    def _near_face(obj, face, fw: float) -> bool:
        """True if the object centre/box falls in the driver's face+hand region."""
        if face.bbox is None:
            return False
        fx1, fy1, fx2, fy2 = face.bbox
        bw, bh = fx2 - fx1, fy2 - fy1
        ex1 = fx1 - 0.6 * bw
        ex2 = fx2 + 0.6 * bw
        ey1 = fy1 - 0.2 * bh
        ey2 = fy2 + 1.0 * bh

        x1, y1, x2, y2 = obj.box
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        if ex1 <= cx <= ex2 and ey1 <= cy <= ey2:
            return True

        ix1, iy1 = max(x1, ex1), max(y1, ey1)
        ix2, iy2 = min(x2, ex2), min(y2, ey2)
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        union = (x2 - x1) * (y2 - y1) + (ex2 - ex1) * (ey2 - ey1) - inter
        return (inter / union) > 0.02 if union > 0 else False

    def _reset(self) -> None:
        self.phone_since = None
        self.drink_since = None
        self.mouth_contact = False
        self.state = BehaviorState()
