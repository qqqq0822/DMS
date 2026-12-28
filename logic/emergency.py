"""Sudden-incapacity / no-response detection.

A still driver is not necessarily incapacitated: waiting at a red light looks
the same. The detector therefore requires:
  1. driving state (demo: manual toggle; production: CAN speed),
  2. a stillness timer,
  3. at least one/two risk signals (eyes closed, head down, face lost,
     extreme roll, abnormal heart rate),
  4. user acknowledgement to stop an emergency alarm.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from logic.fatigue import FatigueState
from logic.vitals import VitalsState
from perception.face import FaceResult
from perception.hands import HandResult
from perception.quality import QualityResult


@dataclass
class EmergencyState:
    level: int = 0
    still_duration: float = 0.0
    face_lost_duration: float = 0.0
    risk_count: int = 0
    risks: str = ""
    evidence: str = ""
    message: str = ""


class EmergencyEstimator:
    def __init__(self, cfg: dict) -> None:
        self.cfg = cfg
        self.still_since = None
        self.face_lost_since = None
        self.prev_hand = None
        self.motion_ema = 0.0
        self.pitch_since = None
        self.roll_since = None
        self.ack_until = -1.0
        self.tilt_since = None
        self.state = EmergencyState()

    def acknowledge(self, t: float) -> None:
        self.tilt_since = None
        self.ack_until = t + self.cfg["acknowledge_cooldown_sec"]
        self.still_since = None
        self.face_lost_since = None
        self.pitch_since = None
        self.roll_since = None
        print("[emergency] acknowledged by driver")

    def reset(self) -> None:
        self.tilt_since = None
        self.still_since = None
        self.face_lost_since = None
        self.prev_hand = None
        self.motion_ema = 0.0
        self.pitch_since = None
        self.roll_since = None

    def update(
        self,
        t: float,
        face: FaceResult,
        hand: HandResult,
        quality: QualityResult,
        driving: bool,
        fatigue: FatigueState,
        vitals: VitalsState,
        body=None,
    ) -> EmergencyState:
        if not driving:
            self.reset()
            self.state = EmergencyState(message="停车状态")
            return self.state

        if quality.score < 30.0:
            self.reset()
            self.state = EmergencyState(message="环境光不足，无法判断")
            return self.state

        # --- motion / face presence ---
        hand_shift = 0.0
        if face.detected:
            self.face_lost_since = None
            fw = max(float(face.face_width), 1.0)
            if hand.detected and hand.center is not None and self.prev_hand is not None:
                hand_shift = float(np.linalg.norm(hand.center - self.prev_hand) / fw)
            if hand.detected and hand.center is not None:
                self.prev_hand = hand.center.copy()
            inst = max(
                face.head_delta / max(self.cfg["head_delta_deg"], 1e-6),
                face.face_shift / max(self.cfg["face_shift_norm"], 1e-6),
                hand_shift / max(self.cfg["hand_shift_norm"], 1e-6),
            )
            self.motion_ema = 0.9 * self.motion_ema + 0.1 * float(inst)
            face_lost_duration = 0.0
        else:
            if self.face_lost_since is None:
                self.face_lost_since = t
            face_lost_duration = t - self.face_lost_since
            self.motion_ema = 0.0

        if self.motion_ema > 1.0:
            self.still_since = None
            still_duration = 0.0
        else:
            if self.still_since is None:
                self.still_since = t
            still_duration = t - self.still_since

        # --- risk signals ---
        risks = []
        if face.detected:
            if abs(face.pitch) > 25.0:
                if self.pitch_since is None:
                    self.pitch_since = t
            else:
                self.pitch_since = None

            if abs(face.roll) > 20.0:
                if self.roll_since is None:
                    self.roll_since = t
            else:
                self.roll_since = None
        else:
            self.pitch_since = None
            self.roll_since = None

        pitch_duration = (t - self.pitch_since) if self.pitch_since is not None else 0.0
        roll_duration = (t - self.roll_since) if self.roll_since is not None else 0.0

        if fatigue.closed_duration > 2.0:
            risks.append("闭眼")
        if pitch_duration > 3.0:
            risks.append("低头")
        if face_lost_duration > 2.0:
            risks.append("人脸丢失")
        if roll_duration > 3.0:
            risks.append("歪头")
        if vitals.abnormal:
            risks.append("心率异常")
        tilt = body.shoulder_tilt if body else None
        if tilt is not None and tilt >= self.cfg.get("tilt_deg", 24):
            if self.tilt_since is None:
                self.tilt_since = t
            if t - self.tilt_since >= self.cfg.get("tilt_sec", 2):
                risks.append("身体倾斜")
        else:
            self.tilt_since = None
        risk_count = len(risks)

        # --- escalation ---
        if t < self.ack_until:
            level = 0
        elif face_lost_duration >= self.cfg["face_lost_l3_sec"]:
            level = 3
        elif (
            still_duration >= self.cfg["still_l3_sec"] and risk_count >= 2
        ):
            level = 3
        elif (
            still_duration >= self.cfg["still_l2_sec"] and risk_count >= 1
        ):
            level = 2
        elif still_duration >= self.cfg["still_l1_sec"] and risk_count:
            level = 1
        elif "身体倾斜" in risks:
            level = 1
        else:
            level = 0

        messages = {
            0: "",
            1: "持续身体倾斜" if "身体倾斜" in risks else "请保持清醒",
            2: "检测到长时间无反应",
            3: "长时间未检测到人脸" if not face.detected else "持续异常姿态，请确认状态",
        }
        evidence = (
            f"静止 {still_duration:.1f}s | 人脸丢失 {face_lost_duration:.1f}s | "
            f"风险 {','.join(risks) if risks else '无'}"
        )
        self.state = EmergencyState(
            level=level,
            still_duration=float(still_duration),
            face_lost_duration=float(face_lost_duration),
            risk_count=int(risk_count),
            risks=",".join(risks),
            evidence=evidence,
            message=messages[level],
        )
        return self.state
