"""Reusable DMS pipeline runner shared by the CLI and the web dashboard."""

from __future__ import annotations

import sys
import time
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from config import CFG
from dms_io.recorder import EventLogger, SnapshotWriter, VideoRecorder
from dms_io.source import FrameSource
from logic.alert_manager import AlertEvent, AlertManager
from logic.behavior import BehaviorEstimator, BehaviorState
from logic.distraction import DistractionEstimator, DistractionState
from logic.emergency import EmergencyEstimator, EmergencyState
from logic.fatigue import FatigueEstimator
from logic.presence import PresenceMonitor
from logic.vitals import VitalsEstimator
from perception.face import FaceAnalyzer
from perception.hands import HandAnalyzer
from perception.objects import ObjectAnalyzer
from perception.quality import QualityAnalyzer
from perception.rppg import RPPG
from ui.hud import HUD, HudContext

ROOT = Path(__file__).resolve().parent


def resolve(path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else (ROOT / p)


@dataclass
class StepResult:
    frame: np.ndarray
    state: dict
    t: float
    idx: int


class DMSRunner:
    def __init__(
        self,
        source=None,
        output=None,
        width: int | None = None,
        height: int | None = None,
        loop: bool = True,
        start_parked: bool = False,
        realtime: bool = True,
        beep: bool = True,
    ) -> None:
        src_cfg = CFG["source"]
        self.width = int(width or src_cfg["width"])
        self.height = int(height or src_cfg["height"])
        self.realtime = realtime
        self.beep = beep
        self.driving = not start_parked
        self.paused = False
        self.closed = False

        source = source if source is not None else src_cfg["path"]
        if isinstance(source, str):
            if source.isdigit():
                source = int(source)
            elif not source.startswith(("rtsp://", "http://", "https://")):
                source = str(resolve(source))

        self.source = FrameSource(
            source, width=self.width, height=self.height, loop=loop
        )
        self.out_video = resolve(output or CFG["output"]["video"])
        self.events_dir = resolve(CFG["output"]["events_dir"])
        self.snapshots_dir = resolve(CFG["output"]["snapshots_dir"])
        self.log_path = self.events_dir / f"events_{time.strftime('%Y%m%d_%H%M%S')}.csv"

        self.quality = QualityAnalyzer(CFG["quality"])

        # YOLO/CUDA must be warmed up before MediaPipe creates its EGL context.
        self.object_analyzer = ObjectAnalyzer(CFG["objects"])
        if self.object_analyzer.enabled:
            self.object_analyzer.process(
                np.zeros((self.height, self.width, 3), dtype=np.uint8), 0
            )

        self.face_analyzer = FaceAnalyzer()
        self.hand_analyzer = HandAnalyzer()
        self.rppg = RPPG(CFG["rppg"], self.source.fps)

        fatigue_cfg = {
            **CFG["eye"],
            "mar_yawn": CFG["mouth"]["mar_yawn"],
            "yawn_min_sec": CFG["mouth"]["yawn_min_sec"],
            "yawn_window_sec": CFG["mouth"]["yawn_window_sec"],
            "suspend_below": CFG["quality"]["suspend_below"],
        }
        self.fatigue = FatigueEstimator(fatigue_cfg)
        self.distraction = DistractionEstimator(
            {**CFG["head"], "suspend_below": CFG["quality"]["suspend_below"]}
        )
        self.behavior = BehaviorEstimator(
            {
                "phone": CFG["phone"],
                "behavior": CFG["behavior"],
                "suspend_below": CFG["quality"]["suspend_below"],
            }
        )
        self.vitals = VitalsEstimator(self.rppg)
        self.emergency = EmergencyEstimator({**CFG["emergency"], **CFG["motion"]})
        self.presence = PresenceMonitor(CFG["presence"])
        self.alerts = AlertManager(CFG["alert"])

        self.hud = HUD()
        self.logger = EventLogger(self.log_path)
        self.snapshots = SnapshotWriter(self.snapshots_dir)
        self.writer = VideoRecorder(self.out_video, self.source.fps, (self.width, self.height))

        self.fps_ema = float(self.source.fps)
        self._last_time = time.perf_counter()
        self._next_tick = time.perf_counter()
        self.frame_no = 0
        self.last_t = 0.0
        self.event_counts: Counter = Counter()
        self.events: deque = deque(maxlen=100)
        self.history: deque = deque(maxlen=900)
        self.latest_jpeg: Optional[bytes] = None
        self.latest_frame: Optional[np.ndarray] = None
        self.state: dict = {"t": 0.0, "idx": 0, "driving": self.driving, "alerts": {"top": None, "system": []}}

    # ------------------------------------------------------------------ controls
    def toggle_driving(self) -> None:
        self.driving = not self.driving
        self.emergency.reset()

    def calibrate(self) -> None:
        self.fatigue.start_calibration()
        self.face_analyzer.reset_calibration()

    def acknowledge(self) -> None:
        self.emergency.acknowledge(self.last_t)

    def set_paused(self, paused: bool) -> None:
        self.paused = paused
        self._next_tick = time.perf_counter()

    # ------------------------------------------------------------------- pipeline
    def step(self) -> Optional[StepResult]:
        if self.paused or self.closed:
            return None

        frame, t, idx = self.source.read()
        if frame is None:
            return None
        self.last_t = t

        quality_raw = self.quality.analyze(frame)

        # Raw frame first; enhanced frame only as a detection fallback.
        face = self.face_analyzer.process(frame)
        detect_frame = frame
        if not face.detected and quality_raw.enhanced is not None:
            face = self.face_analyzer.process(quality_raw.enhanced)
            detect_frame = quality_raw.enhanced

        quality_result = (
            self.quality.refine(frame, face.bbox) if face.detected else quality_raw
        )
        hand = self.hand_analyzer.process(detect_frame)
        objects = self.object_analyzer.process(detect_frame, idx, face)

        # rPPG always uses the raw frame.
        self.rppg.update(t, frame, face, quality_result)
        fatigue_state = self.fatigue.update(t, face, quality_result)
        vitals_state = self.vitals.update(t)
        presence_state = self.presence.update(t, face, quality_result)

        calibrating = (
            self.face_analyzer.pose_calibrating or self.fatigue.calibrating
        )
        if calibrating:
            distraction_state = DistractionState()
            behavior_state = BehaviorState()
            emergency_state = EmergencyState()
            self.emergency.reset()
        else:
            distraction_state = self.distraction.update(t, face, quality_result)
            behavior_state = self.behavior.update(
                t, face, hand, objects, quality_result
            )
            emergency_state = self.emergency.update(
                t,
                face,
                hand,
                quality_result,
                self.driving,
                fatigue_state,
                vitals_state,
            )

        events = self._build_events(
            face,
            fatigue_state,
            distraction_state,
            behavior_state,
            vitals_state,
            presence_state,
            emergency_state,
        )
        system_events = []
        if quality_result.score < CFG["quality"]["suspend_below"]:
            system_events.append(
                AlertEvent(
                    "quality",
                    2,
                    "环境光不足/图像质量差",
                    f"Q {quality_result.score:.0f}",
                )
            )

        alert_state = self.alerts.update(t, events, system_events)

        now = time.perf_counter()
        inst_fps = 1.0 / max(1e-6, now - self._last_time)
        self._last_time = now
        self.fps_ema = 0.9 * self.fps_ema + 0.1 * inst_fps

        ctx = HudContext(
            face=face,
            hand=hand,
            objects=objects,
            quality=quality_result,
            fatigue=fatigue_state,
            distraction=distraction_state,
            behavior=behavior_state,
            vitals=vitals_state,
            emergency=emergency_state,
            alerts=alert_state,
            fps=self.fps_ema,
            driving=self.driving,
            calibrating=calibrating,
        )
        annotated = self.hud.draw(frame, ctx)
        self.writer.write(annotated)

        if alert_state.changed and alert_state.top is not None:
            top = alert_state.top
            self.event_counts[top.key] += 1
            self.logger.log(t, top.key, top.level, top.message, top.evidence)
            if top.level >= 2:
                self.snapshots.save(annotated, t, top.key)
            self.events.appendleft(
                {
                    "t": round(t, 2),
                    "key": top.key,
                    "level": top.level,
                    "message": top.message,
                    "evidence": top.evidence,
                }
            )
            if self.beep and top.level >= CFG["alert"]["sound_min_level"]:
                sys.stdout.write("\a")
                sys.stdout.flush()

        state = self._state_dict(
            t,
            idx,
            self.driving,
            face,
            quality_result,
            fatigue_state,
            distraction_state,
            behavior_state,
            vitals_state,
            presence_state,
            emergency_state,
            alert_state,
            calibrating,
        )
        state["fps"] = round(float(self.fps_ema), 1)
        self.state = state

        if not self.history or t - self.history[-1]["t"] >= 0.2:
            self.history.append(
                {
                    "t": round(t, 2),
                    "fatigue": round(float(fatigue_state.score), 1),
                    "perclos": round(float(fatigue_state.perclos), 3),
                    "ear": round(float(face.ear), 3),
                    "hr": round(float(vitals_state.hr), 1) if vitals_state.valid else None,
                    "quality": round(float(quality_result.score), 1),
                }
            )

        ok, buf = cv2.imencode(
            ".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 80]
        )
        if ok:
            self.latest_jpeg = buf.tobytes()
        self.latest_frame = annotated
        self.frame_no += 1

        if self.realtime:
            self._next_tick += 1.0 / max(self.source.fps, 1.0)
            delay = self._next_tick - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            else:
                self._next_tick = time.perf_counter()

        return StepResult(frame=annotated, state=state, t=t, idx=idx)

    # -------------------------------------------------------------------- helpers
    def _build_events(
        self,
        face,
        fatigue_state,
        distraction_state,
        behavior_state,
        vitals_state,
        presence_state,
        emergency_state,
    ):
        events = []
        if emergency_state.level > 0:
            events.append(
                AlertEvent(
                    "emergency",
                    emergency_state.level,
                    emergency_state.message,
                    emergency_state.evidence,
                )
            )
        if presence_state.level > 0:
            events.append(
                AlertEvent(
                    "face_lost",
                    presence_state.level,
                    presence_state.message,
                    f"丢失 {presence_state.duration:.1f}s",
                )
            )
        if fatigue_state.level > 0:
            events.append(
                AlertEvent(
                    "fatigue",
                    fatigue_state.level,
                    fatigue_state.message,
                    fatigue_state.evidence,
                )
            )
        if behavior_state.phone_level > 0:
            events.append(
                AlertEvent(
                    "phone",
                    behavior_state.phone_level,
                    "打电话",
                    behavior_state.evidence,
                )
            )
        if distraction_state.level > 0:
            events.append(
                AlertEvent(
                    "distraction",
                    distraction_state.level,
                    distraction_state.message,
                    distraction_state.evidence,
                )
            )
        if behavior_state.drink_suspected:
            events.append(
                AlertEvent("drinking", 1, "疑似喝水", behavior_state.evidence)
            )
        if behavior_state.smoke_suspected:
            events.append(
                AlertEvent("smoking", 1, "疑似抽烟", behavior_state.evidence)
            )
        if vitals_state.abnormal:
            events.append(
                AlertEvent(
                    "hr_abnormal",
                    1,
                    "心率异常（参考）",
                    f"{vitals_state.hr:.0f} bpm",
                )
            )
        return events

    @staticmethod
    def _state_dict(
        t,
        idx,
        driving,
        face,
        quality,
        fatigue,
        distraction,
        behavior,
        vitals,
        presence,
        emergency,
        alert_state,
        calibrating,
    ) -> dict:
        top = alert_state.top
        return {
            "t": round(float(t), 2),
            "idx": int(idx),
            "driving": bool(driving),
            "quality": {
                "score": round(float(quality.score), 1),
                "luma": round(float(quality.luma), 1),
                "over": round(float(quality.over_ratio), 3),
                "under": round(float(quality.under_ratio), 3),
            },
            "face": {
                "detected": bool(face.detected),
                "ear": round(float(face.ear), 3),
                "mar": round(float(face.mar), 3),
                "yaw": round(float(face.yaw), 1),
                "pitch": round(float(face.pitch), 1),
                "roll": round(float(face.roll), 1),
                "gaze": face.gaze_zone,
            },
            "fatigue": {
                "level": int(fatigue.level),
                "score": round(float(fatigue.score), 1),
                "perclos": round(float(fatigue.perclos), 3),
                "closed": round(float(fatigue.closed_duration), 1),
                "blinks": int(fatigue.blink_count),
                "yawns": int(fatigue.yawn_count),
                "nods": int(fatigue.nod_count),
                "message": fatigue.message,
            },
            "distraction": {
                "level": int(distraction.level),
                "duration": round(float(distraction.duration), 1),
                "gaze": distraction.gaze_zone,
                "message": distraction.message,
            },
            "behavior": {
                "phone": int(behavior.phone_level),
                "drink": bool(behavior.drink_suspected),
                "smoke": bool(behavior.smoke_suspected),
                "message": behavior.message,
            },
            "vitals": {
                "hr": round(float(vitals.hr), 1),
                "sqi": round(float(vitals.sqi), 3),
                "valid": bool(vitals.valid),
                "abnormal": bool(vitals.abnormal),
            },
            "presence": {
                "level": int(presence.level),
                "duration": round(float(presence.duration), 1),
            },
            "emergency": {
                "level": int(emergency.level),
                "still": round(float(emergency.still_duration), 1),
                "risks": emergency.risks,
                "message": emergency.message,
            },
            "alerts": {
                "top": (
                    {
                        "key": top.key,
                        "level": top.level,
                        "message": top.message,
                        "evidence": top.evidence,
                    }
                    if top is not None
                    else None
                ),
                "system": [
                    {"key": e.key, "level": e.level, "message": e.message}
                    for e in alert_state.system
                ],
            },
            "calibrating": bool(calibrating),
        }

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        try:
            self.source.release()
        finally:
            self.face_analyzer.close()
            self.hand_analyzer.close()
            self.writer.close()
            self.logger.close()
