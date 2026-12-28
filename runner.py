"""Reusable DMS pipeline runner shared by the CLI and the web dashboard."""

from __future__ import annotations

import sys
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from config import CFG
from dms_io.recorder import EventLogger, SnapshotWriter, VideoRecorder
from dms_io.source import FrameSource
from dms_io.browser_camera import BrowserCamera
from logic.alert_manager import AlertEvent, AlertManager
from logic.behavior import BehaviorEstimator, BothHandsReminder, box_distance
from logic.distraction import DistractionEstimator, DistractionState
from logic.emergency import EmergencyEstimator, EmergencyState
from logic.fatigue import FatigueEstimator
from logic.presence import PresenceMonitor
from logic.vitals import VitalsEstimator
from perception.face import FaceAnalyzer
from perception.hands import HandAnalyzer
from perception.objects import ObjectAnalyzer
from perception.pose import PoseAnalyzer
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
        record_dir: Path | None = None,
        driver_lock=None,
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

        self.source = source if isinstance(source, BrowserCamera) else FrameSource(
            source, width=self.width, height=self.height, loop=loop,
            automatic=width is None and height is None,
        )
        self.width, self.height = self.source.width, self.source.height
        self.out_video = resolve(output or CFG["output"]["video"])
        self.events_dir = resolve(CFG["output"]["events_dir"])
        self.snapshots_dir = resolve(CFG["output"]["snapshots_dir"])
        self.log_path = self.events_dir / f"events_{time.strftime('%Y%m%d_%H%M%S')}.csv"
        if record_dir is not None:
            self.events_dir = record_dir
            self.snapshots_dir = record_dir / "snapshots"
            self.log_path = record_dir / "events.csv"

        self.quality = QualityAnalyzer(CFG["quality"])

        # YOLO/CUDA must be warmed up before MediaPipe creates its EGL context.
        self.object_analyzer = ObjectAnalyzer(CFG["objects"])
        if self.object_analyzer.enabled:
            self.object_analyzer.process(
                np.zeros((self.height, self.width, 3), dtype=np.uint8), 0
            )

        self.face_analyzer = FaceAnalyzer(driver_lock)
        self.face_analyzer.pose_calib_frames = max(10, round(3 * self.source.fps))
        self.hand_analyzer = HandAnalyzer()
        self.pose_analyzer = PoseAnalyzer(CFG["pose_interval"])
        self._reset_metrics()

        self.hud = HUD()
        self.logger = EventLogger(self.log_path)
        self.snapshots = SnapshotWriter(self.snapshots_dir)
        self.writer = (None if isinstance(self.source, BrowserCamera) else
                       VideoRecorder(self.out_video, self.source.fps, (self.width, self.height)))
        self._workers = ThreadPoolExecutor(max_workers=3, thread_name_prefix="dms")
        self._write_pending = None
        self.fps_ema = float(self.source.fps)
        self._frame_times = deque(maxlen=31)
        self._next_tick = time.perf_counter()
        self.frame_no = 0
        self.processing_ms = 0.0
        self.last_t = 0.0
        self.event_counts: Counter = Counter()
        self.events: deque = deque(maxlen=100)
        self.history: deque = deque(maxlen=900)
        self.latest_jpeg: Optional[bytes] = None
        self.latest_frame: Optional[np.ndarray] = None
        self.state: dict = {"t": 0.0, "idx": 0, "driving": self.driving, "alerts": {"top": None, "system": []}}

    def _reset_metrics(self):
        self.rppg = RPPG(CFG["rppg"], self.source.fps)

        fatigue_cfg = {
            **CFG["eye"],
            "nod": CFG["nod"],
            "mar_yawn": CFG["mouth"]["mar_yawn"],
            "yawn_min_sec": CFG["mouth"]["yawn_min_sec"],
            "yawn_window_sec": CFG["mouth"]["yawn_window_sec"],
            "yawn_count_alert": CFG["mouth"].get("yawn_count_alert", 3),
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
        self.last_hr_estimate = None
        self.both_hands = BothHandsReminder()
        self.emergency = EmergencyEstimator({**CFG["emergency"], **CFG["motion"]})
        self.presence = PresenceMonitor(CFG["presence"])
        self.alerts = AlertManager(CFG["alert"])

    def change_driver(self, driver, run_id, log_path):
        # Segment switch (driver change / archive split): keep cumulative session
        # yawn/nod totals so on-screen counters do not reset to 0 mid-session.
        prev_nods = self.fatigue.nod.total
        prev_yawns = self.fatigue.yawn.total
        prev_side_count = getattr(self.distraction, "side_total", 0)
        logger = EventLogger(log_path)
        self.logger.close()
        self.logger, self.log_path = logger, log_path
        self.driver, self.run_id = driver, run_id
        self.identity_status = "已自动识别" if driver else "陌生驾驶员"
        self.events.clear()
        self.history.clear()
        self.event_counts.clear()
        self.face_analyzer.reset_calibration()
        self.face_analyzer.prev_raw_pose = self.face_analyzer.prev_centroid = None
        self.face_analyzer.ema_ear = self.face_analyzer.ema_mar = None
        self._reset_metrics()
        self.fatigue.nod.total = prev_nods
        self.fatigue.yawn.total = prev_yawns
        self.distraction.side_total = prev_side_count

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
        self._frame_times.clear()

    def _flush_video(self):
        if self._write_pending is not None:
            pending, self._write_pending = self._write_pending, None
            pending.result()

    # ------------------------------------------------------------------- pipeline
    def step(self) -> Optional[StepResult]:
        if self.paused or self.closed:
            return None

        started = time.perf_counter()
        frame, t, idx = self.source.read()
        if frame is None:
            self._flush_video()
            return None
        self.last_t = t

        # Raw frame first; enhanced frame only as a detection fallback.
        face = self.face_analyzer.process(frame, t)
        detect_frame = frame
        if not face.detected:
            quality_result = self.quality.analyze(frame)
            if quality_result.enhanced is not None:
                detect_frame = quality_result.enhanced
                face = self.face_analyzer.process(detect_frame, t)

        # Independent trackers read the same image. Join before drawing or
        # starting another frame so no tracker receives out-of-order input.
        hand_job = self._workers.submit(self.hand_analyzer.process, detect_frame, face)
        pose_job = self._workers.submit(self.pose_analyzer.process, detect_frame, idx, t)
        if face.detected:
            quality_result = self.quality.refine(frame, face.bbox)
        objects = self.object_analyzer.process(detect_frame, idx, face)

        # rPPG always uses the raw frame. Non-critical: never let a signal
        # filtering error abort the frame before behavior HUD / overlay update.
        try:
            self.rppg.update(t, frame, face, quality_result)
        except Exception as exc:
            self._rppg_errors = getattr(self, "_rppg_errors", 0) + 1
            if self._rppg_errors == 1 or self._rppg_errors % 100 == 0:
                print(f"[rppg] update skipped ({self._rppg_errors}x): {exc}")
        vitals_state = self.vitals.update(t)
        if not face.detected:
            self.last_hr_estimate = None
        if vitals_state.valid:
            stamp = self.rppg.result.t if self.rppg.result.t > 0 else self.rppg.last_est
            self.last_hr_estimate = {"t": round(stamp, 2), "hr": round(vitals_state.hr)}
        lock = self.face_analyzer.driver_lock
        hand = hand_job.result()
        body = pose_job.result()
        self.object_analyzer.refine_gestures(detect_frame, idx, face, hand, body)
        eye_ear = None
        vessel_cover = pose_obscured = False
        if face.detected and face.landmarks is not None:
            for vessel in (objects.cup, objects.bottle):
                if vessel is None:
                    continue
                x1, y1, x2, y2 = vessel.box
                mouth = face.landmarks[[13, 14]].mean(axis=0)
                if box_distance(vessel, mouth) < .15 * face.face_width:
                    vessel_cover = True
                    # Head pose depends on the nose and eye landmarks.
                    pose_obscured |= any(box_distance(vessel, point) == 0
                                         for point in face.landmarks[[1, 33, 133, 263, 362]])
                right, left = face.landmarks[[33, 263]]
                covered = [x1 <= x <= x2 and y1 <= y <= y2 for x, y in (right, left)]
                if covered[0] != covered[1]:
                    eye_ear = face.ear_left if covered[0] else face.ear_right
        if vessel_cover and hasattr(lock, "note_occlusion"):
            lock.note_occlusion(t)
        pending = getattr(lock, "pending", False)
        if pending:
            self.presence = PresenceMonitor(CFG["presence"])
        presence_state = self.presence.update(t, face, quality_result)
        fatigue_state = self.fatigue.update(
            t, face, quality_result, pose_ready=not self.face_analyzer.pose_calibrating,
            eye_ear=eye_ear,
        )

        calibrating = (
            self.face_analyzer.pose_calibrating or self.fatigue.calibrating
        )
        behavior_state = self.behavior.update(
            t, face, hand, objects, quality_result, body, pose_ready=not calibrating
        )
        if calibrating or pending:
            self.distraction.reset_transient()
            distraction_state = DistractionState(side_count=self.distraction.side_total)
            emergency_state = EmergencyState()
            self.emergency.reset()
        else:
            if pose_obscured:
                self.distraction.reset_transient()
                distraction_state = DistractionState(side_count=self.distraction.side_total)
            else:
                distraction_state = self.distraction.update(t, face, quality_result)
            emergency_state = self.emergency.update(
                t,
                face,
                hand,
                quality_result,
                self.driving,
                fatigue_state,
                vitals_state,
                body,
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
        if self.both_hands.update(t, hand.count, self.driving):
            system_events.append(AlertEvent("both_hands", 1, "双手请勿离开方向盘！", "双手持续入镜"))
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
        self._frame_times.append(now)
        if len(self._frame_times) > 1:
            self.fps_ema = (len(self._frame_times) - 1) / max(1e-6, now - self._frame_times[0])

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
        if isinstance(self.source, BrowserCamera) and self.source.remote:
            self.source.overlay = self.hud.remote_overlay(ctx, self.source.read_sequence)
        annotated = self.hud.draw(frame, ctx)
        self._flush_video()
        if self.writer:
            self._write_pending = self._workers.submit(self.writer.write, annotated)

        if alert_state.changed and alert_state.top is not None:
            top = alert_state.top
            self.event_counts[top.key] += 1
            self.logger.log(t, top.key, top.level, top.message, top.evidence)
            if top.level >= 2 and self.writer:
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
        state["face"]["profile_check"] = self.face_analyzer.driver_lock is not None
        state["face"]["checking"] = pending
        if pose_obscured:
            state["face"]["gaze"] = "occluded"
        state["face"]["unknown"] = face.detected and getattr(lock, "unknown", False)
        state["vitals"]["last_estimate"] = self.last_hr_estimate
        state["vitals"]["regions"] = self.rppg.result.regions
        try:
            state["vitals"]["wave"] = self.rppg.waveform_view()
        except Exception:
            state["vitals"]["wave"] = None
        if not face.detected or pose_obscured:
            state["face"]["gx"] = None
            state["face"]["gy"] = None
        state["behavior"]["hands"] = hand.count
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
            ".jpg", self.hud.preview if self.hud.preview is not None else annotated,
            [int(cv2.IMWRITE_JPEG_QUALITY), 55 if getattr(self.source, "remote", False) else 85]
        )
        if ok:
            self.latest_jpeg = buf.tobytes()
        self.latest_frame = annotated
        self.frame_no += 1
        self.processing_ms = (time.perf_counter() - started) * 1000

        if self.realtime and self.source.is_video:
            # Keep the original timebase across slow frames, but avoid a
            # prolonged burst of catch-up frames after a long system stall.
            self._next_tick += 1.0 / max(self.source.fps, 1.0)
            delay = self._next_tick - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            elif delay < -0.5:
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
                    behavior_state.message,
                    behavior_state.evidence,
                    tag="play" if behavior_state.playing_phone else "call",
                )
            )
        if distraction_state.level > 0:
            events.append(
                AlertEvent(
                    "distraction",
                    distraction_state.level,
                    distraction_state.message,
                    distraction_state.evidence,
                    tag=distraction_state.alert_tag,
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
                # Egocentric gaze direction in degrees: gx > 0 = driver right,
                # gy > 0 = downward (combines head pose + eye-iris offset).
                "gx": round(-float(face.yaw) - float(np.clip(100.0 * float(getattr(face, "gaze_dx", 0.0) or 0.0), -22.0, 22.0)), 1),
                "gy": round(float(face.pitch) + float(np.clip(70.0 * float(getattr(face, "gaze_dy", 0.0) or 0.0), -15.0, 20.0)), 1),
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
                "side": distraction.side,
                "side_count": int(distraction.side_count),
            },
            "behavior": {
                "phone": int(behavior.phone_level),
                "looking_phone": bool(behavior.looking_phone),
                "playing_phone": bool(behavior.playing_phone),
                "calling": bool(behavior.calling),
                "evidence": behavior.evidence,
                "drink": bool(behavior.drink_suspected),
                "smoke": bool(behavior.smoke_suspected),
                "message": behavior.message,
            },
            "vitals": {
                "message": vitals.message,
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
                        "tag": top.tag,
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
            self._workers.shutdown(wait=True)
            self._flush_video()
        finally:
            self.face_analyzer.close()
            self.hand_analyzer.close()
            self.pose_analyzer.close()
            if self.writer:
                self.writer.close()
            self.logger.close()
