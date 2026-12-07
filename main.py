"""DMS demo entry point.

Run from the project directory:
    python main.py --source data/demo.mp4 --no-show
or, with a display:
    python main.py --source data/demo.mp4 --show

Keys (when --show is used):
    q / Esc  quit
    d        toggle driving / parked
    a        acknowledge an emergency alarm
    c        start 3-second eye-baseline calibration
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from pathlib import Path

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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DMS local demo")
    parser.add_argument("--source", default=None, help="camera index, video path or RTSP URL")
    parser.add_argument("--output", default=None, help="annotated output video path")
    parser.add_argument("--show", dest="show", action="store_true", help="show a live window")
    parser.add_argument("--no-show", dest="show", action="store_false", help="write video only")
    parser.set_defaults(show=False)
    parser.add_argument("--no-loop", action="store_true", help="do not loop video files")
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--height", type=int, default=None)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--start-parked", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    src_cfg = CFG["source"]
    width = args.width or src_cfg["width"]
    height = args.height or src_cfg["height"]

    source = args.source if args.source is not None else src_cfg["path"]
    if isinstance(source, str):
        if source.isdigit():
            source = int(source)
        elif not source.startswith(("rtsp://", "http://", "https://")):
            source = str(resolve(source))

    try:
        source_obj = FrameSource(
            source, width=width, height=height, loop=not args.no_loop
        )
    except Exception as exc:
        print(f"[error] {exc}")
        print(f"请把演示视频放到 {resolve(src_cfg['path'])}，或用 --source 指定。")
        return 1

    out_video = resolve(args.output or CFG["output"]["video"])
    events_dir = resolve(CFG["output"]["events_dir"])
    snapshots_dir = resolve(CFG["output"]["snapshots_dir"])
    log_path = events_dir / f"events_{time.strftime('%Y%m%d_%H%M%S')}.csv"

    quality = QualityAnalyzer(CFG["quality"])

    # Order matters in WSL: initialise YOLO/CUDA and run one inference BEFORE
    # MediaPipe creates its EGL context. The reverse order segfaults inside
    # torch's first inference (MediaPipe + torch GL/CUDA context conflict).
    object_analyzer = ObjectAnalyzer(CFG["objects"])
    if object_analyzer.enabled:
        print("[dms] warming up YOLO/CUDA before MediaPipe...")
        object_analyzer.process(
            np.zeros((height, width, 3), dtype=np.uint8), 0
        )

    face_analyzer = FaceAnalyzer()
    hand_analyzer = HandAnalyzer()
    rppg = RPPG(CFG["rppg"], source_obj.fps)

    fatigue_cfg = {
        **CFG["eye"],
        "mar_yawn": CFG["mouth"]["mar_yawn"],
        "yawn_min_sec": CFG["mouth"]["yawn_min_sec"],
        "yawn_window_sec": CFG["mouth"]["yawn_window_sec"],
        "suspend_below": CFG["quality"]["suspend_below"],
    }
    fatigue = FatigueEstimator(fatigue_cfg)

    distraction_cfg = {
        **CFG["head"],
        "suspend_below": CFG["quality"]["suspend_below"],
    }
    distraction = DistractionEstimator(distraction_cfg)

    behavior = BehaviorEstimator(
        {
            "phone": CFG["phone"],
            "behavior": CFG["behavior"],
            "suspend_below": CFG["quality"]["suspend_below"],
        }
    )
    vitals = VitalsEstimator(rppg)
    emergency = EmergencyEstimator({**CFG["emergency"], **CFG["motion"]})
    presence = PresenceMonitor(CFG["presence"])
    alerts = AlertManager(CFG["alert"])

    hud = HUD()
    logger = EventLogger(log_path)
    snapshots = SnapshotWriter(snapshots_dir)
    writer = VideoRecorder(out_video, source_obj.fps, (width, height))

    driving = not args.start_parked
    show = args.show
    fps_ema = float(source_obj.fps)
    last_time = time.perf_counter()
    frame_no = 0
    event_counts: Counter = Counter()

    print(
        f"[dms] source={source} fps={source_obj.fps:.1f} "
        f"size={width}x{height} driving={driving}"
    )
    print(f"[dms] output={out_video}")
    print(f"[dms] event log={log_path}")

    try:
        while True:
            frame, t, idx = source_obj.read()
            if frame is None:
                break

            quality_raw = quality.analyze(frame)

            # Prefer the raw frame: CLAHE/gamma changes landmark geometry and can
            # make an open eye look closed (or vice versa). Only fall back to the
            # enhanced frame when raw detection fails.
            face = face_analyzer.process(frame)
            detect_frame = frame
            if not face.detected and quality_raw.enhanced is not None:
                face = face_analyzer.process(quality_raw.enhanced)
                detect_frame = quality_raw.enhanced

            # Score the face ROI for alert gating; the full-frame score was only
            # used to decide whether an enhanced fallback is available.
            quality_result = (
                quality.refine(frame, face.bbox) if face.detected else quality_raw
            )
            hand = hand_analyzer.process(detect_frame)
            objects = object_analyzer.process(detect_frame, idx, face)

            # rPPG must use the raw frame: enhancement distorts the colour signal.
            rppg.update(t, frame, face, quality_result)

            fatigue_state = fatigue.update(t, face, quality_result)
            vitals_state = vitals.update(t)
            presence_state = presence.update(t, face, quality_result)

            calibrating = (
                face_analyzer.pose_calibrating or fatigue.calibrating
            )
            if calibrating:
                # Do not judge behaviour against uncalibrated baselines.
                distraction_state = DistractionState()
                behavior_state = BehaviorState()
                emergency_state = EmergencyState()
                emergency.reset()
            else:
                distraction_state = distraction.update(t, face, quality_result)
                behavior_state = behavior.update(
                    t, face, hand, objects, quality_result
                )
                emergency_state = emergency.update(
                    t,
                    face,
                    hand,
                    quality_result,
                    driving,
                    fatigue_state,
                    vitals_state,
                )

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
                    AlertEvent(
                        "drinking", 1, "疑似喝水", behavior_state.evidence
                    )
                )
            if behavior_state.smoke_suspected:
                events.append(
                    AlertEvent(
                        "smoking", 1, "疑似抽烟", behavior_state.evidence
                    )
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

            alert_state = alerts.update(t, events, system_events)

            now = time.perf_counter()
            inst_fps = 1.0 / max(1e-6, now - last_time)
            last_time = now
            fps_ema = 0.9 * fps_ema + 0.1 * inst_fps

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
                fps=fps_ema,
                driving=driving,
                calibrating=calibrating,
            )
            frame = hud.draw(frame, ctx)
            writer.write(frame)

            if alert_state.changed and alert_state.top is not None:
                top = alert_state.top
                event_counts[top.key] += 1
                logger.log(t, top.key, top.level, top.message, top.evidence)
                if top.level >= 2:
                    snapshots.save(frame, t, top.key)
                if top.level >= CFG["alert"]["sound_min_level"]:
                    sys.stdout.write("\a")
                    sys.stdout.flush()

            if show:
                try:
                    cv2.imshow("DMS Demo", frame)
                    key = cv2.waitKey(1) & 0xFF
                except cv2.error:
                    print("[dms] 无法打开窗口（无显示环境），请改用 --no-show")
                    show = False
                    key = 255
                if key in (27, ord("q")):
                    break
                if key == ord("d"):
                    driving = not driving
                    emergency.reset()
                    print(f"[demo] driving={driving}")
                elif key == ord("a"):
                    emergency.acknowledge(t)
                elif key == ord("c"):
                    fatigue.start_calibration()
                    face_analyzer.reset_calibration()
                    print("[demo] calibration started")

            frame_no += 1
            if args.max_frames and frame_no >= args.max_frames:
                break

    except KeyboardInterrupt:
        print("\n[dms] interrupted")
    finally:
        source_obj.release()
        face_analyzer.close()
        hand_analyzer.close()
        writer.close()
        logger.close()
        if show:
            cv2.destroyAllWindows()

    print(f"[dms] frames={frame_no}, events={dict(event_counts)}")
    print(f"[dms] event log: {log_path}")
    print(f"[dms] annotated video: {out_video}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
