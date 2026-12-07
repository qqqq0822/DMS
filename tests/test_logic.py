"""Lightweight logic tests (no camera, no video needed).

Run:  ~/.venvs/dms/bin/python tests/test_logic.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import CFG  # noqa: E402
from logic.alert_manager import AlertEvent, AlertManager  # noqa: E402
from logic.behavior import BehaviorEstimator  # noqa: E402
from logic.distraction import DistractionEstimator  # noqa: E402
from logic.emergency import EmergencyEstimator  # noqa: E402
from logic.fatigue import FatigueEstimator, FatigueState  # noqa: E402
from logic.vitals import VitalsState  # noqa: E402
from perception.face import FaceResult  # noqa: E402
from perception.hands import HandResult  # noqa: E402
from perception.objects import ObjectResult  # noqa: E402
from perception.quality import QualityAnalyzer, QualityResult  # noqa: E402

Q = QualityResult(score=100.0)
FPS = 30.0
DT = 1.0 / FPS


def mk_face(
    ear=0.30,
    mar=0.10,
    yaw=0.0,
    pitch=0.0,
    roll=0.0,
    gaze="front",
    head_delta=0.0,
    face_shift=0.0,
    landmarks=None,
) -> FaceResult:
    return FaceResult(
        detected=True,
        landmarks=landmarks,
        bbox=(100, 100, 200, 200),
        ear=ear,
        mar=mar,
        yaw=yaw,
        pitch=pitch,
        roll=roll,
        gaze_zone=gaze,
        face_width=100.0,
        head_delta=head_delta,
        face_shift=face_shift,
    )


def test_fatigue() -> None:
    cfg = {
        **CFG["eye"],
        "mar_yawn": CFG["mouth"]["mar_yawn"],
        "yawn_min_sec": CFG["mouth"]["yawn_min_sec"],
        "yawn_window_sec": CFG["mouth"]["yawn_window_sec"],
        "suspend_below": 30,
    }
    est = FatigueEstimator(cfg)
    t = 0.0
    for _ in range(120):  # open eyes during calibration
        est.update(t, mk_face(ear=0.30), Q)
        t += DT
    assert not est.calibrating, "calibration should finish"

    state = None
    for _ in range(60):  # 2 s closed
        state = est.update(t, mk_face(ear=0.10), Q)
        t += DT
    assert state is not None and state.level >= 2, state

    for _ in range(60):  # 4 s total closed
        state = est.update(t, mk_face(ear=0.10), Q)
        t += DT
    assert state is not None and state.level == 3, state
    print("fatigue ok", state.level, round(state.closed_duration, 2))


def test_distraction() -> None:
    est = DistractionEstimator({**CFG["head"], "suspend_below": 30})
    t = 0.0
    state = None
    for _ in range(60):  # 2 s looking away
        state = est.update(t, mk_face(yaw=35.0), Q)
        t += DT
    assert state is not None and state.level >= 1, state

    for _ in range(60):  # 4 s total
        state = est.update(t, mk_face(yaw=35.0), Q)
        t += DT
    assert state is not None and state.level >= 2, state
    print("distraction ok", state.level, round(state.duration, 2))


def test_emergency() -> None:
    est = EmergencyEstimator({**CFG["emergency"], **CFG["motion"]})
    fatigue = FatigueState(closed_duration=5.0)
    vitals = VitalsState(valid=False)
    hand = HandResult(detected=False)
    t = 0.0
    state = None
    for _ in range(int(25 * FPS)):
        state = est.update(
            t,
            mk_face(pitch=30.0, ear=0.10),
            hand,
            Q,
            True,
            fatigue,
            vitals,
        )
        t += DT
    assert state is not None and state.level == 2, state

    for _ in range(int(8 * FPS)):
        state = est.update(
            t,
            mk_face(pitch=30.0, ear=0.10),
            hand,
            Q,
            True,
            fatigue,
            vitals,
        )
        t += DT
    assert state is not None and state.level == 3, state
    print("emergency ok", state.level, round(state.still_duration, 1))


def test_phone() -> None:
    lm = np.zeros((478, 2), dtype=np.float32)
    lm[234] = (100.0, 100.0)  # right ear
    lm[454] = (200.0, 100.0)  # left ear
    lm[13] = (150.0, 150.0)
    lm[14] = (150.0, 155.0)
    face = mk_face(landmarks=lm)
    hand = HandResult(
        detected=True,
        landmarks=np.zeros((21, 2), dtype=np.float32),
        wrist=np.array([100.0, 100.0], dtype=np.float32),
        index_tip=np.array([100.0, 100.0], dtype=np.float32),
        middle_tip=np.array([100.0, 100.0], dtype=np.float32),
    )
    est = BehaviorEstimator(
        {
            "phone": CFG["phone"],
            "behavior": CFG["behavior"],
            "suspend_below": 30,
        }
    )
    t = 0.0
    state = None
    for _ in range(70):  # 2.3 s hand at ear
        state = est.update(t, face, hand, ObjectResult(), Q)
        t += DT
    assert state is not None and state.phone_level == 2, state
    print("phone ok", state.phone_level, round(state.phone_duration, 2))


def test_alert_priority() -> None:
    mgr = AlertManager(CFG["alert"])
    state = mgr.update(
        1.0,
        [
            AlertEvent("fatigue", 2, "fatigue"),
            AlertEvent("emergency", 3, "emergency"),
        ],
        [],
    )
    assert state.top is not None and state.top.key == "emergency", state.top
    print("alert priority ok", state.top.key)


def test_quality_refine() -> None:
    path = ROOT / "data" / "portrait.jpg"
    if not path.exists():
        print("quality refine skipped (no portrait)")
        return
    img = cv2.imread(str(path))
    analyzer = QualityAnalyzer(CFG["quality"])
    full = analyzer.analyze(img)
    face = analyzer.refine(img, (304, 102, 501, 348))
    assert face.score >= full.score, (full.score, face.score)
    print("quality refine ok", round(full.score, 1), "->", round(face.score, 1))


def main() -> int:
    test_fatigue()
    test_distraction()
    test_emergency()
    test_phone()
    test_alert_priority()
    test_quality_refine()
    print("ALL TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
