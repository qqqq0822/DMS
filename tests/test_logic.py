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
from dms_io.source import output_size  # noqa: E402
from logic.alert_manager import AlertEvent, AlertManager  # noqa: E402
from logic.behavior import BehaviorEstimator, BothHandsReminder  # noqa: E402
from logic.distraction import DistractionEstimator  # noqa: E402
from logic.emergency import EmergencyEstimator  # noqa: E402
from logic.fatigue import FatigueEstimator, FatigueState  # noqa: E402
from logic.metrics import EyeWindow, NodDetector  # noqa: E402
from logic.vitals import VitalsState  # noqa: E402
from perception.face import FaceResult  # noqa: E402
from perception.hands import HandResult  # noqa: E402
from perception.objects import DetectedObject, ObjectResult  # noqa: E402
from perception.pose import UpperBody  # noqa: E402
from perception.rppg import RPPG  # noqa: E402
from perception.smoke_cue import mouth_prop, supports_tip  # noqa: E402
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
    gaze_dx=0.0,
    gaze_dy=0.0,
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
        gaze_dx=gaze_dx,
        gaze_dy=gaze_dy,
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
    for _ in range(70):
        state = est.update(t, face, hand, ObjectResult(), Q)
        t += DT
    assert state.phone_level == 0
    phone = ObjectResult(phone=prop(100, 110))
    for _ in range(70):
        state = est.update(t, face, hand, phone, Q)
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


def test_fatigue_interruption() -> None:
    for missing, quality in [(FaceResult(detected=False), Q), (mk_face(), QualityResult(score=5))]:
        est = FatigueEstimator({**CFG["eye"], **CFG["mouth"]})
        est.calibrating = False
        for i in range(61):
            state = est.update(i / FPS, mk_face(ear=0.1, mar=0.6, pitch=20), Q)
        assert state.level == 2
        assert est.update(2.1, missing, quality).level == 0
        state = est.update(7, mk_face(ear=0.1), Q)
        assert state.closed_duration == state.yawn_count == state.nod_count == state.level == 0
        assert est.update(12, mk_face(ear=0.1), Q).closed_duration == 0


def test_perclos_history() -> None:
    window = EyeWindow(2)
    for t, closed in [(0, True), (1, False), (1.1, False), (1.2, False)]:
        window.update(t, closed)
    assert window.update(2.5, False) == (2, 0.25)
    est = FatigueEstimator({**CFG["eye"], **CFG["mouth"]})
    est.calibrating = False
    for i in range(16 * 30 + 1):
        state = est.update(i / FPS, mk_face(ear=0.1 if i % 150 < 90 else 0.3), Q)
        if i == 150:
            assert state.level == 1 and abs(state.perclos - 0.6) < 0.01
        if i == 450:
            assert state.level == 3


def test_alert_escalation() -> None:
    mgr = AlertManager(CFG["alert"])
    reminder = AlertEvent("emergency", 1, "still")
    severe = AlertEvent("fatigue", 3, "closed")
    assert mgr.update(0, [reminder, severe], []).top == severe
    mgr.update(1, [], [])
    assert mgr.update(2, [reminder], []).top is None
    warning = AlertEvent("emergency", 2, "warning")
    assert mgr.update(2.1, [warning], []).top == warning


def test_hand_jitter() -> None:
    lm = np.zeros((478, 2), dtype=np.float32)
    lm[13] = lm[14] = p = np.array([150., 150.])
    face = mk_face(landmarks=lm)
    hand = HandResult(detected=True, landmarks=np.zeros((21, 2)), wrist=p, index_tip=p, middle_tip=p)
    est = BehaviorEstimator(CFG)
    for i in range(7):
        result = est.update(i / 10, face, hand if i % 2 == 0 else HandResult(detected=False), ObjectResult(), Q)
    assert result.smoke_contacts == 1 and not result.smoke_suspected


def prop(x, y):
    return DetectedObject(1, "prop", .9, (x-10, y-20, x+10, y+20), np.array([x, y]))


def gesture(objects, wrist=(150, 150), pitch=0, frames=45, pose_ready=True):
    lm = np.zeros((478, 2), dtype=np.float32)
    lm[13] = lm[14] = (150, 150)
    lm[234], lm[454] = (100, 100), (200, 100)
    face = mk_face(landmarks=lm, pitch=pitch)
    est = BehaviorEstimator(CFG)
    for i in range(frames):
        state = est.update(i / FPS, face, HandResult(), objects, Q, UpperBody((wrist,)),
                           pose_ready=pose_ready)
    return state


def test_screen():
    phone = ObjectResult(phone=prop(150, 220))
    # 手机入镜即可，不要求低头或手部接触。
    play = gesture(phone, (150, 220), 0)
    assert play.looking_phone and play.playing_phone and not play.calling and play.phone_level >= 1
    assert play.message == "玩手机"
    assert gesture(phone, (380, 420), 0).playing_phone
    # 截图 1：按脸宽 100 归一化，手机边缘距耳约 18，手机中心距耳约 68。
    foreground = DetectedObject(67, "cell phone", .61, (218, 40, 318, 210), np.array([268, 125]))
    assert gesture(ObjectResult(phone=foreground), (240, 150)).playing_phone
    assert gesture(ObjectResult(phone=prop(200, 110)), (205, 145)).calling
    assert not gesture(ObjectResult(), (150, 220), 18).phone_level


def test_play_phone_vs_call():
    from logic.alert_manager import AlertManager
    from logic.summary import _violations

    def base_hand(wrist_xy, lm_xy=None):
        arr = np.full((21, 2), lm_xy if lm_xy is not None else wrist_xy, dtype=np.float32)
        return HandResult(detected=True, landmarks=arr, wrist=np.array(wrist_xy, dtype=np.float32),
                          index_tip=np.array(wrist_xy, dtype=np.float32), middle_tip=np.array(wrist_xy, dtype=np.float32))

    lm = np.full((478, 2), 150.0, dtype=np.float32)
    lm[13] = lm[14] = (150, 150)
    lm[234], lm[454] = (100, 100), (200, 100)
    face = mk_face(landmarks=lm, pitch=0)
    phone = DetectedObject(67, "cell phone", .55, (140, 210, 162, 256), np.array([151, 233]))

    # 左手（second hand）拿手机在胸前、右手远离手机、头不低头 -> 判玩手机。
    second = base_hand((151, 230), (151, 230))
    first = base_hand((30, 40), (30, 40))
    hand = HandResult(detected=True, landmarks=first.landmarks, wrist=first.wrist,
                      index_tip=first.index_tip, middle_tip=first.middle_tip, second=second)
    est = BehaviorEstimator(CFG)
    t = 0.0
    for _ in range(15):  # 0.5 s >= 0.4 s confirm
        st = est.update(t, face, hand, ObjectResult(phone=phone), Q, UpperBody(()))
        t += DT
    assert st.playing_phone and st.phone_level == 1 and not st.calling, st

    # 纯 YOLO 漏检（无手机框）0.45s 不中断、计时不清零；随后到 2s 升 L2。
    for _ in range(13):  # ~0.43 s dropout (< phone_grace_sec 0.5)
        st = est.update(t, face, hand, ObjectResult(), Q, UpperBody(()))
        t += DT
    assert st.playing_phone and st.phone_level == 1
    for _ in range(60):
        st = est.update(t, face, hand, ObjectResult(phone=phone), Q, UpperBody(()))
        t += DT
    assert st.playing_phone and st.phone_level == 2

    # 手机贴耳 -> 切换为打电话，与玩手机互斥。
    call_phone = DetectedObject(67, "cell phone", .6, (88, 80, 114, 150), np.array([101, 115]))
    call_hand = base_hand((105, 120), (105, 120))
    for _ in range(40):  # 1.33 s >= call_confirm_sec 0.75
        st = est.update(t, face, call_hand, ObjectResult(phone=call_phone), Q, UpperBody(((105, 150),)))
        t += DT
    assert st.calling and not st.playing_phone and not st.looking_phone and st.message == "打电话", st

    # 方向冷却独立：左看 -> 右看同级立即切换且都进日志类别。
    mgr = AlertManager(CFG["alert"])
    left_ev = AlertEvent("distraction", 1, "向左看", tag="left")
    right_ev = AlertEvent("distraction", 1, "向右看", tag="right")
    s1 = mgr.update(0.0, [left_ev], [])
    assert s1.top.message == "向左看" and s1.changed
    # left 消失产生 left 的冷却；right 不受 left 冷却影响。
    mgr.update(0.5, [], [])
    s2 = mgr.update(0.6, [right_ev], [])
    assert s2.top is not None and s2.top.message == "向右看" and s2.changed

    # 总结护栏：未发生 distraction 时禁止出现“向左看/左右看”，发生 phone 时允许“玩手机”。
    assert _violations("途中向左看次数较多，建议避免左右看", set(), True)
    assert _violations("途中向左看，需保持注意力", {"distraction"}, True) == []
    assert _violations("有玩手机行为", {"phone"}, True) == []
    assert _violations("有玩手机行为", set(), True)


def test_side_look():
    est = DistractionEstimator({**CFG["head"], "suspend_below": 30})
    t = 0.0
    # 头不动、只用眼球向左瞟 (gaze_dx > 0 表示驾驶员左侧)。
    for _ in range(24):  # 0.8 s
        st = est.update(t, mk_face(yaw=0.0, pitch=0.0, gaze_dx=0.16), Q)
        t += DT
    assert st.level >= 1 and st.side == "left" and st.message == "向左看" and st.side_count == 1, st

    # 0.2 s 短暂回到正前方不清零正在进行的左看；超过 0.35 s 才结束片段。
    for _ in range(6):
        st = est.update(t, mk_face(yaw=0.0), Q)
        t += DT
    assert st.side == "left"
    for _ in range(12):  # 累计回落 > 0.35s
        st = est.update(t, mk_face(yaw=0.0), Q)
        t += DT
    assert st.level == 0 and st.side == ""

    # 向右转头 -> 向右看，累计次数变为 2。
    for _ in range(24):
        st = est.update(t, mk_face(yaw=-25.0), Q)
        t += DT
    assert st.side == "right" and "向右看" in st.message and st.side_count == 2, st

    # 人脸短暂丢失 / 校准挂起（reset_transient）保留累计左右看次数。
    for _ in range(30):
        st = est.update(t, FaceResult(detected=False), Q)
        t += DT
    assert st.side_count == 2 and st.side_count == est.side_total

    # 20 秒内左右交替多次 -> 触发“频繁左右张望”。
    est2 = DistractionEstimator({**CFG["head"], "suspend_below": 30})
    t2 = 0.0
    last = None
    saw_frequent = False
    for k in range(7):
        yaw = 24.0 if k % 2 == 0 else -24.0
        for _ in range(15):  # 每段 0.5s
            last = est2.update(t2, mk_face(yaw=yaw), Q)
            if last.side == "both" and last.message == "频繁左右张望" and last.level > 0:
                saw_frequent = True
            t2 += DT
        for _ in range(9):  # 段间回正 0.3s
            last = est2.update(t2, mk_face(yaw=0.0), Q)
            t2 += DT
    assert last.side_count >= 5 and saw_frequent, (last.side_count, saw_frequent)


def test_calibration_actions():
    phone = ObjectResult(phone=prop(150, 220))
    assert gesture(phone, (150, 220), 30, pose_ready=False).playing_phone
    assert gesture(ObjectResult(phone=prop(100, 110)), (100, 110), pose_ready=False).phone_level
    assert gesture(ObjectResult(cigarette=prop(150, 150)), pose_ready=False).smoke_suspected


def test_occluded_prop():
    est = BehaviorEstimator(CFG)
    face = mk_face(landmarks=np.full((478, 2), 150.))
    body = UpperBody(((150, 150),))
    for i in range(90):
        obj = ObjectResult(cigarette=prop(150, 150)) if i < 15 else ObjectResult()
        state = est.update(i / FPS, face, HandResult(), obj, Q, body)
        if 15 <= i <= 50:
            assert state.smoke_suspected
    assert not state.smoke_suspected


def test_output_size():
    assert output_size(720, 1280, 640, 480, True) == (540, 960)
    assert output_size(1920, 1080, 640, 480, False) == (640, 360)
    assert output_size(640, 480, 640, 480, True) == (640, 480)


def test_drink():
    assert gesture(ObjectResult(bottle=prop(150, 170))).drink_suspected
    assert not gesture(ObjectResult(cup=prop(150, 250))).drink_suspected
    assert not gesture(ObjectResult(cup=prop(150, 170)), frames=10).drink_suspected


def test_smoking():
    cig = ObjectResult(cigarette=prop(155, 150))
    assert gesture(cig).smoke_suspected
    assert not gesture(cig, frames=5).smoke_suspected
    assert not gesture(ObjectResult(cigarette=prop(300, 300))).smoke_suspected


def test_smoke_open_mouth_guard():
    def run_state(face, hand, objects, seconds=1.2):
        est = BehaviorEstimator(CFG)
        state = BehaviorState()
        for i in range(int(seconds * FPS)):
            state = est.update(i / FPS, face, hand, objects, Q, UpperBody(()))
        return state

    # 1) Wide open mouth + low-conf cigarette-like box on teeth (0.46) + hand nearby -> no smoke.
    lm = np.zeros((478, 2), dtype=np.float32)
    lm[13], lm[14] = (150, 144), (150, 156)  # inner gap 12px / fw=100 = 0.12
    lm[61], lm[291] = (135, 150), (165, 150)
    face_open = mk_face(landmarks=lm, mar=0.55)
    face_open.face_width = 100.0
    cig_weak = DetectedObject(1, "cigarette", .46, (140, 140, 165, 160), np.array([150, 150]))
    hand_near = HandResult(detected=True, landmarks=np.full((21, 2), [148., 158.]),
                           wrist=np.array([148., 158.]), index_tip=np.array([148., 156.]),
                           middle_tip=np.array([150., 158.]))
    assert not run_state(face_open, hand_near, ObjectResult(cigarette=cig_weak)).smoke_suspected
    # Open mouth + prop segment supported by fingers -> also suppressed.
    prop_seg = np.array([[150., 150.], [185., 145.]])
    cue = ObjectResult(smoke_prop=prop_seg, prop_at_fingers=True)
    assert not run_state(face_open, hand_near, cue).smoke_suspected
    # Open mouth + hand right at lips + strong cig (0.6) -> still allowed (true cig held while talking).
    cig_strong = DetectedObject(1, "cigarette", .62, (140, 140, 165, 160), np.array([150, 150]))
    assert run_state(face_open, hand_near, ObjectResult(cigarette=cig_strong)).smoke_suspected

    # 2) Relaxed mouth (closed): low-conf cig box without hand near mouth -> rejected; with hand -> allowed.
    lm_c = lm.copy()
    lm_c[13], lm_c[14] = (150, 149), (150, 151)
    face_closed = mk_face(landmarks=lm_c, mar=0.05)
    face_closed.face_width = 100.0
    far_hand = HandResult()
    assert not run_state(face_closed, far_hand, ObjectResult(cigarette=cig_weak)).smoke_suspected
    assert run_state(face_closed, hand_near, ObjectResult(cigarette=cig_weak)).smoke_suspected
    # Hysteresis: opening then closing mouth releases gate once gap drops below exit.
    est = BehaviorEstimator(CFG)
    for i in range(15):
        est.update(i / FPS, face_open, hand_near, ObjectResult(cigarette=cig_strong), Q, UpperBody(()))
    assert est.mouth_open
    for i in range(15, 30):
        est.update(i / FPS, face_closed, hand_near, ObjectResult(cigarette=cig_weak), Q, UpperBody(()))
    assert not est.mouth_open


def test_diagonal_prop():
    frame = np.full((360, 360, 3), 75, np.uint8)
    mouth = np.array([180., 180.])
    assert mouth_prop(frame, mouth, 180) is None
    for x in (60, 300):
        sample = frame.copy()
        cv2.line(sample, (x, 60), (160 if x < 180 else 200, 160),
                 (220, 230, 240), 10, cv2.LINE_AA)
        assert mouth_prop(sample, mouth, 180) is not None
    cv2.line(frame, (20, 10), (115, 105), (240, 240, 240), 10)
    assert mouth_prop(frame, mouth, 180) is None


def test_side_prop():
    # Side grip with a gap between the bright shaft and the lip corner.
    mouth = np.array([180., 180.])
    for side in (-1, 1):
        frame = np.full((360, 360, 3), 85, np.uint8)
        corner = mouth + [side * 29, 0]
        cv2.line(frame, (180 + side * 90, 150), (180 + side * 210, 110),
                 (230, 230, 230), 10, cv2.LINE_AA)
        assert mouth_prop(frame, mouth, 180) is None
        segment = mouth_prop(frame, mouth, 180, [corner])
        assert segment is not None
        assert supports_tip(segment, corner - [0, 10], 180, .25)
        assert not supports_tip(segment, corner + [0, 50], 180, .25)


def test_smoke_support():
    cue = ObjectResult(smoke_prop=np.array([[135,135],[80,80]]))
    assert not gesture(cue).smoke_suspected
    cue.prop_at_fingers = True
    assert not gesture(cue, frames=6).smoke_suspected
    assert gesture(cue).smoke_suspected
    cue.prop_at_fingers = False
    cue.prop_model_score = .38
    assert gesture(cue).smoke_suspected
    cue.cup = prop(150, 150)
    assert gesture(cue).drink_suspected and not gesture(cue).smoke_suspected
    cue.phone = prop(100, 110)
    assert gesture(cue, wrist=(100,110)).phone_level
    assert not gesture(cue, wrist=(100,110)).smoke_suspected


def test_touch_mouth():
    assert not gesture(ObjectResult()).message


def test_sitting():
    est = EmergencyEstimator({**CFG["emergency"], **CFG["motion"]})
    for i in range(1200):
        state = est.update(i / FPS, mk_face(), HandResult(), Q, True,
                           FatigueState(), VitalsState(), UpperBody((), 2))
        assert state.level == 0


def test_lean():
    est = EmergencyEstimator({**CFG["emergency"], **CFG["motion"]})
    def update(t, angle):
        return est.update(t, mk_face(), HandResult(), Q, True,
                          FatigueState(), VitalsState(), UpperBody((), angle))
    assert update(0, 30).level == 0
    assert update(2.1, 30).level == 1
    assert update(2.2, 0).level == 0


def test_rppg_low_fs_chrom():
    # Browser camera bursts at 7-12 Hz produce 1.6 s windows shorter than the
    # default filtfilt padlen (21 samples); must not raise ValueError.
    est = RPPG(CFG["rppg"], 10)
    for fs in (7.2, 8.0, 10.5, 12.8):
        t = np.arange(int(6 * fs)) / fs
        rgb = np.column_stack((
            110 + 3 * np.sin(2 * np.pi * 1.2 * t),
            120 + 5 * np.sin(2 * np.pi * 1.2 * t),
            130 + 2 * np.sin(2 * np.pi * 1.2 * t),
        ))
        for method in ("pos", "chrom"):
            bvp = est._bvp_signal(rgb, fs, method)
            assert bvp is None or np.all(np.isfinite(bvp))


def test_rppg_signal_loss():
    estimator = RPPG(CFG["rppg"], FPS)
    lm = np.zeros((478, 2), dtype=np.float32)
    lm[127], lm[356], lm[151] = (4, 0), (36, 0), (20, 20)
    face = mk_face(landmarks=lm)
    frame = np.zeros((40, 40, 3), dtype=np.uint8)
    for i in range(200):
        frame[:] = (100, 120 + round(6 * np.sin(2 * np.pi * 1.2 * i / FPS)), 140)
        estimator.update(i / FPS, frame, face, Q)
        if i < 180:
            assert not estimator.result.valid
    assert estimator.result.valid and abs(estimator.result.hr - 72) < 3

    # Brief motion (0.4 s, longer than the old 0.3 s wipe threshold) skips samples
    # but must NOT clear the accumulated clean window.
    n_before = len(estimator.buffer)
    face.head_delta = CFG["rppg"]["pause_motion_deg"] + 1
    for k in range(12):
        estimator.update(6.7 + k / FPS, frame, face, Q)
        assert not estimator.result.valid
        assert estimator.status == "头部运动，暂缓采样"
    assert len(estimator.buffer) == n_before
    face.head_delta = 0
    estimator.update(7.2, frame, face, Q)
    assert estimator.result.valid and abs(estimator.result.hr - 72) < 3

    # Only a sustained dropout beyond reset_gap_sec (1.5 s) clears the buffer.
    face.head_delta = CFG["rppg"]["pause_motion_deg"] + 1
    for k in range(1, 10):  # 7.23 .. 7.50 s: 0.3 s gap so far -> buffer kept
        estimator.update(7.2 + 0.03 * k, frame, face, Q)
        assert len(estimator.buffer) > 0
    estimator.update(9.2, frame, face, Q)  # >1.5 s without a valid sample -> reset
    assert len(estimator.buffer) == 0 and not estimator.result.valid
    face.head_delta = 0
    estimator.update(9.3, frame, FaceResult(detected=False), Q)
    assert not estimator.buffer and not estimator.result.valid


def test_rppg_solo_cluster():
    from types import SimpleNamespace
    import perception.rppg as rppg_mod
    est = RPPG(CFG["rppg"], 20)
    t = np.arange(200) / 20.0
    rgb = np.column_stack((100 + 0 * t, 120 + 4 * np.sin(2 * np.pi * 1.2 * t), 140 + 0 * t))
    arr_f = np.column_stack((t, rgb, rgb, rgb))
    arr_f[:, 4:] = np.nan  # only forehead available -> single-candidate cluster
    saved_methods = rppg_mod.METHODS
    rppg_mod.METHODS = ("pos",)
    try:
        for sqi, share, expected_valid in ((0.45, 0.25, True), (0.27, 0.13, False)):
            est._bvp_spectrum = lambda bvp, fs, _s=sqi, _p=share: SimpleNamespace(
                hr=72.0, sqi=_s, valid=True, waveform=bvp, peak_share=_p)
            out = est._regions(arr_f)
            assert out is not None and out.valid == expected_valid, (sqi, out)
            if expected_valid:
                assert abs(out.hr - 72.0) < 1e-6
    finally:
        rppg_mod.METHODS = saved_methods


def test_waveform_and_gaze_angle():
    # Live BVP waveform view: non-empty during warm-up, aligned to real span, and
    # recovers cleanly after a brief motion dropout without losing its trace.
    est = RPPG(CFG["rppg"], 20)
    lm = np.zeros((478, 2), dtype=np.float32)
    lm[127], lm[356], lm[151] = (4, 0), (36, 0), (20, 20)
    face = mk_face(landmarks=lm)
    frame = np.zeros((40, 40, 3), dtype=np.uint8)
    t = 0.0
    wave_mid = None
    for i in range(320):  # 16 s at 20 Hz
        t += 0.05
        pulse = 5.0 * np.sin(2 * np.pi * 1.2 * t)
        frame[:] = (100, 120 + round(pulse), 140)
        est.update(t, frame, face, Q)
        if i == 130:  # ~6.5 s: past warm-up threshold
            wave_mid = est.waveform_view()
    assert wave_mid is not None and len(wave_mid["v"]) == 96
    assert wave_mid["span"] >= 4.5 and wave_mid["t1"] > wave_mid["t0"]
    assert max(wave_mid["v"]) - min(wave_mid["v"]) > 0.8  # oscillating, not flat

    # Face gaze angles in _state_dict: positive yaw = driver's left -> gx < 0.
    from runner import DMSRunner
    from logic.alert_manager import AlertState
    f_left = mk_face(yaw=20.0, pitch=10.0)
    st = DMSRunner._state_dict(
        1.0, 10, True, f_left, Q,
        type("F", (), {"level": 0, "score": 0.0, "perclos": 0.0, "closed_duration": 0.0,
                       "blink_count": 0, "yawn_count": 0, "nod_count": 0, "message": ""})(),
        type("D", (), {"level": 0, "duration": 0.0, "gaze_zone": "front", "message": "",
                       "side": "", "side_count": 0})(),
        type("B", (), {"phone_level": 0, "looking_phone": False, "playing_phone": False,
                       "calling": False, "evidence": "", "drink_suspected": False,
                       "smoke_suspected": False, "message": ""})(),
        type("V", (), {"message": "", "hr": 0.0, "sqi": 0.0, "valid": False, "abnormal": False})(),
        type("P", (), {"level": 0, "duration": 0.0})(),
        type("E", (), {"level": 0, "still_duration": 0.0, "risks": [], "message": ""})(),
        AlertState(), False,
    )
    assert st["face"]["gx"] < -15 and st["face"]["gy"] > 8, st["face"]
    f_right = mk_face(yaw=-20.0, pitch=-5.0)
    st2 = DMSRunner._state_dict(
        1.0, 10, True, f_right, Q,
        type("F", (), {"level": 0, "score": 0.0, "perclos": 0.0, "closed_duration": 0.0,
                       "blink_count": 0, "yawn_count": 0, "nod_count": 0, "message": ""})(),
        type("D", (), {"level": 0, "duration": 0.0, "gaze_zone": "front", "message": "",
                       "side": "", "side_count": 0})(),
        type("B", (), {"phone_level": 0, "looking_phone": False, "playing_phone": False,
                       "calling": False, "evidence": "", "drink_suspected": False,
                       "smoke_suspected": False, "message": ""})(),
        type("V", (), {"message": "", "hr": 0.0, "sqi": 0.0, "valid": False, "abnormal": False})(),
        type("P", (), {"level": 0, "duration": 0.0})(),
        type("E", (), {"level": 0, "still_duration": 0.0, "risks": [], "message": ""})(),
        AlertState(), False,
    )
    assert st2["face"]["gx"] > 15 and st2["face"]["gy"] < 0, st2["face"]


def test_pulse_recovery():
    est = RPPG(CFG["rppg"], 20)
    t = np.arange(205) / 20
    rgb = np.column_stack((100+0*t,120+4*np.sin(2*np.pi*1.2*t),140+0*t))
    arr = np.column_stack((t, rgb, rgb, rgb))
    arr[:,1:4] = np.nan
    arr[60:100,4:] = np.nan
    assert not est._regions(arr[:190]).valid
    result = est._regions(arr)
    # Both cheeks lost 2 s mid-window; their recovered 5.2 s tail segments agree
    # and must re-establish two-region consensus without re-collecting 15 s.
    assert result.valid and result.regions == 2 and abs(result.hr - 72) < 3
    assert not est._regions(arr[::4]).valid


def test_rppg_stream():
    # Irregular ~18 fps arrival with occasional skipped motion frames and slow
    # illumination drift; clean signal stays locked near 72 bpm.
    rng = np.random.default_rng(7)
    estimator = RPPG(CFG["rppg"], 20)
    lm = np.zeros((478, 2), dtype=np.float32)
    lm[127], lm[356], lm[151] = (4, 0), (36, 0), (20, 20)
    face = mk_face(landmarks=lm)
    frame = np.zeros((40, 40, 3), dtype=np.uint8)
    t = 0.0
    hrs = []
    for i in range(360):
        t += 0.045 if i % 3 else 0.075  # average ~18.5 fps with jitter
        drift = 6.0 * np.sin(2 * np.pi * 0.1 * t)
        pulse = 5.0 * np.sin(2 * np.pi * 1.2 * t)
        frame[:] = (100 + drift, 120 + drift + round(pulse), 140 + drift)
        face.head_delta = 8 if i % 90 == 70 else 0
        estimator.update(t, frame, face, Q)
        if face.head_delta:
            assert not estimator.result.valid
        elif t > 8.0 and estimator.result.valid:
            hrs.append(estimator.result.hr)
    assert len(hrs) > 15 and abs(np.median(hrs) - 72) < 3 and np.std(hrs) < 3
    estimator.update(t + 0.05, frame, FaceResult(detected=False), Q)
    assert not estimator.result.valid and not estimator.buffer


def test_rppg_harmonic_guard():
    # Second harmonic stronger than the fundamental must not double the HR.
    estimator = RPPG(CFG["rppg"], 20)
    lm = np.zeros((478, 2), dtype=np.float32)
    lm[127], lm[356], lm[151] = (4, 0), (36, 0), (20, 20)
    face = mk_face(landmarks=lm)
    frame = np.zeros((40, 40, 3), dtype=np.uint8)
    for i in range(260):
        t = i / 20
        w = 2 * np.pi * 1.2 * t
        g = 120 + 2.5 * np.sin(w) + 4.5 * np.sin(2 * w)
        frame[:] = (100, g, 140)
        estimator.update(t, frame, face, Q)
    assert estimator.result.valid and abs(estimator.result.hr - 72) < 4


def test_both_hands():
    reminder = BothHandsReminder()
    assert not reminder.update(0., 1, True)
    for i in range(10):
        assert reminder.update(i/20, 2, True) == (i >= 8)
    assert not reminder.update(.50, 1, True)
    assert not reminder.update(.55, 2, True)
    assert not reminder.update(.60, 1, True)
    assert not reminder.update(.65, 2, True)
    assert not reminder.update(.70, 1, True)
    for i in range(12):
        assert not reminder.update(1+i/20, 2, False)
    assert not reminder.update(2., 2, True)
    assert not reminder.update(2.6, 2, True)
    assert HandResult(detected=True, second=HandResult(detected=True)).count == 2
    assert HandResult(detected=True, second=HandResult()).count == 1
    from perception.hands import HandAnalyzer
    lm = np.zeros((21,2), dtype=np.float32)
    lm[[5,9,13,17],1] = 60
    a = HandAnalyzer._hand(lm)
    assert not HandAnalyzer._distinct(a, HandAnalyzer._hand(lm+[5,3]))
    assert HandAnalyzer._distinct(a, HandAnalyzer._hand(lm+[100,0]))
    # Two offset tracks of one partial hand by the ear would normally
    # pass the palm-scale test. Keep a separate hand on the other side.
    mesh = np.zeros((478, 2), dtype=np.float32)
    mesh[234], mesh[454] = (100, 100), (300, 100)
    face = FaceResult(detected=True, landmarks=mesh, face_width=200)
    first = HandAnalyzer._hand(lm+[315, 80])
    duplicate = HandAnalyzer._hand(lm+[355, 80])
    assert HandAnalyzer._distinct(first, duplicate)
    assert not HandAnalyzer._distinct(first, duplicate, face)
    assert HandAnalyzer._distinct(first, HandAnalyzer._hand(lm+[80, 80]), face)
    # 截图 2：误检的腕点在面颊上，指尖沿鼻子和嘴唇排列。
    bbox = (244, 188, 519, 503)
    profile = np.array([(270,345), (296,406), (350,454), (406,467), (445,446),
                        (391,448), (449,447), (460,432), (461,407),
                        (398,409), (460,394), (464,368), (454,355),
                        (396,367), (451,349), (452,329), (436,320),
                        (386,323), (429,310), (430,301), (418,299)], dtype=np.float32)
    assert HandAnalyzer._inside_face(HandAnalyzer._hand(profile), bbox)
    profile[0] = (175, 420)
    assert not HandAnalyzer._inside_face(HandAnalyzer._hand(profile), bbox)


def test_smoking_box():
    from ui.hud import HUD, HudContext
    from logic.alert_manager import AlertState
    from logic.behavior import BehaviorState
    from logic.distraction import DistractionState
    from logic.emergency import EmergencyState
    def candidate(name, x):
        return DetectedObject(1, name, .36, (x,100,x+40,130), np.array([x+20,115]))
    cig, other, phone, cup = [candidate(name, x) for name, x in
                              zip(["cigarette","smoke","cell phone","cup"], [30,160,310,470])]
    objects = ObjectResult(objects=[cig,other,phone,cup], cigarette=cig)
    ctx = HudContext(FaceResult(detected=False), HandResult(), objects, Q, FatigueState(),
                     DistractionState(), BehaviorState(), VitalsState(), EmergencyState(),
                     AlertState(), 20, True)
    hud = HUD()
    hud.capture_preview = True
    for active in (False, True, False):
        ctx.behavior.smoke_suspected = active
        expected = [30,310,470] if active else [310,470]
        marks = hud.remote_overlay(ctx, 1)
        assert [box[0] for box in marks["objects"]] == expected
        assert ("smoke_box" in marks) is False
        if active:
            assert "疑似抽烟" in marks["objects"][0][4]
        hud.draw(np.zeros((480,640,3), dtype=np.uint8), ctx)
        assert [x for x in (30,160,310,470) if hud.preview[115,x].any()] == expected
        assert len(objects.objects) == 4

    # Prop-segment smoking without a YOLO cigarette box still draws a red box.
    objects.cigarette = None
    ctx.behavior.smoke_suspected = True
    objects.smoke_prop = np.array([[200., 200.], [230., 212.]])
    marks = hud.remote_overlay(ctx, 2)
    sb = marks["smoke_box"]
    assert sb[0] < 190 and sb[2] > 240 and sb[4] == "疑似抽烟"
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    hud.draw(frame, ctx)
    xmid = (sb[0] + sb[2]) // 2
    assert frame[sb[1], xmid].any()  # top border painted

    # Hold/grace fallback: no prop segment either -> box around mouth landmarks.
    objects.smoke_prop = None
    lm = np.zeros((478, 3), dtype=float)
    lm[13] = (300, 250, 0)
    lm[14] = (300, 258, 0)
    ctx.face = FaceResult(detected=True, landmarks=lm, face_width=200.0)
    sb = hud.remote_overlay(ctx, 3)["smoke_box"]
    assert sb[0] < 300 < sb[2] and sb[1] < 254 < sb[3]
    ctx.behavior.smoke_suspected = False
    assert "smoke_box" not in hud.remote_overlay(ctx, 4)


def test_short_nods():
    cfg = {**CFG["eye"], **CFG["mouth"], "nod": CFG["nod"]}
    est = FatigueEstimator(cfg)
    est.calibrating = False
    for start, total in [(0,1), (65,2)]:
        for i, pitch in enumerate([0, 9, 9, 9, 0]):
            state = est.update(start + i/20, mk_face(pitch=pitch), Q)
        assert state.nod_count == total and len(est.nod.events) == 1
    assert est.update(130, mk_face(), Q).nod_count == 2 and not est.nod.events
    assert est.update(131, FaceResult(detected=False), Q).nod_count == 2
    est.start_calibration()
    assert est.update(132, mk_face(), Q).nod_count == 2
    assert FatigueEstimator(cfg).state.nod_count == 0
    for fps in (15, 20, 30):
        nod = NodDetector(**CFG["nod"])
        for i in range(fps*2):
            t = i/fps
            count = nod.update(t, 7 if .2 <= t < .4 or .85 <= t < 1.1 else 0)
        assert count == 2, (fps, count)
    # Sustained 3.25 s head-down hold (> max_sec) is still rejected, not a brief nod.
    for series in ([0, 9, 0], [0]+[7]*65+[0], [0, 3, -3, 3, 1], [15, 15, 0]):
        nod = NodDetector(**CFG["nod"])
        for i, angle in enumerate(series):
            assert not nod.update(i/20, angle)
    nod = NodDetector(**CFG["nod"])
    for i, angle in enumerate([0, 10, 10, 10, 0]):
        assert not nod.update(i/20, angle, yaw=35)


def test_yawn_sensitivity_and_cumulative():
    cfg = {**CFG["eye"], **CFG["mouth"], "nod": CFG["nod"]}
    est = FatigueEstimator(cfg)
    est.calibrating = False

    # 1) Moderate yawn (MAR peak ~0.43, ~0.85 s) with a brief jitter dip to 0.33 -> 1 yawn.
    t = 0.0
    seq = [0.15] * 5 + [0.39, 0.41, 0.43, 0.42, 0.43, 0.41, 0.33, 0.44, 0.43, 0.41, 0.30, 0.22] + [0.15] * 10
    dt = 0.075
    for mar in seq:
        st = est.update(t, mk_face(mar=mar), Q)
        t += dt
    assert st.yawn_count == 1 and st.yawn_recent == 1, st

    # 2) Short mouth movement (<0.6 s, talking/speaking) must not count as yawn.
    t0 = t
    for mar in [0.15, 0.44, 0.45, 0.43, 0.41, 0.15, 0.15, 0.42, 0.40, 0.14]:
        st = est.update(t, mk_face(mar=mar), Q)
        t += 0.05
    assert st.yawn_count == 1

    # 3) Very long open-mouth stretch (>4 s) counts at most once until mouth closes.
    t_hold = t
    for i in range(120):
        st = est.update(t_hold + i * 0.05, mk_face(mar=0.55), Q)
    assert st.yawn_count == 2, st.yawn_count

    # 4) Cumulative count never expires after 60 s window; invalid frames keep total too.
    t_far = t_hold + 100.0
    st = est.update(t_far, mk_face(mar=0.15), Q)
    assert st.yawn_count == 2 and st.yawn_recent == 0
    st = est.update(t_far + 0.05, FaceResult(detected=False), Q)
    assert st.yawn_count == 2 and st.message == "暂无法判断"
    st = est.update(t_far + 0.1, mk_face(), Q)
    assert st.yawn_count == 2
    est.start_calibration()
    assert est.state.yawn_count == 2 and est.update(t_far + 0.2, mk_face(), Q).yawn_count == 2


def test_nod_sensitivity_and_baseline():
    # Low-fps (10 fps) modest nods (peak +4.2 deg, partial return to +1.8 deg) count.
    nod = NodDetector(**CFG["nod"])
    t = 0.0
    for i in range(10):
        t = i / 10.0  # settle neutral baseline
        nod.update(t, 0.0)
    for start in (2.0, 4.0):
        for offset, pitch in ((0.0, 0.0), (0.1, 4.2), (0.2, 4.5), (0.3, 1.8)):
            nod.update(start + offset, pitch)
    assert nod.total == 2, nod.total

    # Slower sleepy nods (~1.9 s from threshold to recovery) now count, 3.5 s holds do not.
    nod2 = NodDetector(**CFG["nod"])
    for i in range(20):
        nod2.update(i * 0.05, 0.0)
    slow = [4.5] * 30 + [3.8] * 8 + [1.2]  # 1.95 s descent+recovery
    for i, p in enumerate(slow):
        nod2.update(1.0 + i * 0.05, p)
    assert nod2.total == 1, nod2.total

    # Session totals survive fatigue early returns and driver segment resets.
    cfg = {**CFG["eye"], **CFG["mouth"], "nod": CFG["nod"]}
    est = FatigueEstimator(cfg)
    est.calibrating = False
    for i, p in enumerate([0, 8, 8, 8, 0]):
        st = est.update(i * 0.05, mk_face(pitch=p), Q)
    assert st.nod_count == 1
    st = est.update(5.0, FaceResult(detected=False), Q)
    assert st.nod_count == 1


def test_live_driver_recheck_keeps_landmarks():
    from perception.identity import LiveDriver
    v1 = np.array([1.0, 0.0], dtype="<f4")
    v2 = np.array([0.0, 1.0], dtype="<f4")
    gallery = {"drv1": v1.tobytes(), "drv2": v2.tobytes()}
    current_vec = {"v": v1}

    class Matcher:
        def feature(self, crop):
            return current_vec["v"]

    switched = []
    ld = LiveDriver(Matcher(), lambda: gallery, "drv1", lambda k: switched.append(k))
    lm = np.array([[100, 100], [200, 200]], dtype=np.float32)
    image = np.zeros((300, 300, 3), dtype=np.uint8)

    # Lock initial samples on owner.
    t = 0.0
    for _ in range(6):
        ld.select(image, [lm], t)
        t += 0.3
    assert ld.select(image, [lm], t) is not None

    # Identity becomes uncertain (yawn / head pitch) -> landmarks still flow, no guest switch.
    current_vec["v"] = np.array([-1.0, 0.0], dtype="<f4")
    for k in range(17):
        t += .3
        assert ld.select(image, [lm], t) is lm
        if k >= 2:
            ld.note_occlusion(t)
        assert not ld.unknown and not ld.pending and not switched
    current_vec["v"] = v1
    for _ in range(4):
        t += .3
        assert ld.select(image, [lm], t) is lm
    assert not ld.unknown and ld.verified_at > t - .6
    current_vec["v"] = -v1
    for k in range(20):
        t += 0.3
        out = ld.select(image, [lm], t)
        assert out is not None, f"landmarks hidden during uncertain recheck at step {k}"
    assert switched == [], switched
    assert ld.unknown, "Persistent mismatches without a vessel must still be flagged"

    # A confirmed different person still triggers an ownership switch.
    current_vec["v"] = v2
    for _ in range(8):
        t += 0.3
        ld.select(image, [lm], t)
    assert switched == ["drv2"], switched


def test_cheek_signal():
    # Forehead is static, the cheeks carry a known color oscillation.
    lm = np.zeros((478, 2), dtype=np.float32)
    lm[127], lm[356], lm[151] = (10, 0), (90, 0), (50, 20)
    lm[205], lm[425] = (25, 60), (75, 60)
    face = mk_face(landmarks=lm)
    for rates in [(72, 72), (72, 120), (0, 0)]:
        rppg = RPPG(CFG["rppg"], 20)
        frame = np.full((100,100,3), 105, np.uint8)
        for i in range(201):
            for x, rate in zip((25,75), rates):
                frame[50:70,x-10:x+10,1] = 120 + round(5*np.sin(2*np.pi*i*rate/1200))
            rppg.update(i/20, frame, face, Q)
        if rates == (72, 72):
            assert rppg.result.valid and abs(rppg.result.hr - 72) < 3
            assert rppg.result.regions == 2
        else:
            assert not rppg.result.valid


def test_side_phone():
    # Cropped earpiece and clear edge-on view, mirrored to cover both ears.
    for sign in (-1, 1):
        center = 150 + sign*72
        partial = DetectedObject(67, "cell phone", .61, (center-18,110,center+18,170),
                                 np.array([center,140]))
        assert gesture(ObjectResult(phone=partial), wrist=(center,165)).calling
        assert gesture(ObjectResult(phone=partial), wrist=(150,300)).playing_phone
        edge = DetectedObject(67, "cell phone", .73, (center-22,81,center+22,170),
                              np.array([center,125]))
        assert gesture(ObjectResult(phone=edge), wrist=(150,300)).calling
    phone = DetectedObject(67, "cell phone", .55, (77,86,105,166), np.array([91,126]))
    assert gesture(ObjectResult(phone=phone), wrist=(40,198)).calling
    assert gesture(ObjectResult(phone=phone), wrist=(240,198)).playing_phone
    assert not gesture(ObjectResult(), wrist=(100,100)).phone_level


def main() -> int:
    test_fatigue()
    test_distraction()
    test_emergency()
    test_phone()
    test_alert_priority()
    test_quality_refine()
    test_fatigue_interruption()
    test_perclos_history()
    test_alert_escalation()
    test_hand_jitter()
    test_screen()
    test_calibration_actions()
    test_occluded_prop()
    test_output_size()
    test_drink()
    test_smoking()
    test_diagonal_prop()
    test_side_prop()
    test_smoke_support()
    test_touch_mouth()
    test_sitting()
    test_lean()
    test_rppg_low_fs_chrom()
    test_rppg_signal_loss()
    test_rppg_stream()
    test_rppg_harmonic_guard()
    test_rppg_solo_cluster()
    test_pulse_recovery()
    test_both_hands()
    test_short_nods()
    test_yawn_sensitivity_and_cumulative()
    test_nod_sensitivity_and_baseline()
    test_live_driver_recheck_keeps_landmarks()
    test_smoking_box()
    test_cheek_signal()
    test_side_phone()
    test_play_phone_vs_call()
    test_side_look()
    test_waveform_and_gaze_angle()
    print("ALL TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
