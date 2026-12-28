"""Single-person webcam gestures. Object evidence disambiguates face touches."""
from collections import deque
from dataclasses import dataclass

import numpy as np
from perception.smoke_cue import supports_tip


@dataclass
class BehaviorState:
    phone_level: int = 0
    looking_phone: bool = False      # 兼容旧接口，与 playing_phone 同步
    playing_phone: bool = False      # 检出手机且不满足通话条件
    calling: bool = False            # 贴耳打电话中
    phone_duration: float = 0.0
    drink_suspected: bool = False
    drink_duration: float = 0.0
    smoke_suspected: bool = False
    smoke_contacts: int = 0
    evidence: str = ""
    message: str = ""


def box_distance(obj, point):
    """Pixel distance to the nearest point on a detected object."""
    x1, y1, x2, y2 = obj.box
    x, y = point
    return float(np.hypot(max(x1 - x, x - x2, 0), max(y1 - y, y - y2, 0)))


class BothHandsReminder:
    """Visibility only. The webcam does not measure steering wheel contact."""
    def __init__(self, confirm_sec=.4, grace_sec=.2):
        self.confirm_sec = confirm_sec
        self.grace_sec = grace_sec
        self.since = self.last = None
        self.active = False

    def update(self, t, count, driving):
        if not driving or count != 2 or (self.last is not None and t - self.last > self.grace_sec):
            self.since = self.last = None
            self.active = False
        if driving and count == 2:
            if self.since is None:
                self.since = t
            self.last = t
            self.active = t - self.since >= self.confirm_sec
        return self.active


class BehaviorEstimator:
    def __init__(self, cfg):
        self.phone_cfg = cfg["phone"]
        self.beh_cfg = cfg["behavior"]
        self.suspend_below = cfg.get("suspend_below", 30)
        self.reset()

    def reset(self):
        self.contacts = deque()
        self.mouth_contact = False
        self.action = ""
        self.start = self.last_seen = None
        self.last_cig = None
        self.last_grip = None
        self.mouth_open = False
        self.state = BehaviorState()

    def update(self, t, face, hand, objects, quality, body=None, *, pose_ready=True):
        if not face.detected or face.landmarks is None or quality.score < self.suspend_below:
            self.reset()
            return self.state

        cfg = self.beh_cfg
        lm = face.landmarks
        fw = max(float(face.face_width), 1.0)
        mouth = (lm[13] + lm[14]) / 2
        ears = (lm[234], lm[454])
        points = list(body.wrists) if body else []
        # Include BOTH hands (primary hand may be the right hand resting while the
        # left hand holds the phone). Finger landmarks separate finger contact
        # from a wrist merely passing near a dashboard-mounted phone.
        finger_pts = []
        for h in (hand, getattr(hand, "second", None)):
            if h is None or not h.detected:
                continue
            if h.landmarks is not None and len(h.landmarks) >= 21:
                finger_pts.extend(h.landmarks[[4, 5, 8, 9, 12, 13, 16, 20]])
            else:
                finger_pts.extend(p for p in (h.index_tip, h.middle_tip) if p is not None)
            points.extend(p for p in (h.wrist, h.index_tip, h.middle_tip) if p is not None)
        points.extend(finger_pts)

        def distance(target):
            return min((float(np.linalg.norm(p - target)) / fw for p in points), default=999.)

        def held(obj):
            return any(box_distance(obj, p) < 0.35 * fw for p in points)

        near_mouth = distance(mouth) < cfg["mouth_dist"]
        near_lips = distance(mouth) <= cfg.get("smoke_open_hand_dist", .24)
        # Hysteresis on inner lip opening: real cigarette holding barely parts
        # the lips (gap/fw ~0.08 in test1), whereas talking/yawning opens much wider.
        lip_gap = float(np.linalg.norm(lm[14] - lm[13])) / fw
        if not self.mouth_open and (
            lip_gap >= cfg.get("mouth_open_gap_enter", .115)
            or float(face.mar) >= cfg.get("mouth_open_mar_enter", .30)
        ):
            self.mouth_open = True
        elif self.mouth_open and (
            lip_gap <= cfg.get("mouth_open_gap_exit", .09)
            and float(face.mar) <= cfg.get("mouth_open_mar_exit", .22)
        ):
            self.mouth_open = False
        if near_mouth and not self.mouth_contact and (
            not self.contacts or t - self.contacts[-1] >= cfg.get("contact_gap_sec", 1.)
        ):
            self.contacts.append(t)
        self.mouth_contact = near_mouth
        while self.contacts and self.contacts[0] < t - cfg["smoke_window_sec"]:
            self.contacts.popleft()

        phone = objects.phone
        action = ""
        if phone is not None:
            x1, y1, x2, y2 = phone.box
            # The palm may hide the lower half of a slim handset. Require a
            # tall object at the ear and a wrist below it on the same side.
            grip = (phone.conf >= .32 and y2-y1 > max(.45*fw, 1.25*(x2-x1))
                    and body is not None and any(
                        (p[0]-mouth[0]) * (phone.center[0]-mouth[0]) > 0
                        and p[1] > phone.center[1] and box_distance(phone, p) < .62*fw
                        for p in body.wrists))
            # Fingers can hide the earpiece. Allow a lower box top only for
            # a narrow upright handset alongside the cheek, never a wide back.
            upright = x2-x1 <= .56*fw and y2-y1 >= max(.45*fw, 1.35*(x2-x1))
            gap = self.phone_cfg.get("call_ear_dist", .08) * fw
            near_ears = []
            for ear in ears:
                if abs(phone.center[0] - mouth[0]) <= .25*fw:
                    continue
                dx = abs(phone.center[0] - ear[0])
                if ((dx <= .30*fw and box_distance(phone, ear) <= gap)
                        or (upright and dx <= .34*fw and x1-gap <= ear[0] <= x2+gap
                            and y1-.16*fw <= ear[1] <= y2-.25*fw)):
                    near_ears.append(ear)
            # A clear side-on phone touching the ear can hide the whole hand.
            edge_on = upright and phone.conf >= .65 and any(
                box_distance(phone, ear) <= gap for ear in near_ears)
            supported = edge_on or held(phone) or grip or any(
                distance(ear) < self.phone_cfg["hand_ear_dist"] for ear in near_ears
            )
            tracked = (self.action == "call" and self.last_grip is not None
                       and t - self.last_grip <= 1.5 and phone.conf >= .45)
            if near_ears and supported:
                self.last_grip = t
            action = "call" if near_ears and (supported or tracked) else "screen"

        # The wrist can extend beyond a tilted cup when its rim covers the lips.
        cup = any(obj is not None and box_distance(obj, mouth) < .2 * fw and (
            held(obj) or (box_distance(obj, mouth) == 0 and obj.box[2]-obj.box[0] > .45*fw
                          and any(box_distance(obj, p) < .55*fw for p in points)))
            for obj in (objects.cup, objects.bottle))
        cig = objects.cigarette
        prop = objects.smoke_prop
        prop_near = (not self.mouth_open and prop is not None and (
                     np.linalg.norm(prop[0]-mouth) <= .4*fw or
                     any(supports_tip(prop, lm[i], fw, .27) for i in (61, 291)))
                     and (objects.prop_at_fingers or objects.prop_model_score > 0))
        # Cigarette box cross-check: a low-conf box on lips/teeth without a hand
        # nearby is not enough; wide-open mouth needs tight hand contact + high conf.
        cig_ok = False
        if cig is not None and box_distance(cig, mouth) < 0.4 * fw:
            if self.mouth_open:
                cig_ok = cig.conf >= cfg.get("smoke_open_cig_conf", .55) and near_lips
            elif near_mouth:
                cig_ok = cig.conf >= cfg.get("smoke_cig_hand_conf", .40)
            else:
                cig_ok = cig.conf >= cfg.get("smoke_cig_solo_conf", .55)
        if not action and cup:
            action = "drink"
        if not action and (prop_near or cig_ok):
            action = "smoke"
            self.last_cig = t
        elif (not action and self.state.smoke_suspected and near_mouth
              and self.last_cig is not None
              and t - self.last_cig <= cfg["smoke_hand_hold_sec"]):
            # Fingers may hide a small prop. A touch alone cannot start a label.
            action = "smoke"

        # Hold a confirmed label over a brief dropout, without advancing the timer.
        # Use the SAME grace for dropout hold and timer-resume continuity, otherwise
        # a gap longer than normal grace but shorter than phone grace resets the timer.
        grace = cfg.get("grace_sec", 0.4)
        if self.action in ("call", "screen"):
            grace = max(grace, self.phone_cfg.get("phone_grace_sec", 0.5))
        if not action and self.last_seen is not None and t - self.last_seen <= grace:
            return self.state
        if action != self.action or self.last_seen is None or t - self.last_seen > grace:
            self.start = t
        self.action = action
        self.last_seen = t if action else None
        duration = t - self.start

        state = BehaviorState(smoke_contacts=len(self.contacts))
        if action in ("call", "screen"):
            state.phone_duration = duration
            confirm = (self.phone_cfg["call_confirm_sec"] if action == "call"
                       else self.phone_cfg.get("play_confirm_sec", 0.4))
            state.phone_level = 2 if duration >= self.phone_cfg["duration_sec"] else int(duration >= confirm)
            if state.phone_level:
                state.looking_phone = action == "screen"
                state.playing_phone = action == "screen"
                state.calling = action == "call"
                state.message = "玩手机" if state.playing_phone else "打电话"
        elif action == "drink":
            state.drink_duration = duration
            if duration >= cfg["drink_sec"]:
                state.drink_suspected = True
                state.message = "疑似喝水"
        elif action == "smoke" and duration >= cfg.get("smoke_sec", 0.35):
            state.smoke_suspected = True
            state.message = "疑似抽烟"
        state.evidence = (
            f"手机 {phone is not None} | 杯瓶近嘴 {cup} | 香烟 {cig is not None} | "
            f"手部点 {len(points)} | 俯仰 {face.pitch:.0f}° | 持续 {duration:.1f}s"
        )
        if action == "smoke" and prop_near:
            support = "指尖靠近" if objects.prop_at_fingers else f"整帧复检 {objects.prop_model_score:.2f}"
            state.evidence += f" | 嘴边细长物 · {support}"
        self.state = state
        return state
