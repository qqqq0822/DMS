"""Distraction estimation: head/gaze away plus explicit left/right glances."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from perception.face import FaceResult
from perception.quality import QualityResult


@dataclass
class DistractionState:
    level: int = 0
    duration: float = 0.0
    yaw: float = 0.0
    pitch: float = 0.0
    gaze_zone: str = "front"
    evidence: str = ""
    message: str = ""
    # "left" / "right" / "both" (频繁左右张望) when a side-look alert is active.
    side: str = ""
    # Cumulative confirmed left/right glance count for this driving session.
    side_count: int = 0
    # Raw direction key used by AlertManager to separate cooldown per direction.
    alert_tag: str = ""


class DistractionEstimator:
    def __init__(self, cfg: dict) -> None:
        self.cfg = cfg
        self.away_since = None
        self.away_last_t = None
        self.side_dir = ""
        self.side_since = None
        self.side_last = None
        self.side_counted = False
        self.last_side = ""
        self.flips = deque()
        self.side_total = 0
        self.state = DistractionState()

    def reset_transient(self) -> None:
        """Clear in-progress timers (face loss / calibration) without losing totals."""
        self.away_since = None
        self.away_last_t = None
        self.side_dir = ""
        self.side_since = None
        self.side_last = None
        self.side_counted = False

    def _side_candidate(self, face: FaceResult) -> str:
        """Return 'left' / 'right' in the DRIVER'S OWN body frame, or ''."""
        yaw = float(face.yaw)
        pitch = float(face.pitch)
        dx = float(getattr(face, "gaze_dx", 0.0) or 0.0)
        gaze = face.gaze_zone
        yaw_lim = float(self.cfg.get("side_yaw_deg", 20.0))
        dx_lim = float(self.cfg.get("side_gaze_dx", 0.13))
        pitch_down = float(self.cfg.get("pitch_down_deg", 20))

        # Positive yaw / positive dx corresponds to driver's own left.
        if yaw > yaw_lim:
            return "left"
        if yaw < -yaw_lim:
            return "right"
        # Eye-only glances (head stays roughly straight) or combined gaze away.
        if pitch < pitch_down:
            if abs(dx) > dx_lim:
                return "left" if dx > 0 else "right"
            if gaze in ("left", "right") and abs(yaw) > 12.0:
                return gaze
        return ""

    def update(
        self, t: float, face: FaceResult, quality: QualityResult
    ) -> DistractionState:
        if not face.detected or quality.score < self.cfg.get("suspend_below", 30):
            self.reset_transient()
            self.state = DistractionState(side_count=self.side_total)
            return self.state

        # ---- side (left/right) looking tracking ----
        cand = self._side_candidate(face)
        if cand:
            if cand != self.side_dir:
                self.side_dir = cand
                self.side_since = t
                self.side_counted = False
            self.side_last = t
        elif self.side_dir and self.side_last is not None and (
            t - self.side_last <= float(self.cfg.get("side_grace_sec", 0.35))
        ):
            # Brief dip below threshold does not break an active side glance.
            pass
        else:
            self.side_dir = ""
            self.side_since = None
            self.side_counted = False

        side_min_sec = float(self.cfg.get("side_min_sec", 0.6))
        side_l2_sec = float(self.cfg.get("side_l2_sec", 2.5))
        side_dur = (t - self.side_since) if (self.side_dir and self.side_since is not None) else 0.0

        # Count a confirmed left/right glance once per segment.
        if (
            self.side_dir
            and not self.side_counted
            and side_dur >= float(self.cfg.get("side_count_min_sec", 0.4))
        ):
            self.side_total += 1
            self.side_counted = True
            if self.last_side and self.last_side != self.side_dir:
                self.flips.append(t)
            self.last_side = self.side_dir

        win = float(self.cfg.get("side_look_window_sec", 20.0))
        while self.flips and self.flips[0] < t - win:
            self.flips.popleft()
        frequent = (
            len(self.flips) >= int(self.cfg.get("side_look_switch_count", 4))
        )

        side_level = 0
        side_kind = ""
        side_msg = ""
        side_active = bool(self.side_dir and (side_dur >= side_min_sec or self.side_counted))
        if side_active:
            if frequent and cand in ("", self.side_dir):
                side_kind = "both"
                side_msg = "频繁左右张望"
                side_level = 2 if side_dur >= side_l2_sec else 1
            elif self.side_dir == "left":
                side_kind = "left"
                side_msg = "向左看"
                side_level = 1
            else:
                side_kind = "right"
                side_msg = "向右看"
                side_level = 1
            if side_level and side_kind != "both":
                if side_dur >= 5.0:
                    side_level = 3
                elif side_dur >= side_l2_sec:
                    side_level = 2
                    side_msg = "持续" + side_msg

        # ---- general away-from-road tracking ----
        yaw, pitch = float(face.yaw), float(face.pitch)
        gaze = face.gaze_zone
        dx = float(getattr(face, "gaze_dx", 0.0) or 0.0)
        head_away = (
            abs(yaw) > self.cfg["yaw_distract_deg"]
            or abs(pitch) > self.cfg["pitch_down_deg"]
        )
        gaze_away = gaze in ("left", "right") and (
            abs(yaw) > 12.0 or abs(dx) > float(self.cfg.get("side_gaze_dx", 0.13))
        )
        away = head_away or gaze_away
        if away:
            if self.away_since is None:
                self.away_since = t
            self.away_last_t = t
        elif self.away_since is not None and self.away_last_t is not None and (
            t - self.away_last_t > float(self.cfg.get("away_grace_sec", 0.3))
        ):
            self.away_since = None
            self.away_last_t = None

        away_dur = (t - self.away_since) if self.away_since is not None else 0.0
        away_level = 0
        if away_dur >= 5.0:
            away_level = 3
        elif away_dur >= 3.0:
            away_level = 2
        elif away_dur >= float(self.cfg.get("distract_sec", 1.5)):
            away_level = 1

        generic_msg = {1: "注意力分散", 2: "持续分心", 3: "严重分心"}
        if side_level >= away_level and side_level > 0:
            level, message, out_side, tag = (
                side_level, side_msg, side_kind, side_kind
            )
        elif away_level > 0:
            level, message, out_side, tag = (
                away_level, generic_msg[away_level], "", "general"
            )
        else:
            level, message, out_side, tag = 0, "正常", "", ""

        duration = max(side_dur if side_level else 0.0, away_dur if away_level else 0.0)
        cn_side = {"left": "左", "right": "右", "both": "左右交替", "": "前方"}.get(side_kind, "前方")
        evidence = (
            f"方向 {cn_side} | yaw {yaw:.0f}° | pitch {pitch:.0f}° | "
            f"视线 {gaze} | 持续 {duration:.1f}s | 左右看累计 {self.side_total} 次"
        )
        self.state = DistractionState(
            level=int(level),
            duration=float(duration),
            yaw=yaw,
            pitch=pitch,
            gaze_zone=gaze,
            evidence=evidence,
            message=message,
            side=out_side,
            side_count=self.side_total,
            alert_tag=tag,
        )
        return self.state
