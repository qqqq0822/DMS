"""Alert arbitration: priority, cooldown, system warnings."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

PRIORITY = {
    "emergency": 100,
    "face_lost": 90,
    "fatigue": 80,
    "phone": 70,
    "distraction": 60,
    "smoking": 45,
    "drinking": 40,
    "hr_abnormal": 20,
}


@dataclass
class AlertEvent:
    key: str
    level: int
    message: str
    evidence: str = ""
    priority: int = 0
    # Optional sub-type (e.g. left/right for distraction) so different directions
    # can switch immediately instead of sharing one cooldown bucket.
    tag: str = ""

    def __post_init__(self) -> None:
        if self.priority == 0:
            self.priority = PRIORITY.get(self.key, 10)


@dataclass
class AlertState:
    top: Optional[AlertEvent] = None
    active: List[AlertEvent] = field(default_factory=list)
    system: List[AlertEvent] = field(default_factory=list)
    changed: bool = False


class AlertManager:
    def __init__(self, cfg: dict) -> None:
        self.cfg = cfg
        self.prev_key = None
        self.prev_level = 0
        self.prev_tag = ""
        self.prev_active = {}
        self.cooldowns: dict = {}

    @staticmethod
    def _ckey(event_or_key, tag=""):
        if isinstance(event_or_key, str):
            key = event_or_key
        else:
            key, tag = event_or_key.key, event_or_key.tag
        return f"{key}:{tag}" if tag else key

    def update(
        self,
        t: float,
        events: List[AlertEvent],
        system_events: List[AlertEvent],
    ) -> AlertState:
        for key in list(self.cooldowns):
            if t >= self.cooldowns[key][0]:
                del self.cooldowns[key]

        active = []
        for event in events:
            if event.level <= 0:
                continue
            ck = self._ckey(event)
            if ck in self.cooldowns:
                if event.level < 3 and event.level <= self.cooldowns[ck][1]:
                    continue
                del self.cooldowns[ck]
            active.append(event)
        # A low-level reminder must not hide a more severe warning.
        active.sort(key=lambda e: (e.level, e.priority), reverse=True)

        current_keys = {self._ckey(e): e.level for e in active}
        for key, level in self.prev_active.items():
            if key not in current_keys:
                self.cooldowns[key] = (t + self.cfg.get("cooldown_sec", 10), level)
        self.prev_active = current_keys

        top = active[0] if active else None
        top_key = top.key if top else None
        top_level = top.level if top else 0
        top_tag = top.tag if top else ""
        changed = (top_key, top_level, top_tag) != (self.prev_key, self.prev_level, self.prev_tag)
        self.prev_key, self.prev_level, self.prev_tag = top_key, top_level, top_tag

        system = [e for e in system_events if e.level > 0]
        return AlertState(top=top, active=active, system=system, changed=changed)
