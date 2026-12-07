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
        self.prev_active = set()
        self.cooldowns: dict = {}

    def update(
        self,
        t: float,
        events: List[AlertEvent],
        system_events: List[AlertEvent],
    ) -> AlertState:
        for key in list(self.cooldowns):
            if t >= self.cooldowns[key]:
                del self.cooldowns[key]

        active = []
        for event in events:
            if event.level <= 0:
                continue
            if event.key in self.cooldowns and event.level < 3:
                continue
            active.append(event)
        active.sort(key=lambda e: (e.priority, e.level), reverse=True)

        current_keys = {e.key for e in events if e.level > 0}
        for key in list(self.prev_active):
            if key not in current_keys:
                self.cooldowns[key] = t + self.cfg.get("cooldown_sec", 10)
        self.prev_active = current_keys

        top = active[0] if active else None
        top_key = top.key if top else None
        top_level = top.level if top else 0
        changed = (top_key, top_level) != (self.prev_key, self.prev_level)
        self.prev_key, self.prev_level = top_key, top_level

        system = [e for e in system_events if e.level > 0]
        return AlertState(top=top, active=active, system=system, changed=changed)
