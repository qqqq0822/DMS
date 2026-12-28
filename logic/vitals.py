"""Heart-rate wrapper around rPPG, with a conservative abnormal hint."""

from __future__ import annotations

from dataclasses import dataclass

from perception.rppg import RPPG


@dataclass
class VitalsState:
    hr: float = 0.0
    sqi: float = 0.0
    valid: bool = False
    abnormal: bool = False
    message: str = ""


class VitalsEstimator:
    def __init__(self, rppg: RPPG) -> None:
        self.rppg = rppg
        self.abnormal_since = None
        self.state = VitalsState()

    def update(self, t: float) -> VitalsState:
        result = self.rppg.result
        abnormal = False
        if result.valid and (result.hr > 120.0 or result.hr < 50.0):
            if self.abnormal_since is None:
                self.abnormal_since = t
            abnormal = (t - self.abnormal_since) >= 30.0
        else:
            self.abnormal_since = None

        message = ""
        if result.valid:
            message = f"心率 {result.hr:.0f} bpm"
        else:
            message = self.rppg.status

        self.state = VitalsState(
            hr=float(result.hr),
            sqi=float(result.sqi),
            valid=bool(result.valid),
            abnormal=bool(abnormal),
            message=message,
        )
        return self.state
