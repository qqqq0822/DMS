"""Time-window metrics and small event detectors."""

from __future__ import annotations

from collections import deque

import numpy as np


class SlidingWindow:
    def __init__(self, window_sec: float) -> None:
        self.window = float(window_sec)
        self.items: deque = deque()

    def add(self, t: float, value) -> None:
        self.items.append((float(t), value))
        self.prune(t)

    def prune(self, t: float) -> None:
        while self.items and self.items[0][0] < t - self.window:
            self.items.popleft()

    def fraction(self, pred) -> float:
        if not self.items:
            return 0.0
        return sum(1 for _, v in self.items if pred(v)) / len(self.items)

    def mean(self) -> float:
        if not self.items:
            return 0.0
        return float(np.mean([v for _, v in self.items]))

    def span(self) -> float:
        if len(self.items) < 2:
            return 0.0
        return float(self.items[-1][0] - self.items[0][0])

    def clear(self) -> None:
        self.items.clear()


class EyeWindow:
    """Count only observed intervals, clipping the oldest at the window edge."""

    def __init__(self, seconds: float):
        self.seconds = seconds
        self.intervals = deque()
        self.previous = None

    def update(self, t: float, closed: bool) -> tuple[float, float]:
        if self.previous is not None:
            start, value = self.previous
            self.intervals.append((start, t, value))
        self.previous = (t, closed)
        cutoff = t - self.seconds
        while self.intervals and self.intervals[0][1] <= cutoff:
            self.intervals.popleft()
        observed = shut = 0.0
        for start, end, value in self.intervals:
            duration = end - max(start, cutoff)
            observed += duration
            if value:
                shut += duration
        return observed, shut / observed if observed else 0.0


class BlinkDetector:
    """Tracks blink count and the current continuous eye-closed duration."""

    def __init__(self, min_ms: float = 80, max_ms: float = 400, window_sec: float = 60.0):
        self.min_sec = min_ms / 1000.0
        self.max_sec = max_ms / 1000.0
        self.window = window_sec
        self.closed_since = None
        self.blinks: deque = deque()

    def update(self, t: float, closed: bool):
        if closed:
            if self.closed_since is None:
                self.closed_since = t
        else:
            if self.closed_since is not None:
                duration = t - self.closed_since
                if self.min_sec <= duration <= self.max_sec:
                    self.blinks.append(t)
                self.closed_since = None

        while self.blinks and self.blinks[0] < t - self.window:
            self.blinks.popleft()

        current_closed = (t - self.closed_since) if self.closed_since is not None else 0.0
        return len(self.blinks), current_closed


class YawnDetector:
    """Hysteresis mouth-open detector.

    ``total`` is the cumulative yawn count (never expires with time); ``update``
    returns the recent ``window_sec`` count used for per-minute fatigue scoring.
    """

    def __init__(self, mar_thresh: float = 0.40, min_sec: float = 0.7, window_sec: float = 60.0,
                 release_ratio: float = 0.72, dip_sec: float = 0.20, max_sec: float = 4.0):
        self.thresh = mar_thresh
        self.min_sec = min_sec
        self.window = window_sec
        self.release_ratio = release_ratio
        self.dip_sec = dip_sec
        self.max_sec = max_sec
        self.events: deque = deque()
        self.total = 0
        self.blocked = False
        self.interrupt()

    def interrupt(self) -> None:
        self.open_since = None
        self.below_since = None
        self.blocked = False

    def _reset_open(self) -> None:
        self.open_since = None
        self.below_since = None

    def update(self, t: float, mar: float) -> int:
        enter = self.thresh
        release = self.thresh * self.release_ratio
        if self.blocked:
            if mar < release:
                self.blocked = False
        elif self.open_since is None:
            if mar >= enter:
                self.open_since = t
                self.below_since = None
        else:
            if mar >= release:
                self.below_since = None
            elif self.below_since is None:
                self.below_since = t

            deep_close = mar < self.thresh * 0.5
            long_dip = self.below_since is not None and (t - self.below_since) >= self.dip_sec
            overlong = (t - self.open_since) > self.max_sec
            if deep_close or long_dip or overlong:
                # Measure the full open episode (including bridged dips) from entry to closure.
                if t - self.open_since >= self.min_sec - 1e-6:
                    self.events.append(t)
                    self.total += 1
                self._reset_open()
                if overlong and not deep_close:
                    # One long stretch counts once; wait for a real closure first.
                    self.blocked = True

        while self.events and self.events[0] < t - self.window:
            self.events.popleft()
        return len(self.events)


class NodDetector:
    """Count a downward excursion above adaptive neutral pitch and partial recovery.

    ``total`` is cumulative for the session; ``update`` returns the recent
    ``window_sec`` nod count (for fatigue rate scoring).
    """

    def __init__(self, pitch_thresh=3.5, min_sec=0.08, window_sec=60., max_sec=2.2, cooldown=0.3):
        self.thresh = pitch_thresh
        self.min_sec = min_sec
        self.window = window_sec
        self.max_sec = max_sec
        self.cooldown = cooldown
        self.events: deque = deque()
        self.total = 0
        self.baseline = None
        self.last_t = None
        self.last_event_t = -1e9
        self.holding = False
        self.interrupt()

    def interrupt(self):
        self.active = False
        self.start_t = None
        self.peak_pitch = None

    def update(self, t, pitch, yaw=0., roll=0., ready=True):
        while self.events and self.events[0] < t - self.window:
            self.events.popleft()
        if not ready or abs(yaw) > 30 or abs(roll) > 22:
            self.interrupt()
            self.last_t = t
            return len(self.events)

        dt = max(0.0, t - self.last_t) if self.last_t is not None else 0.0
        self.last_t = t
        if self.baseline is None:
            self.baseline = float(pitch)
        elif not self.active and not self.holding:
            # Track slow posture drift (~15 s time constant) without chasing nods.
            alpha = min(0.2, dt / 15.0)
            step = (pitch - self.baseline) * alpha
            self.baseline += float(max(-0.12, min(0.12, step)))

        rel = pitch - self.baseline
        if self.holding:
            # A sustained head-down hold is not a brief nod; re-arm once near neutral.
            if rel <= max(1.2, self.thresh * 0.5):
                self.holding = False
            return len(self.events)

        if not self.active:
            if rel >= self.thresh:
                self.active = True
                self.start_t = t
                self.peak_pitch = float(pitch)
            return len(self.events)

        self.peak_pitch = max(self.peak_pitch, float(pitch))
        duration = t - self.start_t
        if duration > self.max_sec:
            self.interrupt()
            self.holding = True
            return len(self.events)

        amp = self.peak_pitch - self.baseline
        # Recovery relative to excursion size: coming back ~60% from peak suffices,
        # no need to return all the way to a tiny absolute angle.
        release_delta = max(1.1, 0.40 * amp)
        if pitch <= self.baseline + release_delta:
            prominence = self.peak_pitch - (self.baseline + release_delta)
            self.interrupt()
            if (self.min_sec - 1e-6 <= duration <= self.max_sec
                    and prominence >= 1.5
                    and t - self.last_event_t >= self.cooldown):
                self.events.append(t)
                self.total += 1
                self.last_event_t = t
        return len(self.events)
