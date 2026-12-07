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
    def __init__(self, mar_thresh: float, min_sec: float, window_sec: float):
        self.thresh = mar_thresh
        self.min_sec = min_sec
        self.window = window_sec
        self.open_since = None
        self.events: deque = deque()

    def update(self, t: float, mar: float) -> int:
        if mar >= self.thresh:
            if self.open_since is None:
                self.open_since = t
        else:
            if self.open_since is not None:
                if t - self.open_since >= self.min_sec:
                    self.events.append(t)
                self.open_since = None

        while self.events and self.events[0] < t - self.window:
            self.events.popleft()
        return len(self.events)


class NodDetector:
    """Counts downward head nods (pitch crossing a threshold)."""

    def __init__(self, pitch_thresh: float, min_sec: float = 0.4, window_sec: float = 60.0):
        self.thresh = pitch_thresh
        self.min_sec = min_sec
        self.window = window_sec
        self.down_since = None
        self.events: deque = deque()

    def update(self, t: float, pitch: float) -> int:
        down = pitch > self.thresh
        if down:
            if self.down_since is None:
                self.down_since = t
        else:
            if self.down_since is not None:
                if t - self.down_since >= self.min_sec:
                    self.events.append(t)
                self.down_since = None

        while self.events and self.events[0] < t - self.window:
            self.events.popleft()
        return len(self.events)
