"""Event log, annotated video and event snapshots."""

from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np


class EventLogger:
    def __init__(self, path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.file = open(self.path, "w", newline="", encoding="utf-8")
        self.writer = csv.writer(self.file)
        self.writer.writerow(["time_sec", "event", "level", "message", "evidence"])

    def log(self, t: float, event: str, level: int, message: str, evidence: str = "") -> None:
        self.writer.writerow([f"{t:.2f}", event, level, message, evidence])
        self.file.flush()

    def close(self) -> None:
        self.file.close()


class VideoRecorder:
    def __init__(self, path, fps: float, size) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self.writer = cv2.VideoWriter(str(self.path), fourcc, float(fps), size)
        if not self.writer.isOpened():
            print(f"[recorder] warning: cannot open video writer {self.path}")

    def write(self, frame: np.ndarray) -> None:
        self.writer.write(frame)

    def close(self) -> None:
        self.writer.release()


class SnapshotWriter:
    def __init__(self, directory) -> None:
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)

    def save(self, frame: np.ndarray, t: float, key: str) -> Path:
        safe_key = "".join(c if c.isalnum() or c in "-_" else "_" for c in key)
        path = self.dir / f"{t:08.2f}_{safe_key}.jpg"
        cv2.imwrite(str(path), frame)
        return path
