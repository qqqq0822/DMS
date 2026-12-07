"""Frame source: camera, video file or RTSP stream."""

from __future__ import annotations

import time
from typing import Optional, Tuple

import cv2
import numpy as np


class FrameSource:
    def __init__(
        self,
        source,
        width: int = 640,
        height: int = 480,
        loop: bool = True,
    ) -> None:
        self.width = int(width)
        self.height = int(height)
        self.loop = bool(loop)
        self.read_idx = 0
        self.total_idx = 0
        self.start_time = time.time()

        src = str(source)
        if isinstance(source, int) or src.isdigit():
            self.cap = cv2.VideoCapture(int(src))
            self.kind = "camera"
            self.is_video = False
        elif src.startswith(("rtsp://", "http://", "https://")):
            self.cap = cv2.VideoCapture(src)
            self.kind = "stream"
            self.is_video = False
        else:
            self.cap = cv2.VideoCapture(src)
            self.kind = "video"
            self.is_video = True

        if not self.cap.isOpened():
            raise RuntimeError(f"无法打开输入源: {source}")

        if self.is_video:
            fps = self.cap.get(cv2.CAP_PROP_FPS)
            self.fps = float(fps) if fps and fps > 1.0 else 30.0
            self.frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        else:
            fps = self.cap.get(cv2.CAP_PROP_FPS)
            self.fps = float(fps) if fps and fps > 1.0 else 30.0
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            self.frame_count = 0

    def read(self) -> Tuple[Optional[np.ndarray], float, int]:
        ret, frame = self.cap.read()
        if not ret:
            if self.is_video and self.loop:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                self.read_idx = 0
                ret, frame = self.cap.read()
            if not ret:
                return None, 0.0, self.total_idx

        if frame.shape[1] != self.width or frame.shape[0] != self.height:
            frame = cv2.resize(frame, (self.width, self.height))

        if self.is_video:
            t = self.total_idx / self.fps
        else:
            t = time.time() - self.start_time

        idx = self.total_idx
        self.read_idx += 1
        self.total_idx += 1
        return frame, t, idx

    def release(self) -> None:
        self.cap.release()
