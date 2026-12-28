"""One browser producer, one DMS consumer. Only keep the newest frame."""
from io import BytesIO
import secrets
import threading
import time

import cv2
import numpy as np
from PIL import Image


def decode_jpeg(data):
    if not 0 < len(data) <= 512 * 1024:
        raise ValueError("摄像头帧大小异常")
    with Image.open(BytesIO(data), formats=["JPEG"]) as im:
        if max(im.size) > 960 or min(im.size) < 120:
            raise ValueError("摄像头画面尺寸不支持")
    frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("摄像头画面无法解码")
    return frame


class BrowserCamera:
    is_video = False
    kind = "browser"
    frame_count = 0
    fps = 20.0
    timeout = 8.0

    def __init__(self, samples):
        self.remote = False
        self.read_sequence = 0
        self.overlay = None
        self.transport = "等待传帧"
        self.received = {"HTTP":0, "VP8":0, "JPEG":0}
        self.stream_opens = 0
        self.samples = samples
        self.height, self.width = samples[-1].shape[:2]
        self.token = secrets.token_urlsafe(32)
        self.ready = threading.Condition()
        self.index = self.sequence = 0
        self.pending = samples[-1]
        self.last = self.start = None
        self.elapsed = 0.
        self.stopped = False

    def push(self, seq, frame, elapsed_ms=None, transport="JPEG"):
        with self.ready:
            if self.stopped or seq <= self.sequence:
                return
            if frame.shape[:2] != (self.height, self.width):
                raise ValueError("画面尺寸改变，请重新开启摄像头")
            self.last = time.monotonic()
            self.transport = transport
            self.received[transport] += 1
            # Capture time is independent of network and JPEG encoding jitter.
            arrival = self.last - self.start if self.start is not None else 0.
            capture = elapsed_ms / 1000 if elapsed_ms is not None else arrival
            if not self.elapsed < capture <= arrival + 1.0 or capture < arrival - 2.0:
                capture = max(self.elapsed + .001, arrival)
            self.elapsed = capture
            self.sequence = seq
            self.pending = frame
            self.ready.notify()

    def read(self):
        with self.ready:
            self.ready.wait_for(lambda: self.pending is not None or self.stopped, timeout=.1)
            now = time.monotonic()
            if self.start is None:
                self.start = self.last = now
                self.samples = []
            if now - self.last > self.timeout:
                self.stopped = True
            if self.stopped or self.pending is None:
                return None, 0., self.index
            frame, self.pending = self.pending, None
            self.read_sequence = self.sequence
            self.index += 1
            return frame, self.elapsed, self.index - 1

    def release(self):
        with self.ready:
            self.stopped = True
            self.pending = None
            self.samples = []
            self.ready.notify_all()
