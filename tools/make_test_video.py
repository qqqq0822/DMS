"""Create a short synthetic test video from a still portrait.

This is only for pipeline smoke-testing (face detection, HUD, video writing).
It cannot validate fatigue/distraction accuracy; use a real recorded clip for
that.
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    src = ROOT / "data" / "portrait.jpg"
    dst = ROOT / "data" / "demo.mp4"
    if not src.exists():
        print(f"missing {src}")
        return 1

    img = cv2.imread(str(src))
    if img is None:
        print(f"cannot read {src}")
        return 1

    h, w = img.shape[:2]
    scale = min(640.0 / w, 480.0 / h)
    resized = cv2.resize(img, (int(w * scale), int(h * scale)))
    canvas = np.zeros((480, 640, 3), dtype=np.uint8)
    y0 = (480 - resized.shape[0]) // 2
    x0 = (640 - resized.shape[1]) // 2
    canvas[y0 : y0 + resized.shape[0], x0 : x0 + resized.shape[1]] = resized

    writer = cv2.VideoWriter(
        str(dst), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (640, 480)
    )
    if not writer.isOpened():
        print(f"cannot open writer {dst}")
        return 1

    frames = 300  # 10 seconds at 30 fps
    for i in range(frames):
        dx = int(8 * np.sin(i / 20.0))
        dy = int(5 * np.sin(i / 25.0))
        mat = np.float32([[1, 0, dx], [0, 1, dy]])
        frame = cv2.warpAffine(canvas, mat, (640, 480))
        writer.write(frame)
    writer.release()
    print(f"wrote {dst} ({frames} frames)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
