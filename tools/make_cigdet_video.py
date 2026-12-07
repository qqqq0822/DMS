"""Create a short demo video from a CigDet smoking image."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data" / "datasets" / "cigdet" / "val" / "images" / "smoking_0196.jpg"
DST = ROOT / "data" / "cigdet_demo.mp4"


def pad(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    scale = min(640.0 / w, 480.0 / h)
    resized = cv2.resize(img, (int(w * scale), int(h * scale)))
    canvas = np.zeros((480, 640, 3), dtype=np.uint8)
    y0 = (480 - resized.shape[0]) // 2
    x0 = (640 - resized.shape[1]) // 2
    canvas[y0 : y0 + resized.shape[0], x0 : x0 + resized.shape[1]] = resized
    return canvas


def main() -> int:
    img = cv2.imread(str(SRC))
    if img is None:
        print("missing", SRC)
        return 1
    canvas = pad(img)

    writer = cv2.VideoWriter(
        str(DST), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (640, 480)
    )
    for i in range(300):
        dx = int(3 * np.sin(i / 30.0))
        dy = int(2 * np.sin(i / 37.0))
        mat = np.float32([[1, 0, dx], [0, 1, dy]])
        writer.write(
            cv2.warpAffine(
                canvas, mat, (640, 480), borderMode=cv2.BORDER_REPLICATE
            )
        )
    writer.release()
    print("wrote", DST)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
