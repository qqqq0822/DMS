"""Build a synthetic 20 s demo video: normal -> eyes closed -> yawn -> closed.

Only for visual demo/testing of the state machine. Use a real recorded clip
for threshold validation.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FPS = 30.0


def to_canvas(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    scale = min(640.0 / w, 480.0 / h)
    resized = cv2.resize(img, (int(w * scale), int(h * scale)))
    canvas = np.zeros((480, 640, 3), dtype=np.uint8)
    y0 = (480 - resized.shape[0]) // 2
    x0 = (640 - resized.shape[1]) // 2
    canvas[y0 : y0 + resized.shape[0], x0 : x0 + resized.shape[1]] = resized
    return canvas


def main() -> int:
    open_img = cv2.imread(str(ROOT / "data" / "portrait.jpg"))
    closed_img = cv2.imread(str(ROOT / "data" / "portrait_eyes_closed.jpg"))
    yawn_img = cv2.imread(str(ROOT / "data" / "portrait_yawn.jpg"))
    if open_img is None or closed_img is None or yawn_img is None:
        print("missing portrait images; run make_expression_images.py first")
        return 1

    images = {
        "open": to_canvas(open_img),
        "closed": to_canvas(closed_img),
        "yawn": to_canvas(yawn_img),
    }
    segments = [
        (0.0, 3.0, "open"),
        (3.0, 6.0, "closed"),
        (6.0, 9.0, "open"),
        (9.0, 12.0, "yawn"),
        (12.0, 15.0, "open"),
        (15.0, 18.0, "closed"),
        (18.0, 20.0, "open"),
    ]

    dst = ROOT / "data" / "demo_scenario.mp4"
    writer = cv2.VideoWriter(
        str(dst), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (640, 480)
    )
    frames = int(segments[-1][1] * FPS)
    fade = 0.25

    for i in range(frames):
        t = i / FPS
        idx = next(j for j, (s, e, _) in enumerate(segments) if s <= t < e)
        start, end, name = segments[idx]
        frame = images[name].copy()

        if idx > 0 and t - start < fade:
            prev = images[segments[idx - 1][2]]
            alpha = (t - start) / fade
            frame = cv2.addWeighted(prev, 1.0 - alpha, frame, alpha, 0.0)

        # Small natural drift so the face is not perfectly static.
        dx = int(3 * np.sin(i / 30.0))
        dy = int(2 * np.sin(i / 37.0))
        mat = np.float32([[1, 0, dx], [0, 1, dy]])
        frame = cv2.warpAffine(frame, mat, (640, 480), borderMode=cv2.BORDER_REPLICATE)
        writer.write(frame)

    writer.release()
    print(f"wrote {dst} ({frames} frames)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
