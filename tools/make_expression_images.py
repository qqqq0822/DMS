"""Create edited portraits (eyes closed / yawning) for a synthetic demo video.

This is only a demo asset. It edits the eyes/mouth regions using FaceMesh
landmarks; it is not a substitute for real driver footage.
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from perception.face import LEFT_EYE, RIGHT_EYE, FaceAnalyzer  # noqa: E402

MOUTH_TOP = 13
MOUTH_BOTTOM = 14
MOUTH_LEFT = 61
MOUTH_RIGHT = 291


def skin_color(img: np.ndarray, lm: np.ndarray) -> tuple:
    # Sample a patch between the eyebrows and the nose.
    cx = int((lm[151][0] + lm[1][0]) / 2)
    cy = int((lm[151][1] + lm[1][1]) / 2)
    patch = img[max(0, cy - 8) : cy + 8, max(0, cx - 12) : cx + 12]
    if patch.size == 0:
        return (180, 180, 180)
    return tuple(int(v) for v in np.median(patch.reshape(-1, 3), axis=0))


def close_eyes(img: np.ndarray, lm: np.ndarray, color) -> np.ndarray:
    out = img.copy()
    for eye in (RIGHT_EYE, LEFT_EYE):
        pts = lm[eye]
        x1, y1 = pts.min(axis=0)
        x2, y2 = pts.max(axis=0)
        cx = int((x1 + x2) / 2)
        cy = int((y1 + y2) / 2)
        ax = max(4, int((x2 - x1) * 0.62))
        ay = max(3, int((y2 - y1) * 0.75))
        cv2.ellipse(out, (cx, cy), (ax, ay), 0, 0, 360, color, -1)
        # Eyelid line: upper eye points, slightly compressed.
        upper = pts[[1, 2]] if eye is RIGHT_EYE else pts[[1, 2]]
        p1, p2 = upper[0], upper[1]
        cv2.line(
            out,
            (int(p1[0]), int(p1[1] + 2)),
            (int(p2[0]), int(p2[1] + 2)),
            (40, 40, 60),
            max(2, int((x2 - x1) * 0.06)),
            cv2.LINE_AA,
        )
    return out


def open_mouth(img: np.ndarray, lm: np.ndarray) -> np.ndarray:
    out = img.copy()
    top = lm[MOUTH_TOP]
    bottom = lm[MOUTH_BOTTOM]
    left = lm[MOUTH_LEFT]
    right = lm[MOUTH_RIGHT]
    cx = int((left[0] + right[0]) / 2)
    cy = int((top[1] + bottom[1]) / 2)
    ax = int((right[0] - left[0]) * 0.42)
    ay = int(max(12, (bottom[1] - top[1]) * 3.2))
    cv2.ellipse(out, (cx, cy), (ax, ay), 0, 0, 360, (25, 20, 35), -1)
    # Teeth hint.
    cv2.ellipse(
        out,
        (cx, cy - ay // 2),
        (int(ax * 0.8), max(3, ay // 6)),
        0,
        0,
        180,
        (225, 230, 235),
        -1,
    )
    return out


def main() -> int:
    src = ROOT / "data" / "portrait.jpg"
    img = cv2.imread(str(src))
    fa = FaceAnalyzer()
    r = fa.process(img)
    if not r.detected or r.landmarks is None:
        print("no face in portrait")
        return 1
    lm = r.landmarks
    color = skin_color(img, lm)

    closed = close_eyes(img, lm, color)
    yawn = open_mouth(img, lm)
    cv2.imwrite(str(ROOT / "data" / "portrait_eyes_closed.jpg"), closed)
    cv2.imwrite(str(ROOT / "data" / "portrait_yawn.jpg"), yawn)
    fa.close()
    print("wrote portrait_eyes_closed.jpg and portrait_yawn.jpg")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
