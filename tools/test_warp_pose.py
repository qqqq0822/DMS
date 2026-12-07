"""Check how the head-pose estimator responds to synthetic out-of-plane warps."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from perception.face import FaceAnalyzer  # noqa: E402


def rotation_homography(w: int, h: int, ax: float, ay: float, az: float) -> np.ndarray:
    f = float(w)
    k = np.array([[f, 0, w / 2.0], [0, f, h / 2.0], [0, 0, 1]], dtype=np.float64)
    rx = math.radians(ax)
    ry = math.radians(ay)
    rz = math.radians(az)
    Rx = np.array([[1, 0, 0], [0, math.cos(rx), -math.sin(rx)], [0, math.sin(rx), math.cos(rx)]])
    Ry = np.array([[math.cos(ry), 0, math.sin(ry)], [0, 1, 0], [-math.sin(ry), 0, math.cos(ry)]])
    Rz = np.array([[math.cos(rz), -math.sin(rz), 0], [math.sin(rz), math.cos(rz), 0], [0, 0, 1]])
    return k @ (Rz @ Ry @ Rx) @ np.linalg.inv(k)


def main() -> int:
    img = cv2.imread(str(ROOT / "data" / "portrait.jpg"))
    h, w = img.shape[:2]
    scale = min(640.0 / w, 480.0 / h)
    resized = cv2.resize(img, (int(w * scale), int(h * scale)))
    canvas = np.zeros((480, 640, 3), dtype=np.uint8)
    y0 = (480 - resized.shape[0]) // 2
    x0 = (640 - resized.shape[1]) // 2
    canvas[y0 : y0 + resized.shape[0], x0 : x0 + resized.shape[1]] = resized

    for label, ax, ay, az in [
        ("yaw -30", 0, -30, 0),
        ("yaw -15", 0, -15, 0),
        ("front", 0, 0, 0),
        ("yaw +15", 0, 15, 0),
        ("yaw +30", 0, 30, 0),
        ("pitch +20", 20, 0, 0),
        ("pitch -20", -20, 0, 0),
        ("roll +15", 0, 0, 15),
    ]:
        hmat = rotation_homography(640, 480, ax, ay, az)
        warped = cv2.warpPerspective(canvas, hmat, (640, 480), borderMode=cv2.BORDER_REPLICATE)
        fa = FaceAnalyzer()
        r = fa.process(warped)
        if r.detected:
            print(
                f"{label:10s} detected yaw={r.yaw:6.1f} pitch={r.pitch:6.1f} "
                f"roll={r.roll:6.1f} ear={r.ear:.3f} mar={r.mar:.3f} gaze={r.gaze_zone}"
            )
        else:
            print(f"{label:10s} no face")
        fa.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
