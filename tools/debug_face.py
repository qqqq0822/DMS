"""Print face metrics for a still image (threshold debugging)."""

import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from perception.face import FaceAnalyzer  # noqa: E402


def main() -> int:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "portrait.jpg"
    img = cv2.imread(str(path))
    if img is None:
        print(f"cannot read {path}")
        return 1
    fa = FaceAnalyzer()
    r = fa.process(img)
    print("detected", r.detected)
    if r.detected:
        print("ear", round(r.ear, 4), "left", round(r.ear_left, 4), "right", round(r.ear_right, 4))
        print("mar", round(r.mar, 4))
        print("yaw", round(r.yaw, 2), "pitch", round(r.pitch, 2), "roll", round(r.roll, 2))
        print("gaze", r.gaze_zone)
        print("bbox", r.bbox, "face_width", round(r.face_width, 2))
    fa.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
