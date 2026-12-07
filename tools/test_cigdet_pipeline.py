"""Run face + cigarette ROI + behaviour logic on one CigDet image."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import CFG  # noqa: E402
from logic.behavior import BehaviorEstimator  # noqa: E402
from perception.face import FaceAnalyzer  # noqa: E402
from perception.hands import HandAnalyzer  # noqa: E402
from perception.objects import ObjectAnalyzer  # noqa: E402
from perception.quality import QualityResult  # noqa: E402


def pad_to_frame(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    scale = min(640.0 / w, 480.0 / h)
    resized = cv2.resize(img, (int(w * scale), int(h * scale)))
    canvas = np.zeros((480, 640, 3), dtype=np.uint8)
    y0 = (480 - resized.shape[0]) // 2
    x0 = (640 - resized.shape[1]) // 2
    canvas[y0 : y0 + resized.shape[0], x0 : x0 + resized.shape[1]] = resized
    return canvas


def main() -> int:
    default = ROOT / "data" / "datasets" / "cigdet" / "val" / "images" / "smoking_0196.jpg"
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else default
    img = cv2.imread(str(path))
    if img is None:
        print("cannot read", path)
        return 1
    frame = pad_to_frame(img)

    # YOLO/CUDA must be warmed up before MediaPipe.
    objects = ObjectAnalyzer(CFG["objects"])
    objects.process(np.zeros((480, 640, 3), dtype=np.uint8), 0)
    face = FaceAnalyzer()
    hand = HandAnalyzer()
    behavior = BehaviorEstimator(
        {
            "phone": CFG["phone"],
            "behavior": CFG["behavior"],
            "suspend_below": 30,
        }
    )
    quality = QualityResult(score=100.0)

    t = 0.0
    result = None
    behavior_state = None
    face_result = None
    hand_result = None
    for i in range(30):
        face_result = face.process(frame)
        hand_result = hand.process(frame)
        result = objects.process(frame, i, face_result)
        behavior_state = behavior.update(
            t, face_result, hand_result, result, quality
        )
        t += 1.0 / 30.0

    print("image:", path.name)
    print("face:", face_result.detected, face_result.bbox)
    print(
        "objects:",
        [
            (o.name, round(o.conf, 3), [round(float(v), 1) for v in o.box])
            for o in result.objects
        ],
    )
    print(
        "smoke_suspected:",
        behavior_state.smoke_suspected,
        "message:",
        behavior_state.message,
    )
    print("evidence:", behavior_state.evidence)

    vis = frame.copy()
    if face_result.detected and face_result.bbox:
        x1, y1, x2, y2 = face_result.bbox
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
    for obj in result.objects:
        x1, y1, x2, y2 = [int(v) for v in obj.box]
        cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 128, 0), 2)
        cv2.putText(
            vis,
            f"{obj.name} {obj.conf:.2f}",
            (x1, max(12, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 128, 0),
            1,
            cv2.LINE_AA,
        )
    out = ROOT / "data" / "cigdet_pipeline.png"
    cv2.imwrite(str(out), vis)
    print("wrote", out)

    face.close()
    hand.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
