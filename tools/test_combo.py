"""Isolate the MediaPipe + Ultralytics coexistence crash."""

import os
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
img = cv2.imread(str(ROOT / "data" / "scene_open.png"))
if img is None:
    img = cv2.imread(str(ROOT / "data" / "portrait.jpg"))
print("image", None if img is None else img.shape, flush=True)


def run_face() -> None:
    import mediapipe as mp

    print("mediapipe imported", mp.__version__, flush=True)
    fm = mp.solutions.face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    print("facemesh created", flush=True)
    res = fm.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    print("face processed", bool(res.multi_face_landmarks), flush=True)


def run_yolo() -> None:
    from ultralytics import YOLO

    print("ultralytics imported", flush=True)
    model = YOLO("yolo11n.pt")
    print("yolo loaded", flush=True)
    device = os.environ.get("DMS_TEST_DEVICE", "cpu")
    r = model.predict(img, device=device, verbose=False)
    print("yolo predicted", len(r[0].boxes), flush=True)


order = sys.argv[1] if len(sys.argv) > 1 else "face_first"
print("order", order, flush=True)
if order == "face_first":
    run_face()
    run_yolo()
else:
    run_yolo()
    run_face()
print("DONE", flush=True)
