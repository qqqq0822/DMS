"""Smoke-test YOLO11n on a still frame."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ultralytics import YOLO  # noqa: E402


def main() -> int:
    image = ROOT / "data" / "scene_open.png"
    if not image.exists():
        image = ROOT / "data" / "portrait.jpg"
    model = YOLO("yolo11n.pt")
    results = model.predict(
        str(image), device="0", conf=0.25, verbose=False
    )
    r = results[0]
    print("speed", r.speed)
    print("detections", len(r.boxes))
    for box in r.boxes:
        cls_id = int(box.cls.item())
        print(
            cls_id,
            model.names[cls_id],
            round(float(box.conf.item()), 3),
            [round(float(v), 1) for v in box.xyxy[0].tolist()],
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
