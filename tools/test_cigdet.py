"""Run a trained CigDet model on a validation image and save the annotated result."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        default=str(ROOT / "data" / "runs" / "cigdet_small" / "weights" / "best.pt"),
    )
    parser.add_argument("--image", default=None)
    parser.add_argument("--conf", type=float, default=0.25)
    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.exists():
        print("missing model:", model_path)
        return 1

    if args.image:
        image = Path(args.image)
    else:
        candidates = sorted(
            (ROOT / "data" / "datasets" / "cigdet" / "val" / "images").glob("*.jpg")
        )
        if not candidates:
            print("no validation images")
            return 1
        image = candidates[0]

    model = YOLO(str(model_path))
    result = model.predict(
        str(image), conf=args.conf, device="0", verbose=False
    )[0]
    print("image:", image)
    print("detections:", len(result.boxes))
    for box in result.boxes:
        cls_id = int(box.cls.item())
        print(
            cls_id,
            model.names[cls_id],
            round(float(box.conf.item()), 3),
            [round(float(v), 1) for v in box.xyxy[0].tolist()],
        )

    annotated = result.plot()
    out = ROOT / "data" / "cigdet_test.png"
    cv2.imwrite(str(out), annotated)
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
