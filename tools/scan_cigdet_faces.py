"""Find CigDet validation images where MediaPipe also detects the face."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from perception.face import FaceAnalyzer  # noqa: E402


def main() -> int:
    image_dir = ROOT / "data" / "datasets" / "cigdet" / "val" / "images"
    analyzer = FaceAnalyzer()
    found = 0
    for path in sorted(image_dir.glob("*.jpg")):
        img = cv2.imread(str(path))
        if img is None:
            continue
        result = analyzer.process(img)
        if result.detected:
            found += 1
            print(
                path.name,
                "bbox",
                result.bbox,
                "face_width",
                round(result.face_width, 1),
            )
    analyzer.close()
    print("faces found:", found)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
