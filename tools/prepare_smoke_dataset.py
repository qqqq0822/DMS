"""Prepare smoke-uvylj for YOLO detection.

The Hugging Face repo stores polygon segmentation labels and git-lfs pointer
files (git-lfs is not installed here). We:
  1. read the full file list from the shallow clone,
  2. download each image through the HF resolve endpoint (server-side LFS),
  3. convert polygon labels to YOLO bounding boxes.
"""

from __future__ import annotations

import concurrent.futures
import shutil
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CLONE = Path("/tmp/smoke_clone")
DEST = ROOT / "data" / "datasets" / "smoke"
BASE = "https://huggingface.co/datasets/LibreYOLO/smoke-uvylj/resolve/main/"
SPLITS = ["train", "valid", "test"]


def polygon_to_bbox(line: str):
    parts = line.strip().split()
    if len(parts) < 7:
        return None
    cls = parts[0]
    coords = [float(v) for v in parts[1:]]
    xs = coords[0::2]
    ys = coords[1::2]
    x1, x2 = min(xs), max(xs)
    y1, y2 = min(ys), max(ys)
    w, h = x2 - x1, y2 - y1
    if w <= 0 or h <= 0:
        return None
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    return f"{cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"


def convert_label(path: Path) -> str:
    out = []
    if path.exists():
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            bbox = polygon_to_bbox(line)
            if bbox:
                out.append(bbox)
    return "\n".join(out) + ("\n" if out else "")


def download_image(rel: str):
    dst = DEST / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 1024:
        return True
    url = BASE + urllib.parse.quote(rel)
    req = urllib.request.Request(url, headers={"User-Agent": "dms-demo"})
    try:
        with urllib.request.urlopen(req, timeout=90) as response:
            data = response.read()
        if len(data) < 1024 or data[:7] == b"version":
            return False
        dst.write_bytes(data)
        return True
    except Exception as exc:
        print("FAILED", rel, exc)
        return False


def main() -> int:
    if not CLONE.exists():
        print(f"clone missing: {CLONE}")
        return 1
    DEST.mkdir(parents=True, exist_ok=True)

    images = []
    label_count = 0
    for split in SPLITS:
        img_dir = CLONE / split / "images"
        lbl_dir = CLONE / split / "labels"
        if not img_dir.exists():
            continue
        for img in sorted(img_dir.iterdir()):
            if img.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            rel = img.relative_to(CLONE).as_posix()
            images.append(rel)
            label_src = lbl_dir / f"{img.stem}.txt"
            label_dst = DEST / split / "labels" / f"{img.stem}.txt"
            label_dst.parent.mkdir(parents=True, exist_ok=True)
            label_dst.write_text(convert_label(label_src), encoding="utf-8")
            label_count += 1

    print(f"images={len(images)} labels={label_count}; downloading...")
    ok = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        for result in pool.map(download_image, images):
            ok += int(result)
    print(f"downloaded {ok}/{len(images)} images")

    yaml_src = CLONE / "data.yaml"
    if yaml_src.exists():
        shutil.copy2(yaml_src, DEST / "data.yaml")
    (DEST / "SOURCE.txt").write_text(
        "LibreYOLO/smoke-uvylj\n"
        "Source: https://huggingface.co/datasets/LibreYOLO/smoke-uvylj\n"
        "Original: https://universe.roboflow.com/roboflow-100/smoke-uvylj/dataset/1\n"
        "License: CC-BY-4.0\n"
        "Polygon labels converted to bounding boxes by tools/prepare_smoke_dataset.py\n",
        encoding="utf-8",
    )
    print("ready:", DEST)
    return 0 if ok == len(images) else 2


if __name__ == "__main__":
    raise SystemExit(main())
