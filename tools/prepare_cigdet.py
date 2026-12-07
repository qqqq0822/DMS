"""Prepare the CigDet dataset for Ultralytics YOLO.

CigDet ships 446 train / 111 test images with labels alongside the images.
We reorganise them into train/images, train/labels, val/images, val/labels and
write an absolute-path data.yaml.
"""

from __future__ import annotations

import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data" / "datasets" / "cigdet" / "CigDet_dataset"
DST = ROOT / "data" / "datasets" / "cigdet"
SPLITS = [("train", "train"), ("test", "val")]


def convert_label(path: Path) -> str:
    out = []
    if not path.exists():
        return ""
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.strip().split()
        if len(parts) == 5:
            out.append(line.strip())
        elif len(parts) >= 7:
            cls = parts[0]
            coords = [float(v) for v in parts[1:]]
            xs, ys = coords[0::2], coords[1::2]
            x1, x2 = min(xs), max(xs)
            y1, y2 = min(ys), max(ys)
            w, h = x2 - x1, y2 - y1
            if w > 0 and h > 0:
                out.append(
                    f"{cls} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {w:.6f} {h:.6f}"
                )
    return "\n".join(out) + ("\n" if out else "")


def main() -> int:
    if not SRC.exists():
        print(f"missing raw dataset: {SRC}")
        return 1

    total = 0
    for src_split, dst_split in SPLITS:
        src_dir = SRC / src_split
        if not src_dir.exists():
            print("missing split", src_dir)
            continue
        img_dst = DST / dst_split / "images"
        lbl_dst = DST / dst_split / "labels"
        img_dst.mkdir(parents=True, exist_ok=True)
        lbl_dst.mkdir(parents=True, exist_ok=True)

        images = sorted(src_dir.glob("*.jpg"))
        for img in images:
            shutil.copy2(img, img_dst / img.name)
            label = src_dir / f"{img.stem}.txt"
            (lbl_dst / f"{img.stem}.txt").write_text(
                convert_label(label), encoding="utf-8"
            )
        total += len(images)
        print(f"{src_split} -> {dst_split}: {len(images)} images")

    yaml = DST / "data.yaml"
    yaml.write_text(
        f"path: {DST}\n"
        "train: train/images\n"
        "val: val/images\n"
        "names:\n- cigarette\n"
        "nc: 1\n",
        encoding="utf-8",
    )
    (DST / "SOURCE.txt").write_text(
        "CigDet (Cigarette Detection) Dataset\n"
        "https://data.mendeley.com/datasets/6hyrr8typ7/1\n"
        "DOI: 10.17632/6hyrr8typ7.1\n"
        "License: CC BY 4.0\n"
        "557 images, single class cigarette, YOLO bbox labels\n",
        encoding="utf-8",
    )
    print(f"total images: {total}")
    print("wrote", yaml)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
