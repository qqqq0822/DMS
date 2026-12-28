"""Build three small, separate YOLO detection datasets from COCO 2017."""
import random
import re
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen, urlretrieve

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "data" / "datasets"
CLASSES = {"67": "phone", "41": "cup", "39": "bottle"}
LABELS = "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco2017labels.zip"


def download(job):
    split, stem, dest, boxes = job
    img = dest / "images" / (stem + ".jpg")
    label = dest / "labels" / (stem + ".txt")
    url = f"https://s3.amazonaws.com/images.cocodataset.org/{split}2017/{stem}.jpg"
    if not img.exists():
        for attempt in range(3):
            try:
                with urlopen(url, timeout=20) as response:
                    data = response.read()
                if cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) is None:
                    raise ValueError(url)
                img.write_bytes(data)
                break
            except (OSError, ValueError):
                if attempt == 2:
                    raise
    label.write_text("".join("0 " + box + "\n" for box in boxes))


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    archive = ROOT / "coco2017labels.zip"
    if not archive.exists():
        urlretrieve(LABELS, archive)
    jobs = []
    with zipfile.ZipFile(archive) as z:
        for split, count in (("train", 48), ("val", 16)):
            names = sorted(n for n in z.namelist()
                           if re.fullmatch(rf"coco/labels/{split}2017/\d{{12}}\.txt", n))
            random.Random(42).shuffle(names)
            samples = {key: [] for key in CLASSES}
            for name in names:
                labels = [row.split() for row in z.read(name).decode().splitlines() if row.strip()]
                for key, items in samples.items():
                    if len(items) >= count:
                        continue
                    boxes = [row[1:] for row in labels if row[0] == key]
                    # Require one visible target, but keep all its annotations.
                    if any(float(b[2])*float(b[3]) >= .006 for b in boxes):
                        items.append((Path(name).stem, [" ".join(b) for b in boxes]))
                    elif not boxes and any(r[0] in CLASSES for r in labels) and len(items) < count//4:
                        items.append((Path(name).stem, []))
                if all(len(s) == count for s in samples.values()):
                    break
            for key, items in samples.items():
                if len(items) != count:
                    raise ValueError(f"{split} {key}: only {len(items)} samples")
                dest = ROOT / CLASSES[key] / split
                for folder in ("images", "labels"):
                    (dest / folder).mkdir(parents=True, exist_ok=True)
                jobs.extend((split, stem, dest, boxes) for stem, boxes in items)
                print(split, CLASSES[key], len(items), "positive", sum(bool(b) for _, b in items), flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(download, jobs))
    for name in CLASSES.values():
        folder = ROOT / name
        (folder / "data.yaml").write_text(
            f"path: {folder.as_posix()}\ntrain: train/images\nval: val/images\nnames: [{name}]\n")


if __name__ == "__main__":
    main()
