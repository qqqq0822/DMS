"""Train YOLO11 on a DMS detection dataset: baseline vs augmented.

Examples:
    python tools/train_smoke.py --data data/datasets/smoke/data.yaml --mode both
    python tools/train_smoke.py --data ... --mode aug --imgsz 960 --model yolo11s.pt

The baseline run disables every augmentation; the augmented run enables the
standard small-object recipe (mosaic, mixup, HSV, scale, perspective, flips,
erasing). Both write to data/runs/<name>/results.csv, which the web dashboard
plots.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent

NO_AUG = {
    "hsv_h": 0.0,
    "hsv_s": 0.0,
    "hsv_v": 0.0,
    "degrees": 0.0,
    "translate": 0.0,
    "scale": 0.0,
    "shear": 0.0,
    "perspective": 0.0,
    "flipud": 0.0,
    "fliplr": 0.0,
    "mosaic": 0.0,
    "mixup": 0.0,
    "copy_paste": 0.0,
    "erasing": 0.0,
}

AUG = {
    "hsv_h": 0.015,
    "hsv_s": 0.70,
    "hsv_v": 0.40,
    "degrees": 10.0,
    "translate": 0.10,
    "scale": 0.50,
    "shear": 2.0,
    "perspective": 0.0005,
    "flipud": 0.0,
    "fliplr": 0.5,
    "mosaic": 1.0,
    "mixup": 0.10,
    "copy_paste": 0.0,
    "erasing": 0.40,
    "close_mosaic": 10,
}


def train_one(
    name: str,
    data: str,
    model_name: str,
    epochs: int,
    imgsz: int,
    batch: int,
    device: str,
    augment: dict,
) -> None:
    print(f"[train] {name}: model={model_name} imgsz={imgsz} aug={bool(any(augment.values()))}")
    model = YOLO(model_name)
    model.train(
        data=data,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        workers=4,
        project=str(ROOT / "data" / "runs"),
        name=name,
        exist_ok=True,
        patience=20,
        cache=True,
        plots=True,
        **augment,
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", help="defaults to data/datasets/<prefix>/data.yaml")
    parser.add_argument("--model", default="yolo11s.pt")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="0")
    parser.add_argument("--prefix", default="smoke", help="smoke, cigdet, phone, cup or bottle")
    parser.add_argument(
        "--mode",
        choices=["baseline", "aug", "both", "small", "all"],
        default="both",
    )
    args = parser.parse_args()
    if not args.data:
        args.data = str(ROOT / "data" / "datasets" / args.prefix / "data.yaml")

    if not Path(args.data).exists():
        print(f"data.yaml not found: {args.data}")
        return 1

    if args.mode in ("baseline", "both", "all"):
        train_one(
            f"{args.prefix}_baseline",
            args.data,
            args.model,
            args.epochs,
            args.imgsz,
            args.batch,
            args.device,
            NO_AUG,
        )
    if args.mode in ("aug", "both", "all"):
        train_one(
            f"{args.prefix}_aug",
            args.data,
            args.model,
            args.epochs,
            args.imgsz,
            args.batch,
            args.device,
            AUG,
        )
    if args.mode in ("small", "all"):
        # High-resolution run for small objects; batch lowered to fit 12 GB.
        train_one(
            f"{args.prefix}_small",
            args.data,
            args.model,
            args.epochs,
            960,
            max(4, args.batch // 2),
            args.device,
            AUG,
        )
    print("training done; results are in data/runs/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
