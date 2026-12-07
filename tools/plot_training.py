"""Plot baseline / augmented / small-object training metrics from results.csv."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
COLORS = {
    "baseline": "#94a3b8",
    "aug": "#22c55e",
    "small": "#38bdf8",
}


def read_run(path: Path):
    rows = []
    if not path.exists():
        return rows
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                rows.append(
                    {
                        "epoch": int(float(row.get("epoch", 0))) + 1,
                        "mAP50": float(row.get("metrics/mAP50(B)", 0)),
                        "mAP50_95": float(row.get("metrics/mAP50-95(B)", 0)),
                        "precision": float(row.get("metrics/precision(B)", 0)),
                        "recall": float(row.get("metrics/recall(B)", 0)),
                        "train_box": float(row.get("train/box_loss", 0)),
                        "train_cls": float(row.get("train/cls_loss", 0)),
                        "val_box": float(row.get("val/box_loss", 0)),
                        "val_cls": float(row.get("val/cls_loss", 0)),
                    }
                )
            except (TypeError, ValueError):
                continue
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prefix", default="smoke")
    args = parser.parse_args()

    runs = {
        name: ROOT / "data" / "runs" / f"{args.prefix}_{name}" / "results.csv"
        for name in ("baseline", "aug", "small")
    }
    data = {name: read_run(path) for name, path in runs.items()}
    data = {name: rows for name, rows in data.items() if rows}
    if not data:
        print("no results.csv yet; train first")
        return 1

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle(f"YOLO11s {args.prefix}: baseline vs augmentation vs small", fontsize=14)

    ax = axes[0][0]
    for name, rows in data.items():
        epochs = [r["epoch"] for r in rows]
        ax.plot(epochs, [r["mAP50"] for r in rows], color=COLORS[name], label=f"{name} mAP50")
        ax.plot(
            epochs,
            [r["mAP50_95"] for r in rows],
            color=COLORS[name],
            linestyle="--",
            label=f"{name} mAP50-95",
        )
    ax.set_title("mAP")
    ax.set_xlabel("epoch")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    ax = axes[0][1]
    for name, rows in data.items():
        epochs = [r["epoch"] for r in rows]
        ax.plot(epochs, [r["precision"] for r in rows], color=COLORS[name], label=f"{name} P")
        ax.plot(
            epochs,
            [r["recall"] for r in rows],
            color=COLORS[name],
            linestyle="--",
            label=f"{name} R",
        )
    ax.set_title("precision / recall")
    ax.set_xlabel("epoch")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    ax = axes[1][0]
    for name, rows in data.items():
        epochs = [r["epoch"] for r in rows]
        ax.plot(epochs, [r["train_box"] for r in rows], color=COLORS[name], label=f"{name} box")
        ax.plot(
            epochs,
            [r["train_cls"] for r in rows],
            color=COLORS[name],
            linestyle="--",
            label=f"{name} cls",
        )
    ax.set_title("train loss")
    ax.set_xlabel("epoch")
    ax.set_ylim(0, 12)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    ax = axes[1][1]
    for name, rows in data.items():
        epochs = [r["epoch"] for r in rows]
        ax.plot(epochs, [r["val_box"] for r in rows], color=COLORS[name], label=f"{name} box")
        ax.plot(
            epochs,
            [r["val_cls"] for r in rows],
            color=COLORS[name],
            linestyle="--",
            label=f"{name} cls",
        )
    ax.set_title("val loss (clipped at 12)")
    ax.set_xlabel("epoch")
    ax.set_ylim(0, 12)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out = ROOT / "data" / "runs" / f"training_compare_{args.prefix}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
