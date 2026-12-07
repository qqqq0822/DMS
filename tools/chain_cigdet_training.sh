#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."

echo "[chain] waiting for smoke training to finish..."
while pgrep -f "train_smoke.py --data data/datasets/smoke/data.yaml" >/dev/null; do
  sleep 10
done

echo "[chain] smoke finished; starting CigDet baseline/aug/small"
~/.venvs/dms/bin/python tools/train_smoke.py \
  --data data/datasets/cigdet/data.yaml \
  --prefix cigdet --mode all \
  --epochs 50 --imgsz 640 --batch 16 --device 0

echo "[chain] CigDet training done"
