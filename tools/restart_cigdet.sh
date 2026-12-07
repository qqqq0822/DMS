#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."

# Stop the chained/current CigDet attempt (it just started; avoid OOM).
kill 138925 139078 2>/dev/null || true
pkill -f "train_smoke.py --data data/datasets/cigdet/data.yaml" 2>/dev/null || true
sleep 2

rm -rf data/runs/cigdet_baseline data/runs/cigdet_aug data/runs/cigdet_small

nohup ~/.venvs/dms/bin/python tools/train_smoke.py \
  --data data/datasets/cigdet/data.yaml \
  --prefix cigdet --mode all \
  --epochs 50 --imgsz 640 --batch 8 --device 0 \
  > /tmp/cigdet_train.log 2>&1 &

echo $! > /tmp/cigdet_train.pid
echo "started CigDet training pid=$(cat /tmp/cigdet_train.pid)"
