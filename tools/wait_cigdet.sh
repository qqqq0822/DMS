#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."

while pgrep -f "train_smoke.py --data data/datasets/cigdet/data.yaml" >/dev/null; do
  sleep 15
done

echo "CIGDET_DONE"
for d in cigdet_baseline cigdet_aug cigdet_small; do
  echo "--- $d ---"
  if [ -f "data/runs/$d/results.csv" ]; then
    tail -3 "data/runs/$d/results.csv"
  else
    echo "no results"
  fi
done
