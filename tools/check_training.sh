#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."

echo "--- process ---"
ps aux | grep train_smoke | grep -v grep | head -2 || true

for d in smoke_baseline smoke_aug; do
  echo "--- $d ---"
  if [ -f "data/runs/$d/results.csv" ]; then
    tail -2 "data/runs/$d/results.csv"
  else
    echo "no results.csv"
  fi
done

echo "--- gpu ---"
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
