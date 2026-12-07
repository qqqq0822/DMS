#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."

~/.venvs/dms/bin/python tools/prepare_smoke_dataset.py

echo "--- images ---"
find data/datasets/smoke -name '*.jpg' | wc -l
echo "--- labels ---"
find data/datasets/smoke -name '*.txt' | wc -l
echo "--- yaml ---"
cat data/datasets/smoke/data.yaml
echo "--- sample label ---"
f=$(find data/datasets/smoke/train/labels -name '*.txt' | head -1)
echo "$f"
head -2 "$f"
echo "--- image check ---"
f=$(find data/datasets/smoke/train/images -name '*.jpg' | head -1)
file "$f"
echo "--- size ---"
du -sh data/datasets/smoke
