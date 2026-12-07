#!/usr/bin/env bash
set -u
CLONE=/tmp/smoke_clone
echo "images: $(find "$CLONE" -name '*.jpg' | wc -l)"
echo "labels: $(find "$CLONE" -name '*.txt' | wc -l)"
echo "--- label sample ---"
f=$(find "$CLONE/train/labels" -name '*.txt' | head -1)
echo "$f"
head -3 "$f"
echo "--- data.yaml ---"
cat "$CLONE/data.yaml"
