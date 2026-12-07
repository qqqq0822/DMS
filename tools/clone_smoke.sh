#!/usr/bin/env bash
set -u
rm -rf /tmp/smoke_clone
git clone --depth 1 https://huggingface.co/datasets/LibreYOLO/smoke-uvylj /tmp/smoke_clone
echo "--- size ---"
du -sh /tmp/smoke_clone
echo "--- sample image ---"
f=$(ls /tmp/smoke_clone/train/images 2>/dev/null | head -1)
echo "$f"
if [ -n "$f" ]; then
  file "/tmp/smoke_clone/train/images/$f"
fi
