#!/usr/bin/env bash
if [ -f /tmp/dms_web.pid ]; then
  kill "$(cat /tmp/dms_web.pid)" 2>/dev/null || true
  rm -f /tmp/dms_web.pid
fi
echo "--- gpu ---"
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
