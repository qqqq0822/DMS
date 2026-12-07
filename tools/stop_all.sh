#!/usr/bin/env bash
set -u

if [ -f /tmp/dms_web.pid ]; then
  kill "$(cat /tmp/dms_web.pid)" 2>/dev/null || true
  rm -f /tmp/dms_web.pid
fi
pkill -f "web_app.py" 2>/dev/null || true
pkill -f "tools/train_smoke.py" 2>/dev/null || true
pkill -f "chain_cigdet_training.sh" 2>/dev/null || true
pkill -f "wait_cigdet.sh" 2>/dev/null || true
sleep 1

echo "--- remaining processes ---"
ps aux | grep -E "web_app.py|train_smoke.py|chain_cigdet|wait_cigdet" | grep -v grep || echo "none"

echo "--- port 8000 ---"
if curl -s -m 1 http://localhost:8000/ >/dev/null 2>&1; then
  echo "still responding"
else
  echo "stopped"
fi

echo "--- gpu ---"
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
