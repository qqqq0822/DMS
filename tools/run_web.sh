#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."

if [ -f /tmp/dms_web.pid ]; then
  kill "$(cat /tmp/dms_web.pid)" 2>/dev/null || true
fi

SOURCE="${1:-data/demo_scenario.mp4}"
nohup ~/.venvs/dms/bin/python web_app.py --source "$SOURCE" --port 8000 \
  > /tmp/dms_web.log 2>&1 &
echo $! > /tmp/dms_web.pid

for i in $(seq 1 60); do
  if curl -s -m 1 http://localhost:8000/api/state > /tmp/dms_state.json 2>/dev/null; then
    if grep -q '"loading": false' /tmp/dms_state.json; then
      break
    fi
  fi
  sleep 1
done

echo "---state---"
head -c 900 /tmp/dms_state.json
echo
echo "---home---"
curl -s -o /dev/null -w "%{http_code}\n" http://localhost:8000/
echo "---log---"
tail -8 /tmp/dms_web.log
