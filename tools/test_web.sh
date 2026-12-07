#!/usr/bin/env bash
set -u
BASE=http://localhost:8000

echo "--- video stream (2s) ---"
curl -s -m 2 "$BASE/video" -o /tmp/dms_mjpeg.bin || true
ls -lh /tmp/dms_mjpeg.bin
head -c 32 /tmp/dms_mjpeg.bin | xxd | head -2

echo "--- control ---"
curl -s -X POST -H "Content-Type: application/json" \
  -d '{"action":"toggle_driving"}' "$BASE/api/control"
echo

echo "--- history ---"
curl -s "$BASE/api/history" | head -c 260
echo

echo "--- static js ---"
curl -s -o /dev/null -w "%{http_code}\n" "$BASE/static/app.js"

echo "--- training ---"
curl -s "$BASE/api/training" | head -c 200
echo
