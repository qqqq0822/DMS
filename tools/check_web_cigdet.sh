#!/usr/bin/env bash
set -u
BASE=http://localhost:8000

echo "--- state ---"
curl -s -m 2 "$BASE/api/state" | head -c 800
echo
echo "--- training cigdet ---"
curl -s -m 2 "$BASE/api/training?dataset=cigdet" | head -c 350
echo
echo "--- server log ---"
grep -E "custom model|runner ready|error" /tmp/dms_web.log | tail -5
