#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."

echo "--- smoke baseline best mAP50 / mAP50-95 ---"
awk -F, 'NR>1 {if ($8+0 > m) m=$8+0; if ($9+0 > n) n=$9+0} END {printf "%.4f %.4f\n", m, n}' data/runs/smoke_baseline/results.csv 2>/dev/null
echo "--- smoke aug best mAP50 / mAP50-95 ---"
awk -F, 'NR>1 {if ($8+0 > m) m=$8+0; if ($9+0 > n) n=$9+0} END {printf "%.4f %.4f\n", m, n}' data/runs/smoke_aug/results.csv 2>/dev/null

echo "--- cigdet baseline tail ---"
tail -2 data/runs/cigdet_baseline/results.csv 2>/dev/null || echo no-results

echo "--- processes ---"
ps aux | grep -E 'train_smoke|chain_cigdet' | grep -v grep | head -4

echo "--- smoke error lines ---"
LOG=/mnt/c/Users/q/AppData/Local/Temp/claude/4013d75c3db1927e/3239fbc2-b72f-4ff7-9377-d35a651dde46/tasks/bzxp38o95.output
strings "$LOG" 2>/dev/null | grep -iE 'out of memory|CUDA error|Traceback|RuntimeError|Error:' | tail -15
