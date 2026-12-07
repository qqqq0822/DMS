#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."

for d in cigdet_baseline cigdet_aug cigdet_small; do
  echo "=== $d ==="
  f="data/runs/$d/results.csv"
  if [ -f "$f" ]; then
    awk -F, 'NR>1 {
      if ($8+0 > m50) {m50=$8+0; e50=$1}
      if ($9+0 > m95) {m95=$9+0; e95=$1}
      if ($6+0 > p) {p=$6+0; ep=$1}
      if ($7+0 > r) {r=$7+0; er=$1}
    } END {
      printf "best mAP50=%.4f (ep %d)  best mAP50-95=%.4f (ep %d)\n", m50, e50, m95, e95;
      printf "best P=%.4f (ep %d)  best R=%.4f (ep %d)\n", p, ep, r, er;
    }' "$f"
  else
    echo "no results"
  fi
  ls -lh "data/runs/$d/weights/best.pt" 2>/dev/null || echo "no best.pt"
done
