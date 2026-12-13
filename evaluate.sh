#!/usr/bin/env bash
# Evaluate existing checkpoints without overwriting the tracked results.
set -euo pipefail
out=${1:-runs/evaluation}
mkdir -p "$out"
python src/eval_summary.py > "$out/summary.csv"
python src/eval_feedback.py | tee "$out/feedback.txt"
python src/eval_map_offroad.py | tee "$out/map_check.txt"
printf 'Saved evaluation files in %s\n' "$out"
