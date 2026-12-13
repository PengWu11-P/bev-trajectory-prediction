#!/usr/bin/env bash
# Run from the repository root after preprocessing and caching.
set -euo pipefail
python src/train_state_only.py --modes 1 --seed 0
python src/train_road.py --modes 1 --weight 0 --seed 0
for seed in 0 1 2; do
    python src/train_state_only.py --modes 5 --seed "$seed"
    for weight in 0 5; do
        python src/train_road.py --modes 5 --weight "$weight" --seed "$seed"
    done
done
python src/train_road.py --modes 5 --weight 1 --seed 0
python src/train_road.py --modes 10 --weight 5 --seed 0
python src/eval_feedback.py
python src/eval_map_offroad.py
