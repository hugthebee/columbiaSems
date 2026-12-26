#!/usr/bin/env bash
# E1: train the clean RGB-only and depth-only baselines for seeds 0, 1, 2.
# (The clean RGB-D baselines are the Q0 runs, results/rgbd_seed{0,1,2}.)
# Same budget as Q0: 32 epochs x 89 batches, batch 8, lr 0.001.
# Run from the repo root:  bash scripts/run_baselines.sh
# A run is skipped once validation.json exists (train.py writes it only after the checkpoint reload is verified).
# An unfinished run folder is renamed to *_failed_<time> and kept for diagnosis.
set -eo pipefail
mkdir -p ~/baseline_logs
for modality in rgb depth; do
  for seed in 0 1 2; do
    run="results/${modality}_seed${seed}"
    if [ -f "$run/validation.json" ]; then
      echo "skip $run (finished, checkpoint reload verified)"
      continue
    fi
    if [ -d "$run" ]; then
      failed="${run}_failed_$(date +%Y%m%d_%H%M%S)"
      mv "$run" "$failed"
      echo "kept unfinished run as $failed"
    fi
    echo "=== training $run"
    python -m src.train --config "configs/${modality}.yaml" --seed "$seed" \
      --epochs 32 --batches-per-epoch 89 2>&1 | tee ~/baseline_logs/${modality}_seed${seed}.log
  done
done
echo ALL_BASELINE_RUNS_DONE