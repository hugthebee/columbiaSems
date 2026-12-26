#!/usr/bin/env bash
# E2: train the C3 noise-augmented models (RGB-D, RGB, depth) for seeds 0, 1, 2.
# Same budget as the Q0 baselines: 32 epochs x 89 batches, batch 8, lr 0.001.
# Run from the repo root:  bash scripts/run_noise.sh
# A run is skipped once validation.json exists (train.py writes it only after the checkpoint reload is verified).
# An unfinished run folder is renamed to *_failed_<time> and kept for diagnosis.
set -eo pipefail
mkdir -p ~/noise_logs
for modality in rgbd rgb depth; do
  for seed in 0 1 2; do
    run="results/${modality}_noise_seed${seed}"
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
    python -m src.train --config "configs/${modality}_noise.yaml" --seed "$seed" \
      --epochs 32 --batches-per-epoch 89 2>&1 | tee ~/noise_logs/${modality}_noise_seed${seed}.log
  done
done
echo ALL_NOISE_RUNS_DONE