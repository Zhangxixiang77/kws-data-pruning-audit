#!/bin/bash
# Denoise-only and denoise-then-random controls (response to reviewer 22DA).
# Re-trains the 10%-noise probe, scores all real training WAVs, builds both
# manifests, trains seed-0 5-epoch controls, evaluates them, and aggregates
# the raw script-generated metrics. No output JSON is hand-edited.
#
# Usage: bash execution/rebuttal/run_denoise_controls.sh [DATA_ROOT]
# IMPORTANT: DATA_ROOT must be exactly /home/kimi/gscv2 (the default). The
# paper's file-keyed label flips hash absolute paths; another root changes the
# noise realization and therefore does not reproduce these controls.
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
cd "$HERE"
DATA_ROOT="${1:-/home/kimi/gscv2}"
if [[ "$DATA_ROOT" != "/home/kimi/gscv2" ]]; then
  echo "ERROR: exact reproduction requires DATA_ROOT=/home/kimi/gscv2" >&2
  exit 2
fi
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"

python3 train_baseline.py --data-root "$DATA_ROOT" --frac 1.0 --epochs 4 --seed 0 \
  --label-noise 0.1 --tag reb_n10probe --ckpt-batches 400
CKPT=$(find outputs -maxdepth 1 -type f -name 'reb_n10probe_seed0_*.pt' \
  ! -name '*_ckpt.pt' | sort | tail -1)
if [[ -z "$CKPT" ]]; then
  echo "ERROR: probe checkpoint not found" >&2
  exit 1
fi
python3 compute_scores.py --data-root "$DATA_ROOT" --ckpt "$CKPT" \
  --label-noise 0.1 --tag reb_scores_n10 --batch-size 256
python3 rebuttal/make_denoise_baselines.py

python3 train_baseline.py --data-root "$DATA_ROOT" --frac 1.0 --epochs 5 --seed 0 \
  --label-noise 0.1 --tag reb_denoiseonly --ckpt-batches 400 \
  --selection-manifest outputs/reb_n10_denoise_only.json
python3 train_baseline.py --data-root "$DATA_ROOT" --frac 1.0 --epochs 5 --seed 0 \
  --label-noise 0.1 --tag reb_denoiserand --ckpt-batches 400 \
  --selection-manifest outputs/reb_n10_denoise_random_0.6.json
python3 eval_test.py --data-root "$DATA_ROOT" --glob 'reb_denoise*.pt'
python3 rebuttal/summarize_denoise_controls.py
echo DENOISE_CONTROLS_DONE
