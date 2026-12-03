#!/bin/bash
# Matched-subset 5-epoch rebuttal controls (response to reviewer BBF3).
#
# Motivation: the original 8-epoch clean matrix (Table I) used clean-probe
# manifests (r1b/r1c), while the 5-epoch clean controls (Table III, clean
# column) used noise-study manifests (n10_*), confounding training budget with
# subset identity. These controls re-run the 5-epoch protocol on the IDENTICAL
# clean-probe subsets as Table I, for seeds 0/1/2, label noise 0.
#
# Usage: bash execution/rebuttal/run_matched_controls.sh [DATA_ROOT]
#   DATA_ROOT defaults to /tmp/gscv2 and must contain GSC v0.02 with
#   validation_list.txt (see execution/data/download.sh).
#
# All metrics JSONs are written by train_baseline.py / eval_test.py into
# execution/outputs/ (run_ids fix5_{random,hard,easy}_seed{0,1,2}_*).
# Never hand-edit outputs.
set -e
HERE="$(cd "$(dirname "$0")/.." && pwd)"
cd "$HERE"
DATA_ROOT="${1:-/tmp/gscv2}"
export OMP_NUM_THREADS=2
for S in 0 1 2; do
  # random: same seeded stratified 60% subset as baseline_f060 (subset is
  # independent of epoch count; seed S gives the paired random arm).
  python3 train_baseline.py --data-root "$DATA_ROOT" --frac 0.6 --epochs 5 --seed $S \
    --tag fix5_random --ckpt-batches 400
  # hard: clean-probe per-class top-60% loss manifest (identical to Table I).
  python3 train_baseline.py --data-root "$DATA_ROOT" --frac 1.0 --epochs 5 --seed $S \
    --tag fix5_hard --ckpt-batches 400 \
    --selection-manifest outputs/r1b_stratified_top_loss_0.6_1785523100.json
  # easy: clean-probe per-class bottom-60% loss manifest (identical to Table I).
  python3 train_baseline.py --data-root "$DATA_ROOT" --frac 1.0 --epochs 5 --seed $S \
    --tag fix5_easy --ckpt-batches 400 \
    --selection-manifest outputs/r1c_stratified_bottom_loss_0.6_1785523101.json
done
python3 eval_test.py --data-root "$DATA_ROOT" --glob 'fix5_*.pt'
echo ALL_DONE
