# Rebuttal controls: matched subsets and denoising ablations

All reported metrics come from script-generated JSON/JSONL files. Raw training
outputs are never hand-edited. Test accuracy means clean GSC v2 test accuracy
of the final checkpoint.

## 1. Matched-subset 5-epoch controls (reviewer BBF3)

### Issue

The 8-epoch clean matrix (paper Table I) used clean-probe manifests
(`r1b`/`r1c`), while the 5-epoch clean controls (Table III, clean column) used
the noise-study manifests (`n10_*`). Training budget and subset identity were
therefore confounded in the original budget-dependence comparison.

### Control

Re-run the 5-epoch protocol on the **identical clean-probe subsets as Table I**,
label noise 0, seeds 0/1/2. Every arm has `train_size = 52,746`, exactly as in
the 8-epoch runs, which verifies subset identity file-for-file.

- random: same seeded stratified 60% subset as `baseline_f060` (subset does not
  depend on epoch count)
- hard: `outputs/r1b_stratified_top_loss_0.6_1785523100.json`
- easy: `outputs/r1c_stratified_bottom_loss_0.6_1785523101.json`

Reproduce: `bash execution/rebuttal/run_matched_controls.sh [DATA_ROOT]`
(about 15 min per arm on two CPU cores; 9 arms + test evaluation).

### Results (3 seeds, mean ± population std)

| strategy | val (5ep, matched) | test (5ep, matched) | val (8ep, seed 0) | test (8ep, seed 0) |
|---|---|---|---|---|
| random | 0.9217 ± 0.0022 | 0.9177 ± 0.0042 | 0.9350 | 0.9352 |
| hard | 0.9186 ± 0.0031 | 0.9191 ± 0.0047 | 0.9394 | 0.9384 |
| easy | 0.8997 ± 0.0087 | 0.8961 ± 0.0072 | 0.9023 | 0.8973 |

Paired hard − random differences per seed (percentage points):

- val: −0.57 / −0.16 / −0.20 (mean −0.31; below random in **all three seeds**)
- test: −0.28 / +0.22 / +0.47 (mean +0.14; statistically tied)

### Narrowed conclusion

The seed-0 8-epoch hard advantage (+0.44 pt val, +0.32 pt test) does not
survive the 5-epoch budget on identical subsets: hard is consistently below
random on validation across all three seeds and statistically tied on test,
while easy remains clearly worst under both budgets. These controls support
the narrower claim that the **clean-label hard premium is small and not robust
to training budget**, not a claim that hard significantly beats random on test.
Table III's clean column and Sec. IV should use these matched-subset controls.

## 2. Denoise-only and denoise-then-random controls (reviewer 22DA)

### Issue and protocol

The original N-E arm combined denoising and hard pruning, leaving open whether
recovery came from removing likely flips or from hard-sample selection. We
re-trained the 10%-noise probe (4 epochs, seed 0), scored all 84,843 real
training WAVs, dropped the global top-10% loss decile, and added two 5-epoch
seed-0 controls:

- **denoise-only:** keep all remaining data (no further pruning);
- **denoise-then-random:** seeded per-noisy-class random 60% of the remainder.

The comparison arm is the original **denoise-then-hard 60% (N-E)**. Exact
reproduction requires the absolute data root `/home/kimi/gscv2`, because the
paper's file-keyed label flips hash absolute paths.

Reproduce end to end:
`bash execution/rebuttal/run_denoise_controls.sh /home/kimi/gscv2`

### Manifest audit

- 8,520 total file-keyed flips; the dropped decile contains 7,746 (90.9155%).
- Residual flip rate: 1.0136% in the denoise-only remainder and 1.0543% in the
  denoise-then-random subset.
- Manifests contain 76,359 and 45,811 real WAVs, respectively. Loader
  `train_size` also includes generated silence clips, giving 79,118 and 47,466.

### Results

| arm | data after denoising | seeds | val | test |
|---|---:|---:|---:|---:|
| denoise-only, no pruning | 90% | 0 | 0.9348 | 0.93305 |
| denoise-then-random | 60% | 0 | 0.9174 | 0.91588 |
| denoise-then-hard (original N-E) | 60% | 0 | 0.9145 | 0.91053 |
| noisy random 60% | 60% | 0/1/2 | 0.9049 ± 0.0032 | 0.90177 ± 0.00081 |
| noisy hard 60% | 60% | 0/1/2 | 0.85963 ± 0.00331 | 0.85340 ± 0.00757 |

At approximately the same post-denoising 60% budget, random is +0.29 pt val and
+0.535 pt test above hard in seed 0. Denoise-only also gives strong recovery,
but uses 90% rather than 60% data and is therefore not an iso-data comparison.
These are **single-seed descriptive results** for the three denoising arms, not
significance claims. They show that hard pruning is not necessary for the
observed recovery and that, after denoising, this seed does not favor hard over
random.

## 3. Probe-cost qualification

Cost claims are hardware- and reuse-dependent. On the original CPU setup,
4-epoch noisy-probe training alone took 51.7 min (`noise10_f100`), and a 60%
5-epoch retrain took about 40 min. Their sum is already about 92 min before
scoring, exceeding the approximately 65-min full-data 5-epoch baseline. Thus a
single probe-plus-retrain cycle is not cheaper; savings require amortizing the
same scores over multiple retrains, strategies, or keep fractions. A 1-epoch
probe took 13.4 min but reduced flip localization precision from about 90.5%
to 82.4%, so it is not a free substitute.

## 4. Artifacts

- `outputs/fix5_{random,hard,easy}_seed{0,1,2}_*.json` — raw matched-control metrics
- `outputs/rebuttal_test_eval.jsonl` — matched-control test accuracies
- `outputs/rebuttal_matched_controls_summary.json` — matched-control statistics
- `outputs/reb_n10probe_seed0_*.json` — raw re-trained probe metrics
- `outputs/reb_denoise{only,rand}_seed0_*.json` — raw denoise-control metrics
- `outputs/rebuttal_denoise_test_eval.jsonl` — denoise-arm test accuracies
- `outputs/rebuttal_denoise_manifest_audit.json` — flip-removal audit
- `outputs/rebuttal_denoise_controls_summary.json` — aggregated denoise statistics
- `trace/rounds_20261203.jsonl` — timestamped audit-trail entries

The score dump (`reb_scores_n10_*.json`, about 12.6 MB), generated selection
manifests, and model checkpoints are intentionally not committed. The end-to-end
script regenerates them locally; committed raw metrics and audit JSONs preserve
the reported numbers without hand-edited outputs.
