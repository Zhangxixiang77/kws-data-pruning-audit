# Agent Audit Protocol (v1)

The agent (LLM) audits the GSC v2 training set and discovers a data-selection
mechanism. Every step is trace-logged; all numbers come from script outputs.

## Audit loop

1. **Probe**: train reference model on full data (done: `baseline_f100`, val 94.47%).
2. **Score**: `compute_scores.py --ckpt <probe>` dumps per-sample signals
   {loss, entropy, el2n, margin, proto_dist} for all 84,843 train wavs.
3. **Analyze** (agent, in trace): distribution shapes, per-class quirks,
   harmful-sample hypothesis (high-loss tail), redundancy hypothesis
   (low-signal mass). Agent MUST state hypotheses before seeing outcomes.
4. **Propose** (agent): 2-4 selection strategies as `select_data.py` specs
   (signal × direction × stratification × keep_frac=0.6 primary).
5. **Test**: train each selection with `train_baseline.py --selection-manifest`
   (epochs=8, seed=0). Controls: random-60% (`baseline_f060`), full (`baseline_f100`).
6. **Decide** (agent): go/no-go per hypothesis; log rationale + negative results.

## Decision rules (pre-registered)

- A3 (redundancy): PASS if random-60% retains >= 97% of full-data val acc
  (i.e. >= ~91.6% against 94.47%).
- A4 (agent > naive): PASS if best agent selection beats random-60% by >= 1.0 pt
  at equal budget; STRONG PASS if it also closes >= 60% of the gap to full data.
- Harmful samples: PASS if bottom_k on loss (dropping the high-loss tail)
  beats top_k at equal budget by a significant margin.

## Discipline

- The agent never hand-edits outputs; selection manifests are scripts' products.
- Failed strategies stay in trace with metrics; no silent dropping.
- One factor changes per experiment round; controls reuse identical seeds.
