"""Aggregate the run artifacts in outputs/ into the four evidence files
referenced by claims_index.yaml. Everything written here is computed from
the raw run JSONs / score JSONs in this directory — no hand-entered numbers.

Usage: python3 aggregate_results.py
Writes (into outputs/):
  data_fraction_curve_gsc.json   operating + random-scaling curves, paired seeds
  transfer_esc50.json            A5 transfer results and verdict
  signal_score_analysis.json     quantiles / degeneracy / reservoir stats (GSC probe)
"""
import json, math, os, glob

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs")

LABELS = ["yes", "no", "up", "down", "left", "right", "on", "off",
          "stop", "go", "silence", "unknown"]
UNKNOWN = 11


def load_run(prefix, seed=0):
    """Load a run JSON by tag prefix and seed (excludes *_ckpt files)."""
    pats = sorted(glob.glob(os.path.join(OUT, f"{prefix}_seed{seed}_*.json")) +
                  glob.glob(os.path.join(OUT, f"{prefix}_s{seed}_seed{seed}_*.json")))
    pats = [p for p in pats if "_ckpt" not in p]
    if not pats:
        raise FileNotFoundError(f"no run json for {prefix} seed{seed}")
    with open(pats[-1]) as f:
        return json.load(f)


def best(prefix, seed=0):
    return load_run(prefix, seed)["best_val_acc"]


def mean(xs):
    return sum(xs) / len(xs)


def std(xs):
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / max(1, len(xs) - 1))


def ranks(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(xs):  # average ties
        j = i
        while j + 1 < len(xs) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2.0 + 1
        i = j + 1
    return r


def spearman(a, b):
    ra, rb = ranks(a), ranks(b)
    n = len(a)
    ma, mb = mean(ra), mean(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    da = math.sqrt(sum((x - ma) ** 2 for x in ra))
    db = math.sqrt(sum((y - mb) ** 2 for y in rb))
    return num / (da * db) if da and db else 0.0


def quantile(xs, q):
    xs = sorted(xs)
    pos = q * (len(xs) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def curve_gsc():
    rand60 = [best("baseline_f060", 0), best("baseline_f060_s1", 1),
              best("baseline_f060_s2", 2)]
    champ = [best("agent_r2a", 0), best("agent_r2a_s1", 1),
             best("agent_r2a_s2", 2)]
    full = best("baseline_f100", 0)
    d = {
        "task": "gsc_v2_12class",
        "metric": "best_val_acc",
        "random_scaling_curve": {
            "0.25": best("baseline_f025", 0),
            "0.60_seeds": rand60,
            "0.60_mean": mean(rand60), "0.60_std": std(rand60),
            "1.00": full,
        },
        "class_priority_operating_curve": {
            "0.50": best("agent_r2c", 0),
            "0.60_seeds": champ,
            "0.60_mean": mean(champ), "0.60_std": std(champ),
            "0.70": best("agent_r2d", 0),
            "1.00": full,
        },
        "paired_deltas_seed0_1_2": [c - r for c, r in zip(champ, rand60)],
        "paired_delta_mean": mean([c - r for c, r in zip(champ, rand60)]),
        "paired_delta_std": std([c - r for c, r in zip(champ, rand60)]),
        "retention_champion_vs_full": mean(champ) / full,
        "round1_matrix_keep0.6_seed0": {
            "random": rand60[0],
            "top_k_loss": best("agent_r1a", 0),
            "stratified_top_loss": best("agent_r1b", 0),
            "stratified_bottom_loss": best("agent_r1c", 0),
            "stratified_bottom_proto_dist": best("agent_r1d", 0),
            "combo_stratified": best("agent_r2b", 0),
        },
    }
    with open(os.path.join(OUT, "data_fraction_curve_gsc.json"), "w") as f:
        json.dump(d, f, indent=2)
    return d


def transfer_esc50():
    full = load_run("esc50_full")["best_test_acc"]
    rand = load_run("esc50_rand060")["best_test_acc"]
    hard = load_run("esc50_hard060")["best_test_acc"]
    d = {
        "task": "esc50_folds1-4_train_fold5_test",
        "metric": "best_test_acc",
        "full": full, "random_0.6": rand, "stratified_top_loss_0.6": hard,
        "hard_minus_random": hard - rand,
        "retention_random": rand / full, "retention_hard": hard / full,
        "preregistered_prediction_band": [0.36, 0.42],
        "preregistered_prediction_source": "trace/rounds_20260801.jsonl#2026-08-02-005",
        "verdict": "transfer_negative_as_predicted" if 0.36 <= hard <= 0.42
                   else "prediction_violated",
    }
    with open(os.path.join(OUT, "transfer_esc50.json"), "w") as f:
        json.dump(d, f, indent=2)
    return d


def signal_analysis():
    path = sorted(glob.glob(os.path.join(OUT, "scores_f100probe_*.json")))[-1]
    with open(path) as f:
        rows = json.load(f)["rows"]
    sigs = ["loss", "entropy", "el2n", "margin", "proto_dist"]
    d = {"source": os.path.basename(path), "n": len(rows), "quantiles": {},
         "spearman": {}, "unknown_reservoir": {}, "tail_enrichment": {}}
    for s in sigs:
        v = [r[s] for r in rows]
        d["quantiles"][s] = {str(q): quantile(v, q)
                             for q in (0.1, 0.25, 0.5, 0.75, 0.9, 0.99)}
    d["easy_mass_frac_loss_lt_0.01"] = \
        sum(1 for r in rows if r["loss"] < 0.01) / len(rows)
    for i, a in enumerate(sigs):
        for b in sigs[i + 1:]:
            d["spearman"][f"{a}~{b}"] = spearman(
                [r[a] for r in rows], [r[b] for r in rows])
    unk = [r for r in rows if r["label"] == UNKNOWN]
    d["unknown_reservoir"] = {
        "frac_of_samples": len(unk) / len(rows),
        "mean_loss": mean([r["loss"] for r in unk]),
        "mean_proto_dist": mean([r["proto_dist"] for r in unk]),
        "overall_mean_loss": mean([r["loss"] for r in rows]),
    }
    # top-1% loss tail: class composition vs base rate
    thr = quantile([r["loss"] for r in rows], 0.99)
    tail = [r for r in rows if r["loss"] >= thr]
    base = {c: sum(1 for r in rows if r["label"] == c) / len(rows)
            for c in range(12)}
    d["tail_enrichment"] = {
        "threshold_loss": thr, "tail_n": len(tail),
        "enrichment_vs_base_rate": {
            LABELS[c]: (sum(1 for r in tail if r["label"] == c) / len(tail))
            / base[c] if base[c] else None
            for c in range(12)},
    }
    with open(os.path.join(OUT, "signal_score_analysis.json"), "w") as f:
        json.dump(d, f, indent=2)
    return d


if __name__ == "__main__":
    c = curve_gsc()
    print("curve:", json.dumps({k: c[k] for k in
          ("retention_champion_vs_full", "paired_delta_mean",
           "paired_delta_std")}, indent=1))
    t = transfer_esc50()
    print("esc50:", json.dumps({k: t[k] for k in
          ("full", "random_0.6", "stratified_top_loss_0.6", "verdict")},
          indent=1))
    s = signal_analysis()
    print("signals: easy_mass", round(s["easy_mass_frac_loss_lt_0.01"], 4),
          "| loss~el2n rho", round(s["spearman"]["loss~el2n"], 4),
          "| loss~proto_dist rho", round(s["spearman"]["loss~proto_dist"], 4))
