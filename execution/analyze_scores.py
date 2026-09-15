"""Agent audit round: descriptive analysis of per-sample scores.

Reads a compute_scores.py output JSON and prints a compact, quantitative
report the agent interprets in the trace (distributions, per-class quirks,
cross-signal correlations, tail composition). No selection is performed here.
"""
import argparse
import json
import math
from collections import defaultdict

SIGNALS = ["loss", "entropy", "el2n", "margin", "proto_dist"]
LABELS = ["yes", "no", "up", "down", "left", "right", "on", "off", "stop", "go",
          "silence", "unknown"]


def quantiles(xs, qs=(0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)):
    xs = sorted(xs)
    n = len(xs)
    return {f"q{int(q*100):02d}": round(xs[min(n - 1, int(q * n))], 4) for q in qs}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scores", required=True)
    args = p.parse_args()
    with open(args.scores) as f:
        blob = json.load(f)
    rows = blob["rows"]
    print(f"n={len(rows)} ckpt={blob.get('ckpt')}")

    print("\n== overall signal distributions ==")
    for s in SIGNALS:
        xs = [r[s] for r in rows]
        mean = sum(xs) / len(xs)
        var = sum((x - mean) ** 2 for x in xs) / len(xs)
        print(f"{s:10s} mean={mean:.4f} sd={math.sqrt(var):.4f} {quantiles(xs)}")

    print("\n== per-class means (n, then signal means) ==")
    by_class = defaultdict(list)
    for r in rows:
        by_class[r["label"]].append(r)
    for c in sorted(by_class):
        lst = by_class[c]
        means = {s: round(sum(r[s] for r in lst) / len(lst), 4) for s in SIGNALS}
        print(f"{LABELS[c]:8s} n={len(lst):6d} {means}")

    print("\n== high-loss tail (top 1% loss) class composition ==")
    k = max(1, len(rows) // 100)
    tail = sorted(rows, key=lambda r: r["loss"], reverse=True)[:k]
    comp = defaultdict(int)
    for r in tail:
        comp[LABELS[r["label"]]] += 1
    base = {LABELS[c]: len(by_class[c]) / len(rows) for c in by_class}
    for w, n in sorted(comp.items(), key=lambda kv: -kv[1]):
        enrich = (n / k) / base.get(w, 1e-9)
        print(f"{w:8s} {n:5d} ({n/k:.1%} of tail, {enrich:.1f}x base rate)")

    print("\n== spearman correlations between signals ==")
    def ranks(xs):
        order = sorted(range(len(xs)), key=lambda i: xs[i])
        rk = [0.0] * len(xs)
        for pos, i in enumerate(order):
            rk[i] = pos
        return rk
    def spearman(a, b):
        ra, rb = ranks(a), ranks(b)
        n = len(a)
        ma = sum(ra) / n
        mb = sum(rb) / n
        cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
        va = sum((x - ma) ** 2 for x in ra)
        vb = sum((y - mb) ** 2 for y in rb)
        return cov / math.sqrt(va * vb + 1e-12)
    sig_vals = {s: [r[s] for r in rows] for s in SIGNALS}
    hdr = "          " + "".join(f"{s:>11s}" for s in SIGNALS)
    print(hdr)
    for s1 in SIGNALS:
        line = f"{s1:10s}"
        for s2 in SIGNALS:
            line += f"{spearman(sig_vals[s1], sig_vals[s2]):11.3f}"
        print(line)

    print("\n== near-duplicate / easy mass check ==")
    easy = sum(1 for r in rows if r["loss"] < 0.01)
    print(f"loss<0.01: {easy} ({easy/len(rows):.1%})  "
          f"margin>0.99: {sum(1 for r in rows if r['margin']>0.99)/len(rows):.1%}")


if __name__ == "__main__":
    main()
