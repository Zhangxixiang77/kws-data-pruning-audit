"""Turn per-sample scores + a selection strategy into a data manifest.

Strategy spec (JSON string or file):
  {"strategy": "top_k"|"bottom_k"|"stratified_top"|"stratified_bottom"|"random"
              |"class_priority"|"combo_stratified",
   "signal": "loss"|"entropy"|"el2n"|"margin"|"proto_dist",
   "keep_frac": 0.6, "seed": 0}

Round-2 strategies:
  class_priority: keep 100% of the 10 command classes (+ silence handled by
    trainer), fill the remaining budget from "unknown" by top signal value.
  combo_stratified: per class, rank by (rank(signal) + rank(-proto_dist))
    i.e. hard-but-typical samples first; keep top keep_frac per class.
Output: selection manifest {"spec":..., "n_keep":..., "keep":[...]} written to outputs/.
"""
import argparse
import json
import os
import random
import time

HERE = os.path.dirname(os.path.abspath(__file__))
OUTPUTS = os.path.join(HERE, "outputs")


def select(rows, spec):
    n = len(rows)
    k = max(1, int(n * spec["keep_frac"]))
    sig = spec.get("signal", "loss")
    strat = spec["strategy"]
    if strat == "random":
        rng = random.Random(spec.get("seed", 0))
        idx = list(range(n))
        rng.shuffle(idx)
        return idx[:k]
    if strat == "class_priority":
        UNKNOWN = 11  # LABELS index of "unknown"
        cmd = [i for i, r in enumerate(rows) if r["label"] != UNKNOWN]
        unk = [i for i, r in enumerate(rows) if r["label"] == UNKNOWN]
        unk.sort(key=lambda i: rows[i][sig], reverse=True)  # hardest unknowns
        fill = max(0, k - len(cmd))
        return cmd + unk[:fill]
    if strat == "class_priority_easy":
        # commands 100% + EASIEST unknown fill (noise-filtered variant)
        UNKNOWN = 11
        cmd = [i for i, r in enumerate(rows) if r["label"] != UNKNOWN]
        unk = [i for i, r in enumerate(rows) if r["label"] == UNKNOWN]
        unk.sort(key=lambda i: rows[i][sig])  # ascending: easiest first
        fill = max(0, k - len(cmd))
        return cmd + unk[:fill]
    if strat == "combo_stratified":
        # per class: hard-but-typical = rank(signal desc) + rank(proto_dist asc)
        by_class = {}
        for i, r in enumerate(rows):
            by_class.setdefault(r["label"], []).append(i)
        keep = []
        for _, lst in sorted(by_class.items()):
            rk_sig = {i: p for p, i in enumerate(
                sorted(lst, key=lambda i: rows[i][sig], reverse=True))}
            rk_typ = {i: p for p, i in enumerate(
                sorted(lst, key=lambda i: rows[i]["proto_dist"]))}
            lst.sort(key=lambda i: rk_sig[i] + rk_typ[i])
            kk = max(1, int(len(lst) * spec["keep_frac"]))
            keep.extend(lst[:kk])
        return keep
    if strat in ("stratified_top", "stratified_bottom"):
        rev = strat == "stratified_top"
        by_class = {}
        for i, r in enumerate(rows):
            by_class.setdefault(r["label"], []).append(i)
        keep = []
        for _, lst in sorted(by_class.items()):
            lst.sort(key=lambda i: rows[i][sig], reverse=rev)
            kk = max(1, int(len(lst) * spec["keep_frac"]))
            keep.extend(lst[:kk])
        return keep
    rev = strat == "top_k"
    order = sorted(range(n), key=lambda i: rows[i][sig], reverse=rev)
    return order[:k]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scores", required=True)
    p.add_argument("--spec", required=True, help="JSON string or path")
    p.add_argument("--tag", default="sel")
    args = p.parse_args()

    with open(args.scores) as f:
        rows = json.load(f)["rows"]
    spec = json.loads(args.spec) if args.spec.strip().startswith("{") \
        else json.load(open(args.spec))
    idx = select(rows, spec)
    manifest = {"spec": spec, "scores": os.path.basename(args.scores),
                "n_total": len(rows), "n_keep": len(idx),
                "keep": [rows[i]["path"] for i in idx]}
    name = f"{args.tag}_{spec['strategy']}_{spec.get('signal','-')}_{spec['keep_frac']}_{int(time.time())}.json"
    with open(os.path.join(OUTPUTS, name), "w") as f:
        json.dump(manifest, f)
    print("saved:", name, "keep:", len(idx), "/", len(rows), flush=True)


if __name__ == "__main__":
    main()
