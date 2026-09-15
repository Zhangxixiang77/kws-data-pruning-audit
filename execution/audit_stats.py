"""Zero-training audit statistics over saved manifests and probe score files.

All numbers script-generated from execution/outputs/ artifacts; writes
outputs/audit_stats.json. Flip sets are recomputed with the EXACT procedure of
src/dataset.py (md5 over the absolute training path, root prefix /home/kimi/gscv2).
"""
import hashlib
import json
import os
import random
import glob

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs")
ROOT = "/home/kimi/gscv2"  # the data-root prefix used by every noisy run
N_CLASSES = 12


def flip_info(rel, rate):
    """Replicates src.dataset label-noise: returns (flipped, noisy_label)."""
    p = os.path.join(ROOT, rel)
    h = int(hashlib.md5(p.encode()).hexdigest()[:8], 16)
    frng = random.Random(h)
    if frng.random() < rate:
        return True, None  # target label not needed for rate stats
    return False, None


def load_rows(pattern):
    f = sorted(glob.glob(os.path.join(OUT, pattern)))[-1]
    d = json.load(open(f))
    return d["rows"], os.path.basename(f)


def load_manifest(pattern):
    f = sorted(glob.glob(os.path.join(OUT, pattern)))[-1]
    return set(json.load(open(f))["keep"]), os.path.basename(f)


stats = {}

# ---- base rates over the full real training set (paths from clean probe rows)
rows_clean, f_clean = load_rows("scores_f100probe_*.json")
all_paths = [r["path"] for r in rows_clean]
stats["files"] = {"clean_probe_rows": f_clean, "n_train_real": len(all_paths)}
for rate, key in ((0.1, "10"), (0.2, "20")):
    n_flip = sum(1 for rel in all_paths if flip_info(rel, rate)[0])
    stats[f"base_rate_{key}"] = round(n_flip / len(all_paths), 5)
    stats[f"n_flip_{key}"] = n_flip

# ---- (a) measured flip rates inside each selection manifest
mani = {
    "10": {
        "hard": "n10_stratified_top_loss_0.6_*.json",
        "random": "n10_random_loss_0.6_*.json",
        "easy": "n10_stratified_bottom_loss_0.6_*.json",
        "cp_easy": "n10_class_priority_easy_loss_0.6_*.json",
    },
    "20": {
        "hard": "n20_stratified_top_loss_0.6_*.json",
        "random": "n20_random_loss_0.6_*.json",
        "easy": "n20_stratified_bottom_loss_0.6_*.json",
    },
}
stats["subset_flip_rates"] = {}
for rate_key, strategies in mani.items():
    rate = int(rate_key) / 100
    for strat, pat in strategies.items():
        keep, mf = load_manifest(pat)
        n_flip = sum(1 for rel in keep if flip_info(rel, rate)[0])
        stats["subset_flip_rates"][f"n{rate_key}_{strat}"] = {
            "manifest": mf, "size": len(keep),
            "flipped": n_flip, "rate": round(n_flip / len(keep), 5)}

# ---- (b) clean-probe vs noisy-probe agreement (10% noise)
rows_n10, f_n10 = load_rows("scores_noise10probe_*.json")
loss_clean = {r["path"]: r["loss"] for r in rows_clean}
loss_n10 = {r["path"]: r["loss"] for r in rows_n10}
common = sorted(set(loss_clean) & set(loss_n10))
a = [loss_clean[p] for p in common]
b = [loss_n10[p] for p in common]


def spearman(x, y):
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2.0 + 1
            i = j + 1
        return r
    rx, ry = ranks(x), ranks(y)
    n = len(rx)
    mx, my = sum(rx) / n, sum(ry) / n
    cov = sum((rx[i] - mx) * (ry[i] - my) for i in range(n))
    vx = sum((t - mx) ** 2 for t in rx)
    vy = sum((t - my) ** 2 for t in ry)
    return cov / (vx * vy) ** 0.5


stats["probe_agreement_10"] = {
    "noisy_probe_rows": f_n10, "n_common": len(common),
    "spearman_loss": round(spearman(a, b), 5)}

# Jaccard between clean-probe and noisy-probe hard-60% selections
keep_clean_hard, mf_ch = load_manifest("r1b_stratified_top_loss_0.6_*.json")
keep_noisy_hard, mf_nh = load_manifest("n10_stratified_top_loss_0.6_*.json")
inter = len(keep_clean_hard & keep_noisy_hard)
union = len(keep_clean_hard | keep_noisy_hard)
stats["hard60_jaccard_clean_vs_noisy10"] = {
    "clean_manifest": mf_ch, "noisy_manifest": mf_nh,
    "intersection": inter, "union": union, "jaccard": round(inter / union, 5)}

# ---- (c) flipped fraction across noisy-probe loss deciles (10% noise)
order = sorted(rows_n10, key=lambda r: r["loss"])
dec = []
n = len(order)
for d in range(10):
    chunk = order[d * n // 10:(d + 1) * n // 10]
    fr = sum(1 for r in chunk if flip_info(r["path"], 0.1)[0]) / len(chunk)
    dec.append(round(fr, 5))
stats["flip_frac_by_loss_decile_10"] = dec

# ---- (d) class coverage of global hard-60% (clean) vs stratified
keep_gh, mf_gh = load_manifest("r1a_top_k_loss_0.6_*.json")
label_of = {r["path"]: r["label"] for r in rows_clean}
LABELS = ["yes", "no", "up", "down", "left", "right", "on", "off", "stop", "go",
          "silence", "unknown"]
tot, kept = {}, {}
for rel in all_paths:
    y = label_of[rel]
    tot[y] = tot.get(y, 0) + 1
    if rel in keep_gh:
        kept[y] = kept.get(y, 0) + 1
cov = {LABELS[y]: round(kept.get(y, 0) / tot[y], 4) for y in tot if tot[y] > 100}
stats["global_hard_class_coverage"] = {
    "manifest": mf_gh, "coverage": cov,
    "min": min(cov.values()), "max": max(cov.values())}

with open(os.path.join(OUT, "audit_stats.json"), "w") as f:
    json.dump(stats, f, indent=2)
print(json.dumps(stats, indent=2))
