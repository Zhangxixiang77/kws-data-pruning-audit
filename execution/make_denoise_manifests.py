"""Generate oracle-denoise and N-E (denoise-then-prune) manifests. Script-generated."""
import hashlib
import json
import os
import random
import time

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs")
ROOT = "/home/kimi/gscv2"


def is_flip(rel, rate):
    h = int(hashlib.md5(os.path.join(ROOT, rel).encode()).hexdigest()[:8], 16)
    return random.Random(h).random() < rate


ts = int(time.time())

# Oracle: n10 hard-60% manifest minus the true 10% flip set (trained with noise 0.0)
hard = json.load(open(os.path.join(OUT, "n10_stratified_top_loss_0.6_1787452105.json")))["keep"]
oracle_keep = [rel for rel in hard if not is_flip(rel, 0.1)]
oracle_path = os.path.join(OUT, f"oracle_n10_hard60_deflipped_{ts}.json")
with open(oracle_path, "w") as f:
    json.dump({"keep": oracle_keep,
               "note": "n10 hard-60% manifest minus true 10% flip set (oracle denoise)"}, f)
print("oracle:", len(hard), "->", len(oracle_keep), oracle_path)

# N-E: drop global top-10% by noisy-probe loss, then per-(noisy-)class top-60% of remainder
rows = json.load(open(os.path.join(OUT, "scores_noise10probe_1787451984.json")))["rows"]
rows = sorted(rows, key=lambda r: -r["loss"])
n_drop = len(rows) // 10
remainder = rows[n_drop:]
by_class = {}
for r in remainder:
    by_class.setdefault(r["label"], []).append(r)
keep = []
for y, lst in sorted(by_class.items()):
    lst = sorted(lst, key=lambda r: -r["loss"])
    keep.extend(r["path"] for r in lst[:int(len(lst) * 0.6)])
ne_path = os.path.join(OUT, f"n10_denoise_stratified_top_loss_0.6_{ts}.json")
with open(ne_path, "w") as f:
    json.dump({"keep": sorted(keep),
               "note": "N-E pre-registered: drop top-10% loss, then stratified top-60% of remainder"}, f)
residual = sum(1 for rel in keep if is_flip(rel, 0.1))
print("N-E:", len(rows), "->", len(keep), "residual flips:", residual,
      f"({residual/len(keep):.4f})", ne_path)
