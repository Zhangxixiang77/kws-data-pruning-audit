"""Build denoise-only and denoise-then-random baselines (response to 22DA).

Drops the global top-10% loss decile scored by the re-trained 10%-noise probe,
then either keeps ALL remaining clips (denoise-only, no pruning) or a seeded
per-class random 60% (denoise-then-random). The pre-registered N-E arm is
denoise-then-hard; these two arms separate recovery due to denoising from
recovery due to hard pruning. File-keyed flip statistics use the ORIGINAL
absolute root /home/kimi/gscv2 so the flip set matches the paper exactly.
Script-generated outputs only.
"""
import glob
import hashlib
import json
import os
import random

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "outputs")
ROOT = "/home/kimi/gscv2"


def is_flip(rel, rate=0.1):
    h = int(hashlib.md5(os.path.join(ROOT, rel).encode()).hexdigest()[:8], 16)
    return random.Random(h).random() < rate


scores = sorted(glob.glob(os.path.join(OUT, "reb_scores_n10_*.json")))[-1]
score_data = json.load(open(scores))
rows = score_data["rows"]
rows = sorted(rows, key=lambda r: -r["loss"])
n_drop = len(rows) // 10
remainder = rows[n_drop:]
print("scores:", os.path.basename(scores), "n:", len(rows), "drop:", n_drop)

n_flips_total = sum(is_flip(r["path"]) for r in rows)
n_flips_dropped = sum(is_flip(r["path"]) for r in rows[:n_drop])
rem_flip = sum(is_flip(r["path"]) for r in remainder)
print(f"flips total {n_flips_total}; dropped {n_flips_dropped} "
      f"({n_flips_dropped/n_flips_total:.4f} removed); remainder rate {rem_flip/len(remainder):.4f}")

only = {"spec": {"strategy": "denoise_only", "signal": "loss", "drop_frac": 0.1},
        "scores": os.path.basename(scores), "n_total": len(rows), "n_keep": len(remainder),
        "note": "drop global top-10% loss decile, keep ALL remainder (no pruning)",
        "keep": sorted(r["path"] for r in remainder)}
p1 = os.path.join(OUT, "reb_n10_denoise_only.json")
json.dump(only, open(p1, "w"))
print("saved:", p1, len(remainder))

by_class = {}
for r in remainder:
    by_class.setdefault(r["label"], []).append(r)
rng = random.Random(0)
keep = []
for y, lst in sorted(by_class.items()):
    lst = [r["path"] for r in lst]
    rng.shuffle(lst)
    keep.extend(lst[:max(1, int(len(lst) * 0.6))])
rand_flip = sum(is_flip(rel) for rel in keep)
rand = {"spec": {"strategy": "denoise_then_stratified_random", "signal": "loss",
                 "drop_frac": 0.1, "keep_frac": 0.6, "seed": 0},
        "scores": os.path.basename(scores), "n_total": len(rows), "n_keep": len(keep),
        "note": "drop top-10% loss decile, then per-(noisy-)class seeded random 60%",
        "keep": sorted(keep)}
p2 = os.path.join(OUT, "reb_n10_denoise_random_0.6.json")
json.dump(rand, open(p2, "w"))
print("saved:", p2, len(keep), f"residual flip rate {rand_flip/len(keep):.4f}")

audit = {
    "scores": os.path.basename(scores),
    "probe_checkpoint": score_data["ckpt"],
    "absolute_root_for_file_keyed_noise": ROOT,
    "n_total_real_wav": len(rows),
    "n_drop": n_drop,
    "n_remainder_real_wav": len(remainder),
    "n_denoise_random_real_wav": len(keep),
    "n_flips_total": n_flips_total,
    "n_flips_dropped": n_flips_dropped,
    "flips_dropped_fraction": round(n_flips_dropped / n_flips_total, 6),
    "remainder_flip_rate": round(rem_flip / len(remainder), 6),
    "denoise_random_flip_count": rand_flip,
    "denoise_random_flip_rate": round(rand_flip / len(keep), 6),
    "note": "Manifest counts cover real WAVs; train_size additionally includes generated silence clips."
}
p3 = os.path.join(OUT, "rebuttal_denoise_manifest_audit.json")
json.dump(audit, open(p3, "w"), indent=2)
print("saved:", p3)
