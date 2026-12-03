"""Aggregate script-generated denoise-control metrics; never edits raw runs."""
import glob
import json
import os
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.normpath(os.path.join(HERE, "..", "outputs"))


def one_run(prefix):
    paths = sorted(glob.glob(os.path.join(OUT, prefix + "*.json")))
    if len(paths) != 1:
        raise RuntimeError(f"Expected exactly one metrics JSON for {prefix!r}, got {paths}")
    with open(paths[0]) as f:
        return json.load(f)


def load_tests():
    records = {}
    with open(os.path.join(OUT, "test_eval.jsonl")) as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                records[row["run_id"]] = row
    return records


def metric(run, tests):
    return {
        "run_id": run["run_id"],
        "seed": run["config"]["seed"],
        "epochs": run["config"]["epochs"],
        "train_size_including_generated_silence": run["train_size"],
        "val": run["final_val_acc"],
        "test": tests[run["run_id"]]["test_acc"],
        "wall_time_sec": run["wall_time_sec"],
    }


def three_seed_stats(runs, tests):
    vals = [r["final_val_acc"] for r in runs]
    test_vals = [tests[r["run_id"]]["test_acc"] for r in runs]
    return {
        "run_ids": [r["run_id"] for r in runs],
        "val_mean": round(statistics.mean(vals), 6),
        "val_std_population": round(statistics.pstdev(vals), 6),
        "test_mean": round(statistics.mean(test_vals), 6),
        "test_std_population": round(statistics.pstdev(test_vals), 6),
    }


def pt(a, b):
    return round(100 * (a - b), 3)


def main():
    tests = load_tests()
    probe = one_run("reb_n10probe_seed0_")
    only = one_run("reb_denoiseonly_seed0_")
    rand = one_run("reb_denoiserand_seed0_")
    hard = one_run("n10_denoise_hard_k60_seed0_")
    with open(os.path.join(OUT, "rebuttal_denoise_manifest_audit.json")) as f:
        audit = json.load(f)

    random_runs = [one_run(p) for p in (
        "n10_random_k60_seed0_", "n10_random_k60_s1_seed1_",
        "n10_random_k60_s2_seed2_")]
    noisy_hard_runs = [one_run(p) for p in (
        "n10_stratified_top_k60_seed0_", "n10_stratified_top_k60_s1_seed1_",
        "n10_stratified_top_k60_s2_seed2_")]

    arms = {
        "denoise_only_90pct_no_pruning": metric(only, tests),
        "denoise_then_random_60pct": metric(rand, tests),
        "denoise_then_hard_60pct_original_NE": metric(hard, tests),
    }
    summary = {
        "purpose": "Separate recovery due to denoising from recovery due to hard pruning (reviewer 22DA)",
        "protocol": {
            "label_noise": 0.1,
            "probe": metric(probe, tests) if probe["run_id"] in tests else {
                "run_id": probe["run_id"], "epochs": 4, "seed": 0,
                "wall_time_sec": probe["wall_time_sec"]},
            "new_controls": "5 epochs, seed 0; final-checkpoint clean test accuracy",
            "statistical_caution": "The two new controls and original N-E are single-seed; their differences are descriptive, not significance claims."
        },
        "manifest_audit": audit,
        "seed0_arms": arms,
        "original_noisy_60pct_controls_3seeds": {
            "random": three_seed_stats(random_runs, tests),
            "hard": three_seed_stats(noisy_hard_runs, tests),
        },
        "seed0_differences_pt": {
            "denoise_only_minus_denoise_hard": {
                "val": pt(arms["denoise_only_90pct_no_pruning"]["val"], arms["denoise_then_hard_60pct_original_NE"]["val"]),
                "test": pt(arms["denoise_only_90pct_no_pruning"]["test"], arms["denoise_then_hard_60pct_original_NE"]["test"])},
            "denoise_random_minus_denoise_hard": {
                "val": pt(arms["denoise_then_random_60pct"]["val"], arms["denoise_then_hard_60pct_original_NE"]["val"]),
                "test": pt(arms["denoise_then_random_60pct"]["test"], arms["denoise_then_hard_60pct_original_NE"]["test"])}
        },
        "interpretation": "Denoising alone gives strong recovery. At approximately the same 60% budget after denoising, random is above hard on both val and test in seed 0. Thus hard pruning is not necessary for the observed recovery; no multi-seed superiority claim is made."
    }
    path = os.path.join(OUT, "rebuttal_denoise_controls_summary.json")
    with open(path, "w") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")

    selected = [arms[k]["run_id"] for k in (
        "denoise_only_90pct_no_pruning", "denoise_then_random_60pct",
        "denoise_then_hard_60pct_original_NE")]
    test_path = os.path.join(OUT, "rebuttal_denoise_test_eval.jsonl")
    with open(test_path, "w") as f:
        for run_id in selected:
            f.write(json.dumps(tests[run_id]) + "\n")
    print("saved:", path)
    print("saved:", test_path)


if __name__ == "__main__":
    main()
