"""reproduce.py — ARM bundle entry point (manifest.yaml -> entry_point).

Re-runs the headline claim (C1) end to end:
  data -> full-data baseline (probe) -> audit scores -> class_priority
  selection -> champion run + random control -> compare vs tolerance.

Usage:
  python3 reproduce.py --config configs/headline.yaml [--minimal] \
      [--from-stage STAGE] [--data-root DIR]

Stages: data, baseline, scores, select, train, compare
--minimal: 2 epochs instead of 8, verifies plumbing + directionally
reproduces the gap (full-precision reproduction needs the default 8 epochs;
~2 h on a modern GPU, much slower on CPU).
"""
import argparse, glob, json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs")
STAGES = ["data", "baseline", "scores", "select", "train", "compare"]


def sh(cmd):
    print("[reproduce]", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=HERE)


def latest(pattern):
    hits = sorted(glob.glob(os.path.join(OUT, pattern)))
    hits = [h for h in hits if "_ckpt" not in h]
    if not hits:
        sys.exit(f"[reproduce] missing artifact: {pattern}")
    return hits[-1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/headline.yaml")
    p.add_argument("--minimal", action="store_true")
    p.add_argument("--from-stage", default="data", choices=STAGES)
    p.add_argument("--data-root", default=None,
                   help="defaults to <execution>/data/gscv2")
    args = p.parse_args()

    import yaml
    with open(os.path.join(HERE, args.config)) as f:
        cfg = yaml.safe_load(f)
    data_root = args.data_root or os.path.join(HERE, "data", "gscv2")
    epochs = 2 if args.minimal else cfg["training"]["epochs"]
    tag = "repro_min" if args.minimal else "repro"
    seed = cfg["seed"]
    start = STAGES.index(args.from_stage)

    if start <= STAGES.index("data"):
        sh(["bash", os.path.join("data", "download.sh")])

    if start <= STAGES.index("baseline"):
        sh([sys.executable, "train_baseline.py", "--data-root", data_root,
            "--frac", "1.0", "--epochs", str(epochs),
            "--batch-size", str(cfg["training"]["batch_size"]),
            "--lr", str(cfg["training"]["lr"]),
            "--seed", str(seed), "--tag", f"{tag}_f100",
            "--num-workers", "1", "--resume"])

    if start <= STAGES.index("scores"):
        sh([sys.executable, "compute_scores.py", "--data-root", data_root,
            "--ckpt", latest(f"{tag}_f100_*.pt"),
            "--tag", f"{tag}_scores", "--batch-size", "256"])

    if start <= STAGES.index("select"):
        sel = cfg["selection"]
        for strategy, stag in ((sel["strategy"], f"{tag}_champ"),
                               ("random", f"{tag}_rand")):
            spec = {"strategy": strategy, "signal": sel.get("signal", "loss"),
                    "keep_frac": sel["keep_frac"]}
            sh([sys.executable, "select_data.py",
                "--scores", latest(f"{tag}_scores_*.json"),
                "--spec", json.dumps(spec), "--tag", stag])

    if start <= STAGES.index("train"):
        for stag, run_tag in ((f"{tag}_champ", f"{tag}_champion"),
                              (f"{tag}_rand", f"{tag}_control")):
            sh([sys.executable, "train_baseline.py", "--data-root", data_root,
                "--frac", "1.0", "--epochs", str(epochs),
                "--batch-size", str(cfg["training"]["batch_size"]),
                "--lr", str(cfg["training"]["lr"]),
                "--seed", str(seed), "--tag", run_tag,
                "--num-workers", "1", "--resume",
                "--selection-manifest", latest(f"{stag}_*.json")])

    # compare (always)
    champ = json.load(open(latest(f"{tag}_champion_*.json")))["best_val_acc"]
    ctrl = json.load(open(latest(f"{tag}_control_*.json")))["best_val_acc"]
    full = json.load(open(latest(f"{tag}_f100_*.json")))["best_val_acc"]
    tol = cfg.get("evaluation", {}).get("tolerance", 0.01)
    exp = cfg.get("expected", {})
    rep = {"champion": champ, "random_control": ctrl, "full": full,
           "delta_champ_minus_ctrl": champ - ctrl,
           "retention_vs_full": champ / full,
           "expected_delta": exp.get("delta"), "tolerance": tol,
           "timestamp": int(time.time())}
    ok = exp.get("delta") is None or abs((champ - ctrl) - exp["delta"]) <= tol
    rep["verdict"] = "PASS" if ok else "OUT_OF_TOLERANCE"
    path = os.path.join(OUT, f"reproduce_report_{int(time.time())}.json")
    with open(path, "w") as f:
        json.dump(rep, f, indent=2)
    print(json.dumps(rep, indent=2))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
