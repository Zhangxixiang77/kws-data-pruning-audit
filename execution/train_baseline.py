"""Baseline training for the 12-class GSC v2 KWS task.

Writes every metric to execution/outputs/ as JSON — outputs are script-generated
only, never hand-edited (ARM bundle discipline).
"""
import argparse
import hashlib
import json
import os
import sys
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.dataset import SpeechCommands12, class_counts
from src.model import BCKWSNet, count_params

HERE = os.path.dirname(os.path.abspath(__file__))
OUTPUTS = os.path.join(HERE, "outputs")


def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            pred = model(x).argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.numel()
    return correct / max(total, 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", default="/tmp/data")
    p.add_argument("--frac", type=float, default=1.0, help="training data fraction")
    p.add_argument("--max-per-class", type=int, default=None)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--widths", type=str, default="16,24,32,40")
    p.add_argument("--tag", default="baseline")
    p.add_argument("--num-workers", type=int, default=1)
    p.add_argument("--resume", action="store_true",
                   help="resume from OUTPUTS/{run_id}_ckpt.pt if present (sandbox-recycle tolerant)")
    p.add_argument("--ckpt-batches", type=int, default=300,
                   help="checkpoint every N batches (small file, FUSE-safe)")
    p.add_argument("--label-noise", type=float, default=0.0,
                   help="symmetric label flip rate on training split (file-keyed)")
    p.add_argument("--selection-manifest", default=None,
                   help="agent-produced JSON {'keep': [...]} restricting the training set")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    widths = tuple(int(w) for w in args.widths.split(","))

    cfg = vars(args)
    # operational-only args must not affect run identity (else a code edit
    # silently forks the checkpoint lineage)
    hash_cfg = {k: v for k, v in cfg.items()
                if k not in ("resume", "ckpt_batches", "num_workers")}
    cfg_hash = hashlib.sha256(json.dumps(hash_cfg, sort_keys=True).encode()).hexdigest()[:12]
    run_id = f"{args.tag}_seed{args.seed}_{cfg_hash}"
    log = {"run_id": run_id, "config": cfg, "device": device, "epochs_log": []}
    t0 = time.time()

    train_ds = SpeechCommands12(args.data_root, "training", frac=args.frac,
                                seed=args.seed, max_per_class=args.max_per_class,
                                manifest=args.selection_manifest,
                                label_noise=args.label_noise)
    val_ds = SpeechCommands12(args.data_root, "validation")
    log["train_size"] = len(train_ds)
    log["val_size"] = len(val_ds)
    log["train_class_counts"] = class_counts(train_ds)

    train_ld = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                          num_workers=args.num_workers, drop_last=True)
    val_ld = DataLoader(val_ds, batch_size=256, num_workers=args.num_workers)

    model = BCKWSNet(widths=widths).to(device)
    log["params"] = count_params(model)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    lossf = nn.CrossEntropyLoss()

    ckpt_path = os.path.join(OUTPUTS, f"{run_id}_ckpt.pt")
    start_ep, skip_batches = 0, 0
    if args.resume and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        start_ep, skip_batches = ck["epoch"], ck["batch"]
        log["epochs_log"] = ck["epochs_log"]
        log["resumed_count"] = ck.get("resumed_count", 0) + 1
        print(f"[resume] epoch={start_ep} batch={skip_batches} "
              f"resumes={log['resumed_count']}", flush=True)

    def save_ckpt(ep, bi):
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "epoch": ep, "batch": bi,
                    "epochs_log": log["epochs_log"],
                    "resumed_count": log.get("resumed_count", 0)},
                   ckpt_path)

    for ep in range(start_ep, args.epochs):
        model.train()
        ep_loss = nb = 0
        te = time.time()
        for bi, (x, y) in enumerate(train_ld):
            if ep == start_ep and bi < skip_batches:
                continue
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            out = model(x)
            loss = lossf(out, y)
            loss.backward()
            opt.step()
            ep_loss += loss.item()
            nb += 1
            if nb % args.ckpt_batches == 0:
                save_ckpt(ep, bi + 1)
        sched.step()
        vacc = evaluate(model, val_ld, device)
        row = {"epoch": ep + 1, "train_loss": round(ep_loss / max(nb, 1), 4),
               "val_acc": round(vacc, 4), "epoch_sec": round(time.time() - te, 1)}
        log["epochs_log"].append(row)
        save_ckpt(ep + 1, 0)
        # persist the JSON log after every epoch (not just at the end)
        with open(os.path.join(OUTPUTS, f"{run_id}.json"), "w") as f:
            json.dump(log, f, indent=2)
        print(row, flush=True)
    skip_batches = 0

    log["wall_time_sec"] = round(time.time() - t0, 1)
    log["final_val_acc"] = log["epochs_log"][-1]["val_acc"]
    log["best_val_acc"] = max(e["val_acc"] for e in log["epochs_log"])
    torch.save(model.state_dict(), os.path.join(OUTPUTS, f"{run_id}.pt"))
    with open(os.path.join(OUTPUTS, f"{run_id}.json"), "w") as f:
        json.dump(log, f, indent=2)
    print("saved:", run_id, "| best_val_acc:", log["best_val_acc"], flush=True)


if __name__ == "__main__":
    main()
