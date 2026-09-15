"""A5 transfer experiment trainer: ESC-50 (folds 1-4 train / fold 5 test).

Same model family (BCKWSNet, n_classes=50), same optimizer/schedule/seed
discipline as the GSC pipeline. JSON + ckpt outputs to outputs/, same schema
as train_baseline.py plus esc50-specific fields.
"""
import argparse
import hashlib
import json
import os
import time

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.dataset_esc50 import ESC50
from src.model import BCKWSNet

HERE = os.path.dirname(os.path.abspath(__file__))
OUTPUTS = os.path.join(HERE, "outputs")


def evaluate(model, ld, device):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in ld:
            x, y = x.to(device), y.to(device)
            pred = model(x).argmax(1)
            correct += int((pred == y).sum())
            total += y.numel()
    model.train()
    return correct / max(1, total)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", default="/home/kimi/esc50")
    p.add_argument("--frac", type=float, default=1.0)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tag", default="esc50")
    p.add_argument("--num-workers", type=int, default=1)
    p.add_argument("--selection-manifest", default=None)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--ckpt-batches", type=int, default=20)
    args = p.parse_args()
    cfg = vars(args)

    hash_cfg = {k: v for k, v in cfg.items()
                if k not in ("resume", "ckpt_batches", "num_workers")}
    if cfg["selection_manifest"]:
        hash_cfg["selection_manifest"] = os.path.basename(cfg["selection_manifest"])
    cfg_hash = hashlib.sha256(
        json.dumps(hash_cfg, sort_keys=True).encode()).hexdigest()[:12]
    run_id = f"{cfg['tag']}_seed{cfg['seed']}_{cfg_hash}"
    device = "cuda" if torch.cuda.is_available() else "cpu"

    torch.manual_seed(cfg["seed"])
    train_ds = ESC50(cfg["data_root"], "training", frac=cfg["frac"],
                     seed=cfg["seed"], manifest=cfg["selection_manifest"])
    test_ds = ESC50(cfg["data_root"], "testing", seed=cfg["seed"])
    train_ld = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True,
                          num_workers=cfg["num_workers"])
    test_ld = DataLoader(test_ds, batch_size=64, shuffle=False)

    model = BCKWSNet(n_classes=50).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=cfg["epochs"] * len(train_ld))

    ckpt_path = os.path.join(OUTPUTS, f"{run_id}_ckpt.pt")
    start_epoch, epochs_log, best = 0, [], 0.0
    if cfg["resume"] and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        start_epoch, epochs_log = ck["epoch"], ck["epochs_log"]
        best = ck.get("best", 0.0)
        print(f"[resume] epoch={start_epoch} batch={ck['batch']}", flush=True)

    model.train()
    t0 = time.time()
    for ep in range(start_epoch, cfg["epochs"]):
        te = time.time()
        tot_loss = nb = 0
        for bi, (x, y) in enumerate(train_ld):
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot_loss += float(loss); nb += 1
            if (bi + 1) % cfg["ckpt_batches"] == 0:
                torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                            "sched": sched.state_dict(), "epoch": ep,
                            "batch": bi + 1, "epochs_log": epochs_log,
                            "best": best}, ckpt_path)
        acc = evaluate(model, test_ld, device)
        best = max(best, acc)
        epochs_log.append({"epoch": ep + 1, "train_loss": round(tot_loss / nb, 4),
                           "test_acc": round(acc, 4),
                           "epoch_sec": round(time.time() - te, 1)})
        print(epochs_log[-1], flush=True)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "epoch": ep + 1, "batch": 0,
                    "epochs_log": epochs_log, "best": best}, ckpt_path)

    out = {"run_id": run_id, "config": hash_cfg, "device": device,
           "protocol": "folds1-4 train / fold5 test (single split)",
           "train_size": len(train_ds), "test_size": len(test_ds),
           "params": sum(p_.numel() for p_ in model.parameters()),
           "epochs_log": epochs_log, "best_test_acc": best,
           "wall_time_sec": round(time.time() - t0, 1)}
    with open(os.path.join(OUTPUTS, f"{run_id}.json"), "w") as f:
        json.dump(out, f, indent=2)
    torch.save(model.state_dict(), os.path.join(OUTPUTS, f"{run_id}.pt"))
    print("saved:", run_id, "best:", best, flush=True)


if __name__ == "__main__":
    main()
