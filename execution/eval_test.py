"""One-shot test-set evaluation of saved final-epoch checkpoints.

Appends one JSON line per run to outputs/test_eval.jsonl (script-generated only).
Idempotent: skips run_ids already present in the jsonl.
"""
import argparse
import json
import os
import sys

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.dataset import SpeechCommands12
from src.model import BCKWSNet

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs")
RESULTS = os.path.join(OUT, "test_eval.jsonl")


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
    p.add_argument("--data-root", default="/home/kimi/gscv2")
    p.add_argument("--glob", default="*.pt", help="which .pt files (basename glob)")
    args = p.parse_args()

    import glob as g
    done = set()
    if os.path.exists(RESULTS):
        with open(RESULTS) as f:
            done = {json.loads(l)["run_id"] for l in f if l.strip()}

    ds = SpeechCommands12(args.data_root, "testing")
    ld = DataLoader(ds, batch_size=256, num_workers=1)
    print("test size:", len(ds), flush=True)

    pts = sorted(g.glob(os.path.join(OUT, args.glob)))
    for pt in pts:
        base = os.path.basename(pt)
        if base.endswith("_ckpt.pt"):
            continue
        run_id = base[:-3]
        if run_id in done:
            print("skip", run_id, flush=True)
            continue
        model = BCKWSNet()
        state = torch.load(pt, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"] if "model" in state else state)
        acc = evaluate(model, ld, "cpu")
        rec = {"run_id": run_id, "test_acc": round(acc, 5), "n_test": len(ds)}
        with open(RESULTS, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print("done", rec, flush=True)


if __name__ == "__main__":
    main()
