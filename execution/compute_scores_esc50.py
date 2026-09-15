"""A5: per-sample audit scores over the ESC-50 training set (folds 1-4)
with a probe checkpoint. Same signal schema as compute_scores.py:
{path, label, loss, entropy, el2n, margin, proto_dist} — path = clip filename.
"""
import argparse
import json
import os
import sys
import time

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.dataset_esc50 import ESC50
from src.model import BCKWSNet

HERE = os.path.dirname(os.path.abspath(__file__))
OUTPUTS = os.path.join(HERE, "outputs")


class EmbHook(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.emb = None

    def forward(self, x):
        m = self.model
        x = x.unsqueeze(1).transpose(2, 3)
        x = m.stem(x)
        x = m.blocks(x)
        x = m.head(x)
        self.emb = x.mean(dim=(2, 3))
        return m.fc(self.emb)


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", default="/home/kimi/esc50")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--tag", default="scores_esc50")
    p.add_argument("--batch-size", type=int, default=64)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ds = ESC50(args.data_root, "training", frac=1.0, seed=0)
    ld = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=1)

    model = BCKWSNet(n_classes=50).to(device)
    state = torch.load(args.ckpt, map_location=device, weights_only=False)
    model.load_state_dict(state["model"] if "model" in state else state)
    probe = EmbHook(model)
    probe.eval()

    rows = []
    i0 = 0
    for x, y in ld:
        x = x.to(device)
        logits = probe(x)
        p_ = F.softmax(logits, dim=1)
        y1 = y.to(device)
        oh = F.one_hot(y1, num_classes=logits.shape[1]).float()
        loss = F.cross_entropy(logits, y1, reduction="none")
        ent = (-(p_ * (p_ + 1e-12).log()).sum(1))
        el2n = (p_ - oh).norm(dim=1)
        p_true = p_.gather(1, y1.unsqueeze(1)).squeeze(1)
        p_other = p_.scatter(1, y1.unsqueeze(1), -1.0).max(1).values
        embs = probe.emb.cpu()
        for j in range(x.shape[0]):
            rows.append({"path": ds.names[i0 + j], "label": int(y[j]),
                         "loss": round(float(loss[j]), 5),
                         "entropy": round(float(ent[j]), 5),
                         "el2n": round(float(el2n[j]), 5),
                         "margin": round(float(p_true[j] - p_other[j]), 5),
                         "_emb": embs[j]})
        i0 += x.shape[0]

    E = torch.stack([r["_emb"] for r in rows])
    L = torch.tensor([r["label"] for r in rows])
    classes = sorted(set(L.tolist()))
    proto = {c: E[L == c].mean(0) for c in classes}
    P = torch.stack([proto[c] for c in classes])
    cidx = torch.tensor([classes.index(int(l)) for l in L])
    d = 1 - F.cosine_similarity(E, P[cidx], dim=1)
    for r, dj in zip(rows, d.tolist()):
        r["proto_dist"] = round(dj, 5)
        del r["_emb"]

    name = f"{args.tag}_{int(time.time())}.json"
    with open(os.path.join(OUTPUTS, name), "w") as f:
        json.dump({"ckpt": os.path.basename(args.ckpt), "n": len(rows),
                   "rows": rows}, f)
    print("saved:", name, len(rows), "rows", flush=True)


if __name__ == "__main__":
    main()
