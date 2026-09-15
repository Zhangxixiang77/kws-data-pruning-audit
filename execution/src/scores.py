"""Per-sample scoring signals for data auditing (Day 2+ scaffold).

Signals implemented (all cheap, CPU-friendly, computed with a trained model):
  - loss:    cross-entropy of the sample under the model
  - entropy: predictive entropy
  - el2n:    L2 norm of (softmax - one_hot) error vector (Paul et al. 2021)
  - margin:  p_true - max(p_other)
  - proto_dist: cosine distance from penultimate embedding to class prototype

Forgetting (Toneva et al. 2019) needs training-dynamics hooks and lives in
train_baseline.py (tracks per-sample accuracy flips across epochs) — TODO Day 3.
"""
import torch
import torch.nn.functional as F


@torch.no_grad()
def per_sample_scores(model, loader, device="cpu", embedding_hook=None):
    """Return dict of per-sample score lists aligned with loader order (no shuffle!)."""
    model.eval()
    out = {"loss": [], "entropy": [], "el2n": [], "margin": [], "label": []}
    embs, labels = [], []
    for x, y in loader:
        x = x.to(device)
        logits = model(x)
        p = F.softmax(logits, dim=1)
        y1 = y.to(device)
        oh = F.one_hot(y1, num_classes=logits.shape[1]).float()
        out["loss"].extend(F.cross_entropy(logits, y1, reduction="none").tolist())
        out["entropy"].extend((-(p * (p + 1e-12).log()).sum(1)).tolist())
        out["el2n"].extend(((p - oh).norm(dim=1)).tolist())
        p_true = p.gather(1, y1.unsqueeze(1)).squeeze(1)
        p_other = p.scatter(1, y1.unsqueeze(1), -1.0).max(1).values
        out["margin"].extend((p_true - p_other).tolist())
        out["label"].extend(y.tolist())
        if embedding_hook is not None:
            embs.append(embedding_hook(x).cpu())
            labels.append(y)
    if embedding_hook is not None:
        embs = torch.cat(embs)
        labels = torch.cat(labels)
        proto = torch.stack([embs[labels == c].mean(0) for c in range(embs.shape[0] and int(labels.max()) + 1)])
        d = 1 - F.cosine_similarity(embs, proto[labels], dim=1)
        out["proto_dist"] = d.tolist()
    return out


def select_topk(scores, k, largest=True):
    """Indices of the k highest (or lowest) scores."""
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=largest)
    return order[:k]
