"""Analysis helpers: summary tables, unit selectivity (Paper B, Fig. 5c) and weight statistics."""
import numpy as np
import torch

from .train import load_results


def summarize(path_or_rows, keys=("test_acc", "test_loss")):
    """Group results by tag -> dict(tag -> dict(n, n_params, mean/sd of each key, per-seed values))."""
    rows = load_results(path_or_rows) if isinstance(path_or_rows, str) else path_or_rows
    out = {}
    for r in rows:
        out.setdefault(r["tag"], []).append(r)
    summ = {}
    for tag, rs in out.items():
        rs = sorted(rs, key=lambda r: r["seed"])
        s = dict(n=len(rs), n_params=rs[0]["n_params"], seeds=[r["seed"] for r in rs], config=rs[0]["config"])
        for k in keys:
            v = np.array([r[k] for r in rs], dtype=float)
            s[k] = v.tolist()
            s[k + "_mean"] = float(v.mean())
            s[k + "_sd"] = float(v.std(ddof=1)) if len(v) > 1 else 0.0
        h = {k: np.array([r["history"][k] for r in rs]) for k in rs[0]["history"]}
        s["history_mean"] = {k: v.mean(0).tolist() for k, v in h.items()}
        s["history_sd"] = {k: (v.std(0, ddof=1) if len(rs) > 1 else np.zeros(v.shape[1])).tolist() for k, v in h.items()}
        summ[tag] = s
    return summ


@torch.no_grad()
def hidden_activity(model, x, batch=2000):
    """Dendritic- and somatic-layer activations for inputs x."""
    model.eval()
    d, s = [], []
    for i in range(0, len(x), batch):
        _, a = model(x[i:i + batch], return_all=True)
        d.append(a["dend"]); s.append(a["soma"])
    return torch.cat(d).numpy(), torch.cat(s).numpy()


def selectivity(act, y, n_class=10, frac=0.4):
    """Paper B's selectivity index. A unit is 'active for a class' if its activation is > 0 on
    more than `frac` of that class's test images (the paper uses 400 of ~1000 images).
    Returns, per unit, the number of classes it is active for (0 = silent unit)."""
    hits = np.stack([(act[y == c] > 0).mean(0) for c in range(n_class)])   # (class, unit)
    return (hits > frac).sum(0)


def class_entropy(act, y, n_class=10):
    """Paper B's entropy (Eq. 6): for each unit, the entropy in bits of the distribution of
    its activations over the classes plus an 'inactive' bin. Silent units are returned as NaN."""
    counts = np.stack([(act[y == c] > 0).sum(0) for c in range(n_class)]).astype(float)
    inactive = len(y) - counts.sum(0, keepdims=True)
    p = np.concatenate([counts, inactive]) / len(y)
    with np.errstate(divide="ignore", invalid="ignore"):
        h = -(p * np.where(p > 0, np.log2(p), 0.0)).sum(0)
    h[counts.sum(0) == 0] = np.nan
    return h
