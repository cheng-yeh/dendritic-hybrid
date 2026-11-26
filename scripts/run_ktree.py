"""Small-scale check of Paper A's first result: in a k-tree, the NaCaK nonlinearity trains at
least as well as LeakyReLU.

Task as in the paper: Fashion-MNIST class 0 (T-shirt/top) vs class 6 (Shirt), the pair a linear
classifier separates worst. As in the original code, the two-class training set is cut into
disjoint subsets of 1,000 images and every trial trains on one subset; the test set is the full
two-class test set (2,000 images). Learning rates are the ones the authors tuned for this
dataset (results/hyperparameters/20210207_ktree_lr.hyperopt in their repo).

Two training protocols:
  --protocol short     300 epochs, keep the weights with the lowest validation loss (fast)
  --protocol original  the stopping rule of the original training loop: up to 2,000 epochs; after
                       epoch 200, stop once the running mean of all validation losses so far has
                       not improved for 60 epochs; test with the final weights

    python scripts/run_ktree.py --protocol short --ks 1 4 16
    python scripts/run_ktree.py --protocol original --ks 1
"""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
import torch.nn.functional as F

from dhybrid.data import load_fmnist
from dhybrid.ktree import KTree, pad32

LR = {"lrelu": 0.0006, "nacak": 0.0009}      # tuned by the authors for FMNIST, no synapse, signed weights
CLASS_A, CLASS_B = 0, 6


def two_class(x, y):
    keep = (y == CLASS_A) | (y == CLASS_B)
    return pad32(torch.as_tensor(x[keep])), torch.as_tensor((y[keep] == CLASS_A).astype(np.float32))


def train_one(act, k, trial, xtr, ytr, xva, yva, xte, yte, protocol="short", batch=256):
    torch.manual_seed(1000 * trial + k)
    model = KTree(k=k, act=act, seed=1000 * trial + k)
    opt = torch.optim.Adam(model.parameters(), lr=LR[act])
    epochs = 300 if protocol == "short" else 2000
    best, best_state, val_hist, best_run, wait = float("inf"), None, [], float("inf"), 0
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(xtr))
        for i in range(0, len(xtr), batch):
            b = perm[i:i + batch]
            loss = F.binary_cross_entropy_with_logits(model(xtr[b]), ytr[b])
            if not torch.isfinite(loss):
                break
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            vl = F.binary_cross_entropy_with_logits(model(xva), yva).item()
        if protocol == "short":
            if np.isfinite(vl) and vl < best:
                best, best_state = vl, {n: p.clone() for n, p in model.state_dict().items()}
        else:
            val_hist.append(vl)
            if ep > 200:
                running = float(np.mean(val_hist))
                if running < best_run:
                    best_run, wait = running, 0
                else:
                    wait += 1
                    if wait >= 60:
                        break
    if best_state is not None:
        model.load_state_dict(best_state)
    with torch.no_grad():
        acc = ((model(xte) > 0).float() == yte).float().mean().item()
    return acc, ep + 1


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default="short", choices=["short", "original"])
    ap.add_argument("--ks", type=int, nargs="*", default=[1, 4, 16])
    ap.add_argument("--trials", type=int, default=5)
    a = ap.parse_args()
    torch.set_num_threads(1)
    x_tr, y_tr, x_te, y_te = load_fmnist()
    X, Y = two_class(x_tr, y_tr)
    xte, yte = two_class(x_te, y_te)
    perm = torch.randperm(len(X), generator=torch.Generator().manual_seed(0))
    X, Y = X[perm], Y[perm]
    n_val = len(xte)                               # validation set as large as the test set (as in the paper)
    Xva, Yva, Xtr, Ytr = X[:n_val], Y[:n_val], X[n_val:], Y[n_val:]
    out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", f"ktree_{a.protocol}.jsonl")
    done = set()
    if os.path.exists(out):
        done = {(r["act"], r["k"], r["trial"]) for r in map(json.loads, open(out))}
    for k in a.ks:
        for act in ("lrelu", "nacak"):
            for t in range(a.trials):
                if (act, k, t) in done:
                    continue
                tr = slice(t * 1000, (t + 1) * 1000)
                va = slice(t * 200, (t + 1) * 200)
                t0 = time.time()
                acc, n_ep = train_one(act, k, t, Xtr[tr], Ytr[tr], Xva[va], Yva[va], xte, yte, protocol=a.protocol)
                with open(out, "a") as f:
                    f.write(json.dumps(dict(act=act, k=k, trial=t, test_acc=acc, epochs=n_ep, protocol=a.protocol,
                                            seconds=round(time.time() - t0, 1))) + "\n")
                print(f"k={k:2d} {act:6s} trial {t} test acc {acc:.4f} after {n_ep} epochs", flush=True)
