"""Training loop with the paper's settings: Adam (lr 1e-3), batch 128, cross-entropy,
25 epochs on Fashion-MNIST, no early stopping, no regularisation."""
import json
import os
import time
import numpy as np
import torch
import torch.nn.functional as F

from .data import get_data
from .models import build


@torch.no_grad()
def evaluate(model, x, y, batch=2000):
    model.eval()
    loss, correct = 0.0, 0
    for i in range(0, len(x), batch):
        logits = model(x[i:i + batch])
        loss += F.cross_entropy(logits, y[i:i + batch], reduction="sum").item()
        correct += (logits.argmax(1) == y[i:i + batch]).sum().item()
    return loss / len(x), correct / len(x)


@torch.no_grad()
def robustness(model, x, y, sigmas=(0.25, 0.5, 0.75, 1.0), shifts=(1, 2), seed=0, hw=(28, 28)):
    """Test accuracy on perturbed test images, for a model trained on clean images.
    noise_s: Gaussian pixel noise N(0, s) added and clipped to [0, 1] (the same noise for every model).
    shift_k: image moved by k pixels, mean over the four directions."""
    g = torch.Generator().manual_seed(seed)
    out = {}
    for s in sigmas:
        xn = (x + torch.randn(x.shape, generator=g) * s).clamp(0, 1)
        out[f"noise_{s}"] = evaluate(model, xn, y)[1]
    img = x.view(-1, *hw)
    for k in shifts:
        accs = [evaluate(model, torch.roll(img, sh, dims=dm).reshape(len(x), -1), y)[1]
                for sh, dm in ((k, 1), (-k, 1), (k, 2), (-k, 2))]
        out[f"shift_{k}"] = float(np.mean(accs))
    return out


def run(kind="dann", seed=1, epochs=25, lr=1e-3, batch=128, sigma=0.0, tag=None,
        save_model=None, verbose=True, data_root=None, **model_kw):
    """Train one model and return a dict of results (also JSON-serialisable)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    d = {k: torch.as_tensor(v) for k, v in get_data(seed, sigma=sigma, root=data_root).items()}
    model = build(kind, seed=seed, **model_kw)
    opt = torch.optim.Adam(model.parameters(), lr=lr, eps=1e-7)  # eps as in Keras
    n = len(d["x_train"])
    g = torch.Generator().manual_seed(seed)
    hist = dict(train_loss=[], train_acc=[], val_loss=[], val_acc=[], test_loss=[], test_acc=[])
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n, generator=g)
        run_loss, run_correct = 0.0, 0
        for i in range(0, n, batch):
            b = perm[i:i + batch]
            logits = model(d["x_train"][b])
            loss = F.cross_entropy(logits, d["y_train"][b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            run_loss += loss.item() * len(b)
            run_correct += (logits.argmax(1) == d["y_train"][b]).sum().item()
        vl, va = evaluate(model, d["x_val"], d["y_val"])
        tl, ta = evaluate(model, d["x_test"], d["y_test"])
        for k, v in zip(hist, (run_loss / n, run_correct / n, vl, va, tl, ta)):
            hist[k].append(float(v))
        if verbose:
            print(f"  ep {ep + 1:2d}  train {run_loss / n:.4f}/{run_correct / n:.4f}  "
                  f"val {vl:.4f}/{va:.4f}  test {tl:.4f}/{ta:.4f}  [{time.time() - t0:.0f}s]", flush=True)
    res = dict(kind=kind, tag=tag, seed=seed, epochs=epochs, lr=lr, batch=batch, sigma=sigma,
               config=model.config, n_params=model.n_params(),
               test_loss=hist["test_loss"][-1], test_acc=hist["test_acc"][-1],
               best_val_epoch=int(np.argmin(hist["val_loss"])) + 1,
               seconds=round(time.time() - t0, 1), history=hist,
               robust=robustness(model, d["x_test"], d["y_test"]) if sigma == 0 else None)
    if save_model:
        os.makedirs(os.path.dirname(save_model), exist_ok=True)
        torch.save(dict(state=model.state_dict(), kind=kind, model_kw=model_kw, seed=seed), save_model)
    return res, model


def append_result(path, res):
    """Append one result as a JSON line (safe when several processes write to one file)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(res) + "\n")


def load_results(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def load_model(path):
    ck = torch.load(path, map_location="cpu")
    model = build(ck["kind"], seed=ck["seed"], **ck["model_kw"])
    model.load_state_dict(ck["state"])
    return model.eval()
