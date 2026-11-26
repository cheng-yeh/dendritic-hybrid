"""Are the synapses on rarely active pixels the door for noise? For saved Paper-B models
(grid hybrid, tag lrelu_free): mean |weight| of synapses by how often their pixel is active, and
test accuracy with and without the synapses on 'rare' pixels (training-set mean < 0.05)."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from dhybrid.data import load_fmnist
from dhybrid.train import load_model, evaluate, robustness

torch.set_num_threads(1)
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
xtr, _, x, y = load_fmnist()
x, y = torch.as_tensor(x), torch.as_tensor(y)
mean = torch.as_tensor(xtr.mean(0))
active = torch.as_tensor((xtr > 0).mean(0))                 # fraction of training images in which the pixel is on
rare = mean < 0.05
bins = [(0, 0.05), (0.05, 0.2), (0.2, 0.5), (0.5, 0.8), (0.8, 1.01)]
res = dict(bins=[], acc={})
wsum = np.zeros(len(bins)); wn = np.zeros(len(bins)); accs = {}
add = lambda k, v: accs.setdefault(k, []).append(v)
for seed in (1, 2, 3):
    m = load_model(os.path.join(root, "results", "models", f"hybrid_lrelu_free_s{seed}.pt"))
    W = m.synaptic_matrix().detach()
    for i, (lo, hi) in enumerate(bins):
        sel = W[:, (active >= lo) & (active < hi)]
        wsum[i] += sel.abs().sum().item(); wn[i] += (sel != 0).sum().item()
    add("clean", evaluate(m, x, y)[1])
    for k, v in robustness(m, x, y).items():          # same perturbations as every other model
        add(k, v)
    keep = (~rare)[m.mask.nonzero()[:, 1]]                   # one flag per synapse: its pixel is not rare
    with torch.no_grad():
        m.w_syn.mul_(keep.to(m.w_syn.dtype))
    add("pruned_clean", evaluate(m, x, y)[1])
    for k, v in robustness(m, x, y).items():
        add("pruned_" + k, v)
    res["share_pruned"] = float(1 - keep.float().mean())
for i, (lo, hi) in enumerate(bins):
    res["bins"].append(dict(lo=lo, hi=min(hi, 1.0), n_pixels=int(((active >= lo) & (active < hi)).sum()), mean_abs_w=wsum[i] / wn[i]))
res["acc"] = {k: round(float(np.mean(v)) * 100, 2) for k, v in accs.items()}
res["n_rare_pixels"] = int(rare.sum())
json.dump(res, open(os.path.join(root, "results", "rare_synapses.json"), "w"), indent=1)
print(json.dumps(res, indent=1))
