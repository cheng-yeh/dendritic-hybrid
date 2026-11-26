"""Where does test-time noise enter? Adds Gaussian pixel noise (sigma 0.5) to a subset of pixels only
and reports test accuracy of saved models.  rare = pixels whose mean over the training set is < 0.05
(the border, almost always black); background = pixels that are 0 in the image at hand."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from dhybrid.data import load_fmnist
from dhybrid.train import load_model, evaluate

torch.set_num_threads(1)
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
xtr, _, x, y = load_fmnist()
x, y = torch.as_tensor(x), torch.as_tensor(y)
rare = torch.as_tensor(xtr.mean(0) < 0.05)
print("rare pixels:", int(rare.sum()), "of 784; share of test-image mass on them:", float(x[:, rare].sum() / x.sum()))
noise = torch.randn(x.shape, generator=torch.Generator().manual_seed(0)) * 0.5
masks = {"all pixels": torch.ones_like(x, dtype=torch.bool), "rare pixels only": rare.expand_as(x), "other pixels only": (~rare).expand_as(x),
         "background of each image": x == 0, "object of each image": x > 0}
out = {}
for spec in sys.argv[1:]:                      # e.g. hybrid_lrelu_free
    accs = {k: [] for k in ["clean"] + list(masks)}
    for seed in (1, 2, 3):
        ck = os.path.join(root, "results", "models", f"{spec}_s{seed}.pt")
        if not os.path.exists(ck):
            continue
        m = load_model(ck)
        accs["clean"].append(evaluate(m, x, y)[1])
        for k, mk in masks.items():
            accs[k].append(evaluate(m, (x + noise * mk).clamp(0, 1), y)[1])
    out[spec] = {k: [round(float(np.mean(v)) * 100, 2), len(v)] for k, v in accs.items() if v}
    print(spec, out[spec], flush=True)
json.dump(out, open(os.path.join(root, "results", "noise_sources.json"), "w"), indent=1)
