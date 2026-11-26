"""Noise and shift robustness of models that were trained before `train.robustness` existed.
Loads every checkpoint results/models/<grid>_<tag>_s<seed>.pt of the given grids and writes
results/robust_<grid>.jsonl (same keys as the `robust` field of newer result lines)."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from dhybrid.data import load_fmnist
from dhybrid.train import load_model, load_results, robustness

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_, _, x, y = load_fmnist()
x, y = torch.as_tensor(x), torch.as_tensor(y)
torch.set_num_threads(int(os.environ.get("THREADS", "1")))
for grid in sys.argv[1:]:
    out = os.path.join(root, "results", f"robust_{grid}.jsonl")
    done = {(json.loads(l)["tag"], json.loads(l)["seed"]) for l in open(out)} if os.path.exists(out) else set()
    for r in load_results(os.path.join(root, "results", f"{grid}.jsonl")):
        ck = os.path.join(root, "results", "models", f"{grid}_{r['tag']}_s{r['seed']}.pt")
        if (r["tag"], r["seed"]) in done or not os.path.exists(ck):
            continue
        rb = robustness(load_model(ck), x, y)
        with open(out, "a") as f:
            f.write(json.dumps(dict(tag=r["tag"], seed=r["seed"], test_acc=r["test_acc"], robust=rb)) + "\n")
        print(grid, r["tag"], r["seed"], round(r["test_acc"], 4), {k: round(v, 3) for k, v in rb.items()}, flush=True)
