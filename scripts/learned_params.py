"""What training did to the conductances. Writes results/learned_params.json.
(1) NaCaK with trainable channel conductances: g_Na, g_Ca, g_K per unit (all start at 1).
(2) Synaptic voltage mapping: logistic gain a1 - b1 of every pixel, and the size of the weights on
    rarely lit pixels with and without the mapping (seed 1).
(3) Cable conductances after training under the four non-negativity methods (seed 1)."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from dhybrid.train import load_model
from dhybrid.data import load_fmnist
from dhybrid.hybrid import nn_get

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ck = lambda grid, tag, s: os.path.join(root, "results", "models", f"{grid}_{tag}_s{s}.pt")
out = {}
g = {"dendrites": [], "somata": []}
for s in (1, 2, 3):
    if os.path.exists(ck("conductance", "nacak-all-learng_free", s)):
        m = load_model(ck("conductance", "nacak-all-learng_free", s)).layers[0]
        g["dendrites"].append(m.dend_act.g.detach().abs().numpy()); g["somata"].append(m.soma_act.g.detach().abs().numpy())
for where, arrs in g.items():
    if arrs:
        a = np.concatenate(arrs, axis=1)                       # (3, units pooled over seeds)
        out[f"g_{where}"] = {ch: dict(mean=float(a[i].mean()), sd=float(a[i].std()), p05=float(np.quantile(a[i], 0.05)),
                                      p95=float(np.quantile(a[i], 0.95))) for i, ch in enumerate(("Na", "Ca", "K"))}
active = (load_fmnist()[0] > 0).mean(0)
ks = []
for s in (1, 2, 3):
    if os.path.exists(ck("conductance", "synmap_lrelu_free", s)):
        syn = load_model(ck("conductance", "synmap_lrelu_free", s)).syn
        ks.append((syn.ap1 - syn.am1).detach().flatten().numpy())
if ks:
    k = np.stack(ks)                                           # (seeds, 784)
    out["synmap_gain"] = dict(mean_abs=float(np.abs(k).mean()), init_sd=float(np.sqrt(2 * 2 / 784)),
                              mean_abs_rare=float(np.abs(k[:, active < 0.2]).mean()), mean_abs_common=float(np.abs(k[:, active > 0.8]).mean()),
                              share_negative=float((k < 0).mean()), swing_mean=float(np.abs(1 / (1 + np.exp(-k)) - 0.5).mean()))
# weights on rarely lit pixels (training mean < 0.05), Paper B model against the synaptic mapping
rare = torch.as_tensor(load_fmnist()[0].mean(0) < 0.05)
mean_abs = lambda W: float(W[:, rare].abs().sum() / (W[:, rare] != 0).sum())
if os.path.exists(ck("hybrid", "lrelu_free", 1)) and os.path.exists(ck("conductance", "synmap_lrelu_free", 1)):
    out["mean_abs_weight_on_rare_pixels_seed1"] = dict(
        paper_b=mean_abs(load_model(ck("hybrid", "lrelu_free", 1)).synaptic_matrix().detach()),
        synaptic_mapping=mean_abs(load_model(ck("conductance", "synmap_lrelu_free", 1)).layers[0].synaptic_matrix().detach()))
# cable conductances under the four ways of keeping them non-negative
cable = {}
if os.path.exists(ck("hybrid", "lrelu_nonneg", 1)):
    cable["abs"] = float(load_model(ck("hybrid", "lrelu_nonneg", 1)).w_cable.detach().abs().mean())
for how in ("clamp", "softplus", "exp"):
    if os.path.exists(ck("nonneg", f"lrelu_nonneg-{how}", 1)):
        layer = load_model(ck("nonneg", f"lrelu_nonneg-{how}", 1)).layers[0]
        cable[how] = float(nn_get(layer.w_cable, how).detach().mean())
if cable:
    out["mean_cable_conductance_seed1"] = dict(cable, initial=0.5 * (6.0 / (1024 + 128)) ** 0.5)
json.dump(out, open(os.path.join(root, "results", "learned_params.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
