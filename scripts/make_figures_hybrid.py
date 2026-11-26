"""Figures for Experiments 3 to 6 (figures/fig0_model.png and fig8 ... fig13). Run after
scripts/analyze_hybrid.py and scripts/rare_synapses.py (`bash scripts/reproduce.sh` does all of it)."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import analyze_hybrid as A
from dhybrid.nacak import nacak

ROOT = A.ROOT
FIG = os.path.join(ROOT, "figures")
BLUE, ORANGE, AQUA, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
                     "axes.grid": True, "grid.color": "#e6e4df", "figure.dpi": 150, "savefig.bbox": "tight"})
runs = A.collect()
st = lambda t: A.stats(runs, t)
accs = lambda t: [runs[t][s]["test_acc"] * 100 for s in sorted(runs[t])]


def dots(ax, rows, x0=None):
    """Horizontal dot plot: one row per (tag, label, colour)."""
    for i, (t, lab, c) in enumerate(rows):
        a = accs(t)
        ax.plot(a, [i] * len(a), "o", color=c, alpha=0.5, ms=5)
        ax.plot([np.mean(a)] * 2, [i - 0.3, i + 0.3], color=c, lw=3)
        ax.text(1.01, i, f"{np.mean(a):.2f}", transform=ax.get_yaxis_transform(), va="center")
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[1] for r in rows]); ax.invert_yaxis(); ax.grid(axis="y", visible=False)


# ---- fig0: the model and its switches -------------------------------------------------------
from matplotlib.patches import FancyBboxPatch
fig, ax = plt.subplots(figsize=(11.5, 4.3)); ax.axis("off"); ax.set_xlim(0, 11.5); ax.set_ylim(0, 4.3)
for x, w, name, n in ((0.2, 1.5, "Image", "784 pixels"), (3.7, 1.5, "Dendrites", "S x D = 1,024"), (7.2, 1.5, "Somata", "S = 128"), (10.1, 1.2, "Classes", "10")):
    ax.add_patch(FancyBboxPatch((x, 3.3), w, 0.8, boxstyle="round,pad=0.02,rounding_size=0.08", fc="#f0efec", ec=GREY, lw=1.2))
    ax.text(x + w / 2, 3.82, name, ha="center", va="center", weight="bold"); ax.text(x + w / 2, 3.5, n, ha="center", va="center", color="#555", fontsize=9)
for x0, x1, lab in ((1.72, 3.68, "synapses, 16 per dendrite"), (5.22, 7.18, "cable, D = 8 per soma"), (8.72, 10.08, "read-out")):
    ax.annotate("", xy=(x1, 3.7), xytext=(x0, 3.7), arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1.2))
    ax.text((x0 + x1) / 2, 3.86, lab, ha="center", fontsize=8.5, color="#555")
cols = [(0.95, "front=", ["'raw'", "'onoff'", "'synmap'"]), (2.7, "synapse=", ["'linear'", "'cond'", "syn_sign='nonneg'"]),
        (4.45, "dend_act=", ["'lrelu'", "'nacak'", "'linear'"]), (6.2, "cable=", ["'free'", "'nonneg'", "'cond'"]),
        (7.95, "soma_act=", ["'lrelu'", "'nacak'", "'linear'"])]
for x, arg, opts in cols:
    ax.plot([x, x], [3.28 if arg in ("front=", "dend_act=", "soma_act=") else 3.62, 2.72], color=BLUE, ls=":", lw=1.2)
    ax.text(x, 2.5, arg, ha="center", family="monospace", fontsize=9.5, weight="bold")
    for i, o in enumerate(opts):
        ax.text(x, 2.1 - 0.42 * i, o, ha="center", family="monospace", fontsize=9, color=("k" if i == 0 else BLUE))
ax.plot([0.1, 9.0], [1.9, 1.9], color="#e6e4df", lw=1)
ax.text(9.25, 2.1, "Paper B", fontsize=9.5, weight="bold", va="center"); ax.text(9.25, 1.47, "other options", fontsize=9.5, color=BLUE, weight="bold", va="center")
ax.text(0.2, 0.55, "also:  wiring='lrf' | 'usage' | 'variance' | 'oriented' | 'foveated' | 'mixed' | 'random'      depth=1, 2, 3      learn_g      feedback      norm='div'",
        family="monospace", fontsize=8.5, color="#333")
ax.text(0.2, 0.15, "Arguments of dhybrid.hybrid.HybridDANN. Top row of options = the dendritic ANN of Chavlis & Poirazi (2025).", fontsize=8.5, color="#555")
fig.savefig(os.path.join(FIG, "fig0_model.png")); plt.close(fig)

# ---- fig8: the units ------------------------------------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(12, 3.4))
v = torch.linspace(-70, 120, 400, dtype=torch.float64)
ax[0].plot(v, nacak(v) - nacak(torch.zeros((), dtype=torch.float64)), color=BLUE, lw=2, label="NaCaK")
ax[0].plot(v, torch.where(v > 0, v, 0.1 * v), color=GREY, lw=2, label="LeakyReLU 0.1")
ax[0].set(xlabel="input voltage (mV above rest)", ylabel="output (mV)", title="NaCaK is close to a straight line"); ax[0].legend(frameon=False)
x = np.linspace(0, 1, 200)
for k, c0, col in ((8, -4, BLUE), (3, -1.5, AQUA), (-6, 2, ORANGE)):
    ax[1].plot(x, -70 + 120 / (1 + np.exp(-(k * x + c0))), color=col, lw=2, label=f"gain {k}, offset {c0}")
ax[1].set(xlabel="input x (pixel intensity)", ylabel="synaptic voltage (mV)", title="Synaptic mapping = a logistic per pixel"); ax[1].legend(frameon=False, fontsize=8)
ge = np.linspace(0, 5, 200)
for gi, a_ in ((0, 1.0), (1, 0.6), (3, 0.35)):
    ax[2].plot(ge, (115 * ge - 5 * gi) / (ge + gi + 1), color=BLUE, alpha=a_, lw=2, label=f"inhibition = {gi} leak")
ax[2].axhline(115, color=GREY, ls="--", lw=1); ax[2].plot([0, 1], [0, 115], color=GREY, ls=":", lw=1.5)
ax[2].set(xlabel="excitatory conductance (leak units)", ylabel="dendritic voltage (mV)", title="Conductance dendrite: saturation and shunting"); ax[2].legend(frameon=False, fontsize=8)
fig.savefig(os.path.join(FIG, "fig8_units.png")); plt.close(fig)

# ---- fig9: activation ladder ----------------------------------------------------------------
rows = [(t, A.LABELS[t][0], BLUE if t == "nacak-all_nonneg" else GREY) for t, (_, g) in A.LABELS.items() if g == "act" and t in runs]
rows.sort(key=lambda r: -np.mean(accs(r[0])))
fig, ax = plt.subplots(figsize=(9, 0.38 * len(rows) + 1.2))
dots(ax, rows)
for t in ("lrelu_free", "linear-all"):
    if t in runs:
        ax.axvline(np.mean(accs(t)), color=GREY, ls="--", lw=1)
ax.set(xlabel="test accuracy (%)", title="Experiment 3: units of the network (S=128, D=8, 3 seeds)")
fig.savefig(os.path.join(FIG, "fig9_units_accuracy.png")); plt.close(fig)

# ---- fig10: depth against width -------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6.4, 4))
series = [("1 layer, wider (S=256, D=1..8)", [f"dANN-LRF_D{D}" for D in (1, 2, 4, 8)], GREY, "--"),
          ("LeakyReLU, 1 to 3 layers (S=128)", ["lrelu_free", "lrelu_L2", "lrelu_L3"], BLUE, "-"),
          ("NaCaK, 1 to 3 layers (S=128)", ["nacak-all_free", "nacak-all_L2", "nacak-all_L3"], ORANGE, "-")]
if "wire-usage_S256_D1" in runs:
    series.insert(1, ("1 layer, use-dependent wiring (S=256)", [f"wire-usage_S256_D{D}" for D in (1, 2, 4, 8)], AQUA, "--"))
for lab, tags, c, ls in series:
    s_ = [st(t) for t in tags if t in runs]
    ax.errorbar([s["params"] for s in s_], [s["acc"] for s in s_], yerr=[s["sd"] for s in s_], color=c, ls=ls, marker="o", capsize=2, label=lab)
ax.set(xscale="log", xlabel="trainable weights", ylabel="test accuracy (%)", title="Experiment 4: depth against width"); ax.legend(frameon=False, fontsize=8)
fig.savefig(os.path.join(FIG, "fig10_depth.png")); plt.close(fig)

# ---- fig11: designs, change against the baseline --------------------------------------------
tags = [t for t in ("wire-usage", "wire-variance", "wire-oriented", "wire-foveated", "wire-mixed", "feedback", "front-onoff",
                    "dale-onoff", "dale-onoff-inh", "dale-raw") if t in runs]
fig, ax = plt.subplots(1, 2, figsize=(11, 0.4 * len(tags) + 1.2), sharey=True)
for i, t in enumerate(tags):
    common = [s for s in sorted(runs[t]) if s in runs["lrelu_free"]]
    c = BLUE if t == "wire-usage" else GREY
    for a_, f in ((ax[0], lambda r: r["test_acc"] * 100), (ax[1], lambda r: r["robust"]["noise_0.5"] * 100)):
        d = [f(runs[t][s]) - f(runs["lrelu_free"][s]) for s in common]
        a_.plot(d, [i] * len(d), "o", color=c, alpha=0.5, ms=5); a_.plot([np.mean(d)] * 2, [i - 0.3, i + 0.3], color=c, lw=3)
        a_.text(1.01, i, f"{np.mean(d):+.1f}", transform=a_.get_yaxis_transform(), va="center", fontsize=9)
for a_, ttl in zip(ax, ("clean test images", "test images with noise, s.d. 0.5")):
    a_.axvline(0, color="k", lw=0.8); a_.set(xlabel="change against Paper B's model (points)", title=ttl); a_.grid(axis="y", visible=False)
ax[0].set_yticks(range(len(tags))); short = {"wire-usage": "Use-dependent wiring", "wire-oriented": "Oriented (strip) fields", "wire-variance": "Fields placed by pixel variance"}
ax[0].set_yticklabels([short.get(t, A.LABELS[t][0]) for t in tags]); ax[0].invert_yaxis()
fig.subplots_adjust(wspace=0.16)
fig.savefig(os.path.join(FIG, "fig11_designs.png")); plt.close(fig)

# ---- fig12: noise curves --------------------------------------------------------------------
sig = [0, 0.25, 0.5, 0.75, 1.0]
fig, ax = plt.subplots(figsize=(6.4, 4))
for t, lab, c, ls in (("wire-usage+synmap", "use-dependent wiring + synaptic mapping", BLUE, "-"), ("synmap_lrelu_free", "synaptic mapping", BLUE, "--"),
                      ("wire-usage", "use-dependent wiring", AQUA, "-"), ("lrelu_free", "Paper B baseline", "k", "-"),
                      ("vANN_D8", "fully connected ANN (2.1M weights)", GREY, ":"), ("cond-dend_lrelu_free", "conductance dendrite", ORANGE, "-")):
    if t in runs and all(runs[t][s].get("robust") for s in runs[t]):
        s_ = st(t)
        ax.plot(sig, [s_["acc"]] + [s_[k] for k in A.NOISE], color=c, ls=ls, marker="o", ms=4, label=lab)
rs = json.load(open(os.path.join(ROOT, "results", "rare_synapses.json")))["acc"]
ax.plot(sig, [rs["pruned_clean"]] + [rs["pruned_" + k] for k in A.NOISE], color="k", ls="--", marker="o", ms=4, label="baseline, rare-pixel synapses removed")
ax.axhline(10, color=GREY, lw=0.8, ls="--")
ax.set(xlabel="s.d. of Gaussian pixel noise at test time", ylabel="test accuracy (%)", title="Experiment 6: noise robustness"); ax.legend(frameon=False, fontsize=8)
fig.savefig(os.path.join(FIG, "fig12_noise.png")); plt.close(fig)

# ---- fig13: weights by pixel use ------------------------------------------------------------
rs = json.load(open(os.path.join(ROOT, "results", "rare_synapses.json")))
fig, ax = plt.subplots(figsize=(6, 3))
names = ["<5%", "5-20%", "20-50%", "50-80%", ">80%"]
ax.bar(names, [b["mean_abs_w"] for b in rs["bins"]], color=[BLUE] + [GREY] * 4)
ax.set(xlabel="pixel is lit in ... of training images", ylabel="mean |synaptic weight|", title="Rarely used pixels get the largest weights"); ax.grid(axis="x", visible=False)
fig.savefig(os.path.join(FIG, "fig13_weights_by_use.png")); plt.close(fig)
print("figures written")
