"""Build every figure in figures/ and the tables in results/summary.md from results/*.jsonl
(and, for the weight and selectivity panels, the checkpoints in results/models/).

    python scripts/make_figures.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dhybrid.analysis import summarize, hidden_activity, selectivity
from dhybrid.data import get_data, load_fmnist
from dhybrid.models import DendriticANN
from dhybrid.nacak import nacak, i_na, i_ca, i_k
from dhybrid.train import load_results, load_model

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES, FIG, MOD = (os.path.join(ROOT, d) for d in ("results", "figures", os.path.join("results", "models")))
os.makedirs(FIG, exist_ok=True)

# colours: categorical slots of a colour-blind-validated palette; the control is neutral grey
BLUE, ORANGE, AQUA, GREY, INK, MUTED = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984", "#0b0b0b", "#52514e"
plt.rcParams.update({
    "font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c3c2b7",
    "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlesize": 11,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.grid": True, "grid.color": "#ecebe6",
    "grid.linewidth": 0.8, "figure.dpi": 150, "savefig.bbox": "tight", "legend.frameon": False,
    "figure.facecolor": "white", "axes.facecolor": "white", "axes.axisbelow": True,
})


def load(name):
    p = os.path.join(RES, f"{name}.jsonl")
    return load_results(p) if os.path.exists(p) else []


def save(fig, name):
    fig.savefig(os.path.join(FIG, name))
    plt.close(fig)
    print("wrote figures/" + name)


def pm(s, key, scale=1.0, nd=2):
    return f"{s[key + '_mean'] * scale:.{nd}f} ± {s[key + '_sd'] * scale:.{nd}f}"


# ---------------------------------------------------------------------------------------------
def fig_reproduction(base):
    fams = [("dANN-LRF", BLUE, "o", "dANN, local receptive fields"),
            ("dANN-R", AQUA, "s", "dANN, random inputs"),
            ("dANN-LRFdiag", ORANGE, "^", "dANN, receptive fields on the diagonal"),
            ("vANN", GREY, "D", "vANN, fully connected")]
    fig, ax = plt.subplots(1, 3, figsize=(13.5, 3.9))
    for fam, col, mk, lab in fams:
        tags = sorted([t for t in base if t.startswith(fam + "_D")], key=lambda t: int(t.split("_D")[1]))
        if not tags:
            continue
        x = [base[t]["n_params"] for t in tags]
        for a, key, sc in ((ax[0], "test_acc", 100), (ax[1], "test_loss", 1)):
            m = np.array([base[t][key + "_mean"] for t in tags]) * sc
            sd = np.array([base[t][key + "_sd"] for t in tags]) * sc
            a.errorbar(x, m, yerr=sd, color=col, marker=mk, ms=6, lw=2, capsize=3, label=lab)
            if fam in ("dANN-LRF", "vANN"):
                for xi, mi, si, t in zip(x, m, sd, tags):
                    a.annotate("D=" + t.split("_D")[1], (xi, mi + si), textcoords="offset points", xytext=(0, 5),
                               ha="center", fontsize=8, color=MUTED)
    for a, yl, ttl in ((ax[0], "test accuracy (%)", "Same accuracy, far fewer weights"),
                       (ax[1], "test loss (cross-entropy)", "Lower test loss at every size")):
        a.set_xscale("log"); a.set_xlabel("trainable parameters"); a.set_ylabel(yl); a.set_title(ttl)
    ax[0].legend(loc="lower right", fontsize=8)
    # learning curves of the matched pair at D = 8
    ep = np.arange(1, 26)
    for tag, col, lab in (("vANN_D8", GREY, "vANN"), ("dANN-LRF_D8", BLUE, "dANN-LRF")):
        if tag not in base:
            continue
        h, hs = base[tag]["history_mean"], base[tag]["history_sd"]
        for key, ls in (("val_loss", "-"), ("train_loss", ":")):
            m, sd = np.array(h[key]), np.array(hs[key])
            ax[2].plot(ep[:len(m)], m, ls, color=col, lw=2,
                       label=f"{lab}, {'validation' if key == 'val_loss' else 'training'}")
            ax[2].fill_between(ep[:len(m)], m - sd, m + sd, color=col, alpha=0.15, lw=0)
    ax[2].set_xlabel("epoch"); ax[2].set_ylabel("loss"); ax[2].set_title("The vANN overfits; the dANN does not (D = 8)")
    ax[2].legend(fontsize=8.5)
    fig.suptitle("Experiment 1. Fashion-MNIST, S = 256 somata, mean ± s.d. over 3 seeds", x=0.01, ha="left",
                 fontsize=10, color=MUTED, y=1.03)
    save(fig, "fig1_reproduction.png")


def fig_nacak():
    v = torch.linspace(-100, 120, 441, dtype=torch.float64)
    vv = v.clone().requires_grad_(True)
    (slope,) = torch.autograd.grad(nacak(vv).sum(), vv)
    fig, ax = plt.subplots(1, 3, figsize=(13.5, 3.7))
    for f, col, lab in ((i_na, ORANGE, "I_Na"), (i_ca, BLUE, "I_Ca"), (i_k, AQUA, "I_K")):
        ax[0].plot(v, f(v), color=col, lw=2, label=lab)
    ax[0].set_title("Three ion-channel I-V curves"); ax[0].set_xlabel("membrane potential V (mV)")
    ax[0].set_ylabel("current term (a.u.)"); ax[0].legend()
    ax[1].plot(v, nacak(v), color=INK, lw=2.2, label="NaCaK(V)")
    ax[1].plot(v, 0.5 * v, "--", color=GREY, lw=1.2, label="V / 2 (no channels)")
    ax[1].axvspan(-70, 50, color="#ecebe6", alpha=0.6, lw=0)
    ax[1].text(-10, -46, "range kept by\nJones & Kording", ha="center", fontsize=8, color=MUTED)
    ax[1].set_title("NaCaK = ½ (V + I_Na + I_Ca + I_K)"); ax[1].set_xlabel("V (mV)"); ax[1].set_ylabel("output (mV)")
    ax[1].legend(loc="upper left")
    ax[2].plot(v, slope, color=INK, lw=2.2, label="NaCaK")
    ax[2].plot(v, np.where(v.numpy() > 0, 1.0, 0.1), color=ORANGE, lw=1.6, label="LeakyReLU(0.1)")
    ax[2].set_ylim(0, 1.08); ax[2].set_xlabel("V (mV)"); ax[2].set_ylabel("slope  d output / d V")
    ax[2].set_title(f"A gentle nonlinearity: slope {slope.min():.2f} to {slope.max():.2f}")
    ax[2].legend(loc="lower right", bbox_to_anchor=(1.0, 0.12))
    save(fig, "fig2_nacak.png")
    return float(slope.min()), float(slope.max())


def fig_hybrid(hyb):
    acts = [("linear", "linear\n(no dendritic\nnonlinearity)"), ("nacak10", "NaCaK\n(10 mV per unit)"),
            ("lrelu", "LeakyReLU 0.1\n(Paper B)"), ("relu", "ReLU")]
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.0))
    for a, key, sc, yl in ((ax[0], "test_acc", 100, "test accuracy (%)"), (ax[1], "test_loss", 1, "test loss")):
        for i, (act, _) in enumerate(acts):
            for cable, col, dx in (("free", BLUE, -0.16), ("nonneg", ORANGE, 0.16)):
                tag = f"{act}_{cable}"
                if tag not in hyb:
                    continue
                vals = np.array(hyb[tag][key]) * sc
                a.scatter(np.full(len(vals), i + dx), vals, s=22, color=col, alpha=0.55, zorder=3, lw=0)
                a.hlines(vals.mean(), i + dx - 0.12, i + dx + 0.12, color=col, lw=3, zorder=4)
                a.annotate(f"{vals.mean():.2f}" if sc == 100 else f"{vals.mean():.3f}", (i + dx, vals.max()),
                           textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8, color=INK)
        a.set_xticks(range(len(acts))); a.set_xticklabels([l for _, l in acts], fontsize=8.5)
        a.set_ylabel(yl); a.grid(axis="x", visible=False)
        lo, hi = a.get_ylim(); a.set_ylim(lo, hi + 0.12 * (hi - lo))
    ax[0].set_title("Dendritic nonlinearity and cable sign: accuracy")
    ax[1].set_title("... and test loss")
    for col, lab in ((BLUE, "cable weights free (Paper B)"), (ORANGE, "cable weights ≥ 0 (Paper A's constraint)")):
        ax[0].plot([], [], color=col, lw=3, label=lab)
    ax[0].legend(loc="upper left", fontsize=8.5)
    fig.suptitle("Experiment 2. dANN-LRF, S = 128, D = 8 (19,850 weights), Fashion-MNIST; dots = seeds, bar = mean",
                 x=0.01, ha="left", fontsize=10, color=MUTED, y=1.03)
    save(fig, "fig3_hybrid.png")


def fig_operating_range(hyb):
    vs = [v for v in (1, 3, 10, 30, 100) if f"nacak{v}_free" in hyb]
    if not vs:
        return
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 3.8))
    for a, key, sc, yl in ((ax[0], "test_acc", 100, "test accuracy (%)"), (ax[1], "test_loss", 1, "test loss")):
        m = np.array([hyb[f"nacak{v}_free"][key + "_mean"] for v in vs]) * sc
        sd = np.array([hyb[f"nacak{v}_free"][key + "_sd"] for v in vs]) * sc
        a.errorbar(vs, m, yerr=sd, color=INK, marker="o", lw=2, capsize=3, label="NaCaK dendrites")
        for tag, col, lab in (("lrelu_free", ORANGE, "LeakyReLU dendrites"), ("linear_free", GREY, "linear dendrites")):
            if tag in hyb:
                mu, s = hyb[tag][key + "_mean"] * sc, hyb[tag][key + "_sd"] * sc
                a.axhspan(mu - s, mu + s, color=col, alpha=0.18, lw=0)
                a.axhline(mu, color=col, lw=1.6, ls="--", label=lab)
        a.set_xscale("log"); a.set_xlabel("voltage scale: mV of dendritic potential per unit of synaptic drive")
        a.set_ylabel(yl)
    ax[0].set_title("NaCaK operating range: accuracy"); ax[1].set_title("... and test loss")
    ax[0].legend(fontsize=8.5)
    save(fig, "fig4_operating_range.png")


def fig_weights_selectivity():
    paths = {k: os.path.join(MOD, f"{g}_{t}_s1.pt") for k, (g, t) in dict(
        free=("hybrid", "lrelu_free"), nonneg=("hybrid", "lrelu_nonneg"),
        dann=("baseline", "dANN-LRF_D8"), vann=("baseline", "vANN_D8")).items()}
    if not all(os.path.exists(p) for p in paths.values()):
        print("skipping fig5 (checkpoints missing)")
        return None
    fig, ax = plt.subplots(1, 3, figsize=(13.5, 3.7))
    bins = np.linspace(-1.5, 1.5, 61)
    for key, col, lab in (("free", BLUE, "free"), ("nonneg", ORANGE, "forced ≥ 0")):
        w = load_model(paths[key]).w_cable.detach().abs().numpy() if key == "nonneg" else \
            load_model(paths[key]).w_cable.detach().numpy()
        ax[0].hist(w.flatten(), bins=bins, color=col, alpha=0.65, label=f"{lab} ({(w < 0).mean() * 100:.0f}% negative)")
    ax[0].set_title("Trained cable weights (dendrite → soma)"); ax[0].set_xlabel("weight"); ax[0].set_ylabel("count")
    ax[0].legend(fontsize=8.5)
    d = get_data(1)
    x, y = torch.as_tensor(d["x_test"]), d["y_test"]
    out = {}
    for j, (layer, ttl) in enumerate((("dend", "First hidden layer (dendrites)"), ("soma", "Second hidden layer (somata)"))):
        for key, col, lab, dx in (("dann", BLUE, "dANN-LRF", -0.2), ("vann", GREY, "vANN", 0.2)):
            dend, soma = hidden_activity(load_model(paths[key]), x)
            sel = selectivity(dend if layer == "dend" else soma, y)
            sel = sel[sel > 0]                                      # drop units that pass the criterion for no class
            frac = np.bincount(sel, minlength=11)[1:] / len(sel)
            ax[j + 1].bar(np.arange(1, 11) + dx, frac, width=0.38, color=col, label=lab)
            out[(key, layer)] = (float(np.mean(sel >= 5)), float(np.mean(sel <= 2)), float(np.mean(sel == 10)), float(np.mean(sel == 1)))
        ax[j + 1].set_xticks(range(1, 11)); ax[j + 1].set_xlabel("number of classes a unit responds to")
        ax[j + 1].set_ylabel("fraction of units"); ax[j + 1].set_title(ttl); ax[j + 1].grid(axis="x", visible=False)
        ax[j + 1].legend(fontsize=8.5)
    save(fig, "fig5_weights_selectivity.png")
    return out


def fig_wiring():
    x_tr, y_tr, _, _ = load_fmnist()
    img = x_tr[np.where(y_tr == 9)[0][3]].reshape(28, 28)
    fig, ax = plt.subplots(1, 4, figsize=(14, 3.9), gridspec_kw=dict(wspace=0.35))
    kinds = (("lrf", "Local receptive fields\n(current code)"),
             ("lrf_diag", "Centres on the diagonal\n(public code, late 2024 to Apr 2026)"),
             ("random", "Random inputs\n(dANN-R)"))
    for a, (kind, ttl) in zip(ax, kinds):
        m = DendriticANN(S=256, D=8, sampling=kind, seed=1)
        cover = m.mask.float().sum(0).view(28, 28).numpy()
        im = a.imshow(cover, cmap="Blues", vmin=0)
        a.set_title(f"{ttl}\n{int((cover > 0).sum())} of 784 pixels are read", fontsize=9, fontweight="normal", loc="left")
        a.set_xticks([]); a.set_yticks([]); a.grid(False)
        plt.colorbar(im, ax=a, fraction=0.046, pad=0.04)
    m = DendriticANN(S=256, D=8, sampling="lrf", seed=1)
    ax[3].imshow(img, cmap="gray"); ax[3].set_xticks([]); ax[3].set_yticks([]); ax[3].grid(False)
    for d_i, col in zip(range(8), (BLUE, ORANGE, AQUA, "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")):
        r, c = np.unravel_index(m.mask[d_i].nonzero().squeeze(1).numpy(), (28, 28))
        ax[3].scatter(c, r, s=16, color=col, marker="s", lw=0)
    ax[3].set_title("The 8 dendrites of one soma\n(16 pixels each,\none colour per dendrite)", fontsize=9, fontweight="normal", loc="left")
    fig.suptitle("Which pixels do the dendrites read?  Colour = number of dendrites reading each pixel (S = 256, D = 8, seed 1)",
                 x=0.01, ha="left", fontsize=10, color=MUTED, y=1.04)
    save(fig, "fig6_wiring.png")


def fig_ktree():
    protos = [(p, load(f"ktree_{p}")) for p in ("short", "original")]
    protos = [(p, r) for p, r in protos if r]
    if not protos:
        return None
    titles = dict(short="300 epochs (short budget)", original="original stopping rule (up to 2,000 epochs)")
    fig, axes = plt.subplots(1, len(protos), figsize=(5.6 * len(protos), 3.8), squeeze=False)
    out = {}
    for ax, (proto, rows) in zip(axes[0], protos):
        ks = sorted({r["k"] for r in rows})
        for act, col, lab, dx in (("lrelu", ORANGE, "LeakyReLU (0.01)", -0.08), ("nacak", INK, "NaCaK", 0.08)):
            xs, means = [], []
            for i, k in enumerate(ks):
                v = np.array([r["test_acc"] for r in rows if r["k"] == k and r["act"] == act]) * 100
                if len(v) == 0:
                    continue
                ax.scatter(np.full(len(v), i + dx), v, s=22, color=col, alpha=0.5, lw=0, zorder=3)
                xs.append(i + dx); means.append(v.mean())
                out[(proto, act, k)] = (float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0, len(v), int((v < 55).sum()))
            ax.plot(xs, means, "-o", color=col, lw=2, ms=6, label=lab, zorder=4)
        ax.axhline(50, color=GREY, lw=1, ls=":")
        ax.set_xticks(range(len(ks))); ax.set_xticklabels([str(k) for k in ks]); ax.set_xlabel("k (number of subtrees)")
        ax.set_xlim(-0.6, len(ks) - 0.4); ax.set_ylim(45, 90)
        ax.set_ylabel("test accuracy (%)"); ax.set_title(titles[proto]); ax.legend(loc="lower right", fontsize=8.5)
        ax.grid(axis="x", visible=False)
    fig.suptitle("Paper A check. k-tree neuron on Fashion-MNIST T-shirt vs Shirt; dots = trials (1,000 training images each)",
                 x=0.01, ha="left", fontsize=10, color=MUTED, y=1.03)
    save(fig, "fig7_ktree.png")
    return out


def diagnostics():
    """Cable-weight signs and dendritic voltage ranges of the seed-1 hybrid models."""
    L = ["## Diagnostics of the Experiment 2 models (seed 1)", ""]
    x = torch.as_tensor(get_data(1)["x_test"])
    for tag in ("lrelu_free", "lrelu_nonneg"):
        p = os.path.join(MOD, f"hybrid_{tag}_s1.pt")
        if os.path.exists(p):
            w = load_model(p).w_cable.detach()
            L.append(f"* `{tag}`: {(w < 0).float().mean().item() * 100:.0f}% of trained cable weights are negative.")
    for v in (1, 10, 30, 100):
        p = os.path.join(MOD, f"hybrid_nacak{v}_free_s1.pt")
        if os.path.exists(p):
            with torch.no_grad():
                u = load_model(p)(x, return_all=True)[1]["dend_pre"].flatten()[::37] * v
            lo, hi = torch.quantile(u, torch.tensor([0.01, 0.99])).tolist()
            inside = ((u > -70) & (u < 50)).float().mean().item()
            L.append(f"* `nacak{v}_free`: 98% of dendritic voltages lie between {lo:.0f} and {hi:.0f} mV; "
                     f"{inside * 100:.0f}% lie inside [-70, 50] mV.")
    p = os.path.join(MOD, "hybrid_nacak10-learng_free_s1.pt")
    if os.path.exists(p):
        g = load_model(p).dend_act.conductances().detach().mean(1).tolist()
        L.append(f"* `nacak10-learng_free`: mean learned conductances g_Na = {g[0]:.2f}, g_Ca = {g[1]:.2f}, g_K = {g[2]:.2f} (all start at 1).")
    return L


def write_summary(base, hyb, slope_rng, sel, kt=None):
    L = ["# Results summary", "", "Fashion-MNIST, 25 epochs, Adam (lr 1e-3), batch 128, mean ± s.d. over seeds (n in last column).",
         "Test metrics are taken after the last epoch, as in the original code (no early stopping).", ""]
    if base:
        L += ["## Experiment 1: reproduction (S = 256)", "", "| model | D | parameters | test accuracy (%) | test loss | n |", "|---|---|---|---|---|---|"]
        for t in sorted(base, key=lambda t: (t.split("_D")[0], int(t.split("_D")[1]))):
            s = base[t]
            L.append(f"| {t.split('_D')[0]} | {t.split('_D')[1]} | {s['n_params']:,} | {pm(s, 'test_acc', 100)} | {pm(s, 'test_loss', 1, 3)} | {s['n']} |")
        L.append("")
    if "vANN_D8" in base and "dANN-LRF_D8" in base:
        for t in ("vANN_D8", "dANN-LRF_D8"):
            h = base[t]["history_mean"]; v = np.array(h["val_loss"])
            L.append(f"* {t}: mean validation loss is lowest at epoch {v.argmin() + 1} ({v.min():.3f}) and ends at {v[-1]:.3f}; "
                     f"mean training loss ends at {h['train_loss'][-1]:.3f}.")
        L.append("")
    if hyb:
        L += ["## Experiment 2: biological constraints in the dANN-LRF (S = 128, D = 8)", "",
              "| dendritic nonlinearity | cable weights | parameters | test accuracy (%) | test loss | n |", "|---|---|---|---|---|---|"]
        order = ["linear_free", "linear_nonneg", "nacak10_free", "nacak10_nonneg", "lrelu_free", "lrelu_nonneg", "relu_free",
                 "nacak1_free", "nacak3_free", "nacak30_free", "nacak100_free", "nacak10-learng_free"]
        for t in [t for t in order if t in hyb]:
            s = hyb[t]; a, c = t.rsplit("_", 1)
            L.append(f"| {a} | {c} | {s['n_params']:,} | {pm(s, 'test_acc', 100)} | {pm(s, 'test_loss', 1, 3)} | {s['n']} |")
        L.append("")
    L += [f"NaCaK slope range over -100..120 mV: {slope_rng[0]:.3f} to {slope_rng[1]:.3f}.", ""]
    if sel:
        L += ["## Selectivity (S = 256, D = 8, seed 1; units active for no class excluded)", "",
              "A unit 'responds' to a class if it is active (> 0) on more than 40% of that class's test images.", "",
              "| model | layer | respond to >= 5 classes | respond to <= 2 classes | respond to all 10 | respond to exactly 1 |",
              "|---|---|---|---|---|---|"]
        for (k, layer), (hi, lo, all10, one) in sel.items():
            L.append(f"| {'dANN-LRF' if k == 'dann' else 'vANN'} | {layer} | {hi * 100:.0f}% | {lo * 100:.0f}% | {all10 * 100:.0f}% | {one * 100:.0f}% |")
        L += [""] + diagnostics()
    if kt:
        L += ["", "## Paper A check: k-tree on Fashion-MNIST class 0 vs 6 (1,000 training images per trial)", "",
              "| protocol | nonlinearity | k | test accuracy (%) | trials | trials below 55% |", "|---|---|---|---|---|---|"]
        for (proto, act, k), (m, sd, n, fail) in sorted(kt.items(), key=lambda kv: (kv[0][0], kv[0][2], kv[0][1])):
            L.append(f"| {proto} | {act} | {k} | {m:.2f} ± {sd:.2f} | {n} | {fail} |")
    open(os.path.join(RES, "summary.md"), "w").write("\n".join(L) + "\n")
    print("wrote results/summary.md")


if __name__ == "__main__":
    base = summarize(load("baseline") + load("baseline_extra")) if load("baseline") else {}
    hyb = summarize(load("hybrid")) if load("hybrid") else {}
    slope_rng = fig_nacak()
    fig_wiring()
    if base:
        fig_reproduction(base)
    sel = None
    if hyb:
        fig_hybrid(hyb)
        fig_operating_range(hyb)
        sel = fig_weights_selectivity()
    kt = fig_ktree()
    write_summary(base, hyb, slope_rng, sel, kt)
