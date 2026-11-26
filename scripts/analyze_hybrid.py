"""Tables for Experiments 3 to 6. Reads every results/*.jsonl, writes results/summary_hybrid.md and
results/summary_hybrid.json (the same numbers, machine-readable).

    python scripts/analyze_hybrid.py
"""
import json, os, sys, collections
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, "results")
NOISE = ["noise_0.25", "noise_0.5", "noise_0.75", "noise_1.0"]

# tag -> (label, group); the order here is the order of the tables
LABELS = collections.OrderedDict([
    ("lrelu_free", ("Paper B baseline: LeakyReLU, free cable", "act")),
    ("relu_free", ("ReLU dendrites", "act")),
    ("linear_free", ("Linear dendrites (control)", "act")),
    ("linear-all", ("Linear everywhere (control)", "act")),
    ("nacak10_free", ("NaCaK dendrites", "act")),
    ("nacak-all_free", ("NaCaK dendrites and somata", "act")),
    ("nacak-all_nonneg", ("NaCaK + non-negative cable (the brief's hybrid)", "act")),
    ("nacak-all-learng_free", ("NaCaK with trainable channel conductances", "act")),
    ("synmap_lrelu_free", ("Synaptic voltage mapping + LeakyReLU", "act")),
    ("synmap_nacak-all_nonneg", ("Paper A's full neuron: mapping + NaCaK + non-negative cable", "act")),
    ("cond-dend_lrelu_free", ("Conductance dendrite", "act")),
    ("all-conductance", ("All-conductance: conductance dendrite, NaCaK, conductance cable", "act")),
    ("lrelu_nonneg", ("Non-negative cable, |w| after each step (Paper A)", "nonneg")),
    ("lrelu_nonneg-clamp", ("Non-negative cable, clip at 0", "nonneg")),
    ("lrelu_nonneg-softplus", ("Non-negative cable, softplus", "nonneg")),
    ("lrelu_nonneg-exp", ("Non-negative cable, exponential", "nonneg")),
    ("lrelu_L2", ("LeakyReLU, 2 layers", "depth")), ("lrelu_L3", ("LeakyReLU, 3 layers", "depth")),
    ("nacak-all_L2", ("NaCaK, 2 layers", "depth")), ("nacak-all_L3", ("NaCaK, 3 layers", "depth")),
    ("wire-usage", ("Use-dependent wiring (no synapses on rarely lit pixels)", "wiring")),
    ("wire-variance", ("Receptive fields placed by pixel variance", "wiring")),
    ("wire-foveated", ("Foveated map", "wiring")),
    ("wire-oriented", ("Oriented (strip) receptive fields", "wiring")),
    ("wire-mixed", ("Half local, half wide dendrites", "wiring")),
    ("front-onoff", ("ON and OFF channels in front", "wiring")),
    ("feedback", ("Two-zone units with feedback", "wiring")),
    ("dale-raw", ("All weights non-negative, raw pixels", "dale")),
    ("dale-onoff", ("All weights non-negative, ON and OFF input", "dale")),
    ("dale-onoff-inh", ("... plus one divisive inhibitory unit", "dale")),
    ("wire-usage+synmap", ("Use-dependent wiring + synaptic mapping", "combo")),
    ("wire-usage+nacak-all_nonneg", ("Use-dependent wiring + the brief's hybrid", "combo")),
    ("lrelu_small-init", ("Paper B model, initial synaptic weights 10x smaller (control)", "combo")),
    ("wire-usage_S256_D1", ("Use-dependent wiring, S=256, D=1", "sizes")), ("wire-usage_S256_D2", ("Use-dependent wiring, S=256, D=2", "sizes")),
    ("wire-usage_S256_D4", ("Use-dependent wiring, S=256, D=4", "sizes")), ("wire-usage_S256_D8", ("Use-dependent wiring, S=256, D=8", "sizes")),
    ("noisy0.5_lrelu_free", ("Paper B model, noise 0.5 in training and test", "noisytrain")),
    ("noisy0.5_wire-usage", ("Use-dependent wiring, noise 0.5 in training and test", "noisytrain")),
    ("noisy0.5_synmap_lrelu_free", ("Synaptic mapping, noise 0.5 in training and test", "noisytrain")),
    ("noisy0.5_vANN", ("Fully connected ANN (784-1024-128-10), noise 0.5 in training and test", "noisytrain")),
])
GROUPS = [("act", "Experiment 3: activation functions and conductance units (S = 128, D = 8)"),
          ("nonneg", "Experiment 3b: four ways of keeping a conductance non-negative (cable weights)"),
          ("depth", "Experiment 4: depth"), ("wiring", "Experiment 5: wiring rules, front end, feedback"),
          ("dale", "Experiment 5b: sign constraints (Dale's law)"), ("combo", "Experiments 5 and 6: combinations and controls"),
          ("sizes", "Experiment 6: use-dependent wiring at other sizes (compare with dANN-LRF_D* below)"),
          ("noisytrain", "Experiment 6b: Paper B's noise protocol (noise in training and test images; 'vs baseline' is against the clean-trained model)")]


def load(name):
    p = os.path.join(R, f"{name}.jsonl")
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


def collect():
    """tag -> {seed: record}; robustness of older runs is merged in from robust_<grid>.jsonl."""
    rob = {(r["tag"], r["seed"]): r["robust"] for g in ("hybrid", "baseline", "baseline_extra") for r in load(f"robust_{g}")}
    runs = collections.defaultdict(dict)
    for g in ("baseline", "baseline_extra", "hybrid", "conductance", "nonneg", "depth", "wiring", "dale", "feedback",
              "extra", "combo", "dsweep", "noisytrain", "depthfix"):
        for r in load(g):
            if not r.get("robust"):
                r["robust"] = rob.get((r["tag"], r["seed"]))
            r["grid"] = g
            runs[r["tag"]][r["seed"]] = r
    return runs


def stats(runs, tag, base="lrelu_free"):
    rs = runs[tag]
    seeds = sorted(rs)
    acc = np.array([rs[s]["test_acc"] for s in seeds]) * 100
    out = dict(tag=tag, n=len(seeds), params=rs[seeds[0]]["n_params"], acc=acc.mean(), sd=acc.std(ddof=1) if len(acc) > 1 else 0.0,
               loss=float(np.mean([rs[s]["test_loss"] for s in seeds])), seeds=acc.round(2).tolist(),
               seconds=float(np.mean([rs[s]["seconds"] for s in seeds])))
    if all(rs[s].get("robust") for s in seeds):
        for k in NOISE + ["shift_1", "shift_2"]:
            v = np.array([rs[s]["robust"][k] for s in seeds]) * 100
            out[k], out[k + "_sd"] = v.mean(), (v.std(ddof=1) if len(v) > 1 else 0.0)
        out["noise_mean"] = float(np.mean([out[k] for k in NOISE]))
    if base in runs and base != tag:
        common = [s for s in seeds if s in runs[base]]
        if common:
            d = np.array([rs[s]["test_acc"] - runs[base][s]["test_acc"] for s in common]) * 100
            out["d_acc"], out["d_sd"] = d.mean(), (d.std(ddof=1) if len(d) > 1 else 0.0)
    return out


GLANCE = [("Units", ["lrelu_free", "relu_free", "cond-dend_lrelu_free", "linear_free", "nacak10_free", "all-conductance", "synmap_lrelu_free",
                    "nacak-all_nonneg", "nacak-all-learng_free", "nacak-all_free", "synmap_nacak-all_nonneg", "linear-all"]),
          ("Non-negative cable", ["lrelu_nonneg", "lrelu_nonneg-clamp", "lrelu_nonneg-softplus", "lrelu_nonneg-exp"]),
          ("Depth", ["lrelu_L2", "lrelu_L3", "nacak-all_L2", "nacak-all_L3"]),
          ("Wiring and other designs", ["wire-usage", "wire-variance", "wire-oriented", "wire-foveated", "wire-mixed", "feedback", "front-onoff"]),
          ("Sign constraints", ["dale-onoff", "dale-onoff-inh", "dale-raw"]),
          ("Combinations and controls", ["wire-usage+synmap", "wire-usage+nacak-all_nonneg", "lrelu_small-init"])]


def glance(runs):
    """One table with every S = 128, D = 8 model trained on clean images (the table of docs/REPORT.md)."""
    out = ["| Group | Model | tag | Weights | Clean (%) | Change | Noise 0.25 (%) | Noise 0.5 (%) | Shift 2 px (%) |", "|---|---|---|---|---|---|---|---|---|"]
    for group, tags in GLANCE:
        for i, t in enumerate(tags):
            if t not in runs:
                continue
            s = stats(runs, t)
            out.append(f"| {group if i == 0 else ''} | {LABELS[t][0]} | `{t}` | {s['params']:,} | {s['acc']:.2f} ± {s['sd']:.2f} | "
                       + (f"{s['d_acc']:+.2f}" if "d_acc" in s else "reference")
                       + f" | {s['noise_0.25']:.1f} | {s['noise_0.5']:.1f} | {s['shift_2']:.1f} |")
    return "\n".join(out) + "\n"


def table(rows, cols):
    head = "| " + " | ".join(c[0] for c in cols) + " |\n|" + "---|" * len(cols) + "\n"
    return head + "\n".join("| " + " | ".join(c[1](r) for c in cols) + " |" for r in rows) + "\n"


if __name__ == "__main__":
    runs = collect()
    f2 = lambda k: (lambda r: f"{r[k]:.1f}" if k in r else "")
    cols = [("Variant", lambda r: LABELS.get(r["tag"], (r["tag"],))[0]), ("tag", lambda r: f"`{r['tag']}`"), ("n", lambda r: str(r["n"])),
            ("Weights", lambda r: f"{r['params']:,}"), ("Test acc. (%)", lambda r: f"{r['acc']:.2f} ± {r['sd']:.2f}"),
            ("vs baseline", lambda r: f"{r['d_acc']:+.2f} ± {r['d_sd']:.2f}" if "d_acc" in r else ""), ("Test loss", lambda r: f"{r['loss']:.3f}"),
            ("σ=0.25", f2("noise_0.25")), ("σ=0.5", f2("noise_0.5")), ("σ=0.75", f2("noise_0.75")), ("σ=1.0", f2("noise_1.0")),
            ("shift 1px", f2("shift_1")), ("shift 2px", f2("shift_2"))]
    md = ["# Experiments 3 to 6: summary\n", "Fashion-MNIST, 25 epochs. Accuracy: mean ± s.d. over seeds. 'vs baseline': mean ± s.d. of the "
          "per-seed difference to `lrelu_free`. Noise and shift columns: test accuracy (%) of the clean-trained model on perturbed test images.\n"]
    md.append("\n## At a glance: every S = 128, D = 8 model\n\n'Change' is the mean per-seed difference to `lrelu_free` in points.\n\n" + glance(runs))
    all_rows = {}
    for grp, title in GROUPS:
        rows = [stats(runs, t) for t, (_, g) in LABELS.items() if g == grp and t in runs]
        if grp not in ("act", "sizes", "noisytrain") and "lrelu_free" in runs:
            rows = [stats(runs, "lrelu_free")] + rows
        for r in rows:
            all_rows[r["tag"]] = r
        md.append(f"\n## {title}\n\n" + table(rows, cols))
    other = [stats(runs, t) for t in runs if t not in LABELS]
    for r in other:
        all_rows[r["tag"]] = r
    md.append("\n## All other runs\n\n" + table(sorted(other, key=lambda r: r["tag"]), cols))
    open(os.path.join(R, "summary_hybrid.md"), "w").write("\n".join(md))
    json.dump(all_rows, open(os.path.join(R, "summary_hybrid.json"), "w"), indent=1)
    w = lambda r: (f"{LABELS.get(r['tag'], (r['tag'],))[0][:52]:52s} n={r['n']} {r['params']:7d} {r['acc']:6.2f}±{r['sd']:.2f} "
                   + (f"{r['d_acc']:+.2f}±{r['d_sd']:.2f} " if 'd_acc' in r else "            ")
                   + " ".join(f"{r.get(k, float('nan')):5.1f}" for k in NOISE + ['shift_1', 'shift_2']))
    for t in list(LABELS) + sorted(t for t in runs if t not in LABELS):
        if t in all_rows:
            print(w(all_rows[t]))
