"""Train a named grid of models. One JSON line per trained model is appended to
results/<grid>.jsonl (accuracy, loss, learning curves, weights, robustness). Finished
(tag, seed) pairs are skipped, so a grid can be stopped, restarted or split over processes.

    python scripts/run_grid.py --list                    # every grid and every model in it
    python scripts/run_grid.py conductance               # train one grid, seeds 1 2 3
    python scripts/run_grid.py depth --shard 0/2         # first half of the jobs (run 1/2 in parallel)
    python scripts/run_grid.py wiring --seeds 4 5 --save-models

Grids by experiment
    1  reproduction of Paper B         baseline, baseline_extra
    2  Paper A's constraints, dendrites hybrid
    3  conductance-based units          conductance, nonneg, extra
    4  depth                            depth
    5  wiring, sign constraints         wiring, dale, feedback, combo, dsweep
    6  noise                            every run stores a noise test; noisytrain trains on noise
"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from dhybrid.train import run, append_result, load_results

SEEDS = [1, 2, 3]

# ---- Experiments 3 to 6: hybrid.HybridDANN, S = 128 somata, D = 8 dendrites, 16 synapses each ----
HB = dict(kind="hybrid", S=128, D=8)
NK = dict(dend_act="nacak", soma_act="nacak", v_scale=10.0)        # NaCaK in dendrites and somata
DALE = dict(syn_sign="nonneg", cable="nonneg")                     # every weight below the read-out >= 0
NEW_GRIDS = {
    # Experiment 3: conductance-based units
    "conductance": [
        ("nacak-all_free", NK),
        ("nacak-all_nonneg", dict(NK, cable="nonneg")),                       # the hybrid of the project brief
        ("nacak-all-learng_free", dict(NK, learn_g=True)),                    # + trainable channel conductances
        ("synmap_lrelu_free", dict(front="synmap")),                          # Paper A's synapse alone
        ("synmap_nacak-all_nonneg", dict(NK, front="synmap", cable="nonneg")),  # Paper A's full neuron model
        ("cond-dend_lrelu_free", dict(synapse="cond", dend_act="linear")),    # conductance dendrite alone
        ("all-conductance", dict(synapse="cond", cable="cond", dend_act="nacak", soma_act="nacak")),
    ],
    # Experiment 3b: four ways of keeping the cable weights non-negative ('abs' is lrelu_nonneg of grid hybrid)
    "nonneg": [(f"lrelu_nonneg-{h}", dict(cable="nonneg", how=h)) for h in ("clamp", "softplus", "exp")],
    # Experiment 4: depth
    "depth": [(f"{a}_L{L}", dict(kw, depth=L)) for L in (2, 3) for a, kw in (("lrelu", {}), ("nacak-all", NK))],
    # Experiment 5: wiring rules and sign constraints
    "wiring": [("wire-variance", dict(wiring="variance")), ("wire-oriented", dict(wiring="oriented")),
               ("wire-mixed", dict(wiring="mixed")), ("wire-foveated", dict(wiring="foveated")),
               ("front-onoff", dict(front="onoff"))],
    "dale": [("dale-raw", DALE), ("dale-onoff", dict(DALE, front="onoff")),
             ("dale-onoff-inh", dict(DALE, front="onoff", norm="div"))],
    "feedback": [("feedback", dict(feedback=True))],
    # controls: no nonlinearity anywhere (a linear classifier behind the dANN wiring)
    "extra": [("linear-all", dict(dend_act="linear", soma_act="linear")),
              ("lrelu_small-init", dict(syn_init=0.1))],            # Paper B model, synaptic weights start 10x smaller
    # Experiment 6b: Paper B's own noise protocol (noise of s.d. 0.5 in the training AND the test images)
    "noisytrain": [("noisy0.5_lrelu_free", dict(sigma=0.5)), ("noisy0.5_vANN", dict(kind="vann", sigma=0.5)),
                   ("noisy0.5_synmap_lrelu_free", dict(front="synmap", sigma=0.5)),
                   ("noisy0.5_wire-usage", dict(wiring="usage", sigma=0.5))],
    # Experiment 5c/6: use-dependent wiring (no synapses on rarely active pixels), alone and combined
    "combo": [("wire-usage", dict(wiring="usage")), ("wire-usage+synmap", dict(wiring="usage", front="synmap")),
              ("wire-usage+nacak-all_nonneg", dict(NK, wiring="usage", cable="nonneg"))],
    # efficiency curve of the use-dependent wiring, to set against Experiment 1 (S = 256)
    "dsweep": [(f"wire-usage_S256_D{D}", dict(wiring="usage", S=256, D=D)) for D in (1, 2, 4, 8)],
}


def grid(name):
    """(tag, model keyword arguments) for every configuration of a named grid."""
    jobs = []
    if name == "baseline":
        # Experiment 1. S = 256 somata, D dendrites per soma; the vANN has the same layer
        # sizes (784 -> D*S -> S -> 10) but is fully connected.
        for D in (1, 2, 4, 8):
            jobs.append((f"dANN-LRF_D{D}", dict(kind="dann", S=256, D=D, sampling="lrf")))
            jobs.append((f"vANN_D{D}", dict(kind="vann", S=256, D=D)))
    elif name == "baseline_extra":
        # More of Experiment 1: two other ways of choosing each dendrite's 16 pixels.
        for D in (1, 2, 4, 8):
            # receptive-field centres restricted to the image diagonal (see masks.local_rf)
            jobs.append((f"dANN-LRFdiag_D{D}", dict(kind="dann", S=256, D=D, sampling="lrf_diag")))
            # random (non-local) input sampling, the paper's dANN-R
            jobs.append((f"dANN-R_D{D}", dict(kind="dann", S=256, D=D, sampling="random")))
    elif name == "hybrid":
        # Experiment 2. dANN-LRF with S = 128, D = 8 (19,850 parameters).
        base = dict(kind="dann", S=128, D=8, sampling="lrf")
        nacak = lambda v, **kw: dict(base, dend_act="nacak", v_scale=float(v), **kw)
        for cable in ("free", "nonneg"):                       # 2a: nonlinearity x cable sign
            jobs.append((f"lrelu_{cable}", dict(base, dend_act="lrelu", cable=cable)))
            jobs.append((f"linear_{cable}", dict(base, dend_act="linear", cable=cable)))
            jobs.append((f"nacak10_{cable}", nacak(10, cable=cable)))
        jobs.append(("relu_free", dict(base, dend_act="relu", cable="free")))
        for v in (1, 3, 30, 100):                              # 2b: NaCaK operating range (mV per unit drive)
            jobs.append((f"nacak{v}_free", nacak(v, cable="free")))
        jobs.append(("nacak10-learng_free", nacak(10, cable="free", learn_g=True)))   # 2c: learnable channel densities
    elif name in NEW_GRIDS:
        jobs = [(tag, dict(HB, **kw)) for tag, kw in NEW_GRIDS[name]]
    else:
        raise SystemExit(f"unknown grid {name}")
    return jobs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("grid", nargs="?")
    ap.add_argument("--list", action="store_true", help="print every grid and its models, then exit")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--seeds", type=int, nargs="*", default=SEEDS)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--save-models", action="store_true")
    a = ap.parse_args()
    if a.list or not a.grid:
        for g in ["baseline", "baseline_extra", "hybrid"] + list(NEW_GRIDS):
            print(f"{g}  ({len(grid(g))} models x {len(SEEDS)} seeds)")
            for tag, kw in grid(g):
                print(f"    {tag:30s} " + ", ".join(f"{k}={v}" for k, v in kw.items()))
        raise SystemExit
    torch.set_num_threads(a.threads)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = os.path.join(root, "results", f"{a.grid}.jsonl")
    i, n = map(int, a.shard.split("/"))
    todo = [(tag, kw, s) for s in a.seeds for tag, kw in grid(a.grid)]
    todo = [j for k, j in enumerate(todo) if k % n == i]
    for tag, kw, seed in todo:
        done = {(r["tag"], r["seed"]) for r in load_results(out)} if os.path.exists(out) else set()
        if (tag, seed) in done:
            continue
        print(f"== {tag} seed {seed}", flush=True)
        save = os.path.join(root, "results", "models", f"{a.grid}_{tag}_s{seed}.pt") if a.save_models else None
        res, _ = run(seed=seed, epochs=a.epochs, tag=tag, save_model=save, verbose=False, **kw)
        print(f"   test acc {res['test_acc']:.4f} loss {res['test_loss']:.4f} params {res['n_params']} [{res['seconds']}s]", flush=True)
        append_result(out, res)
