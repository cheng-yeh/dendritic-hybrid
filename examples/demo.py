"""A short tour of the code: train three small models and compare them.

    python examples/demo.py               # 5 epochs each, about one minute on a laptop CPU
    python examples/demo.py --epochs 25   # the setting used for every result in the repository

The three models have the same size (128 somata x 8 dendrites x 16 synapses = 19,850 weights):
  1. Paper B      the dendritic ANN of Chavlis & Poirazi (2025)
  2. the hybrid   the same wiring with Jones & Kording's NaCaK units and non-negative cable weights
  3. use-dependent wiring   Paper B's units, but no synapse is placed on a rarely lit pixel
"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dhybrid.train import run

MODELS = {
    "Paper B (LeakyReLU, free cable)": dict(),
    "Hybrid (NaCaK, non-negative cable)": dict(dend_act="nacak", soma_act="nacak", cable="nonneg"),
    "Use-dependent wiring": dict(wiring="usage"),
}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    print(f"{'model':38s} {'weights':>8s} {'test acc':>9s} {'noise 0.25':>11s} {'noise 0.5':>10s}")
    for name, kw in MODELS.items():
        res, model = run(kind="hybrid", S=128, D=8, seed=a.seed, epochs=a.epochs, verbose=False, **kw)
        rb = res["robust"]            # accuracy of the clean-trained model on noisy test images
        print(f"{name:38s} {res['n_params']:8,d} {res['test_acc'] * 100:8.2f}% {rb['noise_0.25'] * 100:10.1f}% {rb['noise_0.5'] * 100:9.1f}%")
