"""Sanity checks. Run with `python tests/test_equivalence.py` (or pytest).

The first test compares our wiring against the original dendritic_anns code and is skipped
unless that repo is on disk. Point DANN_ORIG at its `codes_` folder, e.g.

    git clone https://github.com/Poirazi-Lab/dendritic_anns
    DANN_ORIG=dendritic_anns/codes_ python tests/test_equivalence.py
"""
import importlib.util
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dhybrid import masks as M
from dhybrid.models import DendriticANN, VanillaANN
from dhybrid.nacak import nacak, NaCaK


def _original_rf_module():
    path = os.environ.get("DANN_ORIG", "")
    f = os.path.join(path, "receptive_fields.py")
    if not os.path.exists(f):
        return None
    spec = importlib.util.spec_from_file_location("orig_receptive_fields", f)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_wiring_matches_original():
    orig = _original_rf_module()
    if orig is None:
        print("  (skipped: set DANN_ORIG to the original repo's codes_ folder)")
        return
    for S, D, seed in [(8, 4, 1), (32, 8, 2), (64, 16, 3)]:
        # local receptive fields: opt.make_masks(..., rfs=True, rfs_type='dendritic')
        rng = np.random.default_rng(seed)
        ref, _ = orig.receptive_fields(np.zeros((28, 28)), somata=S, dendrites=D, num_of_synapses=16,
                                       opt="random", rfs_type="dendritic", prob=0.7, num_channels=1, rng=rng)
        idx, _ = M.local_rf(S, D, 16, 28, 28, seed=seed)
        ours = M.to_dense_mask(idx, np.ones_like(idx, dtype=bool), 784)
        assert np.array_equal(ref, ours), "LRF wiring differs from the original"
        # random inputs: opt.make_masks(..., rfs=False)
        rng = np.random.default_rng(seed)
        ref = orig.random_connectivity(inputs=784, outputs=S * D, conns=16 * S * D, rng=rng)
        ours = M.to_dense_mask(*M.pad(M.random_inputs(S, D, 16, 784, seed=seed)), 784)
        assert np.array_equal(ref, ours), "random wiring differs from the original"
        # dendrite -> soma tree: dendrite j projects to soma j // D
        ref = orig.connectivity(inputs=S * D, outputs=S)
        ours = (np.arange(S * D)[:, None] // D == np.arange(S)[None, :]).astype(int)
        assert np.array_equal(ref, ours)


def test_nacak_matches_paper_equations():
    V = np.linspace(-100, 120, 2201)
    ref = 0.5 * (V + 0.0878 * (113.68 - V) / (1 + np.exp(6.39 - V / 8.98))
                 + 0.129 * (69.62 - V) / (1 + np.exp(-4.40 - V / 4.25))
                 - 2.23 / (0.436 + np.exp(-0.132 * (V - 16.74))))
    assert np.abs(nacak(torch.tensor(V)).numpy() - ref).max() < 1e-10
    # the wrapped activation is zero at rest and equals NaCaK up to scale and offset
    act = NaCaK(v_scale=30.0)
    u = torch.linspace(-3, 3, 13)
    assert abs(float(act(torch.zeros(())))) < 1e-6
    assert torch.allclose(act(u) * 30 + nacak(torch.zeros(())), nacak(30 * u), atol=1e-4)
    # per-unit learnable conductances at their initial value (1) give the same function
    act_g = NaCaK(v_scale=30.0, n_units=13, learn_g=True)
    assert torch.allclose(act_g(u), act(u), atol=1e-5)


def test_forward_equals_dense_reference():
    torch.manual_seed(0)
    x = torch.rand(7, 784)
    for sampling in ("lrf", "random"):
        m = DendriticANN(S=16, D=4, sampling=sampling, seed=1)
        W1, W2 = m.dense_weights()
        a_d = F.leaky_relu(x @ W1.T + m.b_dend, 0.1)
        a_s = F.leaky_relu(a_d @ W2.T + m.b_soma, 0.1)
        ref = a_s @ m.w_out.T + m.b_out
        assert torch.allclose(m(x), ref, atol=1e-5)
        assert m.n_params() == M.n_params_dann(16, 4)
        assert int(m.mask.sum()) == 16 * 16 * 4 == m.w_syn.numel()  # 16 synapses per dendrite on average
        assert int((W2 != 0).sum(0).max()) == 1                      # every dendrite feeds exactly one soma
    v = VanillaANN(S=16, D=4, seed=1)
    assert v.n_params() == M.n_params_vann(16, 4)


def test_constraints_hold_during_training():
    torch.manual_seed(0)
    x, y = torch.rand(64, 784), torch.randint(0, 10, (64,))
    m = DendriticANN(S=16, D=4, sampling="lrf", cable="nonneg", dend_act="nacak", v_scale=30.0, seed=1)
    opt = torch.optim.Adam(m.parameters(), lr=1e-2)
    for _ in range(30):
        loss = F.cross_entropy(m(x), y)
        opt.zero_grad(); loss.backward(); opt.step()
    m(x)                                                            # forward applies w <- |w|
    W1, _ = m.dense_weights()
    assert bool((W1[~m.mask] == 0).all()), "a non-existent synapse became non-zero"
    assert bool((m.w_cable >= 0).all()), "a cable weight went negative"
    assert torch.isfinite(loss)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            print(name)
            fn()
    print("all tests passed")
