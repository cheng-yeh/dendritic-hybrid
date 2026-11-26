"""Checks for the hybrid model (run: python -m pytest tests/test_hybrid.py -q)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from dhybrid.models import DendriticANN
from dhybrid.hybrid import HybridDANN, SynapseMap, E_EXC, E_INH, V_REF
from dhybrid import masks as M


def test_default_equals_paper_model():
    x = torch.rand(32, 784)
    for kw in (dict(), dict(cable="nonneg"), dict(dend_act="nacak", v_scale=10.0), dict(wiring="random")):
        old_kw = {("sampling" if k == "wiring" else k): v for k, v in kw.items()}
        a = DendriticANN(S=16, D=4, seed=3, **old_kw)
        b = HybridDANN(S=16, D=4, seed=3, **kw)
        assert a.n_params() == b.n_params()
        assert torch.allclose(a(x), b(x), atol=1e-6)


def test_conductance_dendrite_is_bounded_and_counts_match():
    m = HybridDANN(S=16, D=4, seed=0, synapse="cond", dend_act="nacak", soma_act="nacak", cable="cond")
    assert m.n_params() == HybridDANN(S=16, D=4, seed=0).n_params()
    _, aux = m(torch.rand(64, 784) * 5, return_all=True)
    v = aux["dend_pre"] * V_REF
    assert v.min() >= E_INH - 1e-3 and v.max() <= E_EXC + 1e-3
    for p in ("leak_d", "leak_s", "w_cable"):
        assert (getattr(m.layers[0], p) >= 0).all()


def test_synapse_map_is_a_logistic_when_leak_is_zero():
    s = SynapseMap(10, seed=1)
    with torch.no_grad():
        s.g0.zero_()
    x = torch.rand(7, 10)
    logistic = torch.sigmoid((s.ap1 - s.am1) * x + (s.ap2 - s.am2))
    assert torch.allclose(s(x), logistic, atol=1e-5)


def test_nonneg_parametrisations_start_equal():
    outs = [HybridDANN(S=16, D=4, seed=2, cable="nonneg", how=h)(torch.ones(4, 784) * 0.3) for h in ("abs", "clamp", "softplus", "exp")]
    for o in outs[1:]:
        assert torch.allclose(outs[0], o, atol=1e-3)


def test_new_wiring_rules_give_16_distinct_pixels():
    var = np.random.default_rng(0).random(784)
    for idx in (M.variance_rf(8, 4, var, seed=0), M.oriented_rf(8, 4, seed=0), M.mixed_rf(8, 4, seed=0),
                M.foveated_rf(8, 4, seed=0), M.random_fixed(32, 16, 128, seed=0)):
        assert idx.shape == (32, 16) and all(len(set(r)) == 16 for r in idx) and idx.min() >= 0
    assert max(M.variance_rf(8, 4, var, seed=0).max(), M.foveated_rf(8, 4, seed=0).max()) < 784


def test_every_variant_trains_one_step():
    x, y = torch.rand(16, 784), torch.randint(0, 10, (16,))
    for kw in (dict(front="onoff", syn_sign="nonneg", cable="nonneg", norm="div"), dict(front="synmap", dend_act="nacak", soma_act="nacak"),
               dict(depth=3), dict(feedback=True), dict(synapse="cond", cable="cond", dend_act="nacak", soma_act="nacak"),
               dict(dend_act="nacak", soma_act="nacak", learn_g=True), dict(wiring="oriented"), dict(wiring="foveated"), dict(wiring="mixed")):
        m = HybridDANN(S=16, D=4, seed=0, **kw)
        loss = torch.nn.functional.cross_entropy(m(x), y)
        loss.backward()
        assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
