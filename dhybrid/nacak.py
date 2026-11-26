"""NaCaK dendritic nonlinearity from Jones & Kording (2022), "Do biological constraints
impair dendritic computation?", Neuroscience 489:262-274.

Ported from `SQGL` in https://github.com/ilennaj/ktree_constraints
(custompackage/load_architecture.py, CC0). In the paper it is Eq. 2-5:

    I_Na(V) = 0.0878 (113.68 - V) / (1 + exp(6.39 - V/8.98))
    I_Ca(V) = 0.129  (69.62  - V) / (1 + exp(-4.40 - V/4.25))
    I_K(V)  = -2.23 / (0.436 + exp(-0.132 (V - 16.74)))
    NaCaK(V) = (1/K) * (V + g_Na I_Na(V) + g_Ca I_Ca(V) + g_K I_K(V)),   1/K = 0.5, g = 1

V is in millivolts. The three I-V curves are fits to peak currents of voltage-clamped
Hodgkin-Huxley Na+, Cav3.2-like Ca2+ and Kv3.3-like K+ channels.
"""
import torch
import torch.nn as nn

ATTEN = 0.5  # the 1/K factor of Eq. 5


def i_na(v):
    return -0.0878 * (v - 113.68) / (1 + torch.exp((6.39 - v / 8.98).clamp(-60, 60)))


def i_ca(v):
    return -0.129 * (v - 69.62) / (1 + torch.exp((-4.40 - v / 4.25).clamp(-60, 60)))


def i_k(v):
    return -2.23 / (0.436 + torch.exp((-0.132 * (v - 16.74)).clamp(-60, 60)))


def nacak(v, g_na=1.0, g_ca=1.0, g_k=1.0, atten=ATTEN):
    """NaCaK transfer function, input and output in mV."""
    return atten * (v + g_na * i_na(v) + g_ca * i_ca(v) + g_k * i_k(v))


class NaCaK(nn.Module):
    """NaCaK as a drop-in activation for a layer whose pre-activation `u` is dimensionless.

    The layer treats `v_scale * u` as a membrane potential in mV, applies NaCaK, removes the
    resting offset NaCaK(0) and converts back:  phi(u) = (NaCaK(v_scale*u) - NaCaK(0)) / v_scale.

    * `v_scale` sets the operating range: with v_scale = 1 a unit pre-activation is 1 mV and
      the function is almost linear; with v_scale = 50 a unit pre-activation spans the range
      where the Ca2+ and K+ currents switch on.
    * `learn_g=True` gives every unit its own non-negative g_Na, g_Ca, g_K (initialised at 1),
      i.e. a learnable ion-channel density per dendrite. Jones & Kording kept g fixed at 1.
    """

    def __init__(self, v_scale=1.0, n_units=None, learn_g=False):
        super().__init__()
        self.v_scale = float(v_scale)
        self.learn_g = learn_g
        if learn_g:
            assert n_units is not None
            self.g = nn.Parameter(torch.ones(3, n_units))  # rows: Na, Ca, K
        self.register_buffer("rest", nacak(torch.zeros(())))

    def conductances(self):
        return self.g.abs() if self.learn_g else None

    def forward(self, u):
        v = self.v_scale * u
        if self.learn_g:
            g = self.g.abs()
            out = ATTEN * (v + g[0] * i_na(v) + g[1] * i_ca(v) + g[2] * i_k(v))
            rest = ATTEN * (g[0] * i_na(torch.zeros(())) + g[1] * i_ca(torch.zeros(())) + g[2] * i_k(torch.zeros(())))
            return (out - rest) / self.v_scale
        return (nacak(v) - self.rest) / self.v_scale
