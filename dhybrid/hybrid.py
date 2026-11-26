"""Hybrid dendritic network: the wiring of Chavlis & Poirazi (2025) with switchable
biophysical parts (Experiments 3 to 6). With default arguments it is the same function, with
the same initial weights, as `models.DendriticANN` (checked in tests/test_hybrid.py).

Switches
--------
front     'raw'     pixels as they are
          'onoff'   fixed centre-surround filter, split into non-negative ON and OFF channels
          'synmap'  Jones & Kording's steady-state synaptic voltage, one synapse per pixel
synapse   'linear'  dendrite drive = sum_j w_j x_j + b                      (Paper B)
          'cond'    dendrite voltage = conductance-weighted mean of reversal potentials
syn_sign  'free' | 'nonneg'   sign of the synaptic weights ('linear' synapses)
dend_act, soma_act   'lrelu' | 'relu' | 'linear' | 'nacak'
cable     'free'    soma drive = sum_d c_d a_d + b                           (Paper B)
          'nonneg'  the same with c_d >= 0                                   (Paper A's constraint)
          'cond'    soma voltage = sum_d g_d a_d / (sum_d g_d + g_leak), g >= 0
how       how a non-negative parameter is kept non-negative: 'abs' | 'clamp' | 'softplus' | 'exp'
wiring    'lrf' | 'random' | 'variance' | 'usage' | 'oriented' | 'mixed' | 'foveated'
depth     number of stacked dendrite->soma layers (layers above the first sample 16 random somata)
feedback  two-zone units: the first-pass class probabilities scale each soma's output
norm      'div' adds one inhibitory unit that divides every soma by the mean somatic activity
syn_init  factor on the initial first-layer synaptic weights (control for Experiment 6)
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import masks as M
from .models import make_act

E_EXC, E_INH = 115.0, -5.0      # mV relative to rest: Paper A's +50 and -70 mV with rest at -65
V_REF = 115.0                   # voltages are carried in units of V_REF
COND_W0, COND_C0 = 0.15, 1.0    # initial range of synaptic and cable conductances (in leak units)
V_OUT = 20.0                    # a conductance soma is read out in units of V_OUT mV
_PIXVAR = {}


def nn_init(w0, how):
    """Raw parameter whose constrained value starts at |w0|."""
    w0 = w0.abs()
    if how == "softplus":
        return torch.log(torch.expm1(w0.clamp_min(1e-4)))
    if how == "exp":
        return torch.log(w0.clamp_min(1e-4))
    return w0.clone()


def nn_get(raw, how):
    """Non-negative value of a raw parameter. 'abs' and 'clamp' project the stored value after
    each optimiser step (Paper A uses 'abs'); 'softplus' and 'exp' re-parametrise."""
    if how == "abs":
        raw.data.abs_()
        return raw
    if how == "clamp":
        raw.data.clamp_(min=0)
        return raw
    return F.softplus(raw) if how == "softplus" else torch.exp(raw)


class SynapseMap(nn.Module):
    """Steady-state synaptic voltage of Jones & Kording (their `Synapse` module): each input has
    an excitatory conductance exp(a1 x + a2), an inhibitory one exp(b1 x + b2) and a leak g0,
    V = (g_e E_e + g_i E_i + g_0 E_0) / (g_e + g_i + g_0). Output is rescaled so that
    E_i -> 0 and E_e -> 1. Same initialisation as the original; g0 is kept >= 0 here."""

    def __init__(self, n_in, seed=0, Ep=50.0, Em=-70.0, E0=-65.0):
        super().__init__()
        self.Ep, self.Em, self.E0 = Ep, Em, E0
        g = torch.Generator().manual_seed(seed + 101)
        for name in ("ap1", "ap2", "am1", "am2", "g0"):
            self.register_parameter(name, nn.Parameter(torch.randn(1, n_in, generator=g) * math.sqrt(2 / n_in)))

    def voltage(self, x):
        ge = torch.exp((self.ap1 * x + self.ap2).clamp(-60, 60))
        gi = torch.exp((self.am1 * x + self.am2).clamp(-60, 60))
        g0 = nn_get(self.g0, "abs")
        return (ge * self.Ep + gi * self.Em + g0 * self.E0) / (ge + gi + g0)

    def forward(self, x):
        return (self.voltage(x) - self.Em) / (self.Ep - self.Em)


class DSLayer(nn.Module):
    """One dendrite->soma layer. `idx` (n_dend, k) lists the inputs of every dendrite."""

    def __init__(self, n_in, S, D, idx, valid, gen, synapse="linear", syn_sign="free", dend_act="lrelu",
                 soma_act="lrelu", cable="free", how="abs", v_scale=10.0, learn_g=False, syn_init=1.0):
        super().__init__()
        self.S, self.D, self.synapse, self.syn_sign, self.cable, self.how = S, D, synapse, syn_sign, cable, how
        n_dend = S * D
        mask = torch.as_tensor(M.to_dense_mask(idx, valid, n_in).T, dtype=torch.bool)       # (n_dend, n_in)
        self.register_buffer("mask", mask)
        self.register_buffer("syn_pos", mask.flatten().nonzero().squeeze(1))
        lim_syn, lim_cab = math.sqrt(6.0 / (n_in + n_dend)), math.sqrt(6.0 / (n_dend + S))  # Keras Glorot limits
        w0 = ((torch.rand(n_dend, n_in, generator=gen) * 2 - 1) * lim_syn).flatten()[self.syn_pos] * syn_init
        c0 = (torch.rand(S, D, generator=gen) * 2 - 1) * lim_cab
        if synapse == "cond":
            self.w_syn = nn.Parameter(w0 / (lim_syn * syn_init) * COND_W0)   # sign = excitatory / inhibitory
            self.leak_d = nn.Parameter(nn_init(torch.ones(n_dend), how))
        else:
            self.w_syn = nn.Parameter(nn_init(w0, how) if syn_sign == "nonneg" else w0.clone())
            self.b_dend = nn.Parameter(torch.zeros(n_dend))
        if cable == "cond":
            self.w_cable = nn.Parameter(nn_init(c0 / lim_cab * COND_C0, how))
            self.leak_s = nn.Parameter(nn_init(torch.ones(S), how))
        else:
            self.w_cable = nn.Parameter(nn_init(c0, how) if cable == "nonneg" else c0.clone())
            self.b_soma = nn.Parameter(torch.zeros(S))
        self.dend_act = make_act(dend_act, n_dend, V_REF if synapse == "cond" else v_scale, learn_g)
        self.soma_act = make_act(soma_act, S, V_REF if cable == "cond" else v_scale, learn_g)

    def synaptic_matrix(self):
        w = nn_get(self.w_syn, self.how) if (self.syn_sign == "nonneg" and self.synapse != "cond") else self.w_syn
        W = torch.zeros(self.mask.numel(), dtype=w.dtype, device=w.device)
        return W.scatter(0, self.syn_pos, w).view(self.mask.shape)

    def forward(self, x):
        W = self.synaptic_matrix()
        if self.synapse == "cond":
            x = x.clamp_min(0)
            g_e, g_i = F.linear(x, W.clamp_min(0)), F.linear(x, (-W).clamp_min(0))
            u_d = (E_EXC * g_e + E_INH * g_i) / (g_e + g_i + nn_get(self.leak_d, self.how) + 1e-6) / V_REF
        else:
            u_d = F.linear(x, W, self.b_dend)
        a_d = self.dend_act(u_d)
        a3 = a_d.view(-1, self.S, self.D)
        if self.cable == "cond":
            g = nn_get(self.w_cable, self.how)
            u_s = (a3 * g).sum(-1) / (g.sum(-1) + nn_get(self.leak_s, self.how) + 1e-6)
        else:
            c = nn_get(self.w_cable, self.how) if self.cable == "nonneg" else self.w_cable
            u_s = (a3 * c).sum(-1) + self.b_soma
        a_s = self.soma_act(u_s)
        return a_s, dict(dend_pre=u_d, dend=a_d, soma_pre=u_s, soma=a_s)


def pixel_stats(root=None):
    """(mean, variance) of every pixel over the training images."""
    if root not in _PIXVAR:
        from .data import load_fmnist
        x = load_fmnist(root)[0]
        _PIXVAR[root] = (x.mean(0), x.var(0))
    return _PIXVAR[root]


def pixel_variance(root=None):
    return pixel_stats(root)[1]


def wire(wiring, S, D, n_syn, H, W, seed, data_root=None):
    """Input indices of every first-layer dendrite: (idx, valid)."""
    if wiring == "random":
        return M.pad(M.random_inputs(S, D, n_syn, H * W, seed=seed))
    if wiring == "lrf":
        idx = M.local_rf(S, D, n_syn, H, W, seed=seed)[0]
    elif wiring == "variance":
        idx = M.variance_rf(S, D, pixel_variance(data_root), n_syn, H, W, seed=seed)
    elif wiring == "usage":
        idx = M.usage_rf(S, D, *pixel_stats(data_root), n_syn, H, W, seed=seed)
    elif wiring == "oriented":
        idx = M.oriented_rf(S, D, n_syn, H, W, seed=seed)
    elif wiring == "mixed":
        idx = M.mixed_rf(S, D, n_syn, H, W, seed=seed)
    elif wiring == "foveated":
        idx = M.foveated_rf(S, D, n_syn, H, W, seed=seed)
    else:
        raise ValueError(wiring)
    return idx, np.ones_like(idx, dtype=bool)


def gaussian_kernel(size=5, sigma=1.5):
    ax = torch.arange(size, dtype=torch.float32) - (size - 1) / 2
    k = torch.exp(-(ax[:, None] ** 2 + ax[None, :] ** 2) / (2 * sigma ** 2))
    return (k / k.sum()).view(1, 1, size, size)


class HybridDANN(nn.Module):
    def __init__(self, S=128, D=8, n_syn=16, depth=1, wiring="lrf", front="raw", synapse="linear",
                 syn_sign="free", dend_act="lrelu", soma_act="lrelu", cable="free", how="abs", v_scale=10.0,
                 learn_g=False, feedback=False, norm=None, syn_init=1.0, n_in=784, n_class=10, img_hw=(28, 28),
                 seed=0):
        super().__init__()
        self.config = dict(S=S, D=D, n_syn=n_syn, depth=depth, wiring=wiring, front=front, synapse=synapse,
                           syn_sign=syn_sign, dend_act=dend_act, soma_act=soma_act, cable=cable, how=how,
                           v_scale=v_scale, learn_g=learn_g, feedback=feedback, norm=norm, syn_init=syn_init,
                           seed=seed)
        H, W = img_hw
        self.S, self.D, self.front, self.feedback, self.norm, self.img_hw = S, D, front, feedback, norm, img_hw
        idx, valid = wire(wiring, S, D, n_syn, H, W, seed)
        n0 = n_in
        if front == "onoff":                       # every synapse listens to the ON or the OFF copy of its pixel
            idx = idx + n_in * np.random.default_rng(seed + 7).integers(0, 2, size=idx.shape)
            n0 = 2 * n_in
            self.register_buffer("surround", gaussian_kernel(5, 1.5))
        elif front == "synmap":
            self.syn = SynapseMap(n_in, seed)
        gen = torch.Generator().manual_seed(seed)
        kw = dict(syn_sign=syn_sign, dend_act=dend_act, soma_act=soma_act, cable=cable, how=how,
                  v_scale=v_scale, learn_g=learn_g)
        layers = [DSLayer(n0, S, D, idx, valid, gen, synapse=synapse, syn_init=syn_init, **kw)]
        for l in range(1, depth):
            idx_l = M.random_fixed(S * D, n_syn, S, seed=seed + 1000 * l)
            layers.append(DSLayer(S, S, D, idx_l, np.ones_like(idx_l, dtype=bool), gen, synapse="linear", **kw))
        self.layers = nn.ModuleList(layers)
        lim_out = math.sqrt(6.0 / (S + n_class))
        self.w_out = nn.Parameter((torch.rand(n_class, S, generator=gen) * 2 - 1) * lim_out)
        self.b_out = nn.Parameter(torch.zeros(n_class))
        self.out_gain = V_REF / V_OUT if cable == "cond" else 1.0
        if feedback:                               # apical zone: class probabilities -> gain of each soma
            self.w_fb = nn.Parameter(torch.zeros(S, n_class))
            self.b_fb = nn.Parameter(torch.zeros(S))
        if norm == "div":
            self.k_inh = nn.Parameter(torch.full((1,), -2.0))

    def front_end(self, x):
        if self.front == "onoff":
            H, W = self.img_hw
            img = x.view(-1, 1, H, W)
            c = 2.0 * (img - F.conv2d(F.pad(img, (2, 2, 2, 2), mode="replicate"), self.surround))
            return torch.cat([c.clamp_min(0).flatten(1), (-c).clamp_min(0).flatten(1)], dim=1)
        if self.front == "synmap":
            return self.syn(x)
        return x

    def forward(self, x, return_all=False):
        h = self.front_end(x)
        for layer in self.layers:
            h, aux = layer(h)
        if self.out_gain != 1.0:
            h = h * self.out_gain
        if self.norm == "div":
            h = h / (1.0 + F.softplus(self.k_inh) * h.clamp_min(0).mean(1, keepdim=True))
        logits = F.linear(h, self.w_out, self.b_out)
        if self.feedback:
            gain = 1.0 + torch.tanh(F.linear(F.softmax(logits, dim=1), self.w_fb, self.b_fb))
            logits = F.linear(h * gain, self.w_out, self.b_out)
        if return_all:
            return logits, aux
        return logits

    def n_params(self):
        return sum(p.numel() for p in self.parameters())
