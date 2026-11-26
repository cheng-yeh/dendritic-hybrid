"""Dendritic ANN (Chavlis & Poirazi 2025) in plain PyTorch, with switches for the biological
constraints of Jones & Kording (2022).

Architecture (one "dendrosomatic" layer, as in the paper's main experiments):

    pixels --synaptic weights--> dendrites --cable weights--> somata --dense--> classes
      784        (16 per dendrite)    S*D     (D per soma, tree)    S              10

Storage. The original keeps a dense (784 x S*D) weight matrix and multiplies weights and
gradients by a 0/1 mask (Eq. 1 and 3 of the paper). Here only the synapses that exist are
parameters (`w_syn`, one value per synapse); each forward pass writes them into a dense matrix
that is zero everywhere else. It is the same function and the same gradient, but the optimiser
touches ~2% of the memory, which roughly halves the training time on a CPU. The dendrite->soma
"cable" layer is an (S, D) array because each dendrite projects to exactly one soma.

Hybrid switches
---------------
dend_act   'lrelu'  LeakyReLU(0.1), the paper's choice
           'linear' identity: a control with *no* dendritic nonlinearity
           'relu'   ReLU
           'nacak'  ion-channel nonlinearity of Jones & Kording (see nacak.py)
cable      'free'   unconstrained cable weights (paper)
           'nonneg' cable weights forced >= 0, the "axial conductance" constraint of Jones &
                    Kording, applied the way their code does it (w <- |w| before every forward).
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import masks as M
from .nacak import NaCaK


def glorot_uniform_(t, fan_in, fan_out):
    """Keras' default Dense initialiser, U(-l, l) with l = sqrt(6 / (fan_in + fan_out))."""
    limit = math.sqrt(6.0 / (fan_in + fan_out))
    with torch.no_grad():
        return t.uniform_(-limit, limit)


def make_act(name, n_units, v_scale=1.0, learn_g=False):
    if name == "lrelu":
        return nn.LeakyReLU(0.1)
    if name == "relu":
        return nn.ReLU()
    if name == "linear":
        return nn.Identity()
    if name == "nacak":
        return NaCaK(v_scale=v_scale, n_units=n_units, learn_g=learn_g)
    raise ValueError(name)


class DendriticANN(nn.Module):
    def __init__(self, S=256, D=16, n_syn=16, sampling="lrf", n_in=784, n_class=10,
                 img_hw=(28, 28), dend_act="lrelu", soma_act="lrelu", cable="free",
                 v_scale=1.0, learn_g=False, seed=0):
        super().__init__()
        self.S, self.D, self.n_in, self.cable = S, D, n_in, cable
        self.config = dict(S=S, D=D, n_syn=n_syn, sampling=sampling, dend_act=dend_act,
                           soma_act=soma_act, cable=cable, v_scale=v_scale, learn_g=learn_g, seed=seed)
        n_dend = S * D

        # ---- wiring: which pixels each dendrite listens to -------------------------------
        if sampling in ("lrf", "lrf_diag"):
            idx, centres = M.local_rf(S, D, n_syn, *img_hw, seed=seed, diagonal=(sampling == "lrf_diag"))
            valid = np.ones_like(idx, dtype=bool)
            self.register_buffer("centres", torch.as_tensor(centres))
        elif sampling == "random":
            idx, valid = M.pad(M.random_inputs(S, D, n_syn, n_in, seed=seed))
        else:
            raise ValueError(sampling)
        mask = torch.as_tensor(M.to_dense_mask(idx, valid, n_in).T, dtype=torch.bool)   # (S*D, n_in)
        self.register_buffer("mask", mask)
        self.register_buffer("syn_pos", mask.flatten().nonzero().squeeze(1))            # flat positions

        # ---- parameters (same initial distributions as the Keras original) ---------------
        g = torch.Generator().manual_seed(seed)
        lim_syn = math.sqrt(6.0 / (n_in + n_dend))          # Dense(784 -> S*D), then masked
        lim_cab = math.sqrt(6.0 / (n_dend + S))             # Dense(S*D -> S), then masked
        lim_out = math.sqrt(6.0 / (S + n_class))
        dense_init = (torch.rand(n_dend, n_in, generator=g) * 2 - 1) * lim_syn
        self.w_syn = nn.Parameter(dense_init.flatten()[self.syn_pos].clone())            # one per synapse
        self.b_dend = nn.Parameter(torch.zeros(n_dend))
        self.w_cable = nn.Parameter((torch.rand(S, D, generator=g) * 2 - 1) * lim_cab)
        self.b_soma = nn.Parameter(torch.zeros(S))
        self.w_out = nn.Parameter((torch.rand(n_class, S, generator=g) * 2 - 1) * lim_out)
        self.b_out = nn.Parameter(torch.zeros(n_class))
        if cable == "nonneg":
            self.w_cable.data.abs_()

        self.dend_act = make_act(dend_act, n_dend, v_scale, learn_g)
        self.soma_act = make_act(soma_act, S, v_scale, False)

    # -- forward pass, returning every intermediate so the analysis code can use it --------
    def forward(self, x, return_all=False):
        if self.cable == "nonneg":
            self.w_cable.data.abs_()                       # Jones & Kording: w <- |w|
        u_d = F.linear(x, self.synaptic_matrix(), self.b_dend)                      # (B, S*D)
        a_d = self.dend_act(u_d)
        u_s = (a_d.view(-1, self.S, self.D) * self.w_cable).sum(-1) + self.b_soma   # (B, S)
        a_s = self.soma_act(u_s)
        logits = F.linear(a_s, self.w_out, self.b_out)
        if return_all:
            return logits, dict(dend_pre=u_d, dend=a_d, soma_pre=u_s, soma=a_s)
        return logits

    def synaptic_matrix(self):
        """Dense (S*D, n_in) pixel->dendrite matrix: w_syn at existing synapses, 0 elsewhere."""
        W = torch.zeros(self.mask.numel(), dtype=self.w_syn.dtype, device=self.w_syn.device)
        return W.scatter(0, self.syn_pos, self.w_syn).view(self.mask.shape)

    def n_params(self):
        """Number of trainable weights (only existing synapses are parameters)."""
        n = self.w_syn.numel() + self.b_dend.numel() + self.w_cable.numel()
        n += self.b_soma.numel() + self.w_out.numel() + self.b_out.numel()
        if isinstance(self.dend_act, NaCaK) and self.dend_act.learn_g:
            n += self.dend_act.g.numel()
        return n

    def dense_weights(self):
        """(S*D, n_in) synaptic matrix and (S, S*D) cable matrix, as the original stores them."""
        n_dend = self.S * self.D
        W1 = self.synaptic_matrix().detach().cpu()
        W2 = torch.zeros(self.S, n_dend)
        W2.scatter_(1, torch.arange(n_dend).view(self.S, self.D), self.w_cable.detach().cpu())
        return W1, W2


class VanillaANN(nn.Module):
    """Fully connected control with the same layer sizes: n_in -> D*S -> S -> n_class."""

    def __init__(self, S=256, D=16, n_in=784, n_class=10, seed=0, **_):
        super().__init__()
        self.S, self.D = S, D
        self.config = dict(S=S, D=D, sampling="all", seed=seed)
        torch.manual_seed(seed)
        self.l1, self.l2, self.out = nn.Linear(n_in, S * D), nn.Linear(S * D, S), nn.Linear(S, n_class)
        for l in (self.l1, self.l2, self.out):
            glorot_uniform_(l.weight, l.in_features, l.out_features)
            nn.init.zeros_(l.bias)
        self.act = nn.LeakyReLU(0.1)

    def forward(self, x, return_all=False):
        u1 = self.l1(x); a1 = self.act(u1)
        u2 = self.l2(a1); a2 = self.act(u2)
        logits = self.out(a2)
        if return_all:
            return logits, dict(dend_pre=u1, dend=a1, soma_pre=u2, soma=a2)
        return logits

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


def build(kind, **kw):
    """kind: 'dann' (Paper B), 'vann' (fully connected control) or 'hybrid' (hybrid.HybridDANN)."""
    if kind == "hybrid":
        from .hybrid import HybridDANN
        return HybridDANN(**kw)
    return VanillaANN(**kw) if kind == "vann" else DendriticANN(**kw)
