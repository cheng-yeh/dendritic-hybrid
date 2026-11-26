"""A minimal re-implementation of the k-tree neuron of Jones & Kording (2021, 2022).

The original (https://github.com/ilennaj/ktree_constraints, CC0) builds every tree level as a
sparse matrix and needs torch_sparse. A binary-tree level is simply "pair up neighbours,
weight them, add them", so here a level is one reshape:

    y[b, tree, node] = w[tree, node, 0] * x[b, tree, 2*node] + w[tree, node, 1] * x[b, tree, 2*node+1] + bias

Settings copied from the original code: 1,024 leaves (28x28 image zero-padded to 32x32),
10 levels, weights ~ N(0, 1), biases 0, k identical subtrees summed by a linear root node,
one output logit trained with binary cross-entropy.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .nacak import nacak


class KTree(nn.Module):
    def __init__(self, k=1, n_leaves=1024, act="nacak", positive=False, leak=0.01, seed=0):
        super().__init__()
        self.k, self.act, self.positive, self.leak = k, act, positive, leak
        g = torch.Generator().manual_seed(seed)
        sizes, n = [], n_leaves
        while n > 1:
            sizes.append(n // 2)
            n //= 2
        self.w = nn.ParameterList([nn.Parameter(torch.randn(k, m, 2, generator=g)) for m in sizes])
        self.b = nn.ParameterList([nn.Parameter(torch.zeros(k, m)) for m in sizes])
        if positive:
            for w in self.w:
                w.data.abs_()
        self.root = nn.Linear(k, 1)
        nn.init.zeros_(self.root.bias)

    def nonlin(self, v):
        if self.act == "nacak":
            return nacak(v)                      # ion-channel nonlinearity, v in mV
        if self.act == "lrelu":
            return F.leaky_relu(v, self.leak)
        if self.act == "relu":
            return F.relu(v)
        if self.act == "linear":
            return v
        raise ValueError(self.act)

    def forward(self, x):                        # x: (batch, 1024) in [0, 1]
        y = x[:, None, :].expand(-1, self.k, -1)  # every subtree sees the same input
        for w, b in zip(self.w, self.b):
            if self.positive:
                w.data.abs_()                    # non-negative "axial conductance" weights
            y = (y.reshape(y.shape[0], self.k, -1, 2) * w).sum(-1) + b
            y = self.nonlin(y)
        return self.root(y.squeeze(-1)).squeeze(-1)   # one logit per image

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


def pad32(x):
    """(N, 784) -> (N, 1024): zero-pad 28x28 images to 32x32 and flatten."""
    return F.pad(x.view(-1, 28, 28), (2, 2, 2, 2)).reshape(-1, 1024)
