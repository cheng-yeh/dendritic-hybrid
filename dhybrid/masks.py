"""Connectivity of the dendritic ANN of Chavlis & Poirazi (2025), Nat. Commun. 16:943.

These functions re-implement the sampling in `receptive_fields.py` / `opt.make_masks` of
https://github.com/Poirazi-Lab/dendritic_anns (GPL-3.0). They consume random numbers in the
same order as the original, so for the same seed they return the same connectivity
(checked in tests/test_equivalence.py when the original repo is on disk).

Instead of a dense 0/1 mask of shape (n_inputs, n_dendrites) we return, for every dendrite,
the list of input indices it is wired to. Dendrite j belongs to soma j // D.
"""
import numpy as np


def _neighbourhood(H, W, r, c, size=1, perimeter=False):
    """Pixels within Chebyshev distance `size` of (r, c), clipped to the image.
    With perimeter=True only the ring at distance == size."""
    r0, r1 = max(0, r - size), min(H - 1, r + size)
    c0, c1 = max(0, c - size), min(W - 1, c + size)
    rr, cc = np.meshgrid(np.arange(r0, r1 + 1), np.arange(c0, c1 + 1), indexing="ij")
    if perimeter:
        keep = np.maximum(np.abs(rr - r), np.abs(cc - c)) == size
        return np.column_stack((rr[keep], cc[keep]))
    return np.column_stack((rr.flatten(), cc.flatten()))


def _synapses_around(H, W, centre, n_syn, rng):
    """`n_syn` pixels around `centre`: the 3x3 block first, then random pixels from
    successively larger rings until there are enough (same rule as the original)."""
    r, c = int(centre[0]), int(centre[1])
    pix = _neighbourhood(H, W, r, c)
    if len(pix) < n_syn:
        radius = 2
        while len(pix) < n_syn:
            ring = _neighbourhood(H, W, r, c, size=radius, perimeter=True)
            if len(ring) == 0:
                break
            need = n_syn - len(pix)
            if len(ring) > need:
                pix = np.concatenate((pix, ring[rng.choice(len(ring), size=need, replace=False)]))
            else:
                pix = np.concatenate((pix, ring))
            radius += 1
    elif len(pix) > n_syn:
        pix = pix[rng.choice(len(pix), size=n_syn, replace=False)]
    if len(pix) != n_syn:
        raise ValueError(f"could not find {n_syn} pixels; image too small")
    return pix[:, 0] * W + pix[:, 1]  # flat index, row-major like the original reshape


def local_rf(S, D, n_syn=16, H=28, W=28, seed=None, diagonal=False):
    """dANN-LRF: every dendrite gets its own random centre and samples `n_syn` pixels around it.
    Returns an int array (S*D, n_syn) of flat pixel indices and the (S*D, 2) centres.

    diagonal=True reproduces the behaviour of the public code between late 2024 and April 2026:
    row and column of each centre were drawn from two generators with the same seed, so every
    centre sat on the image diagonal (fixed upstream in commit 0d41171)."""
    rng = np.random.default_rng(seed)
    if diagonal:
        c = rng.choice(min(H, W), size=S * D, replace=True)
        centres = list(zip(c, c))
    else:
        flat = rng.choice(H * W, size=S * D, replace=True)
        centres = list(zip(*np.unravel_index(flat, (H, W))))
    idx = np.stack([np.sort(_synapses_around(H, W, ctr, n_syn, rng)) for ctr in centres])
    return idx, np.array(centres)


def random_inputs(S, D, n_syn=16, n_in=784, seed=None):
    """dANN-R: n_syn*S*D connections thrown uniformly at random into the (inputs x dendrites)
    matrix, exactly as the original does. Dendrites therefore have a *variable* number of
    synapses (mean n_syn). Returns a list of S*D index arrays."""
    rng = np.random.default_rng(seed)
    n_dend = S * D
    chosen = rng.choice(n_in * n_dend, n_syn * n_dend, replace=False)
    rows, cols = np.unravel_index(chosen, (n_in, n_dend))  # mask[input, dendrite] = 1
    order = np.argsort(cols, kind="stable")
    rows, cols = rows[order], cols[order]
    bounds = np.searchsorted(cols, np.arange(n_dend + 1))
    return [np.sort(rows[bounds[j]:bounds[j + 1]]) for j in range(n_dend)]


def pad(index_lists):
    """Pad variable-length index lists to a rectangle. Returns (idx, valid)."""
    k = max(len(a) for a in index_lists)
    idx = np.zeros((len(index_lists), k), dtype=np.int64)
    valid = np.zeros((len(index_lists), k), dtype=bool)
    for j, a in enumerate(index_lists):
        idx[j, :len(a)] = a
        valid[j, :len(a)] = True
    return idx, valid


def to_dense_mask(idx, valid, n_in):
    """Dense 0/1 mask (n_in, n_dend), the format used by the original code."""
    m = np.zeros((n_in, idx.shape[0]), dtype=np.int64)
    for j in range(idx.shape[0]):
        m[idx[j][valid[j]], j] = 1
    return m


def n_params_dann(S, D, n_syn=16, n_class=10):
    """Trainable parameters of a dANN (formula of `utils.num_trainable_params`)."""
    return (n_syn + 1) * D * S + (D + 1) * S + (S + 1) * n_class


def n_params_vann(S, D, n_in=784, n_class=10):
    """Trainable parameters of the matched vanilla ANN: n_in -> D*S -> S -> n_class."""
    return (n_in + 1) * D * S + (D * S + 1) * S + (S + 1) * n_class


# ---------------------------------------------------------------------------------------------
# Wiring rules that are NOT in the original paper (Experiment 5). Each returns an int array
# (S*D, n_syn) of flat pixel indices, like local_rf.
# ---------------------------------------------------------------------------------------------
def variance_rf(S, D, pix_var, n_syn=16, H=28, W=28, seed=None):
    """Local receptive fields whose centres are drawn in proportion to each pixel's variance
    over the training images, so that no dendrite is spent on the always-black border."""
    rng = np.random.default_rng(seed)
    p = np.asarray(pix_var, dtype=np.float64).flatten()
    flat = rng.choice(H * W, size=S * D, replace=True, p=p / p.sum())
    centres = list(zip(*np.unravel_index(flat, (H, W))))
    return np.stack([np.sort(_synapses_around(H, W, c, n_syn, rng)) for c in centres])


def oriented_rf(S, D, n_syn=16, H=28, W=28, seed=None, half_width=0.75):
    """Every dendrite reads a thin strip of pixels through a random centre at a random angle
    (an edge detector by construction, like a V1 simple cell)."""
    rng = np.random.default_rng(seed)
    rr, cc = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    rr, cc = rr.flatten().astype(float), cc.flatten().astype(float)
    out = []
    for _ in range(S * D):
        r0, c0, th = rng.uniform(0, H - 1), rng.uniform(0, W - 1), rng.uniform(0, np.pi)
        along = (rr - r0) * np.sin(th) + (cc - c0) * np.cos(th)
        across = -(rr - r0) * np.cos(th) + (cc - c0) * np.sin(th)
        score = np.abs(along) + 1e3 * (np.abs(across) > half_width)   # nearest pixels inside the strip first
        out.append(np.sort(np.argsort(score, kind="stable")[:n_syn]))
    return np.stack(out)


def mixed_rf(S, D, n_syn=16, H=28, W=28, seed=None):
    """Half of each soma's dendrites have a local receptive field, the other half sample
    n_syn pixels from anywhere in the image (detail and context in one cell)."""
    rng = np.random.default_rng(seed)
    out = []
    for j in range(S * D):
        if (j % D) < (D + 1) // 2:
            ctr = np.unravel_index(rng.integers(H * W), (H, W))
            out.append(np.sort(_synapses_around(H, W, ctr, n_syn, rng)))
        else:
            out.append(np.sort(rng.choice(H * W, size=n_syn, replace=False)))
    return np.stack(out)


def foveated_rf(S, D, n_syn=16, H=28, W=28, seed=None, r0=3.0):
    """Cortical-magnification wiring: receptive-field centres have density ~ 1/(r + r0) around
    the image centre, and each field's side grows with r (n_syn pixels drawn from a block of
    half-width 2 + r/4)."""
    rng = np.random.default_rng(seed)
    rr, cc = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    r = np.hypot(rr - (H - 1) / 2, cc - (W - 1) / 2)
    p = (1.0 / (r + r0)).flatten()
    flat = rng.choice(H * W, size=S * D, replace=True, p=p / p.sum())
    out = []
    for f in flat:
        ri, ci = np.unravel_index(f, (H, W))
        block = _neighbourhood(H, W, ri, ci, size=2 + int(r[ri, ci] // 4))
        pick = block[rng.choice(len(block), size=n_syn, replace=False)]
        out.append(np.sort(pick[:, 0] * W + pick[:, 1]))
    return np.stack(out)


def random_fixed(n_dend, n_syn, n_in, seed=None):
    """Exactly n_syn distinct random inputs per dendrite (used for stacked layers)."""
    rng = np.random.default_rng(seed)
    return np.stack([np.sort(rng.choice(n_in, size=n_syn, replace=False)) for _ in range(n_dend)])


def usage_rf(S, D, pix_mean, pix_var, n_syn=16, H=28, W=28, seed=None, min_mean=0.05):
    """Use-dependent wiring: synapses are only made on pixels that are used (training-set mean
    >= min_mean). Centres are drawn in proportion to pixel variance among the used pixels and each
    dendrite takes the n_syn used pixels nearest to its centre."""
    rng = np.random.default_rng(seed)
    used = np.flatnonzero(np.asarray(pix_mean).flatten() >= min_mean)
    p = np.asarray(pix_var, dtype=np.float64).flatten()[used]
    centres = used[rng.choice(len(used), size=S * D, replace=True, p=p / p.sum())]
    ur, uc = np.unravel_index(used, (H, W))
    out = []
    for c in centres:
        r0, c0 = divmod(int(c), W)
        d = np.hypot(ur - r0, uc - c0) + rng.uniform(0, 1e-3, size=len(used))   # random tie-break
        out.append(np.sort(used[np.argsort(d)[:n_syn]]))
    return np.stack(out)
