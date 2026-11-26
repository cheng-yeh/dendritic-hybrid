"""Fashion-MNIST loading, the 90/10 train/validation split and input noise, following
`get_data` in the original dendritic_anns code."""
import os
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLASS_NAMES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
               "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]


def load_fmnist(root=None):
    """Returns x_train (60000, 784) float32 in [0,1], y_train, x_test (10000, 784), y_test.

    Looks for `<root>/fmnist.npz` first. If it is missing, downloads the canonical files with
    torchvision (needs internet) and caches them as fmnist.npz."""
    root = root or os.path.join(HERE, "data")
    path = os.path.join(root, "fmnist.npz")
    if not os.path.exists(path):
        from torchvision.datasets import FashionMNIST
        tr = FashionMNIST(root, train=True, download=True)
        te = FashionMNIST(root, train=False, download=True)
        np.savez_compressed(path,
                            x_train=tr.data.numpy().reshape(-1, 784), y_train=tr.targets.numpy().astype(np.uint8),
                            x_test=te.data.numpy().reshape(-1, 784), y_test=te.targets.numpy().astype(np.uint8))
    d = np.load(path)
    f = lambda a: a.astype(np.float32) / 255.0
    return f(d["x_train"]), d["y_train"].astype(np.int64), f(d["x_test"]), d["y_test"].astype(np.int64)


def get_data(seed, sigma=0.0, val_frac=0.1, root=None):
    """Shuffle the training set with `seed`, hold out the last `val_frac` for validation and,
    if sigma > 0, add Gaussian pixel noise N(0, sigma) to train, validation and test images and
    clip to [0, 1] (the paper's noise protocol: models are trained *and* tested on noisy images)."""
    x_tr, y_tr, x_te, y_te = load_fmnist(root)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(x_tr))
    x_tr, y_tr = x_tr[perm], y_tr[perm]
    n_val = int(val_frac * len(x_tr))
    out = dict(x_train=x_tr[:-n_val], y_train=y_tr[:-n_val],
               x_val=x_tr[-n_val:], y_val=y_tr[-n_val:], x_test=x_te, y_test=y_te)
    if sigma > 0:
        for k in ("x_train", "x_val", "x_test"):
            noise = rng.normal(0.0, sigma, size=out[k].shape).astype(np.float32)
            out[k] = np.clip(out[k] + noise, 0.0, 1.0)
    return out
