"""dataset loading. MNIST (LeCun et al., 1998) is downloaded once and cached as .npz.

`--quick` mode uses scikit-learn's bundled 8x8 digits set so the whole pipeline can be
smoke-tested in seconds without downloading anything. real results must use MNIST.
"""
import os
import numpy as np


def _split_val(X, y, val_size, seed):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))
    val_idx, tr_idx = idx[:val_size], idx[val_size:]
    return X[tr_idx], y[tr_idx], X[val_idx], y[val_idx]


def _load_mnist_raw(data_dir):
    cache = os.path.join(data_dir, "mnist.npz")
    if os.path.exists(cache):
        d = np.load(cache)
        return d["xtr"], d["ytr"], d["xte"], d["yte"]
    from torchvision import datasets  # only needed for the one-time download
    tr = datasets.MNIST(data_dir, train=True, download=True)
    te = datasets.MNIST(data_dir, train=False, download=True)
    xtr, ytr = tr.data.numpy(), tr.targets.numpy()
    xte, yte = te.data.numpy(), te.targets.numpy()
    os.makedirs(data_dir, exist_ok=True)
    np.savez_compressed(cache, xtr=xtr, ytr=ytr, xte=xte, yte=yte)
    return xtr, ytr, xte, yte


def load_data(quick=False, data_dir="data", val_size=10000, seed=0):
    """return dict with flat float32 arrays in [0,1]: X_train/val/test (N, D), y_* (N,),
    plus 'img_side' (28 for MNIST, 8 for quick mode)."""
    if quick:
        from sklearn.datasets import load_digits
        d = load_digits()
        X = (d.data / 16.0).astype(np.float32)
        y = d.target.astype(np.int64)
        rng = np.random.default_rng(seed)
        idx = rng.permutation(len(X))
        n_te, n_val = 360, 300
        te, va, tr = idx[:n_te], idx[n_te:n_te + n_val], idx[n_te + n_val:]
        return dict(X_train=X[tr], y_train=y[tr], X_val=X[va], y_val=y[va],
                    X_test=X[te], y_test=y[te], img_side=8)
    xtr, ytr, xte, yte = _load_mnist_raw(data_dir)
    Xtr = (xtr.reshape(len(xtr), -1) / 255.0).astype(np.float32)   # flatten 28x28 -> 784, scale to [0,1]
    Xte = (xte.reshape(len(xte), -1) / 255.0).astype(np.float32)
    X_train, y_train, X_val, y_val = _split_val(Xtr, ytr.astype(np.int64), val_size, seed)
    return dict(X_train=X_train, y_train=y_train, X_val=X_val, y_val=y_val,
                X_test=Xte, y_test=yte.astype(np.int64), img_side=28)
