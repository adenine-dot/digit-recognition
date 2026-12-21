"""multi-layer perceptron written from scratch with NumPy only.

forward:   Z_l = A_{l-1} W_l + b_l ;  A_l = f(Z_l)  (hidden) ;  A_L = softmax(Z_L)
loss:      mean cross-entropy  (+ optional 0.5 * l2 * sum(W^2))
backward:  dZ_L = A_L - Y   (softmax + cross-entropy)
           dW_l = A_{l-1}^T dZ_l / m ;  db_l = sum(dZ_l)/m
           dZ_{l-1} = (dZ_l W_l^T) * f'(Z_{l-1})
update:    mini-batch gradient descent  W <- W - lr * dW
"""
import time
import numpy as np


def _relu(z):
    return np.maximum(0.0, z)


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


# each entry: (f(z), f'(z, a)) where a = f(z) is passed in so sigmoid/tanh reuse it
ACTIVATIONS = {
    "relu": (_relu, lambda z, a: (z > 0).astype(z.dtype)),
    "sigmoid": (_sigmoid, lambda z, a: a * (1.0 - a)),
    "tanh": (np.tanh, lambda z, a: 1.0 - a ** 2),
}


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)          # numerical stability
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def one_hot(y, k=10):
    Y = np.zeros((len(y), k))
    Y[np.arange(len(y)), y] = 1.0
    return Y


class MLP:
    def __init__(self, layer_sizes, activation="relu", seed=0, l2=0.0, dtype=np.float32):
        assert activation in ACTIVATIONS, f"unknown activation {activation}"
        self.sizes = list(layer_sizes)
        self.activation = activation
        self.l2 = l2
        self.dtype = dtype
        self.f, self.df = ACTIVATIONS[activation]
        rng = np.random.default_rng(seed)
        self.W, self.b = [], []
        for fan_in, fan_out in zip(self.sizes[:-1], self.sizes[1:]):
            if activation == "relu":                      # He initialisation
                std = np.sqrt(2.0 / fan_in)
            else:                                         # Xavier/Glorot initialisation
                std = np.sqrt(2.0 / (fan_in + fan_out))
            self.W.append((rng.standard_normal((fan_in, fan_out)) * std).astype(dtype))
            self.b.append(np.zeros(fan_out, dtype=dtype))

    # ------------------------------------------------------------------ forward / loss
    def forward(self, X):
        X = X.astype(self.dtype, copy=False)
        self.Z, self.A = [], [X]
        L = len(self.W)
        for l in range(L):
            z = self.A[-1] @ self.W[l] + self.b[l]
            self.Z.append(z)
            self.A.append(softmax(z) if l == L - 1 else self.f(z))
        return self.A[-1]

    def loss(self, probs, Y):
        ce = -np.mean(np.sum(Y * np.log(probs + 1e-12), axis=1))
        if self.l2:
            ce += 0.5 * self.l2 * sum(np.sum(W ** 2) for W in self.W)
        return float(ce)

    # ------------------------------------------------------------------ backward
    def backward(self, Y):
        """uses the cache from the last forward() call. returns (dW list, db list)."""
        m = Y.shape[0]
        L = len(self.W)
        dW, db = [None] * L, [None] * L
        dZ = self.A[-1] - Y                                # softmax + ce
        for l in reversed(range(L)):
            dW[l] = self.A[l].T @ dZ / m + self.l2 * self.W[l]
            db[l] = dZ.sum(axis=0) / m
            if l > 0:
                dA = dZ @ self.W[l].T
                dZ = dA * self.df(self.Z[l - 1], self.A[l])
        return dW, db

    def step(self, dW, db, lr):
        for l in range(len(self.W)):
            self.W[l] -= lr * dW[l]
            self.b[l] -= lr * db[l]

    # ------------------------------------------------------------------ training
    def fit(self, X, y, X_val=None, y_val=None, epochs=20, lr=0.1, batch_size=64,
            seed=0, verbose=True):
        rng = np.random.default_rng(seed)
        Y = one_hot(y, self.sizes[-1])
        n = len(X)
        hist = {k: [] for k in ["train_loss", "val_loss", "train_acc", "val_acc", "epoch_time"]}
        for ep in range(epochs):
            t0 = time.time()
            idx = rng.permutation(n)
            run_loss, correct = 0.0, 0
            for s in range(0, n, batch_size):
                b = idx[s:s + batch_size]
                P = self.forward(X[b])
                run_loss += self.loss(P, Y[b]) * len(b)
                correct += int((P.argmax(1) == y[b]).sum())
                dW, db = self.backward(Y[b])
                self.step(dW, db, lr)
            hist["train_loss"].append(run_loss / n)
            hist["train_acc"].append(correct / n)
            if X_val is not None:
                vl, va = self.evaluate(X_val, y_val)
                hist["val_loss"].append(vl)
                hist["val_acc"].append(va)
            hist["epoch_time"].append(time.time() - t0)
            if verbose:
                msg = f"epoch {ep + 1:3d}/{epochs}  train_loss {hist['train_loss'][-1]:.4f}  train_acc {hist['train_acc'][-1]:.4f}"
                if X_val is not None:
                    msg += f"  val_loss {hist['val_loss'][-1]:.4f}  val_acc {hist['val_acc'][-1]:.4f}"
                print(msg + f"  ({hist['epoch_time'][-1]:.1f}s)", flush=True)
            if not np.isfinite(hist["train_loss"][-1]):
                print("Training diverged (NaN loss) - stopping.")
                break
        return hist

    # ------------------------------------------------------------------ inference
    def predict_proba(self, X, batch_size=5000):
        out = [self.forward(X[i:i + batch_size]) for i in range(0, len(X), batch_size)]
        return np.vstack(out)

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)

    def evaluate(self, X, y):
        P = self.predict_proba(X)
        loss = float(-np.mean(np.log(P[np.arange(len(y)), y] + 1e-12)))
        return loss, float((P.argmax(1) == y).mean())

    def n_params(self):
        return int(sum(W.size + b.size for W, b in zip(self.W, self.b)))

    # ------------------------------------------------------------------ persistence
    def save(self, path):
        arrs = {f"W{i}": W for i, W in enumerate(self.W)}
        arrs.update({f"b{i}": b for i, b in enumerate(self.b)})
        np.savez(path, sizes=np.array(self.sizes), activation=np.array(self.activation), **arrs)

    @classmethod
    def load(cls, path):
        d = np.load(path)
        m = cls(d["sizes"].tolist(), str(d["activation"]))
        m.W = [d[f"W{i}"] for i in range(len(m.sizes) - 1)]
        m.b = [d[f"b{i}"] for i in range(len(m.sizes) - 1)]
        return m
