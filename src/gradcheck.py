"""gradient check: compare analytic backprop gradients with centred finite differences.
run:  python -m src.gradcheck
"""
import numpy as np
from .mlp_numpy import MLP, one_hot


def gradient_check(activation, l2=0.0, eps=1e-5, seed=0):
    rng = np.random.default_rng(seed)
    net = MLP([6, 5, 4, 3], activation, seed=seed, l2=l2, dtype=np.float64)
    for b in net.b:                      # non-zero biases: avoids z == 0 exactly (ReLU kink)
        b[:] = rng.standard_normal(b.shape) * 0.5
    X = rng.standard_normal((8, 6))
    y = rng.integers(0, 3, 8)
    Y = one_hot(y, 3)
    net.forward(X)
    dW, db = net.backward(Y)

    def loss():
        return net.loss(net.forward(X), Y)

    worst = 0.0
    for params, grads in ((net.W, dW), (net.b, db)):
        for P, G in zip(params, grads):
            for idx in np.ndindex(P.shape):
                old = P[idx]
                P[idx] = old + eps; lp = loss()
                P[idx] = old - eps; lm = loss()
                P[idx] = old
                num = (lp - lm) / (2 * eps)
                rel = abs(num - G[idx]) / max(1e-8, abs(num) + abs(G[idx]))
                worst = max(worst, rel)
    return worst


if __name__ == "__main__":
    for act in ("relu", "sigmoid", "tanh"):
        for l2 in (0.0, 0.01):
            err = gradient_check(act, l2)
            print(f"{act:8s} l2={l2:<5} max relative error = {err:.2e}  {'OK' if err < 1e-5 else 'FAIL'}")
