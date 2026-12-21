"""bonus: visualise learned first-layer weights and misclassified test examples.
run:  python -m src.visualize [--quick]
"""
import argparse, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .data import load_data
from .mlp_numpy import MLP


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/mlp_scratch.npz")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default="results/visuals")
    a = ap.parse_args()
    if a.quick:                                  # keep smoke-test files away from the real results
        a.out, a.model = "results/quick/visuals", "models/quick/mlp_scratch.npz"
    os.makedirs(a.out, exist_ok=True)
    net, d = MLP.load(a.model), None
    d = load_data(a.quick)
    side = d["img_side"]

    W = net.W[0]                                        # (D, hidden)
    n = min(64, W.shape[1]); cols = 8; rows = int(np.ceil(n / cols))
    fig, ax = plt.subplots(rows, cols, figsize=(cols, rows))
    for i, a_ in enumerate(np.atleast_1d(ax).ravel()):
        a_.axis("off")
        if i < n:
            a_.imshow(W[:, i].reshape(side, side), cmap="seismic", vmin=-abs(W[:, i]).max(), vmax=abs(W[:, i]).max())
    fig.suptitle("Learned first-layer weights"); fig.tight_layout()
    fig.savefig(f"{a.out}/weights.png", dpi=200); plt.close(fig)

    P = net.predict_proba(d["X_test"]); pred = P.argmax(1)
    wrong = np.where(pred != d["y_test"])[0][:25]
    fig, ax = plt.subplots(5, 5, figsize=(7, 7.5))
    for a_ in ax.ravel():
        a_.axis("off")
    for a_, i in zip(ax.ravel(), wrong):
        a_.imshow(d["X_test"][i].reshape(side, side), cmap="gray")
        a_.set_title(f"true {d['y_test'][i]} / pred {pred[i]}", fontsize=8)
    fig.suptitle("Misclassified test examples"); fig.tight_layout()
    fig.savefig(f"{a.out}/misclassified.png", dpi=200); plt.close(fig)
    print(f"Saved weights.png and misclassified.png to {a.out}/")


if __name__ == "__main__":
    main()
