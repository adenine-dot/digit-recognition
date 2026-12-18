"""extra study: how much does accuracy drop when test digits are moved by a few pixels?
run after training:  python -m src.robustness
"""
import json
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .data import load_data
from .mlp_numpy import MLP
from .predict import available_models, predict_proba
from .preprocess import to_mnist
from .torch_models import CNN, evaluate


def shift(X, pixels):
    """move every 28x28 image right and down by the same number of pixels (empty space is black)."""
    imgs = X.reshape(-1, 28, 28)
    out = np.zeros_like(imgs)
    out[:, pixels:, pixels:] = imgs[:, :28 - pixels, :28 - pixels]
    return out.reshape(len(X), -1)


def demo_pipeline(d, n=1000):
    """accuracy on the first n test digits after they pass through the demo preprocessing."""
    rows = []
    for name in available_models():
        correct = 0
        for img, label in zip(d["X_test"][:n], d["y_test"][:n]):
            picture = 255 - (img.reshape(28, 28) * 255).astype(np.uint8)    # black ink on white paper
            vec, _, _ = to_mnist(picture)
            correct += int(predict_proba(vec, name).argmax() == label)
        rows.append({"Model": name, "Images": n, "Accuracy": correct / n})
    df = pd.DataFrame(rows)
    df.to_csv("results/demo_pipeline.csv", index=False)
    print(df.to_markdown(index=False, floatfmt=".4f"))


def main():
    d = load_data()
    mlp = MLP.load("models/mlp_scratch.npz")
    cnn = CNN(28)
    cnn.load_state_dict(torch.load("models/cnn.pt", map_location="cpu"))
    y = torch.tensor(d["y_test"])

    rows = []
    for p in range(5):
        X = shift(d["X_test"], p)
        _, mlp_acc = mlp.evaluate(X, d["y_test"])
        _, cnn_acc, _ = evaluate(cnn, torch.tensor(X), y, "cpu")
        rows.append({"Shift (px)": p, "Scratch MLP": mlp_acc, "CNN": cnn_acc})

    df = pd.DataFrame(rows)
    df.to_csv("results/robustness.csv", index=False)
    open("results/robustness.tex", "w").write(df.to_latex(index=False, float_format="%.4f"))
    print(df.to_markdown(index=False, floatfmt=".4f"))

    fig, ax = plt.subplots(figsize=(5, 3.4))
    ax.plot(df["Shift (px)"], df["Scratch MLP"], "o-", label="scratch MLP")
    ax.plot(df["Shift (px)"], df["CNN"], "s--", label="CNN")
    ax.set(xlabel="shift in pixels (right and down)", ylabel="test accuracy", xticks=range(5))
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig("results/robustness.png", dpi=200)
    plt.close(fig)

    demo_pipeline(d)


if __name__ == "__main__":
    main()
