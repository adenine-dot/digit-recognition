import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_curves(hist, path, title=""):
    ep = np.arange(1, len(hist["train_loss"]) + 1)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].plot(ep, hist["train_loss"], label="train")
    if hist.get("val_loss"):
        ax[0].plot(ep, hist["val_loss"], label="validation")
    ax[0].set(xlabel="epoch", ylabel="cross-entropy loss", title="Loss " + title)
    ax[1].plot(ep, hist["train_acc"], label="train")
    if hist.get("val_acc"):
        ax[1].plot(ep, hist["val_acc"], label="validation")
    ax[1].set(xlabel="epoch", ylabel="accuracy", title="Accuracy " + title)
    for a in ax:
        a.legend()
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_confusion(cm, path, title="Confusion matrix"):
    fig, ax = plt.subplots(figsize=(5.5, 5))
    im = ax.imshow(cm, cmap="Blues")
    k = cm.shape[0]
    ax.set(xticks=range(k), yticks=range(k), xlabel="predicted", ylabel="true", title=title)
    thr = cm.max() / 2
    for i in range(k):
        for j in range(k):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
                    color="white" if cm[i, j] > thr else "black")
    fig.colorbar(im, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
