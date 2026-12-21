"""hyper-parameter experiments for the from-scratch MLP.

study 1: learning rate x activation  (selection by validation accuracy, report test accuracy)
study 2: number of hidden units, using the best (lr, activation) from study 1
outputs CSV / Markdown / LaTeX tables and plots in results/experiments/.
example:  python -m src.experiments --epochs 15
"""
import argparse, json, os, time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .data import load_data
from .mlp_numpy import MLP


def run(d, hidden, act, lr, epochs, batch, seed):
    net = MLP([d["X_train"].shape[1], hidden, 10], act, seed=seed)
    t0 = time.time()
    h = net.fit(d["X_train"], d["y_train"], d["X_val"], d["y_val"], epochs=epochs,
                lr=lr, batch_size=batch, seed=seed, verbose=False)
    dt = time.time() - t0
    tl, ta = net.evaluate(d["X_test"], d["y_test"])
    return dict(activation=act, lr=lr, hidden=hidden, epochs=epochs,
                final_train_loss=h["train_loss"][-1], final_val_loss=h["val_loss"][-1],
                val_acc=h["val_acc"][-1], test_acc=ta, test_loss=tl, time_s=dt), h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--lrs", type=float, nargs="+", default=[0.01, 0.1, 0.5])
    ap.add_argument("--acts", nargs="+", default=["relu", "sigmoid", "tanh"])
    ap.add_argument("--hidden_grid", type=int, nargs="+", default=[16, 32, 64, 128, 256])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default="results/experiments")
    a = ap.parse_args()
    if a.quick:                                  # keep smoke-test files away from the real results
        a.out = "results/quick/experiments"
    os.makedirs(a.out, exist_ok=True)
    d = load_data(a.quick, seed=a.seed)

    # ---------------- study 1: lr x activation
    rows, hists = [], {}
    for act in a.acts:
        for lr in a.lrs:
            r, h = run(d, a.hidden, act, lr, a.epochs, a.batch, a.seed)
            rows.append(r); hists[(act, lr)] = h
            print(f"{act:8s} lr={lr:<5} val_acc={r['val_acc']:.4f} test_acc={r['test_acc']:.4f} {r['time_s']:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(f"{a.out}/lr_activation.csv", index=False)
    cols = ["activation", "lr", "final_train_loss", "final_val_loss", "val_acc", "test_acc", "time_s"]
    t = df[cols].copy()
    with open(f"{a.out}/lr_activation.md", "w") as f:
        f.write(t.to_markdown(index=False, floatfmt=".4f"))
    t.columns = ["Activation", "LR", "Train loss", "Val loss", "Val acc", "Test acc", "Time (s)"]
    open(f"{a.out}/lr_activation.tex", "w").write(
        t.to_latex(index=False, float_format="%.4f", escape=True))

    fig, ax = plt.subplots(1, len(a.acts), figsize=(4.2 * len(a.acts), 3.6), sharey=True)
    ax = np.atleast_1d(ax)
    for i, act in enumerate(a.acts):
        for lr in a.lrs:
            ax[i].plot(hists[(act, lr)]["val_loss"], label=f"lr={lr}")
        ax[i].set(title=act, xlabel="epoch", yscale="log")
        ax[i].grid(alpha=0.3)
    ax[0].set_ylabel("validation loss"); ax[0].legend()
    fig.tight_layout(); fig.savefig(f"{a.out}/lr_activation_val_loss.png", dpi=200); plt.close(fig)

    best = df.loc[df["val_acc"].idxmax()]
    print(f"\nBest by validation accuracy: {best['activation']} lr={best['lr']}")

    # ---------------- study 2: hidden units
    rows2 = []
    for hdn in a.hidden_grid:
        r, _ = run(d, hdn, best["activation"], float(best["lr"]), a.epochs, a.batch, a.seed)
        rows2.append(r)
        print(f"hidden={hdn:<4} val_acc={r['val_acc']:.4f} test_acc={r['test_acc']:.4f} {r['time_s']:.0f}s", flush=True)
    df2 = pd.DataFrame(rows2)
    df2.to_csv(f"{a.out}/hidden_units.csv", index=False)
    t2 = df2[["hidden", "final_train_loss", "final_val_loss", "val_acc", "test_acc", "time_s"]].copy()
    open(f"{a.out}/hidden_units.md", "w").write(t2.to_markdown(index=False, floatfmt=".4f"))
    t2.columns = ["Hidden units", "Train loss", "Val loss", "Val acc", "Test acc", "Time (s)"]
    open(f"{a.out}/hidden_units.tex", "w").write(t2.to_latex(index=False, float_format="%.4f"))
    fig, ax = plt.subplots(figsize=(5, 3.6))
    ax.plot(df2["hidden"], df2["val_acc"], "o-", label="validation")
    ax.plot(df2["hidden"], df2["test_acc"], "s--", label="test")
    ax.set(xscale="log", xlabel="hidden units", ylabel="accuracy",
           title=f"{best['activation']}, lr={best['lr']}")
    ax.set_xticks(df2["hidden"], labels=df2["hidden"]); ax.minorticks_off()
    ax.grid(alpha=0.3); ax.legend(); fig.tight_layout()
    fig.savefig(f"{a.out}/hidden_units.png", dpi=200); plt.close(fig)

    json.dump(dict(best_activation=best["activation"], best_lr=float(best["lr"]),
                   best_val_acc=float(best["val_acc"]), best_test_acc=float(best["test_acc"])),
              open(f"{a.out}/best_config.json", "w"), indent=2)
    print(f"Saved tables and plots to {a.out}/")


if __name__ == "__main__":
    main()
