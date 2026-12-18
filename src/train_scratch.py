"""train one from-scratch NumPy MLP and save curves, confusion matrix, report and model.
example:  python -m src.train_scratch --activation relu --lr 0.1 --hidden 128 --epochs 20
"""
import argparse, json, os, time
import numpy as np
from .data import load_data
from .mlp_numpy import MLP
from .metrics import confusion_matrix, per_class_report, top_confusions
from .plotting import plot_curves, plot_confusion


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--activation", default="relu", choices=["relu", "sigmoid", "tanh"])
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--hidden", type=int, nargs="+", default=[128])
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--l2", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quick", action="store_true", help="8x8 sklearn digits smoke test")
    ap.add_argument("--out", default="results/scratch")
    ap.add_argument("--model", default="models/mlp_scratch.npz")
    a = ap.parse_args()
    if a.quick:                                  # keep smoke-test files away from the real results
        a.out, a.model = "results/quick/scratch", "models/quick/mlp_scratch.npz"

    os.makedirs(a.out, exist_ok=True)
    os.makedirs(os.path.dirname(a.model), exist_ok=True)
    d = load_data(a.quick, seed=a.seed)
    sizes = [d["X_train"].shape[1], *a.hidden, 10]
    net = MLP(sizes, a.activation, seed=a.seed, l2=a.l2)
    print(f"Architecture {sizes}, {net.n_params():,} parameters, activation={a.activation}, lr={a.lr}")

    t0 = time.time()
    hist = net.fit(d["X_train"], d["y_train"], d["X_val"], d["y_val"],
                   epochs=a.epochs, lr=a.lr, batch_size=a.batch, seed=a.seed)
    train_time = time.time() - t0

    test_loss, test_acc = net.evaluate(d["X_test"], d["y_test"])
    pred = net.predict(d["X_test"])
    cm = confusion_matrix(d["y_test"], pred)
    summary = dict(model="scratch_mlp", sizes=sizes, activation=a.activation, lr=a.lr, batch=a.batch,
                   epochs=a.epochs, params=net.n_params(), train_time_s=train_time,
                   test_acc=test_acc, test_loss=test_loss, val_acc=hist["val_acc"][-1],
                   per_class=per_class_report(cm), top_confusions=top_confusions(cm))
    json.dump(summary, open(f"{a.out}/summary.json", "w"), indent=2)
    json.dump(hist, open(f"{a.out}/history.json", "w"))
    np.save(f"{a.out}/confusion_matrix.npy", cm)
    plot_curves(hist, f"{a.out}/curves.png", f"(scratch MLP, {a.activation}, lr={a.lr})")
    plot_confusion(cm, f"{a.out}/confusion_matrix.png", "Scratch MLP - test set")
    net.save(a.model)
    print(f"\nTEST accuracy {test_acc:.4f}  loss {test_loss:.4f}  time {train_time:.1f}s")
    print("Most confused (true, pred, count):", summary["top_confusions"])
    print(f"Saved model to {a.model} and results to {a.out}/")


if __name__ == "__main__":
    main()
