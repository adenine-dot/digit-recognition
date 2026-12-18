"""library implementations in PyTorch: (1) the same MLP as the scratch version, (2) a small CNN.
example:  python -m src.torch_models --activation relu --lr 0.1 --hidden 128 --epochs 20
"""
import argparse, json, os, time
import numpy as np
import torch
import torch.nn as nn
from .data import load_data
from .metrics import confusion_matrix, per_class_report, top_confusions
from .plotting import plot_curves, plot_confusion

ACT = {"relu": nn.ReLU, "sigmoid": nn.Sigmoid, "tanh": nn.Tanh}


def make_mlp(in_dim, hidden, activation):
    return nn.Sequential(nn.Linear(in_dim, hidden), ACT[activation](), nn.Linear(hidden, 10))


class CNN(nn.Module):
    """conv(16)-pool-conv(32)-pool-flatten-dense(128)-dropout-dense(10)."""
    def __init__(self, side=28):
        super().__init__()
        self.side = side
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2))
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(32 * (side // 4) ** 2, 128), nn.ReLU(),
                                  nn.Dropout(0.3), nn.Linear(128, 10))

    def forward(self, x):
        x = x.view(-1, 1, self.side, self.side)   # accepts flat (N, side*side) input too
        return self.head(self.features(x))


def n_params(m):
    return sum(p.numel() for p in m.parameters())


@torch.no_grad()
def evaluate(model, X, y, dev, bs=2000):
    model.eval()
    loss_sum, preds = 0.0, []
    for i in range(0, len(X), bs):
        out = model(X[i:i + bs].to(dev))
        loss_sum += nn.functional.cross_entropy(out, y[i:i + bs].to(dev), reduction="sum").item()
        preds.append(out.argmax(1).cpu())
    preds = torch.cat(preds)
    return loss_sum / len(X), (preds == y).float().mean().item(), preds.numpy()


def train(model, d, opt, epochs, batch, dev, seed):
    g = torch.Generator().manual_seed(seed)
    Xtr, ytr = d["Xtr"], d["ytr"]
    hist = {k: [] for k in ["train_loss", "val_loss", "train_acc", "val_acc", "epoch_time"]}
    for ep in range(epochs):
        model.train(); t0 = time.time()
        perm = torch.randperm(len(Xtr), generator=g)
        run, correct = 0.0, 0
        for s in range(0, len(Xtr), batch):
            idx = perm[s:s + batch]
            xb, yb = Xtr[idx].to(dev), ytr[idx].to(dev)
            opt.zero_grad()
            out = model(xb)
            loss = nn.functional.cross_entropy(out, yb)
            loss.backward(); opt.step()
            run += loss.item() * len(idx); correct += (out.argmax(1) == yb).sum().item()
        vl, va, _ = evaluate(model, d["Xva"], d["yva"], dev)
        hist["train_loss"].append(run / len(Xtr)); hist["train_acc"].append(correct / len(Xtr))
        hist["val_loss"].append(vl); hist["val_acc"].append(va); hist["epoch_time"].append(time.time() - t0)
        print(f"epoch {ep + 1:3d}/{epochs} train_loss {hist['train_loss'][-1]:.4f} val_loss {vl:.4f} val_acc {va:.4f}", flush=True)
    return hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--activation", default="relu", choices=list(ACT))
    ap.add_argument("--lr", type=float, default=0.1, help="SGD lr for the MLP (matches scratch run)")
    ap.add_argument("--cnn_lr", type=float, default=1e-3, help="Adam lr for the CNN")
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default="results/torch")
    ap.add_argument("--models_dir", default="models")
    a = ap.parse_args()
    if a.quick:                                  # keep smoke-test files away from the real results
        a.out, a.models_dir = "results/quick/torch", "models/quick"
    os.makedirs(a.out, exist_ok=True); os.makedirs(a.models_dir, exist_ok=True)
    torch.manual_seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raw = load_data(a.quick, seed=a.seed)
    t = lambda x, dt: torch.tensor(x, dtype=dt)
    d = dict(Xtr=t(raw["X_train"], torch.float32), ytr=t(raw["y_train"], torch.long),
             Xva=t(raw["X_val"], torch.float32), yva=t(raw["y_val"], torch.long),
             Xte=t(raw["X_test"], torch.float32), yte=t(raw["y_test"], torch.long))
    side, in_dim = raw["img_side"], raw["X_train"].shape[1]

    runs = {
        "torch_mlp": (make_mlp(in_dim, a.hidden, a.activation),
                      lambda m: torch.optim.SGD(m.parameters(), lr=a.lr)),
        "cnn": (CNN(side), lambda m: torch.optim.Adam(m.parameters(), lr=a.cnn_lr)),
    }
    for name, (model, mk_opt) in runs.items():
        model.to(dev)
        print(f"\n=== {name}: {n_params(model):,} parameters on {dev} ===")
        t0 = time.time()
        hist = train(model, d, mk_opt(model), a.epochs, a.batch, dev, a.seed)
        tt = time.time() - t0
        tl, ta, pred = evaluate(model, d["Xte"], d["yte"], dev)
        cm = confusion_matrix(raw["y_test"], pred)
        od = f"{a.out}/{name}"; os.makedirs(od, exist_ok=True)
        summary = dict(model=name, params=n_params(model), train_time_s=tt, test_acc=ta, test_loss=tl,
                       val_acc=hist["val_acc"][-1], epochs=a.epochs, batch=a.batch,
                       per_class=per_class_report(cm), top_confusions=top_confusions(cm))
        json.dump(summary, open(f"{od}/summary.json", "w"), indent=2)
        json.dump(hist, open(f"{od}/history.json", "w"))
        np.save(f"{od}/confusion_matrix.npy", cm)
        plot_curves(hist, f"{od}/curves.png", f"({name})")
        plot_confusion(cm, f"{od}/confusion_matrix.png", f"{name} - test set")
        torch.save(model.cpu().state_dict(), f"{a.models_dir}/{name}.pt")
        print(f"{name}: TEST accuracy {ta:.4f}  loss {tl:.4f}  time {tt:.1f}s")


if __name__ == "__main__":
    main()
