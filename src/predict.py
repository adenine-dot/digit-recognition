"""shared model loading + prediction used by the demo and the CLI.
CLI:  python -m src.predict path/to/digit.png [--model scratch|cnn]
"""
import argparse, os
import numpy as np
from PIL import Image
from .mlp_numpy import MLP
from .preprocess import to_mnist

SCRATCH = "models/mlp_scratch.npz"
CNN = "models/cnn.pt"


def available_models():
    out = []
    if os.path.exists(SCRATCH):
        out.append("Scratch MLP (NumPy)")
    if os.path.exists(CNN):
        out.append("CNN (PyTorch)")
    return out


def predict_proba(vec, model_name):
    if model_name.startswith("Scratch"):
        return MLP.load(SCRATCH).predict_proba(vec)[0]
    import torch
    from .torch_models import CNN as CNNNet
    net = CNNNet(28)
    net.load_state_dict(torch.load(CNN, map_location="cpu"))
    net.eval()
    with torch.no_grad():
        return torch.softmax(net(torch.tensor(vec)), 1).numpy()[0]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--model", default="scratch", choices=["scratch", "cnn"])
    a = ap.parse_args()
    vec, _, ok = to_mnist(Image.open(a.image))
    if not ok:
        raise SystemExit("No digit found in the image.")
    p = predict_proba(vec, "Scratch MLP (NumPy)" if a.model == "scratch" else "CNN (PyTorch)")
    print(f"Prediction: {p.argmax()}  (confidence {p.max():.1%})")
    print({i: round(float(x), 3) for i, x in enumerate(p)})
