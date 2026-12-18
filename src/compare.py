"""build the final comparison table: scratch MLP vs PyTorch MLP vs CNN.
run after train_scratch and torch_models:  python -m src.compare
"""
import json, os
import pandas as pd

PATHS = {"Scratch MLP (NumPy)": "results/scratch/summary.json",
         "PyTorch MLP": "results/torch/torch_mlp/summary.json",
         "CNN (PyTorch)": "results/torch/cnn/summary.json"}

rows = []
for name, p in PATHS.items():
    if os.path.exists(p):
        s = json.load(open(p))
        rows.append({"Model": name, "Parameters": s["params"], "Val acc": s["val_acc"],
                     "Test acc": s["test_acc"], "Test loss": s["test_loss"], "Train time (s)": s["train_time_s"]})
df = pd.DataFrame(rows)
os.makedirs("results", exist_ok=True)
df.to_csv("results/comparison.csv", index=False)
open("results/comparison.md", "w").write(df.to_markdown(index=False, floatfmt=".4f"))
open("results/comparison.tex", "w").write(df.to_latex(index=False, float_format="%.4f"))
print(df.to_markdown(index=False, floatfmt=".4f"))
