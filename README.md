# Handwritten Digit Recognition with Neural Networks
**CS-344L Artificial Intelligence Lab - Semester Project, Group 07 - Air University Islamabad (Fall 2026)**

Recognise handwritten digits (MNIST) with
1. an **MLP written from scratch in NumPy** (forward pass, backpropagation, mini-batch gradient descent), and
2. the same MLP plus a **small CNN in PyTorch**,

with a hyper-parameter study (learning rate x activation function, hidden units), diagnostics
(loss curves, confusion matrix, per-class metrics, misclassified examples, learned weights) and a
**draw-a-digit demo** (Gradio).

## Results (test set, seed 0)
| Model | Parameters | Test accuracy |
|---|---|---|
| Scratch MLP (NumPy) | 101,770 | 98.00% |
| PyTorch MLP | 101,770 | 98.01% |
| CNN (PyTorch) | 206,922 | 99.32% |

Trained models are already in `models/`, so the demo runs right after installing: `python app/demo_gradio.py`
(click the brush icon, draw a digit, press Predict).

## Install
Use Python 3.10 to 3.12.

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
MNIST is downloaded automatically on first run into `data/` (needs internet once).

## Run
```bash
python -m src.gradcheck                    # numerical gradient check of backprop
python -m pytest -q                        # unit tests
python -m src.train_scratch --activation relu --lr 0.1 --hidden 128 --epochs 30   # scratch MLP -> models/mlp_scratch.npz
python -m src.experiments --epochs 15      # lr x activation grid + hidden-unit study -> results/experiments/
python -m src.torch_models --epochs 30     # PyTorch MLP + CNN -> models/*.pt
python -m src.compare                      # final comparison table -> results/comparison.*
python -m src.visualize                    # bonus: weights + misclassified digits
python -m src.robustness                   # shifted digits + demo preprocessing accuracy
python app/demo_gradio.py                  # draw-a-digit demo at http://127.0.0.1:7860
./run_all.sh                               # everything except the demo (windows: run_all.bat)
```
Add `--quick` to `train_scratch`, `experiments`, `torch_models`, `visualize` for a seconds-long smoke test
on scikit-learn's 8x8 digits (pipeline check only, saved under `results/quick/`).

## Repository layout
| Path | Purpose |
|---|---|
| `src/mlp_numpy.py` | From-scratch MLP: He/Xavier init, ReLU/sigmoid/tanh, softmax + cross-entropy, backprop, SGD, save/load |
| `src/gradcheck.py` | Analytic vs. finite-difference gradients |
| `src/train_scratch.py` | Train one scratch model, produce curves / confusion matrix / report |
| `src/experiments.py` | Experiment grids, CSV + Markdown + LaTeX tables, plots |
| `src/torch_models.py` | PyTorch MLP (same architecture) and CNN |
| `src/compare.py` | Scratch vs PyTorch MLP vs CNN table |
| `src/preprocess.py` | Converts drawings/photos to MNIST format (invert, crop, 20x20, centre by mass) |
| `src/visualize.py` | Bonus visualisations |
| `app/demo_gradio.py` | Draw / upload demo |
| `src/robustness.py` | Accuracy on shifted digits and on demo-style input |
| `report/` | IEEE LaTeX report (`main.tex`, `main.pdf`, `figures/`). On Overleaf upload this folder only. After a new run, copy new tables/plots into `figures/` |
| `docs/VIVA_PREP.md` | Questions each member must be able to answer |

## Dataset and citations
- MNIST: Y. LeCun, L. Bottou, Y. Bengio, P. Haffner, "Gradient-based learning applied to document recognition", Proc. IEEE 86(11), 1998. http://yann.lecun.com/exdb/mnist/
- Libraries: NumPy, Matplotlib, pandas, scikit-learn, PyTorch/torchvision, Gradio.

## Generative-AI declaration
An AI assistant (Claude, Anthropic) generated the project code, ran the reported experiments and drafted the
report. The members are responsible for reviewing and re-running the work and for being able to explain it.

## Team
| Member | Part |
|---|---|
| Adina Shafqat (241842) | From-scratch NumPy neural network, gradient check, unit tests, scratch results |
| Anna | Hyper-parameter experiments, weight and misclassified-digit visualisations |
| Hania | PyTorch MLP and CNN, model comparison |
| Danial | Draw-a-digit demo, preprocessing test, robustness test, report, viva notes |

> Educational project. Not for use in financial, legal or identity-verification workflows.
