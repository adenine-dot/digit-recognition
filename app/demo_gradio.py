"""draw-a-digit demo.  run from the repo root:  python app/demo_gradio.py
train first (python -m src.train_scratch ; python -m src.torch_models)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.preprocess import to_mnist
from src.predict import available_models, predict_proba

MODELS = available_models()
if not MODELS:
    raise SystemExit("No trained models found in models/. Train first (see README).")


def _extract(img):
    if img is None:
        return None
    if isinstance(img, dict):                       # gradio >= 5 sketchpad/imageeditor output
        img = img.get("composite")
    return img


def classify(img, model_name):
    img = _extract(img)
    if img is None:
        return None, None, "Draw or upload a digit first."
    vec, processed, ok = to_mnist(np.asarray(img))
    if not ok:
        return None, None, "No digit detected - draw bigger/darker strokes."
    p = predict_proba(vec, model_name)
    fig, ax = plt.subplots(figsize=(4.5, 2.6))
    ax.bar(range(10), p); ax.set(xticks=range(10), ylim=(0, 1.08), xlabel="digit", ylabel="probability")
    fig.tight_layout()
    label = f"Prediction: {int(p.argmax())}   (confidence {p.max():.1%})"
    big = np.kron(processed, np.ones((8, 8)))           # enlarge 28x28 so it is visible on screen
    big = (big * 255).astype(np.uint8)
    plt.close(fig)
    return big, fig, label


with gr.Blocks(title="Handwritten Digit Recognition") as demo:
    gr.Markdown("# Handwritten digit recognition\nDraw a single digit (or upload a photo), choose a model, press Predict. "
                "The processed 28x28 image shows exactly what the network sees.\n\n*Educational demo trained on MNIST.*")
    model = gr.Dropdown(MODELS, value=MODELS[0], label="Model")
    with gr.Tabs():
        with gr.Tab("Draw"):
            gr.Markdown("Click the **brush icon** on the left of the pad, then draw.")
            sketch = gr.Sketchpad(label="Draw a digit", type="numpy", canvas_size=(400, 400),
                                  brush=gr.Brush(default_size=28, colors=["#000000"], color_mode="fixed"))
            b1 = gr.Button("Predict", variant="primary")
        with gr.Tab("Upload"):
            up = gr.Image(label="Upload image of a digit", type="numpy")
            b2 = gr.Button("Predict upload", variant="primary")
    with gr.Row():
        proc = gr.Image(label="Preprocessed 28x28 input", image_mode="L", width=200, height=200)
        plot = gr.Plot(label="Class probabilities")
    out = gr.Textbox(label="Result")
    b1.click(classify, [sketch, model], [proc, plot, out])
    b2.click(classify, [up, model], [proc, plot, out])

if __name__ == "__main__":
    demo.launch()
