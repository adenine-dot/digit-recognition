"""turn a user drawing / uploaded photo into an MNIST-style 28x28 input.

MNIST digits are white on black, scaled to fit a 20x20 box and centred in 28x28 by centre of
mass. skipping these steps is the #1 reason demos predict garbage.
"""
import numpy as np
from PIL import Image


def _to_gray(img):
    arr = np.asarray(img)
    if arr.ndim == 3:
        if arr.shape[2] == 4:                                    # RGBA -> composite over white
            a = arr[..., 3:4].astype(np.float32) / 255.0
            arr = arr[..., :3].astype(np.float32) * a + 255.0 * (1 - a)
        arr = arr[..., :3].astype(np.float32).mean(axis=2)
    arr = arr.astype(np.float32)
    if arr.max() > 1.5:
        arr = arr / 255.0
    return arr


def to_mnist(img, side=28, box=20):
    """return (vector of shape (1, side*side) float32 in [0,1], image (side, side), ok flag)."""
    g = _to_gray(img)
    border = np.concatenate([g[0], g[-1], g[:, 0], g[:, -1]])
    if np.median(border) > 0.5:                                  # dark ink on light paper -> invert
        g = 1.0 - g
    g = (g - g.min()) / (g.max() - g.min() + 1e-8)
    mask = g > 0.25
    if mask.sum() < 10:                                          # nothing drawn
        return np.zeros((1, side * side), np.float32), np.zeros((side, side), np.float32), False
    ys, xs = np.where(mask)
    crop = g[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = crop.shape
    scale = box / max(h, w)
    nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
    small = np.asarray(Image.fromarray((crop * 255).astype(np.uint8)).resize((nw, nh), Image.LANCZOS),
                       dtype=np.float32) / 255.0
    canvas = np.zeros((side, side), np.float32)
    top, left = (side - nh) // 2, (side - nw) // 2
    canvas[top:top + nh, left:left + nw] = small
    tot = canvas.sum()                                           # centre of mass -> image centre
    cy, cx = (canvas.sum(1) @ np.arange(side)) / tot, (canvas.sum(0) @ np.arange(side)) / tot
    dy, dx = int(round(side / 2 - 0.5 - cy)), int(round(side / 2 - 0.5 - cx))
    dy = max(-top, min(dy, side - top - nh))                     # limit the shift so ink never wraps around
    dx = max(-left, min(dx, side - left - nw))
    canvas = np.roll(canvas, (dy, dx), axis=(0, 1))
    return canvas.reshape(1, -1), canvas, True
