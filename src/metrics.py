"""metrics implemented with NumPy (confusion matrix, per-class precision/recall/f1)."""
import numpy as np


def confusion_matrix(y_true, y_pred, k=10):
    cm = np.zeros((k, k), dtype=int)
    np.add.at(cm, (y_true, y_pred), 1)       # rows = true class, cols = predicted class
    return cm


def per_class_report(cm):
    tp = np.diag(cm).astype(float)
    precision = tp / np.maximum(cm.sum(axis=0), 1)
    recall = tp / np.maximum(cm.sum(axis=1), 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return {str(i): dict(precision=float(precision[i]), recall=float(recall[i]),
                         f1=float(f1[i]), support=int(cm[i].sum())) for i in range(len(tp))}


def top_confusions(cm, n=5):
    off = cm.copy()
    np.fill_diagonal(off, 0)
    flat = np.dstack(np.unravel_index(np.argsort(-off.ravel())[:n], off.shape))[0]
    return [(int(t), int(p), int(off[t, p])) for t, p in flat]
