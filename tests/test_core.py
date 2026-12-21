import numpy as np
from src.mlp_numpy import MLP, softmax, one_hot
from src.gradcheck import gradient_check
from src.metrics import confusion_matrix, per_class_report
from src.data import load_data
from src.preprocess import to_mnist


def test_softmax_rows_sum_to_one():
    p = softmax(np.random.randn(5, 10) * 50)
    assert np.allclose(p.sum(1), 1) and np.isfinite(p).all()


def test_gradients_match_numerical():
    for act in ("relu", "sigmoid", "tanh"):
        assert gradient_check(act, l2=0.01) < 1e-5


def test_training_learns_and_save_load(tmp_path):
    d = load_data(quick=True)
    net = MLP([64, 32, 10], "relu", seed=1)
    net.fit(d["X_train"], d["y_train"], epochs=15, lr=0.2, verbose=False)
    _, acc = net.evaluate(d["X_test"], d["y_test"])
    assert acc > 0.9
    net.save(tmp_path / "m.npz")
    net2 = MLP.load(tmp_path / "m.npz")
    assert np.allclose(net.predict_proba(d["X_test"]), net2.predict_proba(d["X_test"]), atol=1e-6)


def test_confusion_and_report():
    y = np.array([0, 1, 1, 2]); p = np.array([0, 1, 2, 2])
    cm = confusion_matrix(y, p, 3)
    assert cm.trace() == 3 and cm[1, 2] == 1
    assert per_class_report(cm)["2"]["recall"] == 1.0


def _drawing(polarity_white_on_black, offset=(0, 0)):
    img = np.zeros((280, 280), np.uint8)
    img[60 + offset[0]:220 + offset[0], 120 + offset[1]:150 + offset[1]] = 255   # a thick "1"
    return img if polarity_white_on_black else 255 - img


def test_preprocess_shape_range_centering_and_polarity():
    a, _, ok_a = to_mnist(_drawing(True))
    b, _, ok_b = to_mnist(_drawing(False))            # black ink on white paper
    c, _, _ = to_mnist(_drawing(True, (-20, 30)))     # same digit, shifted
    assert ok_a and ok_b and a.shape == (1, 784) and 0 <= a.min() and a.max() <= 1
    assert np.allclose(a, b, atol=1e-3)               # polarity handled
    assert np.allclose(a, c, atol=0.05)               # position invariant
    img = a.reshape(28, 28)
    ys, xs = np.nonzero(img); assert 3 <= ys.min() and ys.max() <= 24


def test_preprocess_blank_canvas():
    _, _, ok = to_mnist(np.zeros((280, 280, 3), np.uint8))
    assert not ok
