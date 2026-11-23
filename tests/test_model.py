import numpy as np

from adaptive_robot.config import ModelConfig
from adaptive_robot.core.ltc import LTCLayer
from adaptive_robot.core.model import NumpyLTCNet


def test_ltc_layer_forward_shape_and_gradient_close_to_numerical():
    rng = np.random.default_rng(0)
    layer = LTCLayer(input_dim=3, units=4, rng=rng)
    x = rng.normal(size=(2, 5, 3))
    h, cache = layer.forward(x, return_cache=True)
    assert h.shape == (2, 4)

    dh = np.zeros((2, 4))
    dh[0, 0] = 1.0
    grads, _ = layer.backward(dh, cache)
    assert grads["W"].shape == layer.W.shape
    assert grads["U"].shape == layer.U.shape

    eps = 1e-5
    original = layer.W.copy()
    layer.W[0, 0] += eps
    plus = layer.forward(x)[0, 0]
    layer.W[0, 0] -= 2 * eps
    minus = layer.forward(x)[0, 0]
    layer.W = original
    numerical = (plus - minus) / (2 * eps)
    assert abs(numerical - grads["W"][0, 0]) < 1e-3


def test_model_training_reduces_loss_and_roundtrips(tmp_path):
    cfg = ModelConfig(ltc_units=8, dense1=6, dense2=4)
    rng = np.random.default_rng(3)
    x = rng.normal(size=(64, cfg.seq_len, cfg.n_features))
    y = (x[:, -1, 0] > 0).astype(float)
    model = NumpyLTCNet(cfg, seed=1)
    before = float(np.mean((model.predict(x) - y) ** 2))
    history = model.fit(x, y, epochs=8, batch_size=16, seed=2)
    after = float(np.mean((model.predict(x) - y) ** 2))
    assert after < before
    assert len(history.epochs) == 8

    path = model.save(tmp_path / "model.npz")
    restored = NumpyLTCNet.load(path)
    np.testing.assert_allclose(restored.predict(x), model.predict(x))
