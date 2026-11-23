"""Optional TensorFlow/Keras implementation used for TFLite deployment.

The architecture is the one from ``legacy/train.py`` (Eq. 15 in the paper).
TensorFlow is deliberately an optional dependency: training/simulation work
with the NumPy implementation, while this module is used on the build machine
that produces ``model.tflite`` and ``model_int8.tflite`` for the Raspberry Pi.
"""

from __future__ import annotations

from typing import Any, Dict

from ..config import ModelConfig

try:  # pragma: no cover - depends on the host environment
    import tensorflow as tf
    from tensorflow.keras import layers, models

    TENSORFLOW_AVAILABLE = True
except ImportError:  # pragma: no cover
    tf = None  # type: ignore[assignment]
    layers = None  # type: ignore[assignment]
    models = None  # type: ignore[assignment]
    TENSORFLOW_AVAILABLE = False


if TENSORFLOW_AVAILABLE:

    class LTCLayer(layers.Layer):
        """TFLite-friendly discrete LTC layer (unrolled, fixed input length)."""

        def __init__(self, units: int, **kwargs: Any):
            super().__init__(**kwargs)
            self.units = int(units)

        def build(self, input_shape: Any) -> None:
            self.W = self.add_weight(
                shape=(input_shape[-1], self.units),
                initializer="random_normal",
                trainable=True,
                name="ltc_W",
            )
            self.U = self.add_weight(
                shape=(self.units, self.units),
                initializer="random_normal",
                trainable=True,
                name="ltc_U",
            )
            self.b = self.add_weight(
                shape=(self.units,), initializer="zeros", trainable=True, name="ltc_b"
            )
            super().build(input_shape)

        def call(self, inputs: Any) -> Any:
            h = tf.zeros((tf.shape(inputs)[0], self.units))
            for t in range(inputs.shape[1]):
                x_t = inputs[:, t, :]
                h = tf.tanh(tf.matmul(x_t, self.W) + tf.matmul(h, self.U) + self.b)
            return h

        def get_config(self) -> Dict[str, Any]:
            config = super().get_config()
            config.update({"units": self.units})
            return config

    def build_model(config: ModelConfig | Dict[str, Any] | None = None):
        """Build and compile the LTCNN from the paper."""

        cfg = config or ModelConfig()
        if not isinstance(cfg, ModelConfig):
            cfg = ModelConfig(**cfg)
        model = models.Sequential([
            LTCLayer(cfg.ltc_units, input_shape=(cfg.seq_len, cfg.n_features)),
            layers.Dense(cfg.dense1, activation="relu"),
            layers.Dense(cfg.dense2, activation="relu"),
            layers.Dense(1),
        ])
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=cfg.lr),
            loss="mse",
            metrics=["mae"],
        )
        return model

else:  # pragma: no cover

    class LTCLayer:  # type: ignore[no-redef]
        def __init__(self, *_args: Any, **_kwargs: Any):
            raise RuntimeError("TensorFlow is not installed; pip install -r requirements-tf.txt")

    def build_model(*_args: Any, **_kwargs: Any):  # type: ignore[misc]
        raise RuntimeError("TensorFlow is not installed; pip install -r requirements-tf.txt")
