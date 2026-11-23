"""TensorFlow Lite export for the onboard Raspberry Pi.

Float and INT8-quantized models are produced from the Keras model so the
runtime can run with the same weights that were trained offline.  Requires the
optional TensorFlow toolchain (``requirements-tf.txt``).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from ..config import ModelConfig
from ..models.keras_model import TENSORFLOW_AVAILABLE


@dataclass(frozen=True)
class ExportResult:
    keras_path: Path
    float_path: Path
    int8_path: Path | None

    def as_dict(self) -> dict[str, str | None]:
        return {
            "keras": str(self.keras_path),
            "float_tflite": str(self.float_path),
            "int8_tflite": None if self.int8_path is None else str(self.int8_path),
        }


def keras_from_numpy(model: Any, config: ModelConfig | None = None) -> Any:
    """Create the Keras twin of a trained :class:`NumpyLTCNet` and copy weights."""

    if not TENSORFLOW_AVAILABLE:
        raise RuntimeError("TensorFlow is not installed; pip install -r requirements-tf.txt")
    from ..models.keras_model import build_model

    cfg = config or model.config
    keras_model = build_model(cfg)
    ltc, dense1, dense2, out = keras_model.layers[:4]
    ltc.set_weights([model.ltc.W, model.ltc.U, model.ltc.b])
    dense1.set_weights([model.W1, model.b1])
    dense2.set_weights([model.W2, model.b2])
    out.set_weights([model.W3, model.b3])
    return keras_model


def export_tflite(
    model: Any,
    out_dir: Path | str,
    representative_data: Sequence[np.ndarray] | None = None,
    config: ModelConfig | None = None,
) -> ExportResult:
    """Save a Keras model as ``model.keras``, ``model.tflite`` and INT8 variant."""

    if not TENSORFLOW_AVAILABLE:
        raise RuntimeError(
            "TensorFlow is not installed. Install requirements-tf.txt on the "
            "export machine, or use the NumPy model for simulation only."
        )
    import tensorflow as tf

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg = config or ModelConfig()

    keras_path = out / "ltcnn_model.keras"
    float_path = out / "model.tflite"
    int8_path = out / "model_int8.tflite"
    model.save(keras_path)

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    float_path.write_bytes(converter.convert())

    if representative_data is not None:
        def representative_dataset():
            for sample in representative_data[:200]:
                arr = np.asarray(sample, dtype=np.float32)
                if arr.ndim == 2:
                    arr = arr[None, ...]
                yield [arr]

        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.representative_dataset = representative_dataset
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        converter.inference_input_type = tf.int8
        converter.inference_output_type = tf.int8
        int8_path.write_bytes(converter.convert())
        return ExportResult(keras_path, float_path, int8_path)

    return ExportResult(keras_path, float_path, None)
