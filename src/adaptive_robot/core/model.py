"""NumPy LTC -> dense control network with full training support.

This mirrors the Keras architecture in ``legacy/train.py``::

    LTCLayer -> Dense(relu) -> Dense(relu) -> Dense(linear)

and adds the pieces needed for a maintainable project: deterministic seeded
initialisation, analytic gradients, early stopping, metrics history and model
serialisation.  TensorFlow is optional; use ``models.keras_model`` when it is
available to export TFLite for the Raspberry Pi.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..config import ModelConfig, TrainConfig
from .ltc import LTCCache, LTCLayer

if TYPE_CHECKING:  # no runtime import: keeps the legacy predict path dependency-free
    from ..sim.adaptive import OnlineTerrainAdapter
    from ..sim.protocol import TerrainCondition


@dataclass
class EpochStats:
    epoch: int
    loss: float
    val_loss: Optional[float] = None
    val_mae: Optional[float] = None

    def as_dict(self) -> Dict[str, Any]:
        return {
            "epoch": self.epoch,
            "loss": round(float(self.loss), 6),
            "val_loss": None if self.val_loss is None else round(float(self.val_loss), 6),
            "val_mae": None if self.val_mae is None else round(float(self.val_mae), 6),
        }


@dataclass
class TrainingHistory:
    epochs: List[EpochStats] = field(default_factory=list)
    best_epoch: int = 0
    best_val_loss: float = float("inf")

    def as_dict(self) -> Dict[str, Any]:
        return {
            "epochs": [e.as_dict() for e in self.epochs],
            "best_epoch": self.best_epoch,
            "best_val_loss": round(float(self.best_val_loss), 6),
        }


class NumpyLTCNet:
    """Small, dependency-light network used for training and simulation."""

    def __init__(self, config: ModelConfig, seed: int = 42):
        self.config = config
        self.rng = np.random.default_rng(seed)
        self.ltc = LTCLayer(config.n_features, config.ltc_units, self.rng)
        self.W1 = self._he(config.ltc_units, config.dense1)
        self.b1 = np.zeros(config.dense1)
        self.W2 = self._he(config.dense1, config.dense2)
        self.b2 = np.zeros(config.dense2)
        self.W3 = self._he(config.dense2, 1)
        self.b3 = np.array([0.50], dtype=float)
        self.hidden_state: Optional[np.ndarray] = None

    def _he(self, fan_in: int, fan_out: int) -> np.ndarray:
        return self.rng.normal(0.0, np.sqrt(2.0 / max(1, fan_in)), size=(fan_in, fan_out))

    def reset_state(self) -> None:
        """Reset the internal continuous hidden state to zero/uninitialized."""
        self.hidden_state = None

    def initial_state(self, batch_size: int = 1) -> np.ndarray:
        """Return zero initial hidden state for the LTC recurrent layer."""
        return self.ltc.initial_state(batch_size=batch_size)

    def step(self, x: np.ndarray, dt: Optional[float] = None) -> float:
        """Advance the continuous-time network by one step using internal state tracking."""
        x_arr = np.asarray(x, dtype=float)
        if x_arr.ndim == 1:
            x_arr = x_arr[None, :]
        if self.hidden_state is None:
            self.hidden_state = self.initial_state(batch_size=x_arr.shape[0])
        self.hidden_state = self.ltc.step(x_arr, self.hidden_state, dt=dt)
        z1 = self.hidden_state @ self.W1 + self.b1
        a1 = np.maximum(z1, 0.0)
        z2 = a1 @ self.W2 + self.b2
        a2 = np.maximum(z2, 0.0)
        out = (a2 @ self.W3 + self.b3).reshape(-1)
        return float(out[0])

    def step_stateful(
        self,
        x: np.ndarray,
        h_prev: Optional[np.ndarray] = None,
        dt: Optional[float] = None,
    ) -> Tuple[float, np.ndarray]:
        """Advance continuous-time network given explicit previous hidden state."""
        x_arr = np.asarray(x, dtype=float)
        if x_arr.ndim == 1:
            x_arr = x_arr[None, :]
        if h_prev is None:
            h_prev = self.initial_state(batch_size=x_arr.shape[0])
        h_next = self.ltc.step(x_arr, h_prev, dt=dt)
        z1 = h_next @ self.W1 + self.b1
        a1 = np.maximum(z1, 0.0)
        z2 = a1 @ self.W2 + self.b2
        a2 = np.maximum(z2, 0.0)
        out = (a2 @ self.W3 + self.b3).reshape(-1)
        return float(out[0]), h_next

    # ------------------------------------------------------------------ forward
    def _forward_batch(self, x: np.ndarray, return_cache: bool = False):
        h, cache = self.ltc.forward(x, return_cache=True)
        z1 = h @ self.W1 + self.b1
        a1 = np.maximum(z1, 0.0)
        z2 = a1 @ self.W2 + self.b2
        a2 = np.maximum(z2, 0.0)
        out = (a2 @ self.W3 + self.b3).reshape(-1)
        if not return_cache:
            return out
        return out, (cache, z1, a1, z2, a2, h)

    def predict(
        self,
        x: np.ndarray,
        condition: Optional["TerrainCondition"] = None,
        adapter: Optional["OnlineTerrainAdapter"] = None,
    ) -> np.ndarray:
        """Continuous network output, optionally biased by a terrain adapter.

        When BOTH ``condition`` and ``adapter`` are supplied, the adapter's
        ``bias(condition)`` is added to the continuous network output BEFORE any
        downstream command mapping (the mapper lives in ``sim.controller``).
        If either argument is ``None`` the legacy path runs verbatim, so the
        returned array is bit-identical to the pre-adapter implementation.
        Adapter state is never stored on the model, so save/load is unchanged.
        """

        x = np.asarray(x, dtype=float)
        if x.ndim == 2:
            x = x[None, ...]
        out = self._forward_batch(x)
        if condition is not None and adapter is not None:
            out = out + float(adapter.bias(condition))
        return out

    # ---------------------------------------------------------------- backward
    def _loss_grads(self, x: np.ndarray, y: np.ndarray):
        y = np.asarray(y, dtype=float).reshape(-1)
        pred, (cache, z1, a1, z2, a2, h) = self._forward_batch(x, return_cache=True)
        n = max(1, y.size)
        diff = pred - y
        loss = float(np.mean(diff * diff))
        mae = float(np.mean(np.abs(diff)))

        d_out = ((2.0 / n) * diff).reshape(-1, 1)
        gW3 = a2.T @ d_out
        gb3 = np.array([d_out.sum()])
        da2 = d_out @ self.W3.T
        dz2 = da2 * (z2 > 0)
        gW2 = a1.T @ dz2
        gb2 = dz2.sum(axis=0)
        da1 = dz2 @ self.W2.T
        dz1 = da1 * (z1 > 0)
        gW1 = h.T @ dz1
        gb1 = dz1.sum(axis=0)
        dh = dz1 @ self.W1.T
        g_ltc, _ = self.ltc.backward(dh, cache)

        grads = {
            "ltc": g_ltc,
            "W1": gW1, "b1": gb1,
            "W2": gW2, "b2": gb2,
            "W3": gW3, "b3": gb3,
        }
        return loss, mae, grads

    def _apply(self, grads: Dict[str, Any], lr: float) -> None:
        self.ltc.set_params({
            name: self.ltc.params[name] - lr * grad
            for name, grad in grads["ltc"].items()
        })
        self.W1 -= lr * grads["W1"]
        self.b1 -= lr * grads["b1"]
        self.W2 -= lr * grads["W2"]
        self.b2 -= lr * grads["b2"]
        self.W3 -= lr * grads["W3"]
        self.b3 -= lr * grads["b3"]

    # ------------------------------------------------------------------ training
    def fit(
        self,
        x: np.ndarray,
        y: np.ndarray,
        *,
        epochs: Optional[int] = None,
        batch_size: Optional[int] = None,
        lr: Optional[float] = None,
        validation_data: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        early_stopping_patience: int = 0,
        seed: Optional[int] = None,
        verbose: bool = False,
    ) -> TrainingHistory:
        """Train with mini-batch gradient descent and optional early stopping."""

        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1)
        cfg = TrainConfig()
        epochs = int(epochs if epochs is not None else cfg.epochs)
        batch_size = int(batch_size if batch_size is not None else cfg.batch_size)
        lr = float(lr if lr is not None else self.config.lr)
        seed_value = int(seed) if seed is not None else self.config.ltc_units * 1000 + epochs
        rng = np.random.default_rng(seed_value)

        history = TrainingHistory()
        best_weights = self._weights()
        wait = 0
        for epoch in range(1, epochs + 1):
            order = rng.permutation(len(x))
            total = 0.0
            for start in range(0, len(order), batch_size):
                idx = order[start:start + batch_size]
                _, _, grads = self._loss_grads(x[idx], y[idx])
                self._apply(grads, lr)
                total += float(np.mean((self.predict(x[idx]) - y[idx]) ** 2)) * len(idx)
            loss = total / len(x)
            stats = EpochStats(epoch=epoch, loss=loss)
            if validation_data is not None:
                xv, yv = validation_data
                pred = self.predict(xv)
                stats.val_loss = float(np.mean((pred - np.asarray(yv)) ** 2))
                stats.val_mae = float(np.mean(np.abs(pred - np.asarray(yv))))
                if stats.val_loss < history.best_val_loss - 1e-9:
                    history.best_val_loss = stats.val_loss
                    history.best_epoch = epoch
                    best_weights = self._weights()
                    wait = 0
                else:
                    wait += 1
            history.epochs.append(stats)
            if verbose and (epoch % 10 == 0 or epoch == 1):
                print(f"epoch {epoch:3d} loss={loss:.5f} val={stats.val_loss}")

            if early_stopping_patience and wait >= early_stopping_patience:
                self._set_weights(best_weights)
                break
        if validation_data is not None:
            self._set_weights(best_weights)
        return history

    # ------------------------------------------------------------ serialisation
    def _weights(self) -> Dict[str, np.ndarray]:
        return {
            "ltc.W": self.ltc.W.copy(), "ltc.U": self.ltc.U.copy(), "ltc.b": self.ltc.b.copy(),
            "W1": self.W1.copy(), "b1": self.b1.copy(),
            "W2": self.W2.copy(), "b2": self.b2.copy(),
            "W3": self.W3.copy(), "b3": self.b3.copy(),
        }

    def _set_weights(self, weights: Dict[str, np.ndarray]) -> None:
        self.ltc.set_params({"W": weights["ltc.W"], "U": weights["ltc.U"], "b": weights["ltc.b"]})
        self.W1 = weights["W1"].copy()
        self.b1 = weights["b1"].copy()
        self.W2 = weights["W2"].copy()
        self.b2 = weights["b2"].copy()
        self.W3 = weights["W3"].copy()
        self.b3 = weights["b3"].copy()

    def save(self, path: Path | str) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = self._weights()
        np.savez_compressed(path, **arrays)
        meta = {
            "config": self.config.__dict__,
            "weights": sorted(arrays),
            "framework": "numpy",
        }
        path.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path | str) -> "NumpyLTCNet":
        path = Path(path)
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        model = cls(ModelConfig(**meta["config"]))
        with np.load(path) as data:
            model._set_weights({k: data[k] for k in meta["weights"]})
        return model
