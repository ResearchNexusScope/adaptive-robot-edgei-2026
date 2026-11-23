"""NumPy reference implementation of the LTC-inspired recurrent layer.

Paper eq. 15 (discrete approximation)::

    h_t = tanh(W x_t + U h_{t-1} + b)

The continuous-time analogue is ``dh/dt = -h/tau + f(Wx + Uh + b)``.  The
Keras implementation used for TFLite export lives in ``models/keras_model.py``
and follows the same equations; this module keeps the learning path runnable
without TensorFlow (which is not available on every development machine).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np


@dataclass
class LTCCache:
    """Per-sample forward caches needed by backpropagation through time."""

    x: np.ndarray          # (T, input_dim)
    h_prev: np.ndarray     # (T, units)
    h: np.ndarray          # (T, units)
    pre_activation: np.ndarray  # (T, units)


class LTCLayer:
    """Batched, vectorised LTC layer with analytic BPTT gradients."""

    def __init__(self, input_dim: int, units: int, rng: np.random.Generator):
        self.input_dim = int(input_dim)
        self.units = int(units)
        scale_w = 0.8 / np.sqrt(max(1, self.input_dim))
        scale_u = 0.8 / np.sqrt(max(1, self.units))
        self.W = rng.normal(0.0, scale_w, size=(self.input_dim, self.units))
        self.U = rng.normal(0.0, scale_u, size=(self.units, self.units))
        self.b = np.zeros(self.units, dtype=float)

    @property
    def params(self) -> Dict[str, np.ndarray]:
        return {"W": self.W, "U": self.U, "b": self.b}

    def set_params(self, params: Dict[str, np.ndarray]) -> None:
        self.W = np.asarray(params["W"], dtype=float)
        self.U = np.asarray(params["U"], dtype=float)
        self.b = np.asarray(params["b"], dtype=float)

    def forward(self, x: np.ndarray, return_cache: bool = False):
        """Run a batch of sequences.

        Args:
            x: ``(batch, time, input_dim)`` float array.
            return_cache: keep intermediate states for training.

        Returns:
            Final hidden state ``(batch, units)`` and, optionally, its cache.
        """

        x = np.asarray(x, dtype=float)
        if x.ndim != 3 or x.shape[-1] != self.input_dim:
            raise ValueError(f"expected (batch, time, {self.input_dim}), got {x.shape}")

        batch = x.shape[0]
        h = np.zeros((batch, self.units), dtype=float)
        if not return_cache:
            for t in range(x.shape[1]):
                h = np.tanh(x[:, t, :] @ self.W + h @ self.U + self.b)
            return h

        xs, h_prevs, hs, acts = [], [], [], []
        for t in range(x.shape[1]):
            h_prev = h
            pre = x[:, t, :] @ self.W + h_prev @ self.U + self.b
            h = np.tanh(pre)
            xs.append(x[:, t, :])
            h_prevs.append(h_prev)
            hs.append(h)
            acts.append(pre)
        cache = LTCCache(
            x=np.stack(xs, axis=1),
            h_prev=np.stack(h_prevs, axis=1),
            h=np.stack(hs, axis=1),
            pre_activation=np.stack(acts, axis=1),
        )
        return h, cache

    def backward(self, dh: np.ndarray, cache: LTCCache) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
        """Backpropagate through time.

        Args:
            dh: gradient of the loss w.r.t. the final hidden state, shape
                ``(batch, units)``.
            cache: object returned by :meth:`forward` with ``return_cache=True``.

        Returns:
            Parameter gradients and gradient w.r.t. the initial hidden state.
        """

        dh = np.asarray(dh, dtype=float)
        dW = np.zeros_like(self.W)
        dU = np.zeros_like(self.U)
        db = np.zeros_like(self.b)
        dh_next = dh

        for t in range(cache.h.shape[1] - 1, -1, -1):
            h = cache.h[:, t, :]
            x_t = cache.x[:, t, :]
            h_prev = cache.h_prev[:, t, :]
            da = dh_next * (1.0 - h * h)
            dW += x_t.T @ da
            dU += h_prev.T @ da
            db += da.sum(axis=0)
            dh_next = da @ self.U.T

        grads = {"W": dW, "U": dU, "b": db}
        return grads, dh_next
