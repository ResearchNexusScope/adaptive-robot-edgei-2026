"""Genuine Liquid Time-Constant (LTC) model — Hasani et al. 2021, simplified form.

This is a *true* liquid time-constant recurrent model, not a fixed-tau leaky
integrator.  Each unit i obeys the continuous-time ODE (paper Eq. 1,
"Liquid Time-constant Networks", AAAI 2021, arXiv:2006.04439):

    dx_i/dt = -[ 1/tau_i + f_i(x, I, t, theta) ] * x_i
              + f_i(x, I, t, theta) * A_i

with per-unit fixed time constant ``tau_i``, per-unit output-control bias
(reversal potential) ``A_i``, and a sigmoidal synaptic nonlinearity

    f_i(x, I, theta) = sigmoid( (W x)_i + (U x_hidden)_i + b_i ),   0 < f_i < 1

where ``W`` maps external input into the unit, ``U`` is recurrent coupling and
``b`` is a bias.  Because ``f`` depends on both the current input ``I`` and the
hidden state ``x``, the **system time constant is input-dependent** ("liquid"):

    tau_sys_i = tau_i / (1 + tau_i * f_i(x, I, theta))
              = 1 / (1/tau_i + f_i(x, I, theta))                     (paper prose)

    tau_i/(1 + tau_i)  <=  tau_sys_i  <=  tau_i       (since 0 < f_i < 1)

so every unit is always at least as fast as its base ``tau_i``.  Stronger
coupling speeds a unit up exactly when it raises ``f``; arbitrary signed ``W``
or saturation can prevent or reverse that.  Bounds are exact-arithmetic;
floating point may sit on an endpoint.  This is precisely the liquid
input-dependence that is missing from fixed-tau recurrent layers — note the
repo's own ``core.ltc.LTCLayer`` is a *tanh* RNN (``h=tanh(Wx+Uh+b)``), not a
liquid layer, and the fixed-tau variant on the reviewed feature branch is
likewise not genuinely liquid (see GitHub issue #1).

Discretization.  ``integrator="fused"`` (default) uses the paper's own fused
explicit/implicit Euler solver (paper ``FusedStep`` / closed form Eq. 4;
Eq. 3 is the implicit precursor ``x_{t+1}=x_t+dt(-(1/tau+f)x_{t+1}+fA)``):

    x_{t+1} = ( x_t + dt * f * A ) / ( 1 + dt * (1/tau + f) )        (paper Eq. 4)

``integrator="euler"`` is explicit Euler; ``integrator="rk4"`` is classic
Runge-Kutta 4 on the ODE.  ``dt`` is the external timestep per ``step``;
``substeps`` subdivides it (``Delta_t = dt / substeps``).

Scope / honesty.  This module is a faithful, dependency-light NumPy
implementation of the *simplified* LTC ODE.  The official reference
implementation is ``ncps.torch.LTC`` (already used in this repo's Wave-7
benchmark as ``ltc_ncp``); it uses a richer conductance-based biological form
(``gleak``/``vleak``/``cm``/``erev`` synapses + ``ode_unfolds``), not a
semi-implicit special case of this simplified equation.  This class does **not**
claim any performance advantage.  ``fit_readout`` trains *only* a linear output
readout on top of a fixed random liquid reservoir (like an echo-state network)
by ridge regression on the pre-readout activation; it is not
backpropagation-through-time of the liquid dynamics, and with
``output_mode="tanh"`` the ridge fit is not exactly optimal for the final
``tanh``.  ``f`` here is a plain ``sigmoid(Wx + Uh + b)``; the paper allows
richer ``f`` and sparse wirings.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np


def _sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerically safe logistic sigmoid.

    Range is (0, 1) in exact arithmetic. Clipping the input to +-60 prevents
    ``exp`` overflow, but IEEE-754 rounding can still return exactly 0.0 or 1.0
    at extreme magnitudes; non-finite inputs are not sanitised here.
    """

    z = np.clip(np.asarray(z, dtype=float), -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-z))


@dataclass
class LiquidTimeConstantCell:
    """A bank of ``units`` genuine LTC neurons (paper Eq. 1).

    Stateless cell: holds parameters; caller threads the hidden state.
    """

    input_dim: int
    units: int
    tau: np.ndarray            # (units,) base time constant per unit, > 0
    W: np.ndarray              # (input_dim, units) input synapse weights
    U: np.ndarray              # (units, units) recurrent synapse weights
    b: np.ndarray              # (units,) synapse bias
    A: np.ndarray              # (units,) output-control bias / reversal potential
    dt: float = 0.1            # external timestep per `step`
    substeps: int = 1          # subdivisions per external step (Delta_t = dt/substeps)
    integrator: str = "fused"  # "fused" (paper Eq.4) | "euler" | "rk4"

    def __post_init__(self) -> None:
        self.input_dim = int(self.input_dim)
        self.units = int(self.units)
        self.tau = np.asarray(self.tau, dtype=float).reshape(self.units)
        self.W = np.asarray(self.W, dtype=float).reshape(self.input_dim, self.units)
        self.U = np.asarray(self.U, dtype=float).reshape(self.units, self.units)
        self.b = np.asarray(self.b, dtype=float).reshape(self.units)
        self.A = np.asarray(self.A, dtype=float).reshape(self.units)
        if np.any(self.tau <= 0.0) or not np.all(np.isfinite(self.tau)):
            raise ValueError("tau must be strictly positive and finite")
        if not np.isfinite(self.dt) or self.dt <= 0.0:
            raise ValueError("dt must be strictly positive and finite")
        if not (np.all(np.isfinite(self.W)) and np.all(np.isfinite(self.U))
                and np.all(np.isfinite(self.b)) and np.all(np.isfinite(self.A))):
            raise ValueError("W, U, b, A must all be finite")
        substeps = int(self.substeps)
        if substeps < 1 or substeps != self.substeps:
            raise ValueError("substeps must be an integer >= 1")
        self.substeps = substeps
        if self.integrator not in {"fused", "euler", "rk4"}:
            raise ValueError(f"unknown integrator {self.integrator!r}")

    @classmethod
    def build(
        cls,
        input_dim: int,
        units: int,
        rng: np.random.Generator,
        *,
        tau: float = 1.0,
        dt: float = 0.1,
        substeps: int = 1,
        integrator: str = "fused",
        recurrent_scale: float = 0.5,
        reversal: float = 1.0,
    ) -> "LiquidTimeConstantCell":
        """Deterministically initialise a cell from a NumPy generator."""

        input_dim = int(input_dim)
        units = int(units)
        scale_w = 1.0 / np.sqrt(max(1, input_dim))
        scale_u = recurrent_scale / np.sqrt(max(1, units))
        W = rng.normal(0.0, scale_w, size=(input_dim, units))
        U = rng.normal(0.0, scale_u, size=(units, units))
        np.fill_diagonal(U, 0.0)  # no self-coupling by default
        b = np.zeros(units, dtype=float)
        A = np.full(units, float(reversal), dtype=float)
        tau_arr = np.full(units, float(tau), dtype=float)
        return cls(
            input_dim=input_dim,
            units=units,
            tau=tau_arr,
            W=W,
            U=U,
            b=b,
            A=A,
            dt=float(dt),
            substeps=substeps,
            integrator=integrator,
        )

    # -- dynamics -----------------------------------------------------------
    @property
    def leak(self) -> np.ndarray:
        """Base leakage 1/tau per unit."""

        return 1.0 / self.tau

    def synaptic_activation(self, hidden: np.ndarray, x: np.ndarray) -> np.ndarray:
        """f in (0,1): sigmoid(Wx + Uh + b). `x` is current external input."""

        hidden = np.asarray(hidden, dtype=float).reshape(self.units)
        x = np.asarray(x, dtype=float).reshape(self.input_dim)
        return _sigmoid(x @ self.W + hidden @ self.U + self.b)

    def effective_time_constant(self, hidden: np.ndarray, x: np.ndarray) -> np.ndarray:
        """Liquid time constant tau_sys = tau / (1 + tau f) per unit."""

        f = self.synaptic_activation(hidden, x)
        return self.tau / (1.0 + self.tau * f)

    def dh_dt(self, hidden: np.ndarray, x: np.ndarray) -> np.ndarray:
        """Continuous-time derivative dx/dt (paper Eq. 1)."""

        hidden = np.asarray(hidden, dtype=float).reshape(self.units)
        f = self.synaptic_activation(hidden, x)
        return -(self.leak + f) * hidden + f * self.A

    # -- one update ---------------------------------------------------------
    def fused_step(self, hidden: np.ndarray, x: np.ndarray, dt: float) -> np.ndarray:
        """One paper Eq. 3 fused explicit/implicit Euler update."""

        hidden = np.asarray(hidden, dtype=float).reshape(self.units)
        f = self.synaptic_activation(hidden, x)
        numerator = hidden + dt * f * self.A
        denominator = 1.0 + dt * (self.leak + f)
        return numerator / denominator

    def _euler(self, hidden: np.ndarray, x: np.ndarray, dt: float) -> np.ndarray:
        return hidden + dt * self.dh_dt(hidden, x)

    def _rk4(self, hidden: np.ndarray, x: np.ndarray, dt: float) -> np.ndarray:
        k1 = self.dh_dt(hidden, x)
        k2 = self.dh_dt(hidden + 0.5 * dt * k1, x)
        k3 = self.dh_dt(hidden + 0.5 * dt * k2, x)
        k4 = self.dh_dt(hidden + dt * k3, x)
        return hidden + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    def step(self, hidden: np.ndarray, x: np.ndarray, dt: Optional[float] = None) -> np.ndarray:
        """Advance one external timestep, splitting into ``substeps`` substeps."""

        h = np.asarray(hidden, dtype=float).reshape(self.units).copy()
        total_dt = self.dt if dt is None else float(dt)
        if not np.isfinite(total_dt) or total_dt <= 0.0:
            raise ValueError("dt must be strictly positive and finite")
        sub_dt = total_dt / self.substeps
        advance = {"fused": self.fused_step, "euler": self._euler, "rk4": self._rk4}[self.integrator]
        for _ in range(self.substeps):
            h = advance(h, x, sub_dt)
        return h

    def initial_state(self, value: float = 0.0) -> np.ndarray:
        return np.full(self.units, float(value), dtype=float)


@dataclass
class LiquidTimeConstantNetwork:
    """Sequence model: an LTC reservoir + trained linear output readout.

    The liquid cell parameters are fixed after construction; only
    ``W_out``/``b_out`` are fitted (by ridge regression in :meth:`fit_readout`).
    """

    cell: LiquidTimeConstantCell
    output_dim: int
    W_out: np.ndarray            # (units, output_dim)
    b_out: np.ndarray            # (output_dim,)
    output_mode: str = "linear"  # "linear" | "tanh"
    _hidden: np.ndarray = None   # type: ignore[assignment]

    def __post_init__(self) -> None:
        self.output_dim = int(self.output_dim)
        self.W_out = np.asarray(self.W_out, dtype=float).reshape(self.cell.units, self.output_dim)
        self.b_out = np.asarray(self.b_out, dtype=float).reshape(self.output_dim)
        if self.output_mode not in {"linear", "tanh"}:
            raise ValueError(f"unknown output_mode {self.output_mode!r}")
        self._hidden = self.cell.initial_state()

    @classmethod
    def build(
        cls,
        input_dim: int,
        units: int,
        output_dim: int,
        *,
        seed: int = 0,
        output_mode: str = "linear",
        **cell_kwargs,
    ) -> "LiquidTimeConstantNetwork":
        rng = np.random.default_rng(seed)
        cell = LiquidTimeConstantCell.build(input_dim, units, rng, **cell_kwargs)
        W_out = np.zeros((units, int(output_dim)), dtype=float)
        b_out = np.zeros(int(output_dim), dtype=float)
        return cls(cell=cell, output_dim=int(output_dim), W_out=W_out, b_out=b_out, output_mode=output_mode)

    def reset(self, value: float = 0.0) -> None:
        self._hidden = self.cell.initial_state(value)

    @property
    def hidden(self) -> np.ndarray:
        return self._hidden.copy()

    def _readout(self, h: np.ndarray) -> np.ndarray:
        y = h @ self.W_out + self.b_out
        return np.tanh(y) if self.output_mode == "tanh" else y

    def step(self, x: np.ndarray, dt: Optional[float] = None) -> np.ndarray:
        """Advance one timestep with external input `x`, return output."""

        self._hidden = self.cell.step(self._hidden, np.asarray(x, dtype=float), dt=dt)
        return self._readout(self._hidden)

    def forward(
        self,
        sequence: np.ndarray,
        *,
        h0: Optional[np.ndarray] = None,
        reset: bool = True,
        return_states: bool = False,
    ):
        """Run a full sequence ``(T, input_dim)``.

        Returns outputs ``(T, output_dim)``; with ``return_states`` also returns
        final hidden and the per-step hidden trajectory ``(T, units)``.
        """

        seq = np.asarray(sequence, dtype=float)
        if seq.ndim != 2 or seq.shape[1] != self.cell.input_dim:
            raise ValueError(f"expected (T, {self.cell.input_dim}), got {seq.shape}")
        h = self.cell.initial_state() if (reset and h0 is None) else (
            np.asarray(h0, dtype=float).reshape(self.cell.units).copy() if h0 is not None else self._hidden.copy()
        )
        outputs: List[np.ndarray] = []
        states: List[np.ndarray] = []
        for t in range(seq.shape[0]):
            h = self.cell.step(h, seq[t])
            outputs.append(self._readout(h))
            states.append(h.copy())
        self._hidden = h
        out = np.stack(outputs, axis=0) if outputs else np.zeros((0, self.output_dim))
        if return_states:
            traj = np.stack(states, axis=0) if states else np.zeros((0, self.cell.units))
            return out, h.copy(), traj
        return out

    # -- readout fitting (NOT full LTC training) ---------------------------
    def _collect_hidden(self, sequences: Sequence[np.ndarray]) -> np.ndarray:
        """Per-timestep hidden trajectories (reset per sequence); `_hidden` preserved."""

        saved = self._hidden.copy()
        feats: List[np.ndarray] = []
        try:
            for seq in sequences:
                _, _, traj = self.forward(np.asarray(seq, dtype=float), return_states=True)
                feats.append(traj)
        finally:
            self._hidden = saved
        return np.concatenate(feats, axis=0) if feats else np.zeros((0, self.cell.units))

    def fit_readout(
        self,
        sequences: Sequence[np.ndarray],
        targets: Sequence[np.ndarray],
        *,
        ridge: float = 1e-6,
    ) -> "LiquidTimeConstantNetwork":
        """Fit ONLY the linear readout ``W_out/b_out`` by ridge regression.

        `targets[i]` must align per timestep with `sequences[i]`, shape
        ``(T, output_dim)`` (a ``(T,)`` vector is accepted for output_dim==1).
        Liquid dynamics parameters are left untouched.  This is honest reservoir
        readout training, not backprop-through-time.  Ridge solves the
        pre-readout activation; with ``output_mode="tanh"`` it is not exactly
        optimal for the final ``tanh`` (pair with ``output_mode="linear"``).
        """

        if len(sequences) != len(targets):
            raise ValueError("sequences and targets must have equal length")
        if len(sequences) == 0:
            raise ValueError("need at least one sequence to fit the readout")
        if not (np.isfinite(ridge) and ridge >= 0.0):
            raise ValueError("ridge must be finite and >= 0")
        H = self._collect_hidden(sequences)
        if H.shape[0] == 0:
            raise ValueError("no timesteps to fit the readout")
        # rebuild targets aligned to collected hidden order
        ys: List[np.ndarray] = []
        for seq, tgt in zip(sequences, targets):
            t_arr = np.asarray(tgt, dtype=float)
            if t_arr.ndim == 1:
                t_arr = t_arr.reshape(-1, 1) if self.output_dim == 1 else t_arr.reshape(t_arr.shape[0], -1)
            if t_arr.shape != (len(seq), self.output_dim):
                raise ValueError(
                    f"target shape {t_arr.shape} != (T={len(seq)}, output_dim={self.output_dim})"
                )
            ys.append(t_arr)
        Y = np.concatenate(ys, axis=0)
        ones = np.ones((H.shape[0], 1))
        Phi = np.concatenate([H, ones], axis=1)            # (N, units+1)
        reg = ridge * np.eye(Phi.shape[1])
        reg[-1, -1] = 0.0                                   # don't penalise intercept
        beta = np.linalg.solve(Phi.T @ Phi + reg, Phi.T @ Y)  # (units+1, output_dim)
        self.W_out = beta[:-1, :].copy()
        self.b_out = beta[-1, :].copy()
        return self

    def predict(self, sequence: np.ndarray, **kwargs) -> np.ndarray:
        return self.forward(sequence, **kwargs)


def make_liquid_ltc(
    input_dim: int,
    units: int,
    output_dim: int,
    *,
    seed: int = 0,
    **kwargs,
) -> LiquidTimeConstantNetwork:
    """Convenience constructor for a genuine LTC model."""

    return LiquidTimeConstantNetwork.build(input_dim, units, output_dim, seed=seed, **kwargs)
