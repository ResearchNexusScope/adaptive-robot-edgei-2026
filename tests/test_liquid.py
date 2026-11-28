"""Tests for the genuine Liquid Time-Constant (LTC) model in core.liquid.

These verify the *mathematical* properties of a real LTC (paper Eq. 1 & 3),
not any performance claim.  Nothing here asserts benchmark superiority.
"""

from __future__ import annotations

import numpy as np
import pytest

from adaptive_robot.core.liquid import (
    LiquidTimeConstantCell,
    LiquidTimeConstantNetwork,
    make_liquid_ltc,
)


def _cell(**kw) -> LiquidTimeConstantCell:
    rng = np.random.default_rng(0)
    base = dict(input_dim=2, units=3, tau=1.0, dt=0.1, substeps=1, integrator="fused")
    base.update(kw)
    return LiquidTimeConstantCell.build(rng=rng, **{k: v for k, v in base.items() if k in {
        "input_dim", "units", "tau", "dt", "substeps", "integrator", "recurrent_scale", "reversal"
    }})


# --- 1. It is genuinely liquid: effective time constant is input-dependent ---

def test_effective_time_constant_changes_with_input():
    cell = _cell(input_dim=1, units=1, recurrent_scale=0.0)
    cell.W = np.array([[1.0]])
    cell.U = np.array([[0.0]])
    cell.b = np.array([0.0])
    cell.A = np.array([1.0])
    cell.tau = np.array([1.0])
    h = np.array([0.0])
    tau_low = cell.effective_time_constant(h, np.array([-3.0]))[0]
    tau_high = cell.effective_time_constant(h, np.array([+3.0]))[0]
    assert tau_high < tau_low  # stronger input -> faster unit
    assert tau_low != tau_high


def test_effective_time_constant_changes_with_hidden_state():
    cell = _cell(units=1, recurrent_scale=1.0)
    cell.U = np.array([[1.5]])
    cell.b = np.array([0.0])
    x = np.array([0.0, 0.0])
    tau_a = cell.effective_time_constant(np.array([-1.0]), x)[0]
    tau_b = cell.effective_time_constant(np.array([+1.0]), x)[0]
    assert tau_a != tau_b


def test_effective_time_constant_bounds():
    cell = _cell(units=4)
    rng = np.random.default_rng(1)
    for _ in range(50):
        h = rng.normal(size=4) * 3
        x = rng.normal(size=2) * 3
        tau_sys = cell.effective_time_constant(h, x)
        f = cell.synaptic_activation(h, x)
        assert np.all(f > 0.0) and np.all(f < 1.0)          # sigmoid strictly in (0,1)
        assert np.all(tau_sys < cell.tau + 1e-12)           # never slower than base tau
        assert np.all(tau_sys > cell.tau / (1.0 + cell.tau) - 1e-9)  # lower bound tau/(1+tau)
        # exact identity: tau_sys = 1 / (1/tau + f)
        assert np.allclose(tau_sys, 1.0 / (1.0 / cell.tau + f))
        assert np.allclose(tau_sys, cell.tau / (1.0 + cell.tau * f))


def test_not_fixed_tau_unlike_plain_leaky_layer():
    # A genuine LTC's tau_sys varies; a fixed-tau layer would be constant.
    cell = _cell(units=2, recurrent_scale=0.3)
    x = np.array([0.4, -0.7])
    h = np.array([0.1, 0.2])
    tau_vals = np.array([cell.effective_time_constant(h * s, x)[0] for s in (0.0, 1.0, 3.0, 10.0)])
    assert np.ptp(tau_vals) > 1e-3


# --- 2. ODE right-hand side (paper Eq. 1) is exact -------------------------

def test_dh_dt_matches_paper_equation_1():
    cell = _cell(units=3, recurrent_scale=0.4, reversal=0.8, tau=1.3)
    h = np.array([0.2, -0.5, 0.9])
    x = np.array([0.7, -0.1])
    f = cell.synaptic_activation(h, x)
    expected = -(1.0 / cell.tau + f) * h + f * cell.A
    assert np.allclose(cell.dh_dt(h, x), expected)


def test_synaptic_activation_is_sigmoid_of_affine():
    cell = _cell(units=3, recurrent_scale=0.4)
    h = np.array([0.2, -0.5, 0.9])
    x = np.array([0.7, -0.1])
    pre = x @ cell.W + h @ cell.U + cell.b
    assert np.allclose(cell.synaptic_activation(h, x), 1.0 / (1.0 + np.exp(-pre)))


# --- 3. Fused solver is paper Eq. 3 exactly --------------------------------

def test_fused_step_matches_paper_equation_3():
    cell = _cell(units=3, recurrent_scale=0.4, reversal=0.9, tau=1.1)
    h = np.array([0.3, -0.2, 0.5])
    x = np.array([0.4, 0.6])
    dt = 0.07
    f = cell.synaptic_activation(h, x)
    expected = (h + dt * f * cell.A) / (1.0 + dt * (1.0 / cell.tau + f))
    assert np.allclose(cell.fused_step(h, x, dt), expected)


def test_fused_step_converges_to_ode_as_dt_shrinks():
    cell = _cell(units=3, recurrent_scale=0.4, reversal=0.9, tau=1.1)
    h = np.array([0.3, -0.2, 0.5])
    x = np.array([0.4, 0.6])
    deriv = cell.dh_dt(h, x)
    err_big = np.max(np.abs((cell.fused_step(h, x, 1e-1) - h) / 1e-1 - deriv))
    err_small = np.max(np.abs((cell.fused_step(h, x, 1e-4) - h) / 1e-4 - deriv))
    assert err_small < err_big
    assert err_small < 1e-2


# --- 4. Fixed point / steady state -----------------------------------------

def test_steady_state_fixed_point_no_recurrence():
    # With U=0 and constant input, f is constant; h* = f A / (1/tau + f).
    cell = _cell(units=1, recurrent_scale=0.0, reversal=1.0, tau=1.0, dt=0.05, substeps=4)
    cell.U = np.array([[0.0]])
    cell.W = np.array([[0.8], [-0.3]])
    cell.b = np.array([0.1])
    cell.tau = np.array([1.0])
    cell.A = np.array([1.0])
    x = np.array([0.5, 0.2])
    f = cell.synaptic_activation(np.array([0.0]), x)[0]
    h_star = f * cell.A[0] / (1.0 / cell.tau[0] + f)
    h = np.array([0.0])
    for _ in range(4000):
        h = cell.step(h, x)
    assert h[0] == pytest.approx(h_star, abs=1e-4)
    assert np.allclose(cell.dh_dt(np.array([h_star]), x), 0.0, atol=1e-6)


def test_state_bounded_for_unbounded_input():
    cell = _cell(units=3, recurrent_scale=0.3, reversal=1.0, tau=1.0, dt=0.1, substeps=2)
    h = np.array([0.0, 0.0, 0.0])
    for _ in range(500):
        h = cell.step(h, np.array([1e6, -1e6]))
    assert np.all(np.isfinite(h))
    assert np.all(np.abs(h) <= np.max(np.abs(cell.A)) + 1e-6)


# --- 5. Integrators agree in the small-step limit --------------------------

@pytest.mark.parametrize("integrator", ["fused", "euler", "rk4"])
def test_all_integrators_approximate_ode_flow(integrator):
    cell = _cell(units=3, recurrent_scale=0.4, reversal=0.9, tau=1.1,
                 dt=1e-3, substeps=1, integrator=integrator)
    h0 = np.array([0.3, -0.2, 0.5])
    x = np.array([0.4, 0.6])
    h = h0.copy()
    n = 100
    for _ in range(n):
        h = cell.step(h, x)
    total_t = cell.dt * n
    # reference: many explicit-Euler substeps on the raw ODE
    ref = h0.copy()
    micro = total_t / 100000
    for _ in range(100000):
        ref = ref + micro * cell.dh_dt(ref, x)
    assert np.max(np.abs(h - ref)) < 5e-3


def test_rk4_more_accurate_than_euler_single_step():
    rng = np.random.default_rng(3)
    h0 = rng.normal(size=3)
    x = rng.normal(size=2)
    dt = 0.2
    # `_cell` always seeds rng(0), so all cells share identical random params.
    proto = _cell(units=3, recurrent_scale=0.4, reversal=0.9, tau=1.1, dt=dt, substeps=1)
    # reference: fine-grained explicit Euler on the raw ODE over one `dt`
    ref = h0.copy()
    micro = dt / 100000
    for _ in range(100000):
        f = proto.synaptic_activation(ref, x)
        ref = ref + micro * (-(proto.leak + f) * ref + f * proto.A)
    eu = _cell(units=3, recurrent_scale=0.4, reversal=0.9, tau=1.1, dt=dt, substeps=1, integrator="euler")
    rk = _cell(units=3, recurrent_scale=0.4, reversal=0.9, tau=1.1, dt=dt, substeps=1, integrator="rk4")
    err_euler = np.max(np.abs(eu.step(h0, x) - ref))
    err_rk4 = np.max(np.abs(rk.step(h0, x) - ref))
    assert err_rk4 < err_euler


# --- 6. Validation ---------------------------------------------------------

def test_rejects_nonpositive_tau_and_dt():
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError):
        LiquidTimeConstantCell.build(2, 3, rng, tau=0.0)
    with pytest.raises(ValueError):
        LiquidTimeConstantCell.build(2, 3, rng, tau=-1.0)
    with pytest.raises(ValueError):
        LiquidTimeConstantCell.build(2, 3, rng, dt=0.0)
    with pytest.raises(ValueError):
        LiquidTimeConstantCell.build(2, 3, rng, substeps=0)
    with pytest.raises(ValueError):
        LiquidTimeConstantCell.build(2, 3, rng, integrator="nope")


def test_bad_input_shape_rejected():
    cell = _cell()  # input_dim=2, units=3
    with pytest.raises(ValueError):
        cell.dh_dt(np.zeros(5), np.zeros(2))   # hidden size != units
    with pytest.raises(ValueError):
        cell.dh_dt(np.zeros(3), np.zeros(4))   # input size != input_dim
    with pytest.raises(ValueError):
        cell.step(np.zeros(3), np.zeros(5))


# --- 7. Network wrapper ----------------------------------------------------

def test_network_forward_shapes_and_reset():
    net = make_liquid_ltc(input_dim=4, units=6, output_dim=2, seed=0, dt=0.1)
    seq = np.random.default_rng(0).normal(size=(5, 4))
    out, h_final, traj = net.forward(seq, return_states=True)
    assert out.shape == (5, 2)
    assert h_final.shape == (6,)
    assert traj.shape == (5, 6)
    net.reset()
    assert np.allclose(net.hidden, 0.0)


def test_network_reproducible_with_seed():
    seq = np.random.default_rng(1).normal(size=(7, 3))
    a = make_liquid_ltc(3, 5, 2, seed=42).forward(seq)
    b = make_liquid_ltc(3, 5, 2, seed=42).forward(seq)
    assert np.allclose(a, b)


def test_streaming_step_matches_forward():
    net = make_liquid_ltc(3, 5, 2, seed=7)
    seq = np.random.default_rng(2).normal(size=(4, 3))
    streamed = np.stack([net.step(seq[t]) for t in range(len(seq))], axis=0)
    replayed = make_liquid_ltc(3, 5, 2, seed=7).forward(seq)
    assert np.allclose(streamed, replayed, atol=1e-9)


def test_forward_bad_sequence_shape():
    net = make_liquid_ltc(3, 5, 2, seed=0)
    with pytest.raises(ValueError):
        net.forward(np.zeros((4, 99)))


# --- 8. Readout fitting is honest reservoir training ----------------------

def test_fit_readout_reduces_error_on_synthetic_task():
    rng = np.random.default_rng(0)
    net = make_liquid_ltc(input_dim=1, units=16, output_dim=1, seed=0, dt=0.1, reversal=0.0)

    def make_pairs(n):
        seqs, tgts = [], []
        for _ in range(n):
            s = rng.normal(size=(12, 1))
            # target: 1-step delayed copy of the input (a temporal task)
            tgt = np.vstack([np.zeros((1, 1)), s[:-1]])
            seqs.append(s)
            tgts.append(tgt)
        return seqs, tgts

    tr_seqs, tr_tgts = make_pairs(40)
    te_seqs, te_tgts = make_pairs(10)

    def mse(seqs, tgts):
        errs = []
        for s, t in zip(seqs, tgts):
            pred = net.forward(s)
            errs.append(np.mean((pred - t) ** 2))
        return float(np.mean(errs))

    before = mse(te_seqs, te_tgts)
    net.fit_readout(tr_seqs, tr_tgts, ridge=1e-3)
    after = mse(te_seqs, te_tgts)
    assert after < before


def test_fit_readout_leaves_liquid_dynamics_untouched():
    rng = np.random.default_rng(0)
    net = make_liquid_ltc(2, 4, 1, seed=5)
    snap = {k: getattr(net.cell, k).copy() for k in ("tau", "W", "U", "b", "A")}
    seqs = [rng.normal(size=(6, 2)) for _ in range(3)]
    tgts = [rng.normal(size=(6, 1)) for _ in range(3)]
    net.fit_readout(seqs, tgts)
    for k, v in snap.items():
        assert np.allclose(getattr(net.cell, k), v)


def test_fit_readout_shape_validation():
    net = make_liquid_ltc(2, 4, 1, seed=0)
    with pytest.raises(ValueError):
        net.fit_readout([np.zeros((5, 2))], [np.zeros((4, 1))])     # target length mismatch
    with pytest.raises(ValueError):
        net.fit_readout([np.zeros((5, 2))], [np.zeros((5, 3))])     # output_dim mismatch
    net.fit_readout([np.zeros((5, 2))], [np.zeros((5, 1))], ridge=0.0)  # valid shapes must not raise


# --- 9. Robustness (Critic findings) --------------------------------------

def test_rejects_noninteger_and_nonfinite():
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError):
        LiquidTimeConstantCell.build(2, 3, rng, substeps=1.9)   # non-integer substeps
    with pytest.raises(ValueError):
        LiquidTimeConstantCell.build(2, 3, rng, tau=float("nan"))
    with pytest.raises(ValueError):
        LiquidTimeConstantCell.build(2, 3, rng, tau=float("inf"))
    with pytest.raises(ValueError):
        LiquidTimeConstantCell.build(2, 3, rng, dt=float("nan"))


def test_fit_readout_restores_hidden_state():
    rng = np.random.default_rng(0)
    net = make_liquid_ltc(2, 4, 1, seed=3)
    # put network in a non-zero state
    net.forward(rng.normal(size=(5, 2)))
    before = net.hidden
    seqs = [rng.normal(size=(6, 2)) for _ in range(3)]
    tgts = [rng.normal(size=(6, 1)) for _ in range(3)]
    net.fit_readout(seqs, tgts)
    assert np.allclose(net.hidden, before)   # _hidden not clobbered by fitting


def test_fit_readout_rejects_bad_ridge_and_empty():
    net = make_liquid_ltc(2, 4, 1, seed=0)
    with pytest.raises(ValueError):
        net.fit_readout([np.zeros((5, 2))], [np.zeros((5, 1))], ridge=-1.0)
    with pytest.raises(ValueError):
        net.fit_readout([np.zeros((5, 2))], [np.zeros((5, 1))], ridge=float("nan"))
    with pytest.raises(ValueError):
        net.fit_readout([], [])
