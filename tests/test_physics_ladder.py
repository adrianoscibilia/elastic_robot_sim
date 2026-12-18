"""The elastic_sim pieces of the physics ladder: two-line transmission error, spring knee blending, tangent springs,
the time-varying (LTV) recursion.

The ladder itself (rungs, gate, gating, alignment, te_randomised tier) moved with ``tools/r8_physics_ladder.py`` to
plan4ari-dynid-bench (``tests/test_physics_ladder.py``), the TE tracker and the summary's seed to lnn_paper
(``tests/test_reports.py``), on 2026-12-18.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def test_two_line_error_is_the_sum_and_slope_its_derivative():
    from elastic_sim.plant_extras import TransmissionError

    error = TransmissionError(amplitude=(2e-4,), order=(320.0,), phase=(0.3,), amplitude_n=(1e-4,), order_n=(160.0,),
                              phase_n=(1.1,))
    theta = np.linspace(0.0, 0.2, 2001).reshape(-1, 1)
    expected = 2e-4 * np.sin(320.0 * theta + 0.3) + 1e-4 * np.sin(160.0 * theta + 1.1)
    assert np.array_equal(error.error(theta), expected)
    numeric = np.gradient(expected[:, 0], theta[:, 0])
    assert np.max(np.abs(error.slope(theta)[1:-1, 0] - numeric[1:-1])) < 1e-3 * 0.08
    assert error.max_slope() == pytest.approx(2e-4 * 320.0 + 1e-4 * 160.0)


def test_knee_factor_is_the_catalogue_outside_the_blend_and_smooth_across():
    from elastic_sim.two_mass import knee_factor

    factors, knees = np.array([[0.69, 1.0, 1.44]]), np.array([[29.0, 108.0]])
    at = lambda tau: knee_factor(np.array([[tau]]), factors, knees)[0, 0]  # noqa: E731
    assert at(0.0) == 0.69 and at(29.0 * 0.9) == 0.69
    assert at(29.0 * 1.1) == pytest.approx(1.0) and at(108.0 * 0.9) == pytest.approx(1.0)
    assert at(108.0 * 1.1) == pytest.approx(1.44) and at(-500.0) == pytest.approx(1.44)
    assert at(29.0) == pytest.approx(0.5 * (0.69 + 1.0))
    sweep = np.linspace(0.0, 200.0, 20001).reshape(-1, 1)
    curve = knee_factor(sweep, factors, knees)[:, 0]
    assert np.all(np.diff(curve) >= -1e-12)
    assert np.max(np.abs(np.diff(curve))) < 1.5 * 0.31 * (sweep[1, 0] / (2 * 0.1 * 29.0))   # smoothstep's peak slope


def test_constant_stiffness_given_per_sample_changes_nothing():
    from elastic_sim.two_mass import filter_sequence

    t = np.arange(0.0, 2.0, 1e-3)
    tau = np.column_stack([5.0 * np.sin(2 * np.pi * 3.0 * t), 2.0 * np.sin(2 * np.pi * 7.0 * t)])
    inertia, k, d = np.tile([2.0, 1.0], (len(t), 1)), np.array([2e4, 1e4]), np.array([20.0, 10.0])
    for integrator in ("trapezoidal", "backward_euler"):
        one = filter_sequence(tau, inertia, k, d, 1e-3, integrator=integrator)["tau_s"]
        other = filter_sequence(tau, inertia, np.tile(k, (len(t), 1)), d, 1e-3, integrator=integrator)["tau_s"]
        assert np.array_equal(one, other)


def test_tangent_spring_equals_the_total_one_at_constant_stiffness():
    from elastic_sim.two_mass import filter_sequence

    t = np.arange(0.0, 2.0, 1e-3)
    tau = np.column_stack([5.0 * np.sin(2 * np.pi * 3.0 * t), 2.0 * np.sin(2 * np.pi * 7.0 * t)])
    inertia, k, d = np.tile([2.0, 1.0], (len(t), 1)), np.array([2e4, 1e4]), np.array([20.0, 10.0])
    total = filter_sequence(tau, inertia, k, d, 1e-3)["tau_s"]
    tangent = filter_sequence(tau, inertia, k, d, 1e-3, spring="tangent")["tau_s"]
    assert tangent == pytest.approx(total, rel=1e-8, abs=1e-8)


def test_tangent_spring_has_no_step_at_a_knee_and_follows_the_curve():
    from elastic_sim.plant_extras import StiffnessNonlinearity
    from elastic_sim.two_mass import filter_sequence, knee_factor

    # A slow ramp through a knee: the true spring's deflection keeps the torque continuous.
    h, steps, k0 = 1e-3, 4000, 1e4
    factors, knees = np.array([[0.7, 1.0, 1.4]]), np.array([[20.0, 60.0]])
    tau = np.linspace(0.0, 100.0, steps).reshape(-1, 1)
    k = k0 * knee_factor(tau, factors, knees)
    args = (np.full((steps, 1), 1.0), k, np.array([5.0]), h)
    total, tangent = (filter_sequence(tau, *args, spring=spring) for spring in ("total", "tangent"))
    # Quasi-static: both carry the load.
    assert tangent["tau_s"][-1, 0] == pytest.approx(100.0, abs=0.5)
    # Only the tangent form's deflection is the catalogue curve's.
    spring = StiffnessNonlinearity.from_torque_knees(factors, knees, np.array([k0]))
    assert spring.torque(tangent["delta"][-1:], np.array([k0]))[0, 0] == pytest.approx(100.0, rel=0.02)
    assert abs(spring.torque(total["delta"][-1:], np.array([k0]))[0, 0] - 100.0) > 5.0
    # And the step: crossing the knee within about a period of the mode, from rest above the first knee.
    tau = np.interp(np.arange(steps) * h, [0.0, 1.0, 1.05, 4.0], [50.0, 50.0, 70.0, 70.0]).reshape(-1, 1)
    k = k0 * knee_factor(tau, factors, knees)
    args = (np.full((steps, 1), 1.0), k, np.array([5.0]), h)
    total, tangent = (filter_sequence(tau, *args, spring=spring)["tau_s"] for spring in ("total", "tangent"))
    assert np.abs(tangent - tau).max() < 0.5 * np.abs(total - tau).max()


def test_catalogue_curve_is_the_plants_spring_and_its_inverse():
    from elastic_sim.plant_extras import StiffnessNonlinearity
    from elastic_sim.two_mass import catalogue_deflection, catalogue_torque

    factors, knees = np.array([[0.69, 1.0, 1.44], [0.74, 1.0, 1.68]]), np.array([[29.0, 108.0], [14.0, 48.0]])
    k0 = np.array([2.6e4, 1.23e4])
    deflection = np.random.default_rng(0).normal(0.0, 0.01, (2000, 2))
    plant = StiffnessNonlinearity.from_torque_knees(factors, knees, k0).torque(deflection, k0)
    assert np.abs(catalogue_torque(deflection, k0, factors, knees) - plant).max() < 1e-9
    assert np.abs(catalogue_deflection(plant, k0, factors, knees) - deflection).max() < 1e-15


def test_tangent_step_and_its_reversal_cancel_inside_a_blend():
    """06 Sec 1.2: the step's mean slope, so an oscillation inside a knee's blend does not ratchet S up the curve."""
    from elastic_sim.two_mass import filter_sequence, knee_factor

    h, steps, k0 = 1e-3, 3000, 1e4
    factors, knees = np.array([[1.0, 1.5]]), np.array([[50.0]])
    t = np.arange(steps) * h
    # A ramp into the blend, then a lightly damped ring there, then the ramp back out to the start.
    tau = (np.interp(t, [0.0, 0.5, 2.5, 3.0], [40.0, 50.0, 50.0, 40.0])
           + 2.0 * np.sin(2 * np.pi * 15.0 * t) * ((t > 0.5) & (t < 2.5))).reshape(-1, 1)
    # The region follows the filter's own S (iterated to its fixed point), so what is left is the discretisation's.
    selector = tau
    for _ in range(12):
        k = k0 * knee_factor(selector, factors, knees, 0.1)
        out = filter_sequence(tau, np.full((steps, 1), 1.0), k, np.array([1.0]), h, spring="tangent",
                              initial_deflection=np.array([0.004]))
        selector = out["tau_s"] - 1.0 * out["delta_dot"]
    spring = selector
    # Back below the blend, the spring sits on the same straight segment it started on: S - K_0 delta at both ends.
    start, end = spring[0, 0] - k0 * out["delta"][0, 0], spring[-1, 0] - k0 * out["delta"][-1, 0]
    assert abs(end - start) < 0.02
    with pytest.raises(ValueError, match="initial_deflection"):
        filter_sequence(tau, np.full((steps, 1), 1.0), k, np.array([1.0]), h, initial_deflection=np.array([0.0]))


def test_ltv_recursion_follows_a_step_in_stiffness_at_the_new_frequency():
    from elastic_sim.two_mass import filter_sequence

    # A free oscillation after a stiffness change rings at sqrt(K / M) of the new K.
    h, m, steps = 1e-4, 1.0, 40000
    k = np.full((steps, 1), 1000.0)
    k[steps // 2:] = 4000.0
    tau = np.zeros((steps, 1))
    tau[:50] = 100.0
    out = filter_sequence(tau, np.full((steps, 1), m), k, np.zeros(1), h)["delta"][:, 0]
    def frequency(x):
        return (np.sum(np.diff(np.sign(x)) != 0) / 2.0) / (len(x) * h)
    assert frequency(out[1000:steps // 2]) == pytest.approx(np.sqrt(1000.0) / (2 * np.pi), rel=0.02)
    assert frequency(out[steps // 2:]) == pytest.approx(np.sqrt(4000.0) / (2 * np.pi), rel=0.02)
