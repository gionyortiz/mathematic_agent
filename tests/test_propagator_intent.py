"""Tests for the Verlet orbit propagator and intent classifier."""

import numpy as np

from math_agent import MathAgent

agent = MathAgent()


def test_circular_orbit_energy_conserved():
    state = agent.propagator.circular_orbit(altitude=400_000, dt=10.0, steps=600)
    drift = abs(state.energy[-1] - state.energy[0])
    relative = drift / abs(state.energy[0])
    assert relative < 1e-3  # symplectic integrator keeps energy stable


def test_circular_orbit_radius_stable():
    state = agent.propagator.circular_orbit(altitude=400_000, dt=10.0, steps=600)
    radii = np.linalg.norm(state.positions, axis=1)
    # A circular orbit should keep a near-constant radius.
    assert (radii.max() - radii.min()) / radii.mean() < 0.02


def test_state_summary_keys():
    state = agent.propagator.circular_orbit(altitude=400_000, dt=10.0, steps=100)
    summary = state.as_dict()
    assert {"steps", "apoapsis_m", "periapsis_m", "energy_drift"} <= summary.keys()


def test_intent_single():
    plan = agent.plan("compute the derivative of sin(x)")
    assert plan["compound"] is False
    assert plan["steps"][0]["module"] == "calculus"


def test_intent_compound():
    plan = agent.plan("find the eigenvalues, then solve the ODE")
    assert plan["compound"] is True
    modules = [s["module"] for s in plan["steps"]]
    assert "linear_algebra" in modules
    assert "differential_equations" in modules


def test_intent_orbit_and_rsa():
    plan = agent.plan("propagate the orbit and then encrypt the result with rsa")
    modules = [s["module"] for s in plan["steps"]]
    assert "orbital_mechanics" in modules
    assert "rsa" in modules
