"""Focused tests for the chaos_theory expert package."""

from __future__ import annotations

import math

from math_agent.expert.chaos_theory.expert import ChaosTheoryExpert


def test_define_chaos_theory() -> None:
    expert = ChaosTheoryExpert()
    result = expert.run("define chaos theory")
    assert result.ok
    assert "definition" in result.answer.result


def test_logistic_map_iteration() -> None:
    expert = ChaosTheoryExpert()
    result = expert.run("logistic map r 3.9 x0 0.2 steps 10")
    assert result.ok
    assert len(result.answer.result["orbit"]) == 11


def test_logistic_fixed_points() -> None:
    expert = ChaosTheoryExpert()
    result = expert.run("logistic fixed points r 2.5")
    assert result.ok
    assert result.answer.result["fixed_points"] == [0.0, 0.6]


def test_logistic_stability() -> None:
    expert = ChaosTheoryExpert()
    result = expert.run("logistic stability r 2.5")
    assert result.ok
    assert "stability" in result.answer.result


def test_logistic_lyapunov() -> None:
    expert = ChaosTheoryExpert()
    result = expert.run("logistic lyapunov r 4 x0 0.2 steps 1000 discard 100")
    assert result.ok
    assert "lyapunov_exponent" in result.answer.result


def test_orbit_divergence() -> None:
    expert = ChaosTheoryExpert()
    result = expert.run("orbit divergence logistic r 3.9 x0 0.2 x1 0.2001 steps 20")
    assert result.ok
    assert len(result.answer.result["trace"]) == 21


def test_tent_map() -> None:
    expert = ChaosTheoryExpert()
    result = expert.run("tent map mu 2 x0 0.2 steps 10")
    assert result.ok
    assert len(result.answer.result["orbit"]) == 11


def test_doubling_map() -> None:
    expert = ChaosTheoryExpert()
    result = expert.run("doubling map x0 0.123 steps 8")
    assert result.ok
    assert len(result.answer.result["orbit"]) == 9


def test_lorenz_derivatives() -> None:
    expert = ChaosTheoryExpert()
    result = expert.run("lorenz derivatives x 1 y 1 z 1 sigma 10 rho 28 beta 2.6666667")
    assert result.ok
    assert math.isclose(result.answer.result["dx"], 0.0)
    assert result.answer.result["dy"] > 0


def test_bifurcation_regime_fixed() -> None:
    expert = ChaosTheoryExpert()
    result = expert.run("bifurcation regime logistic r 2.8")
    assert result.ok
    assert "stable fixed point" in result.answer.result["regime"]


def test_bifurcation_regime_chaotic() -> None:
    expert = ChaosTheoryExpert()
    result = expert.run("bifurcation regime logistic r 3.9")
    assert result.ok
    assert "chaotic" in result.answer.result["regime"]


def test_feigenbaum_constants() -> None:
    expert = ChaosTheoryExpert()
    result = expert.run("feigenbaum constants")
    assert result.ok
    assert math.isclose(result.answer.result["delta"], expert.FEIGENBAUM_DELTA)


def test_box_counting_dimension() -> None:
    expert = ChaosTheoryExpert()
    result = expert.run("fractal box dimension boxes 100 scale 0.01")
    assert result.ok
    assert math.isclose(result.answer.result["box_counting_dimension"], 1.0)
