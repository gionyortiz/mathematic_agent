"""Focused tests for the bifurcation theory expert package."""

from __future__ import annotations

from math_agent.expert.bifurcation_theory.expert import BifurcationTheoryExpert


def test_define_bifurcation() -> None:
    expert = BifurcationTheoryExpert()
    result = expert.run("define bifurcation theory")
    assert result.ok
    assert "definition" in result.answer.result


def test_equilibria_saddle_node() -> None:
    expert = BifurcationTheoryExpert()
    result = expert.run("equilibria expression r + x^2 parameter r")
    assert result.ok
    assert "equilibria" in result.answer.result


def test_stability_transcritical_r2() -> None:
    expert = BifurcationTheoryExpert()
    result = expert.run("stability expression r*x - x^2 parameter r value 2")
    assert result.ok
    assert result.answer.result["parameter_value"] == 2


def test_classify_saddle_node() -> None:
    expert = BifurcationTheoryExpert()
    result = expert.run("classify normal form dxdt r + x^2")
    assert result.ok
    assert result.answer.result["classification"] == "saddle_node"


def test_classify_transcritical() -> None:
    expert = BifurcationTheoryExpert()
    result = expert.run("classify normal form dxdt r*x - x^2")
    assert result.ok
    assert result.answer.result["classification"] == "transcritical"


def test_classify_pitchfork() -> None:
    expert = BifurcationTheoryExpert()
    result = expert.run("classify normal form dxdt r*x - x^3")
    assert result.ok
    assert result.answer.result["classification"] == "pitchfork"


def test_critical_parameter() -> None:
    expert = BifurcationTheoryExpert()
    result = expert.run("pitchfork critical parameter")
    assert result.ok
    assert result.answer.result["critical_parameter"] == 0.0


def test_logistic_fixed_points() -> None:
    expert = BifurcationTheoryExpert()
    result = expert.run("logistic map fixed points r 2.5")
    assert result.ok
    assert result.answer.result["fixed_points"] == [0.0, 0.6]


def test_logistic_stability() -> None:
    expert = BifurcationTheoryExpert()
    result = expert.run("logistic map stability r 2.5")
    assert result.ok
    assert "stability" in result.answer.result


def test_jacobian_stability_stable() -> None:
    expert = BifurcationTheoryExpert()
    result = expert.run("jacobian stability eigenvalues -1 -2")
    assert result.ok
    assert result.answer.result["classification"] == "locally asymptotically stable"


def test_jacobian_stability_unstable() -> None:
    expert = BifurcationTheoryExpert()
    result = expert.run("jacobian stability eigenvalues 0.5 -1")
    assert result.ok
    assert result.answer.result["classification"] == "unstable"


def test_phase_line() -> None:
    expert = BifurcationTheoryExpert()
    result = expert.run("phase line expression x*(1-x)")
    assert result.ok
    assert "stability" in result.answer.result
