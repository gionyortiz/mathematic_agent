"""Tests for calculus and differential equation expert packages."""

from __future__ import annotations

from math_agent.expert import CalculusExpert, DifferentialEquationsExpert


def test_derivative() -> None:
    expert = CalculusExpert()
    result = expert.run("derivative of x^3")
    assert result.ok
    assert result.answer == "3*x**2"
    assert result.verified


def test_integral() -> None:
    expert = CalculusExpert()
    result = expert.run("integral of x^2")
    assert result.ok
    assert result.answer == "x**3/3"
    assert result.verified


def test_limit() -> None:
    expert = CalculusExpert()
    result = expert.run("limit of sin(x)/x as x approaches 0")
    assert result.ok
    assert result.answer == "1"
    assert result.verified


def test_gradient() -> None:
    expert = CalculusExpert()
    result = expert.run("gradient of x^2 + y^2")
    assert result.ok
    assert result.answer == ["2*x", "2*y"]
    assert result.verified


def test_taylor() -> None:
    expert = CalculusExpert()
    result = expert.run("taylor of sin(x) around 0 order 5")
    assert result.ok
    assert "x**3" in result.answer
    assert result.verified


def test_ode() -> None:
    expert = DifferentialEquationsExpert()
    result = expert.run("solve y' - y = 0")
    assert result.ok
    assert "Eq(y(x)," in result.answer or "y(x)" in result.answer
    assert result.verified
