"""Tests for FractionalCalculusExpert."""

from __future__ import annotations

import math

import pytest
import sympy as sp

from math_agent.expert import FractionalCalculusExpert


@pytest.fixture()
def expert() -> FractionalCalculusExpert:
    return FractionalCalculusExpert()


def test_define_fractional_calculus(expert: FractionalCalculusExpert) -> None:
    result = expert.run("define fractional calculus")
    assert result.ok
    assert "definition" in result.answer.result


def test_fractional_derivative_monomial(expert: FractionalCalculusExpert) -> None:
    result = expert.run("fractional derivative order 1/2 of x^3")
    assert result.ok
    x = sp.Symbol("x")
    expected = sp.simplify(sp.gamma(4) / sp.gamma(sp.Rational(7, 2)) * x ** sp.Rational(5, 2))
    assert sp.simplify(sp.sympify(result.answer.result["expression"]) - expected) == 0


def test_fractional_integral_monomial(expert: FractionalCalculusExpert) -> None:
    result = expert.run("fractional integral order 1/2 of x^2")
    assert result.ok
    x = sp.Symbol("x")
    expected = sp.simplify(sp.gamma(3) / sp.gamma(sp.Rational(7, 2)) * x ** sp.Rational(5, 2))
    assert sp.simplify(sp.sympify(result.answer.result["expression"]) - expected) == 0


def test_fractional_derivative_numeric_value(expert: FractionalCalculusExpert) -> None:
    result = expert.run("fractional derivative order 1/2 of x^3")
    assert result.ok
    x = sp.Symbol("x")
    expr = sp.sympify(result.answer.result["expression"])
    assert math.isclose(float(expr.subs(x, 4)), float((sp.gamma(4) / sp.gamma(sp.Rational(7, 2)) * x ** sp.Rational(5, 2)).subs(x, 4)))
