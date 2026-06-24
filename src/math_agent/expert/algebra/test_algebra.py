"""Focused tests for the algebra expert package."""

from __future__ import annotations

import math

from math_agent.expert.algebra.expert import AlgebraExpert


def test_simplify() -> None:
    expert = AlgebraExpert()
    result = expert.run("simplify (x + 2) * (x + 3)")
    assert result.ok
    assert result.answer.result["expression"] == "x**2 + 5*x + 6"


def test_expand() -> None:
    expert = AlgebraExpert()
    result = expert.run("expand (x + 1)^2")
    assert result.ok
    assert result.answer.result["expression"] == "x**2 + 2*x + 1"


def test_factor() -> None:
    expert = AlgebraExpert()
    result = expert.run("factor x^2 - 5x + 6")
    assert result.ok
    assert result.answer.result["expression"] == "(x - 3)*(x - 2)"


def test_solve_equation() -> None:
    expert = AlgebraExpert()
    result = expert.run("solve x^2 - 5x + 6 = 0")
    assert result.ok
    assert set(result.answer.result["solutions"]) == {"2", "3"}


def test_solve_system() -> None:
    expert = AlgebraExpert()
    result = expert.run("solve x + y = 10 and x - y = 2")
    assert result.ok
    assert result.answer.result["solution"] == {"x": "6", "y": "4"}


def test_evaluate() -> None:
    expert = AlgebraExpert()
    result = expert.run("evaluate x^2 + 3x + 2 at x 4")
    assert result.ok
    assert math.isclose(float(result.answer.result["value"]), 30.0)


def test_roots() -> None:
    expert = AlgebraExpert()
    result = expert.run("roots of x^2 - 9")
    assert result.ok
    assert set(result.answer.result["roots"]) == {"-3", "3"}


def test_degree() -> None:
    expert = AlgebraExpert()
    result = expert.run("degree of x^5 + 2x^2 + 1")
    assert result.ok
    assert result.answer.result["degree"] == 5


def test_inequality() -> None:
    expert = AlgebraExpert()
    result = expert.run("solve inequality x^2 - 4 > 0")
    assert result.ok
    assert "x" in result.answer.result["solution_set"]
