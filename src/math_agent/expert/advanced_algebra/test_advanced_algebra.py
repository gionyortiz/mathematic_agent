"""Focused tests for the Advanced Algebra expert package."""

from __future__ import annotations

from math_agent.expert.advanced_algebra.expert import AdvancedAlgebraExpert


def test_solve_quadratic() -> None:
    expert = AdvancedAlgebraExpert()
    result = expert.run("solve quadratic a 1 b -5 c 6")
    assert result.ok
    assert sorted(result.answer.result["roots"]) == [2.0, 3.0]


def test_evaluate_polynomial() -> None:
    expert = AdvancedAlgebraExpert()
    result = expert.run("evaluate polynomial coefficients 1 5 6 at x 2")
    assert result.ok
    assert result.answer.result["value"] == 20


def test_arithmetic_sequence() -> None:
    expert = AdvancedAlgebraExpert()
    result = expert.run("arithmetic sequence a1 3 d 4 n 10")
    assert result.ok
    assert result.answer.result["term"] == 39


def test_geometric_sequence() -> None:
    expert = AdvancedAlgebraExpert()
    result = expert.run("geometric sequence a1 2 r 3 n 5")
    assert result.ok
    assert result.answer.result["term"] == 162


def test_arithmetic_series() -> None:
    expert = AdvancedAlgebraExpert()
    result = expert.run("arithmetic series a1 3 d 4 n 10")
    assert result.ok
    assert result.answer.result["sum"] == 210


def test_geometric_series() -> None:
    expert = AdvancedAlgebraExpert()
    result = expert.run("geometric series a1 2 r 3 n 5")
    assert result.ok
    assert result.answer.result["sum"] == 242


def test_log_rule() -> None:
    expert = AdvancedAlgebraExpert()
    result = expert.run("log rule product")
    assert result.ok
    assert "log_b(MN)" in result.answer.result["formula"]


def test_exponent_rule() -> None:
    expert = AdvancedAlgebraExpert()
    result = expert.run("exponent rule power")
    assert result.ok
    assert "(a^m)^n" in result.answer.result["formula"]
