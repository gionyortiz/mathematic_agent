"""Tests for the difference equations expert."""

from __future__ import annotations

import math

from math_agent.expert import DifferenceEquationsExpert


def test_define_difference_equations() -> None:
    expert = DifferenceEquationsExpert()
    result = expert.run("define difference equations")
    assert result.ok
    assert "definition" in result.answer.result


def test_arithmetic_sequence() -> None:
    expert = DifferenceEquationsExpert()
    result = expert.run("arithmetic sequence a0 2 d 3 n 5")
    assert result.ok
    assert result.answer.result["x_n"] == 17


def test_geometric_sequence() -> None:
    expert = DifferenceEquationsExpert()
    result = expert.run("geometric sequence a0 2 r 3 n 5")
    assert result.ok
    assert result.answer.result["x_n"] == 486


def test_simulate_affine() -> None:
    expert = DifferenceEquationsExpert()
    result = expert.run("simulate affine a 0.5 b 2 x0 10 steps 5")
    assert result.ok
    assert len(result.answer.result["sequence"]) == 6


def test_affine_fixed_point() -> None:
    expert = DifferenceEquationsExpert()
    result = expert.run("affine fixed point a 0.5 b 2")
    assert result.ok
    assert result.answer.result["fixed_point"] == 4


def test_affine_stability() -> None:
    expert = DifferenceEquationsExpert()
    result = expert.run("affine stability a 0.5")
    assert result.ok
    assert result.answer.result["stable"] is True
    assert result.answer.result["classification"] == "asymptotically stable"


def test_affine_explicit() -> None:
    expert = DifferenceEquationsExpert()
    result = expert.run("affine explicit a 0.5 b 2 x0 10 n 5")
    assert result.ok
    assert "x_n" in result.answer.result


def test_linear_homogeneous() -> None:
    expert = DifferenceEquationsExpert()
    result = expert.run("linear homogeneous a 2 x0 3 n 4")
    assert result.ok
    assert result.answer.result["x_n"] == 48


def test_discrete_growth() -> None:
    expert = DifferenceEquationsExpert()
    result = expert.run("discrete growth x0 100 rate 0.1 n 5")
    assert result.ok
    assert math.isclose(result.answer.result["x_n"], 100 * (1.1**5))


def test_discrete_decay() -> None:
    expert = DifferenceEquationsExpert()
    result = expert.run("discrete decay x0 100 rate 0.1 n 5")
    assert result.ok
    assert math.isclose(result.answer.result["x_n"], 100 * (0.9**5))


def test_fibonacci_number() -> None:
    expert = DifferenceEquationsExpert()
    result = expert.run("fibonacci n 10")
    assert result.ok
    assert result.answer.result["fibonacci"] == 55


def test_fibonacci_sequence() -> None:
    expert = DifferenceEquationsExpert()
    result = expert.run("fibonacci sequence n 8")
    assert result.ok
    assert result.answer.result["sequence"] == [0, 1, 1, 2, 3, 5, 8, 13, 21]


def test_second_order_recurrence() -> None:
    expert = DifferenceEquationsExpert()
    result = expert.run("second order step c1 1 c2 1 x0 0 x1 1 steps 8")
    assert result.ok
    assert result.answer.result["sequence"] == [0, 1, 1, 2, 3, 5, 8, 13, 21]


def test_logistic_map() -> None:
    expert = DifferenceEquationsExpert()
    result = expert.run("logistic map r 3.2 x0 0.2 steps 10")
    assert result.ok
    assert len(result.answer.result["sequence"]) == 11


def test_logistic_fixed_points() -> None:
    expert = DifferenceEquationsExpert()
    result = expert.run("logistic fixed points r 3.2")
    assert result.ok
    assert result.answer.result["fixed_points"][0] == 0.0
    assert math.isclose(result.answer.result["fixed_points"][1], (3.2 - 1) / 3.2)


def test_logistic_stability() -> None:
    expert = DifferenceEquationsExpert()
    result = expert.run("logistic stability r 2.5")
    assert result.ok
    assert result.answer.result["nonzero_fixed_point_stable"] is True
