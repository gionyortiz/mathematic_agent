"""Tests for the convex analysis expert."""

from __future__ import annotations

import math

from math_agent.expert import ConvexAnalysisExpert


def test_define_convex_analysis() -> None:
    expert = ConvexAnalysisExpert()
    result = expert.run("define convex analysis")
    assert result.ok
    assert "definition" in result.answer.result
    assert result.verified


def test_convex_combination() -> None:
    expert = ConvexAnalysisExpert()
    result = expert.run("convex combination x 2 y 10 lambda 0.25")
    assert result.ok
    assert math.isclose(result.answer.result["value"], 8.0)
    assert result.verified


def test_is_convex_combination_weights() -> None:
    expert = ConvexAnalysisExpert()
    result = expert.run("is convex combination weights 0.2 0.3 0.5")
    assert result.ok
    assert result.answer.result["valid"] is True
    assert result.verified


def test_jensen_two_point() -> None:
    expert = ConvexAnalysisExpert()
    result = expert.run("jensen function x^2 x1 1 x2 3 lambda 0.5")
    assert result.ok
    assert result.answer.result["holds"] is True
    assert result.verified


def test_quadratic_convexity() -> None:
    expert = ConvexAnalysisExpert()
    result = expert.run("check convex quadratic a 2 b 3 c 1")
    assert result.ok
    assert result.answer.result["is_convex"] is True
    assert result.answer.result["second_derivative"] == 4
    assert result.verified


def test_strong_convex_quadratic() -> None:
    expert = ConvexAnalysisExpert()
    result = expert.run("check strong convex quadratic a 2")
    assert result.ok
    assert result.answer.result["is_strongly_convex"] is True
    assert result.answer.result["mu"] == 4
    assert result.verified


def test_quadratic_minimizer() -> None:
    expert = ConvexAnalysisExpert()
    result = expert.run("quadratic minimizer a 2 b -8 c 1")
    assert result.ok
    assert result.answer.result["x_star"] == 2
    assert result.verified


def test_absolute_value_subgradient_zero() -> None:
    expert = ConvexAnalysisExpert()
    result = expert.run("subgradient absolute value x 0")
    assert result.ok
    assert result.answer.result["subgradient"] == "[-1, 1]"
    assert result.verified


def test_absolute_value_subgradient_positive() -> None:
    expert = ConvexAnalysisExpert()
    result = expert.run("subgradient absolute value x 3")
    assert result.ok
    assert result.answer.result["subgradient"] == [1.0]
    assert result.verified


def test_projection_interval() -> None:
    expert = ConvexAnalysisExpert()
    result = expert.run("projection interval value 12 lower 0 upper 10")
    assert result.ok
    assert result.answer.result["projection"] == 10
    assert result.verified


def test_distance_interval() -> None:
    expert = ConvexAnalysisExpert()
    result = expert.run("distance interval value -3 lower 0 upper 10")
    assert result.ok
    assert result.answer.result["distance"] == 3
    assert result.verified


def test_projection_box() -> None:
    expert = ConvexAnalysisExpert()
    result = expert.run("projection box point 3 -2 lower 0 0 upper 2 2")
    assert result.ok
    assert result.answer.result["projection"] == [2.0, 0.0]
    assert result.verified


def test_support_interval_positive_direction() -> None:
    expert = ConvexAnalysisExpert()
    result = expert.run("support interval direction 5 lower 0 upper 10")
    assert result.ok
    assert result.answer.result["support"] == 50
    assert result.verified


def test_indicator_interval_inside() -> None:
    expert = ConvexAnalysisExpert()
    result = expert.run("indicator interval value 5 lower 0 upper 10")
    assert result.ok
    assert result.answer.result["indicator"] == 0.0
    assert result.answer.result["inside"] is True
    assert result.verified


def test_indicator_interval_outside() -> None:
    expert = ConvexAnalysisExpert()
    result = expert.run("indicator interval value 12 lower 0 upper 10")
    assert result.ok
    assert result.answer.result["indicator"] == math.inf
    assert result.answer.result["inside"] is False
    assert result.verified


def test_conjugate_quadratic() -> None:
    expert = ConvexAnalysisExpert()
    result = expert.run("conjugate quadratic coefficient 2 y 8")
    assert result.ok
    assert result.answer.result["conjugate"] == 8
    assert result.verified


def test_lipschitz_gradient_quadratic() -> None:
    expert = ConvexAnalysisExpert()
    result = expert.run("lipschitz gradient quadratic a 3")
    assert result.ok
    assert result.answer.result["L"] == 6
    assert result.verified


def test_first_order_optimality() -> None:
    expert = ConvexAnalysisExpert()
    result = expert.run("optimality gradient norm 0.00001 tolerance 0.001")
    assert result.ok
    assert result.answer.result["approximately_optimal"] is True
    assert result.verified


def test_feasible_interval() -> None:
    expert = ConvexAnalysisExpert()
    result = expert.run("feasible interval value 5 lower 0 upper 10")
    assert result.ok
    assert result.answer.result["feasible"] is True
    assert result.verified
