"""Focused tests for the algebraic geometry expert package."""

from __future__ import annotations

from math_agent.expert.algebraic_geometry.expert import AlgebraicGeometryExpert


def test_define_affine_variety() -> None:
    expert = AlgebraicGeometryExpert()
    result = expert.run("define affine variety")
    assert result.ok
    assert "definition" in result.answer.result


def test_zero_set() -> None:
    expert = AlgebraicGeometryExpert()
    result = expert.run("zero set x^2 + y^2 - 1")
    assert result.ok
    assert result.answer.result["notation"] == "V(x^2 + y^2 - 1)"


def test_polynomial_system() -> None:
    expert = AlgebraicGeometryExpert()
    result = expert.run("solve polynomial system x^2 + y^2 - 1 = 0 and y - x = 0")
    assert result.ok
    assert result.answer.result["solution_count"] >= 1


def test_curve_intersection() -> None:
    expert = AlgebraicGeometryExpert()
    result = expert.run("intersection of curves y - x^2 = 0 and y - 1 = 0")
    assert result.ok
    assert result.answer.result["intersection_count"] == 2


def test_singular_points() -> None:
    expert = AlgebraicGeometryExpert()
    result = expert.run("singular points of y^2 - x^3")
    assert result.ok
    assert result.answer.result["singular_count"] >= 1


def test_homogeneous_check() -> None:
    expert = AlgebraicGeometryExpert()
    result = expert.run("is homogeneous x^2 + xy + y^2")
    assert result.ok
    assert result.answer.result["is_homogeneous"] is True


def test_projective_normalize() -> None:
    expert = AlgebraicGeometryExpert()
    result = expert.run("projective normalize point 2 4 6")
    assert result.ok
    assert result.answer.result["normalized_point"] == [1.0, 2.0, 3.0]


def test_dimension_heuristic() -> None:
    expert = AlgebraicGeometryExpert()
    result = expert.run("dimension heuristic equations 2 variables 3")
    assert result.ok
    assert result.answer.result["expected_dimension"] == 1
