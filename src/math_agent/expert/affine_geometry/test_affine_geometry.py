"""Focused tests for the Affine Geometry expert package."""

from __future__ import annotations

import math

from math_agent.expert.affine_geometry.expert import AffineGeometryExpert


def test_midpoint() -> None:
    expert = AffineGeometryExpert()
    result = expert.run("midpoint between 0 0 and 4 6")
    assert result.ok
    assert result.answer.result["midpoint"] == [2.0, 3.0]


def test_affine_combination() -> None:
    expert = AffineGeometryExpert()
    result = expert.run("affine combination weight 0.25 point 0 0 point 8 4")
    assert result.ok
    assert result.answer.result["point"] == [2.0, 1.0]


def test_collinearity_true() -> None:
    expert = AffineGeometryExpert()
    result = expert.run("are points 0 0 2 2 4 4 collinear")
    assert result.ok
    assert result.answer.result["is_collinear"] is True


def test_triangle_area() -> None:
    expert = AffineGeometryExpert()
    result = expert.run("triangle area points 0 0 4 0 0 3")
    assert result.ok
    assert math.isclose(result.answer.result["area"], 6.0)


def test_translation() -> None:
    expert = AffineGeometryExpert()
    result = expert.run("translate point 2 3 by 5 -1")
    assert result.ok
    assert result.answer.result["translated_point"] == [7.0, 2.0]


def test_scale_point() -> None:
    expert = AffineGeometryExpert()
    result = expert.run("scale point 2 3 by 2 4")
    assert result.ok
    assert result.answer.result["scaled_point"] == [4.0, 12.0]


def test_affine_transform() -> None:
    expert = AffineGeometryExpert()
    result = expert.run("apply affine matrix 1 0 0 1 translation 5 -2 point 3 4")
    assert result.ok
    assert result.answer.result["transformed_point"] == [8.0, 2.0]
    assert result.answer.result["area_scale"] == 1.0


def test_barycentric_coordinates() -> None:
    expert = AffineGeometryExpert()
    result = expert.run("barycentric coordinates point 1 1 triangle 0 0 4 0 0 4")
    assert result.ok
    bary = result.answer.result["barycentric"]
    assert math.isclose(sum(bary), 1.0)
    assert all(math.isclose(a, b) for a, b in zip(bary, [0.5, 0.25, 0.25]))


def test_affine_independence() -> None:
    expert = AffineGeometryExpert()
    result = expert.run("affine independent points 0 0 1 0 0 1")
    assert result.ok
    assert result.answer.result["affine_independent"] is True
