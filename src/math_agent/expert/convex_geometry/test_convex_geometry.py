"""Tests for the convex geometry expert."""

from __future__ import annotations

import math

from math_agent.expert import ConvexGeometryExpert


def test_define_convex_geometry() -> None:
    expert = ConvexGeometryExpert()
    result = expert.run("define convex geometry")
    assert result.ok
    assert "definition" in result.answer.result


def test_convex_combination_point() -> None:
    expert = ConvexGeometryExpert()
    result = expert.run("convex combination p1 0 0 p2 10 0 lambda 0.25")
    assert result.ok
    assert result.answer.result["point"] == [7.5, 0.0]


def test_convex_weights_check() -> None:
    expert = ConvexGeometryExpert()
    result = expert.run("is convex weights 0.2 0.3 0.5")
    assert result.ok
    assert result.answer.result["valid"] is True


def test_convex_hull() -> None:
    expert = ConvexGeometryExpert()
    result = expert.run("convex hull points 0 0;1 1;2 0;1 0;0 2")
    assert result.ok
    assert result.answer.result["hull_size"] >= 3


def test_polygon_convexity() -> None:
    expert = ConvexGeometryExpert()
    result = expert.run("polygon convex points 0 0;4 0;4 3;0 3")
    assert result.ok
    assert result.answer.result["is_convex"] is True


def test_point_in_convex_polygon() -> None:
    expert = ConvexGeometryExpert()
    result = expert.run("point in convex polygon point 2 1 polygon 0 0;4 0;4 3;0 3")
    assert result.ok
    assert result.answer.result["inside"] is True


def test_halfspace_membership() -> None:
    expert = ConvexGeometryExpert()
    result = expert.run("halfspace contains point 1 2 normal 1 0 offset 3")
    assert result.ok
    assert result.answer.result["contains"] is True


def test_support_polygon() -> None:
    expert = ConvexGeometryExpert()
    result = expert.run("support polygon direction 1 0 points 0 0;4 0;4 3;0 3")
    assert result.ok
    assert result.answer.result["support"] == 4


def test_minkowski_sum_polygons() -> None:
    expert = ConvexGeometryExpert()
    result = expert.run("minkowski sum polygon1 0 0;1 0;0 1 polygon2 0 0;2 0;0 2")
    assert result.ok
    assert "hull" in result.answer.result


def test_projection_box() -> None:
    expert = ConvexGeometryExpert()
    result = expert.run("projection box point 3 -2 lower 0 0 upper 2 2")
    assert result.ok
    assert result.answer.result["projection"] == [2.0, 0.0]


def test_distance_box() -> None:
    expert = ConvexGeometryExpert()
    result = expert.run("distance box point 3 -2 lower 0 0 upper 2 2")
    assert result.ok
    assert math.isclose(result.answer.result["distance"], math.sqrt(5))


def test_separating_hyperplane_two_points() -> None:
    expert = ConvexGeometryExpert()
    result = expert.run("separate points p1 0 0 p2 3 0")
    assert result.ok
    assert result.answer.result["normal"] == [3.0, 0.0]
    assert result.answer.result["midpoint"] == [1.5, 0.0]


def test_segment_membership() -> None:
    expert = ConvexGeometryExpert()
    result = expert.run("segment contains point p 2 0 a 0 0 b 4 0")
    assert result.ok
    assert result.answer.result["contains"] is True


def test_simplex_area() -> None:
    expert = ConvexGeometryExpert()
    result = expert.run("simplex area a 0 0 b 4 0 c 0 3")
    assert result.ok
    assert math.isclose(result.answer.result["area"], 6.0)


def test_barycentric() -> None:
    expert = ConvexGeometryExpert()
    result = expert.run("barycentric point 1 1 triangle 0 0;4 0;0 4")
    assert result.ok
    assert result.answer.result["inside"] is True


def test_box_volume() -> None:
    expert = ConvexGeometryExpert()
    result = expert.run("box volume lower 0 0 0 upper 2 3 4")
    assert result.ok
    assert result.answer.result["volume"] == 24
    assert result.answer.result["dimension"] == 3
