"""Focused tests for the computational geometry expert package."""

from __future__ import annotations

import math

from math_agent.expert.computational_geometry.expert import ComputationalGeometryExpert


def test_define_computational_geometry() -> None:
    expert = ComputationalGeometryExpert()
    result = expert.run("define computational geometry")
    assert result.ok
    assert "definition" in result.answer.result


def test_distance() -> None:
    expert = ComputationalGeometryExpert()
    result = expert.run("distance p1 0 0 p2 3 4")
    assert result.ok
    assert math.isclose(result.answer.result["distance"], 5.0)


def test_midpoint() -> None:
    expert = ComputationalGeometryExpert()
    result = expert.run("midpoint p1 0 0 p2 4 6")
    assert result.ok
    assert result.answer.result["midpoint"] == [2.0, 3.0]


def test_dot_product() -> None:
    expert = ComputationalGeometryExpert()
    result = expert.run("dot p1 1 2 p2 3 4")
    assert result.ok
    assert result.answer.result["dot_product"] == 11


def test_cross_product() -> None:
    expert = ComputationalGeometryExpert()
    result = expert.run("cross p1 1 2 p2 3 4")
    assert result.ok
    assert result.answer.result["cross_product"] == -2


def test_orientation() -> None:
    expert = ComputationalGeometryExpert()
    result = expert.run("orientation a 0 0 b 1 0 c 1 1")
    assert result.ok
    assert result.answer.result["orientation"] == "counterclockwise"


def test_point_on_segment() -> None:
    expert = ComputationalGeometryExpert()
    result = expert.run("point on segment p 1 1 a 0 0 b 2 2")
    assert result.ok
    assert result.answer.result["on_segment"] is True


def test_segment_intersection() -> None:
    expert = ComputationalGeometryExpert()
    result = expert.run("segments intersect a 0 0 b 2 2 c 0 2 d 2 0")
    assert result.ok
    assert result.answer.result["intersects"] is True


def test_line_equation() -> None:
    expert = ComputationalGeometryExpert()
    result = expert.run("line equation p1 0 0 p2 2 2")
    assert result.ok
    assert result.answer.result["equation"] == "-2.0x + 2.0y + 0.0 = 0"


def test_point_line_distance() -> None:
    expert = ComputationalGeometryExpert()
    result = expert.run("point line distance p 1 0 a 0 0 b 2 2")
    assert result.ok
    assert math.isclose(result.answer.result["distance"], math.sqrt(2) / 2)


def test_triangle_area() -> None:
    expert = ComputationalGeometryExpert()
    result = expert.run("triangle area a 0 0 b 4 0 c 0 3")
    assert result.ok
    assert math.isclose(result.answer.result["area"], 6.0)


def test_polygon_area() -> None:
    expert = ComputationalGeometryExpert()
    result = expert.run("polygon area points 0 0;4 0;4 3;0 3")
    assert result.ok
    assert math.isclose(result.answer.result["area"], 12.0)


def test_polygon_perimeter() -> None:
    expert = ComputationalGeometryExpert()
    result = expert.run("polygon perimeter points 0 0;4 0;4 3;0 3")
    assert result.ok
    assert math.isclose(result.answer.result["perimeter"], 14.0)


def test_point_in_polygon() -> None:
    expert = ComputationalGeometryExpert()
    result = expert.run("point in polygon point 2 1 polygon 0 0;4 0;4 3;0 3")
    assert result.ok
    assert result.answer.result["inside"] is True


def test_convex_hull() -> None:
    expert = ComputationalGeometryExpert()
    result = expert.run("convex hull points 0 0;1 1;2 0;1 0;0 2")
    assert result.ok
    assert result.answer.result["hull_size"] >= 3


def test_bounding_box() -> None:
    expert = ComputationalGeometryExpert()
    result = expert.run("bounding box points 0 0;4 1;-1 3")
    assert result.ok
    assert result.answer.result["bounding_box"] == {"min_x": -1.0, "min_y": 0.0, "max_x": 4.0, "max_y": 3.0}


def test_closest_pair() -> None:
    expert = ComputationalGeometryExpert()
    result = expert.run("closest pair points 0 0;3 4;1 1;2 2")
    assert result.ok
    assert math.isclose(result.answer.result["distance"], math.sqrt(2))


def test_barycentric() -> None:
    expert = ComputationalGeometryExpert()
    result = expert.run("barycentric point 1 1 triangle 0 0;4 0;0 4")
    assert result.ok
    assert result.answer.result["inside_triangle"] is True


def test_point_in_circle() -> None:
    expert = ComputationalGeometryExpert()
    result = expert.run("circle point test point 3 4 center 0 0 radius 5")
    assert result.ok
    assert result.answer.result["inside_or_on"] is True


def test_circle_circle_intersection() -> None:
    expert = ComputationalGeometryExpert()
    result = expert.run("circle circle intersection c1 0 0 r1 5 c2 8 0 r2 5")
    assert result.ok
    assert result.answer.result["status"] == "two intersections"
    assert len(result.answer.result["intersections"]) == 2
