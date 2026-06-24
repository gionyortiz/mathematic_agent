"""Tests for the coordinate geometry expert."""

from __future__ import annotations

import math

from math_agent.expert import CoordinateGeometryExpert


def test_define_coordinate_geometry() -> None:
    expert = CoordinateGeometryExpert()
    result = expert.run("define coordinate geometry")
    assert result.ok
    assert "definition" in result.answer.result


def test_distance() -> None:
    expert = CoordinateGeometryExpert()
    result = expert.run("distance p1 0 0 p2 3 4")
    assert result.ok
    assert result.answer.result["distance"] == 5


def test_midpoint() -> None:
    expert = CoordinateGeometryExpert()
    result = expert.run("midpoint p1 0 0 p2 4 6")
    assert result.ok
    assert result.answer.result["midpoint"] == [2.0, 3.0]


def test_slope() -> None:
    expert = CoordinateGeometryExpert()
    result = expert.run("slope p1 1 2 p2 3 6")
    assert result.ok
    assert result.answer.result["slope"] == 2


def test_line_through_two_points() -> None:
    expert = CoordinateGeometryExpert()
    result = expert.run("line through p1 0 1 p2 2 5")
    assert result.ok
    assert "equation" in result.answer.result


def test_point_slope_line() -> None:
    expert = CoordinateGeometryExpert()
    result = expert.run("point slope line point 2 3 slope 4")
    assert result.ok
    assert result.answer.result["point_slope_form"] == "y - 3.0 = 4.0(x - 2.0)"


def test_slope_intercept() -> None:
    expert = CoordinateGeometryExpert()
    result = expert.run("slope intercept slope 2 intercept 3")
    assert result.ok
    assert result.answer.result["equation"] == "y = 2.0x + 3.0"


def test_parallel_slopes() -> None:
    expert = CoordinateGeometryExpert()
    result = expert.run("parallel slopes m1 2 m2 2")
    assert result.ok
    assert result.answer.result["parallel"] is True


def test_perpendicular_slopes() -> None:
    expert = CoordinateGeometryExpert()
    result = expert.run("perpendicular slopes m1 2 m2 -0.5")
    assert result.ok
    assert result.answer.result["perpendicular"] is True


def test_line_intersection() -> None:
    expert = CoordinateGeometryExpert()
    result = expert.run("line intersection line1 a 1 b -1 c 0 line2 a 1 b 1 c -4")
    assert result.ok
    assert result.answer.result["intersection"] == [2.0, 2.0]


def test_point_line_distance() -> None:
    expert = CoordinateGeometryExpert()
    result = expert.run("point line distance point 1 0 line a 1 b -1 c 0")
    assert result.ok
    assert math.isclose(result.answer.result["distance"], math.sqrt(2) / 2)


def test_circle_equation() -> None:
    expert = CoordinateGeometryExpert()
    result = expert.run("circle equation center 1 2 radius 5")
    assert result.ok
    assert result.answer.result["equation"] == "(x - 1.0)^2 + (y - 2.0)^2 = 25.0"


def test_point_on_circle() -> None:
    expert = CoordinateGeometryExpert()
    result = expert.run("point on circle point 4 6 center 1 2 radius 5")
    assert result.ok
    assert result.answer.result["on_circle"] is True


def test_circle_from_diameter() -> None:
    expert = CoordinateGeometryExpert()
    result = expert.run("circle from diameter p1 0 0 p2 4 0")
    assert result.ok
    assert result.answer.result["center"] == [2.0, 0.0]
    assert result.answer.result["radius"] == 2.0


def test_parabola_equation() -> None:
    expert = CoordinateGeometryExpert()
    result = expert.run("parabola vertex h 1 k 2 p 3 orientation vertical")
    assert result.ok
    assert result.answer.result["focus"] == [1.0, 5.0]


def test_ellipse_equation() -> None:
    expert = CoordinateGeometryExpert()
    result = expert.run("ellipse equation center 0 0 a 5 b 3")
    assert result.ok
    assert result.answer.result["equation"] == "(x - 0.0)^2/25.0 + (y - 0.0)^2/9.0 = 1"


def test_hyperbola_equation() -> None:
    expert = CoordinateGeometryExpert()
    result = expert.run("hyperbola equation center 0 0 a 5 b 3 orientation horizontal")
    assert result.ok
    assert result.answer.result["equation"] == "(x - 0.0)^2/25.0 - (y - 0.0)^2/9.0 = 1"


def test_translate_point() -> None:
    expert = CoordinateGeometryExpert()
    result = expert.run("translate point 1 2 dx 3 dy 4")
    assert result.ok
    assert result.answer.result["point"] == [4.0, 6.0]


def test_scale_point() -> None:
    expert = CoordinateGeometryExpert()
    result = expert.run("scale point 1 2 sx 3 sy 4")
    assert result.ok
    assert result.answer.result["point"] == [3.0, 8.0]


def test_rotate_point() -> None:
    expert = CoordinateGeometryExpert()
    result = expert.run("rotate point 1 0 angle 90")
    assert result.ok
    assert math.isclose(result.answer.result["point"][0], 0.0, abs_tol=1e-9)
    assert math.isclose(result.answer.result["point"][1], 1.0, abs_tol=1e-9)


def test_polygon_area() -> None:
    expert = CoordinateGeometryExpert()
    result = expert.run("polygon area points 0 0;4 0;4 3;0 3")
    assert result.ok
    assert result.answer.result["area"] == 12
