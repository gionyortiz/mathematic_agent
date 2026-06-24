"""Tests for the Euclidean Geometry expert."""

from __future__ import annotations

import math

import pytest

from math_agent.expert import EuclideanGeometryExpert


@pytest.fixture()
def expert() -> EuclideanGeometryExpert:
    return EuclideanGeometryExpert()


def test_define_euclidean_geometry(expert: EuclideanGeometryExpert) -> None:
    result = expert.run("define euclidean geometry")
    assert result.ok
    assert "definition" in result.answer.result


def test_distance(expert: EuclideanGeometryExpert) -> None:
    result = expert.run("distance p1 0 0 p2 3 4")
    assert result.ok
    assert result.answer.result["distance"] == 5


def test_midpoint(expert: EuclideanGeometryExpert) -> None:
    result = expert.run("midpoint p1 0 0 p2 4 6")
    assert result.ok
    assert result.answer.result["midpoint"] == [2.0, 3.0]


def test_slope_points(expert: EuclideanGeometryExpert) -> None:
    result = expert.run("slope points p1 1 2 p2 3 6")
    assert result.ok
    assert result.answer.result["slope"] == 2


def test_line_through_points(expert: EuclideanGeometryExpert) -> None:
    result = expert.run("line through points p1 1 2 p2 3 6")
    assert result.ok
    assert result.answer.result["slope"] == 2
    assert result.answer.result["intercept"] == 0


def test_parallel_slopes(expert: EuclideanGeometryExpert) -> None:
    result = expert.run("parallel slopes m1 2 m2 2")
    assert result.ok
    assert result.answer.result["parallel"] is True


def test_perpendicular_slopes(expert: EuclideanGeometryExpert) -> None:
    result = expert.run("perpendicular slopes m1 2 m2 -0.5")
    assert result.ok
    assert result.answer.result["perpendicular"] is True


def test_pythagorean_hypotenuse(expert: EuclideanGeometryExpert) -> None:
    result = expert.run("pythagorean hypotenuse a 3 b 4")
    assert result.ok
    assert result.answer.result["hypotenuse"] == 5


def test_pythagorean_leg(expert: EuclideanGeometryExpert) -> None:
    result = expert.run("pythagorean leg hypotenuse 5 leg 3")
    assert result.ok
    assert result.answer.result["leg"] == 4


def test_pythagorean_check(expert: EuclideanGeometryExpert) -> None:
    result = expert.run("pythagorean check a 3 b 4 c 5")
    assert result.ok
    assert result.answer.result["is_right_triangle"] is True


def test_triangle_area_base_height(expert: EuclideanGeometryExpert) -> None:
    result = expert.run("triangle area base 10 height 5")
    assert result.ok
    assert result.answer.result["area"] == 25


def test_triangle_perimeter(expert: EuclideanGeometryExpert) -> None:
    result = expert.run("triangle perimeter sides 3 4 5")
    assert result.ok
    assert result.answer.result["perimeter"] == 12
    assert result.answer.result["valid_triangle"] is True


def test_triangle_missing_angle(expert: EuclideanGeometryExpert) -> None:
    result = expert.run("triangle missing angle a 60 b 70")
    assert result.ok
    assert result.answer.result["angle"] == 50


def test_triangle_area_coordinates(expert: EuclideanGeometryExpert) -> None:
    result = expert.run("triangle area coordinates points 0 0;4 0;0 3")
    assert result.ok
    assert result.answer.result["area"] == 6


def test_circle_area(expert: EuclideanGeometryExpert) -> None:
    result = expert.run("circle area radius 3")
    assert result.ok
    assert math.isclose(result.answer.result["area"], math.pi * 9)


def test_circle_circumference(expert: EuclideanGeometryExpert) -> None:
    result = expert.run("circle circumference radius 3")
    assert result.ok
    assert math.isclose(result.answer.result["circumference"], 6 * math.pi)


def test_arc_length(expert: EuclideanGeometryExpert) -> None:
    result = expert.run("arc length radius 3 angle_degrees 60")
    assert result.ok
    assert math.isclose(result.answer.result["arc_length"], math.pi)


def test_sector_area(expert: EuclideanGeometryExpert) -> None:
    result = expert.run("sector area radius 3 angle_degrees 60")
    assert result.ok
    assert math.isclose(result.answer.result["area"], 1.5 * math.pi)


def test_rectangle_area_perimeter(expert: EuclideanGeometryExpert) -> None:
    assert expert.run("rectangle area width 4 height 5").answer.result["area"] == 20
    assert expert.run("rectangle perimeter width 4 height 5").answer.result["perimeter"] == 18


def test_polygon_interior_sum(expert: EuclideanGeometryExpert) -> None:
    result = expert.run("polygon interior sum sides 5")
    assert result.ok
    assert result.answer.result["sum_degrees"] == 540


def test_regular_polygon_angles(expert: EuclideanGeometryExpert) -> None:
    interior = expert.run("regular polygon interior angle sides 6")
    exterior = expert.run("regular polygon exterior angle sides 6")
    assert interior.ok
    assert exterior.ok
    assert interior.answer.result["angle_degrees"] == 120
    assert exterior.answer.result["angle_degrees"] == 60


def test_translate_point(expert: EuclideanGeometryExpert) -> None:
    result = expert.run("translate point x 1 y 2 dx 3 dy 4")
    assert result.ok
    assert result.answer.result["point"] == [4, 6]


def test_rotate_point(expert: EuclideanGeometryExpert) -> None:
    result = expert.run("rotate point x 1 y 0 angle_degrees 90")
    assert result.ok
    assert math.isclose(result.answer.result["point"][0], 0.0, abs_tol=1e-9)
    assert math.isclose(result.answer.result["point"][1], 1.0, abs_tol=1e-9)


def test_reflect_point(expert: EuclideanGeometryExpert) -> None:
    result = expert.run("reflect point x 2 y -3 axis x")
    assert result.ok
    assert result.answer.result["point"] == [2, 3]