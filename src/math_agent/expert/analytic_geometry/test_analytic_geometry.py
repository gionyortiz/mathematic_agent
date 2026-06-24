"""Focused tests for the analytic geometry expert package."""

from __future__ import annotations

import math

from math_agent.expert.analytic_geometry.expert import AnalyticGeometryExpert


def test_distance_2d() -> None:
    expert = AnalyticGeometryExpert()
    result = expert.run("distance between 0 0 and 3 4")
    assert result.ok
    assert math.isclose(result.answer.result["distance"], 5.0)


def test_midpoint() -> None:
    expert = AnalyticGeometryExpert()
    result = expert.run("midpoint between 0 0 and 4 6")
    assert result.ok
    assert result.answer.result["midpoint"] == [2.0, 3.0]


def test_slope() -> None:
    expert = AnalyticGeometryExpert()
    result = expert.run("slope between 1 2 and 3 6")
    assert result.ok
    assert math.isclose(result.answer.result["slope"], 2.0)


def test_line_through_points() -> None:
    expert = AnalyticGeometryExpert()
    result = expert.run("line through 0 0 and 2 2")
    assert result.ok
    assert result.answer.result["slope"] == 1.0


def test_circle_equation() -> None:
    expert = AnalyticGeometryExpert()
    result = expert.run("circle center 1 2 radius 5")
    assert result.ok
    assert result.answer.result["radius"] == 5


def test_conic_classification_circle() -> None:
    expert = AnalyticGeometryExpert()
    result = expert.run("classify conic A 1 B 0 C 1 D 0 E 0 F -25")
    assert result.ok
    assert result.answer.result["classification"] == "ellipse/circle"


def test_line_intersection() -> None:
    expert = AnalyticGeometryExpert()
    result = expert.run("line intersection x + y = 4 and x - y = 2")
    assert result.ok
    assert result.answer.result["count"] == 1


def test_circle_line_intersection() -> None:
    expert = AnalyticGeometryExpert()
    result = expert.run("circle line intersection circle x^2 + y^2 - 25 = 0 line y - x = 0")
    assert result.ok
    assert result.answer.result["count"] == 2


def test_3d_distance() -> None:
    expert = AnalyticGeometryExpert()
    result = expert.run("3d distance between 0 0 0 and 1 2 2")
    assert result.ok
    assert math.isclose(result.answer.result["distance"], 3.0)


def test_vector_3d() -> None:
    expert = AnalyticGeometryExpert()
    result = expert.run("vector from 1 2 3 to 4 6 8")
    assert result.ok
    assert result.answer.result["vector"] == [3.0, 4.0, 5.0]


def test_projectile_trajectory_point() -> None:
    expert = AnalyticGeometryExpert()
    result = expert.run("trajectory point x0 0 y0 0 vx 10 vy 20 t 2 gravity 9.8")
    assert result.ok
    assert result.answer.result["point"] == [20.0, 20.4]
