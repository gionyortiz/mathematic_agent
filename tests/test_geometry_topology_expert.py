"""Tests for geometry and topology experts."""

from __future__ import annotations

import math

from math_agent.expert import GeometryExpert, TopologyExpert


def test_distance() -> None:
    expert = GeometryExpert()
    result = expert.run("distance between (0,0) and (3,4)")
    assert result.ok
    assert math.isclose(float(result.answer), 5.0, rel_tol=1e-9)
    assert result.verified


def test_angle() -> None:
    expert = GeometryExpert()
    result = expert.run("angle between (1,0) and (0,1)")
    assert result.ok
    assert math.isclose(float(result.answer), math.pi / 2, rel_tol=1e-9)
    assert result.verified


def test_polygon_area() -> None:
    expert = GeometryExpert()
    result = expert.run("polygon area of (0,0) (4,0) (4,3) (0,3)")
    assert result.ok
    assert math.isclose(float(result.answer), 12.0, rel_tol=1e-9)
    assert result.verified


def test_circle() -> None:
    expert = GeometryExpert()
    result = expert.run("circle radius 2")
    assert result.ok
    assert math.isclose(result.answer["area"], math.pi * 4, rel_tol=1e-9)
    assert result.verified


def test_euler_characteristic() -> None:
    expert = TopologyExpert()
    result = expert.run("euler characteristic with 8 vertices 12 edges 6 faces")
    assert result.ok
    assert result.answer.result["euler_characteristic"] == 2
    assert result.verified


def test_genus_and_betti() -> None:
    expert = TopologyExpert()
    genus = expert.run("genus from euler 2")
    betti = expert.run("betti numbers sphere dimension 2")
    assert genus.ok and genus.answer.result["genus"] == 0 and genus.verified
    assert betti.ok and betti.answer.result["betti"] == [1, 0, 1] and betti.verified
