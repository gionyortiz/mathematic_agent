"""Tests for the differential geometry expert."""

from __future__ import annotations

import math

from math_agent.expert import DifferentialGeometryExpert


def test_define_differential_geometry() -> None:
    expert = DifferentialGeometryExpert()
    result = expert.run("define differential geometry")
    assert result.ok
    assert "definition" in result.answer.result


def test_define_manifold() -> None:
    expert = DifferentialGeometryExpert()
    result = expert.run("define manifold")
    assert result.ok
    assert "definition" in result.answer.result


def test_tangent_vector() -> None:
    expert = DifferentialGeometryExpert()
    result = expert.run("tangent vector x t^2 y t^3 at 2")
    assert result.ok
    assert result.answer.result["tangent"] == (4.0, 12.0)


def test_curve_speed() -> None:
    expert = DifferentialGeometryExpert()
    result = expert.run("curve speed x t^2 y t^3 at 2")
    assert result.ok
    assert math.isclose(result.answer.result["speed"], math.sqrt(160.0))


def test_unit_tangent() -> None:
    expert = DifferentialGeometryExpert()
    result = expert.run("unit tangent x t y t^2 at 1")
    assert result.ok
    ux, uy = result.answer.result["unit_tangent"]
    assert math.isclose(math.sqrt(ux * ux + uy * uy), 1.0)


def test_curvature() -> None:
    expert = DifferentialGeometryExpert()
    result = expert.run("curvature x t y t^2 at 1")
    assert result.ok
    assert math.isclose(result.answer.result["curvature"], 2 / (5 ** 1.5))


def test_first_fundamental_form() -> None:
    expert = DifferentialGeometryExpert()
    result = expert.run("first fundamental form E 1 F 0 G 4 du 3 dv 2")
    assert result.ok
    assert result.answer.result["ds2"] == 25


def test_gaussian_curvature() -> None:
    expert = DifferentialGeometryExpert()
    result = expert.run("gaussian curvature k1 2 k2 3")
    assert result.ok
    assert result.answer.result["K"] == 6


def test_mean_curvature() -> None:
    expert = DifferentialGeometryExpert()
    result = expert.run("mean curvature k1 2 k2 3")
    assert result.ok
    assert result.answer.result["H"] == 2.5


def test_normal_curvature() -> None:
    expert = DifferentialGeometryExpert()
    result = expert.run("normal curvature k1 2 k2 1 theta 0")
    assert result.ok
    assert math.isclose(result.answer.result["k_n"], 2.0)


def test_principal_curvatures_from_kh() -> None:
    expert = DifferentialGeometryExpert()
    result = expert.run("principal curvatures K 6 H 2.5")
    assert result.ok
    assert result.answer.result["principal_curvatures"] == (3.0, 2.0)


def test_flat_geodesic_step() -> None:
    expert = DifferentialGeometryExpert()
    result = expert.run("geodesic flat step x0 0 y0 0 vx 1 vy 2 h 0.5")
    assert result.ok
    assert result.answer.result["x1"] == 0.5
    assert result.answer.result["y1"] == 1.0
