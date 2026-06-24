"""Focused tests for the complex geometry expert package."""

from __future__ import annotations

import math

from math_agent.expert.complex_geometry.expert import ComplexGeometryExpert


def test_define_complex_geometry() -> None:
    expert = ComplexGeometryExpert()
    result = expert.run("define complex geometry")
    assert result.ok
    assert "definition" in result.answer.result


def test_distance() -> None:
    expert = ComplexGeometryExpert()
    result = expert.run("distance z1 1 2 z2 4 6")
    assert result.ok
    assert math.isclose(result.answer.result["distance"], 5.0)


def test_midpoint() -> None:
    expert = ComplexGeometryExpert()
    result = expert.run("midpoint z1 1 2 z2 3 4")
    assert result.ok
    assert result.answer.result["midpoint"] == {"real": 2.0, "imag": 3.0}


def test_angle() -> None:
    expert = ComplexGeometryExpert()
    result = expert.run("angle z1 0 0 z2 1 1")
    assert result.ok
    assert math.isclose(result.answer.result["angle_degrees"], 45.0)


def test_rotate_point() -> None:
    expert = ComplexGeometryExpert()
    result = expert.run("rotate point 1 0 angle 90")
    assert result.ok
    assert math.isclose(result.answer.result["rotated"]["real"], 0.0, abs_tol=1e-9)
    assert math.isclose(result.answer.result["rotated"]["imag"], 1.0, abs_tol=1e-9)


def test_scale_point() -> None:
    expert = ComplexGeometryExpert()
    result = expert.run("scale point 1 2 factor 3")
    assert result.ok
    assert result.answer.result["scaled"] == {"real": 3.0, "imag": 6.0}


def test_translate_point() -> None:
    expert = ComplexGeometryExpert()
    result = expert.run("translate point 1 2 by 3 4")
    assert result.ok
    assert result.answer.result["translated"] == {"real": 4.0, "imag": 6.0}


def test_affine_map() -> None:
    expert = ComplexGeometryExpert()
    result = expert.run("affine map a 2 0 z 1 1 b 3 0")
    assert result.ok
    assert result.answer.result["value"] == {"real": 5.0, "imag": 2.0}


def test_mobius_identity() -> None:
    expert = ComplexGeometryExpert()
    result = expert.run("mobius transform a 1 0 b 0 0 c 0 0 d 1 0 z 2 3")
    assert result.ok
    assert result.answer.result["value"] == {"real": 2.0, "imag": 3.0}


def test_mobius_transform() -> None:
    expert = ComplexGeometryExpert()
    result = expert.run("mobius transform a 1 0 b 1 0 c 1 0 d 0 0 z 2 0")
    assert result.ok
    assert result.answer.result["value"] == {"real": 1.5, "imag": 0.0}


def test_mobius_fixed_points() -> None:
    expert = ComplexGeometryExpert()
    result = expert.run("mobius fixed points a 1 b 1 c 1 d 0")
    assert result.ok
    assert "fixed_points" in result.answer.result


def test_cross_ratio() -> None:
    expert = ComplexGeometryExpert()
    result = expert.run("cross ratio z1 0 0 z2 1 0 z3 2 0 z4 3 0")
    assert result.ok
    assert result.answer.result["cross_ratio"] == {"real": 1.3333333333333333, "imag": 0.0}


def test_circle() -> None:
    expert = ComplexGeometryExpert()
    result = expert.run("circle center 1 2 radius 5")
    assert result.ok
    assert result.answer.result["radius"] == 5


def test_point_on_circle() -> None:
    expert = ComplexGeometryExpert()
    result = expert.run("point on circle point 4 6 center 1 2 radius 5")
    assert result.ok
    assert result.answer.result["on_circle"] is True


def test_line_through() -> None:
    expert = ComplexGeometryExpert()
    result = expert.run("line through z1 0 0 z2 2 2")
    assert result.ok
    assert result.answer.result["direction"] == {"real": 2.0, "imag": 2.0}


def test_inversion() -> None:
    expert = ComplexGeometryExpert()
    result = expert.run("inversion point 2 0 center 0 0 radius 1")
    assert result.ok
    assert result.answer.result["inverted"] == {"real": 0.5, "imag": 0.0}


def test_reflect_real_axis() -> None:
    expert = ComplexGeometryExpert()
    result = expert.run("reflect real axis point 3 4")
    assert result.ok
    assert result.answer.result["reflected"] == {"real": 3.0, "imag": -4.0}


def test_reflect_imaginary_axis() -> None:
    expert = ComplexGeometryExpert()
    result = expert.run("reflect imaginary axis point 3 4")
    assert result.ok
    assert result.answer.result["reflected"] == {"real": -3.0, "imag": 4.0}


def test_conformal_local() -> None:
    expert = ComplexGeometryExpert()
    result = expert.run("conformal local derivative 0 2")
    assert result.ok
    assert math.isclose(result.answer.result["local_scale"], 2.0)
    assert math.isclose(result.answer.result["local_rotation_degrees"], 90.0)
