"""Tests for the Elliptic Geometry expert."""

from __future__ import annotations

import math

import pytest

from math_agent.expert import EllipticGeometryExpert


@pytest.fixture()
def expert():
    return EllipticGeometryExpert()


def test_define_elliptic_geometry(expert):
    result = expert.run("define elliptic geometry")
    assert result.ok
    assert "definition" in result.answer.result


def test_define_great_circle(expert):
    result = expert.run("define great circle")
    assert result.ok
    assert "definition" in result.answer.result


def test_parallel_property(expert):
    result = expert.run("parallel property")
    assert result.ok
    assert "No parallel lines" in result.answer.result["property"]


def test_antipodal_identification(expert):
    result = expert.run("antipodal identify point 1 0 0")
    assert result.ok
    assert result.answer.result["antipodal"] == [-1.0, -0.0, -0.0]
    assert result.answer.result["same_elliptic_point"] is True


def test_unit_vector_lat_lon(expert):
    result = expert.run("unit vector lat 0 lon 0")
    assert result.ok
    assert result.answer.result["vector"] == [1.0, 0.0, 0.0]


def test_central_angle_vectors(expert):
    result = expert.run("central angle vectors a 1 0 0 b 0 1 0")
    assert result.ok
    assert math.isclose(result.answer.result["angle_degrees"], 90.0)


def test_spherical_distance(expert):
    result = expert.run("spherical distance radius 6371 angle_degrees 90")
    assert result.ok
    assert math.isclose(result.answer.result["distance"], 6371 * math.pi / 2)


def test_great_circle_distance_lat_lon(expert):
    result = expert.run("great circle distance radius 6371 lat1 0 lon1 0 lat2 0 lon2 90")
    assert result.ok
    assert math.isclose(result.answer.result["distance"], 6371 * math.pi / 2, rel_tol=1e-9)


def test_chord_distance(expert):
    result = expert.run("chord distance radius 1 angle_degrees 90")
    assert result.ok
    assert math.isclose(result.answer.result["chord"], math.sqrt(2))


def test_arc_length(expert):
    result = expert.run("arc length radius 2 angle_degrees 60")
    assert result.ok
    assert math.isclose(result.answer.result["arc_length"], 2 * math.pi / 3)


def test_angle_excess(expert):
    result = expert.run("angle excess angles 90 90 90")
    assert result.ok
    assert result.answer.result["excess_degrees"] == 90


def test_triangle_area_from_angles(expert):
    result = expert.run("triangle area radius 1 angles 90 90 90")
    assert result.ok
    assert math.isclose(result.answer.result["area"], math.pi / 2)


def test_triangle_area_from_excess(expert):
    result = expert.run("triangle area excess radius 2 excess_degrees 30")
    assert result.ok
    assert math.isclose(result.answer.result["area"], 4 * math.pi / 6)


def test_spherical_law_cosines_side(expert):
    result = expert.run("spherical law cosine side a 60 b 60 angle_c 60")
    assert result.ok
    assert "side_c_degrees" in result.answer.result


def test_spherical_law_sines_side(expert):
    result = expert.run("spherical law sine side_a 30 angle_a 40 angle_b 50")
    assert result.ok
    assert "side_b_degrees" in result.answer.result


def test_curvature_from_radius(expert):
    result = expert.run("curvature radius radius 2")
    assert result.ok
    assert result.answer.result["curvature"] == 0.25


def test_radius_from_curvature(expert):
    result = expert.run("radius curvature curvature 0.25")
    assert result.ok
    assert result.answer.result["radius"] == 2


def test_sphere_circumference(expert):
    result = expert.run("sphere circumference radius 2")
    assert result.ok
    assert math.isclose(result.answer.result["circumference"], 4 * math.pi)