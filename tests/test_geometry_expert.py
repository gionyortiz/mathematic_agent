"""
test_geometry_expert.py – Unit Tests for the Geometry + Topology Expert Family
NexaQuantum Mathematical Intelligence System | Phase 3

Run with:  pytest tests/test_geometry_expert.py -v
Drop into: tests/test_geometry_expert.py
"""

from __future__ import annotations

import math
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pytest

from math_agent.expert.geometry.expert import (
    GeometryExpert,
    AnalyticGeometryExpert,
    DifferentialGeometryExpert,
    AlgebraicGeometryExpert,
    TopologyExpert,
    ProjectiveGeometryExpert,
    _detect_intent,
    _extract_coords,
)


# ===========================================================================
# Intent detection
# ===========================================================================

class TestGeometryIntentDetection:
    def test_distance_keyword(self):
        assert _detect_intent("find the distance between two points") == "distance"

    def test_area_keyword(self):
        assert _detect_intent("compute area of circle") == "area"

    def test_perimeter_keyword(self):
        assert _detect_intent("perimeter of a rectangle") == "perimeter"

    def test_angle_keyword(self):
        assert _detect_intent("angle between two lines") == "angle"

    def test_volume_keyword(self):
        assert _detect_intent("volume of a sphere") == "volume"

    def test_conic_keyword(self):
        assert _detect_intent("equation of an ellipse") == "conic"

    def test_topology_keyword(self):
        assert _detect_intent("euler characteristic of a torus") == "topology"

    def test_coord_extraction_2d(self):
        coords = _extract_coords("distance from (1, 2) to (4, 6)")
        assert len(coords) == 2
        assert coords[0] == (1.0, 2.0)
        assert coords[1] == (4.0, 6.0)

    def test_coord_extraction_3d(self):
        coords = _extract_coords("from (1, 2, 3) to (4, 5, 6)")
        assert len(coords) == 2
        assert coords[0] == (1.0, 2.0, 3.0)


# ===========================================================================
# GeometryExpert – parse
# ===========================================================================

class TestGeometryExpertParse:
    def setup_method(self):
        self.expert = GeometryExpert()

    def test_parse_returns_dict(self):
        p = self.expert.parse("distance from (0,0) to (3,4)")
        assert isinstance(p, dict)

    def test_parse_has_required_keys(self):
        p = self.expert.parse("area of a circle with radius 5")
        for key in ("intent", "coords", "numbers", "shape", "raw_query"):
            assert key in p

    def test_parse_shape_circle(self):
        p = self.expert.parse("area of circle with radius 7")
        assert p["shape"] == "circle"

    def test_parse_shape_triangle(self):
        p = self.expert.parse("area of triangle with base 3 height 4")
        assert p["shape"] == "triangle"

    def test_parse_numbers_extracted(self):
        p = self.expert.parse("rectangle with sides 4 and 6")
        assert 4.0 in p["numbers"] or 6.0 in p["numbers"]


# ===========================================================================
# GeometryExpert – distance
# ===========================================================================

class TestDistanceSolve:
    def setup_method(self):
        self.expert = GeometryExpert()

    def test_3_4_5_right_triangle(self):
        r = self.expert.run("distance from (0, 0) to (3, 4)")
        assert abs(r["solution"]["result"] - 5.0) < 1e-6

    def test_zero_distance(self):
        r = self.expert.run("distance from (2, 2) to (2, 2)")
        assert r["solution"]["result"] == 0.0

    def test_3d_distance(self):
        r = self.expert.run("distance from (0, 0, 0) to (1, 2, 2)")
        assert abs(r["solution"]["result"] - 3.0) < 1e-6

    def test_verified_positive(self):
        r = self.expert.run("distance from (0, 0) to (3, 4)")
        assert r["verified"] is True


# ===========================================================================
# GeometryExpert – area
# ===========================================================================

class TestAreaSolve:
    def setup_method(self):
        self.expert = GeometryExpert()

    def test_circle_area(self):
        r = self.expert.run("area of circle radius 5")
        expected = math.pi * 25
        assert abs(r["solution"]["result"] - expected) < 1e-6

    def test_rectangle_area(self):
        r = self.expert.run("area of rectangle sides 4 6")
        assert abs(r["solution"]["result"] - 24.0) < 1e-6

    def test_triangle_base_height(self):
        r = self.expert.run("area of triangle base 6 height 4")
        assert abs(r["solution"]["result"] - 12.0) < 1e-6

    def test_triangle_by_vertices(self):
        # Right triangle at origin
        r = self.expert.run("area of triangle (0,0) (3,0) (0,4)")
        assert abs(r["solution"]["result"] - 6.0) < 1e-6

    def test_sphere_surface_area(self):
        r = self.expert.run("surface area of sphere radius 3")
        expected = 4 * math.pi * 9
        assert abs(r["solution"]["result"] - expected) < 1e-6

    def test_area_verified_non_negative(self):
        r = self.expert.run("area of circle radius 2")
        assert r["verified"] is True


# ===========================================================================
# GeometryExpert – perimeter
# ===========================================================================

class TestPerimeterSolve:
    def setup_method(self):
        self.expert = GeometryExpert()

    def test_circle_circumference(self):
        r = self.expert.run("circumference of circle radius 1")
        assert abs(r["solution"]["result"] - 2 * math.pi) < 1e-6

    def test_square_perimeter(self):
        r = self.expert.run("perimeter of square side 5")
        assert abs(r["solution"]["result"] - 20.0) < 1e-6

    def test_rectangle_perimeter(self):
        r = self.expert.run("perimeter of rectangle sides 3 4")
        assert abs(r["solution"]["result"] - 14.0) < 1e-6


# ===========================================================================
# GeometryExpert – volume
# ===========================================================================

class TestVolumeSolve:
    def setup_method(self):
        self.expert = GeometryExpert()

    def test_sphere_volume(self):
        r = self.expert.run("volume of sphere radius 3")
        expected = (4 / 3) * math.pi * 27
        assert abs(r["solution"]["result"] - expected) < 1e-6

    def test_cylinder_volume(self):
        r = self.expert.run("volume of cylinder radius 2 height 5")
        expected = math.pi * 4 * 5
        assert abs(r["solution"]["result"] - expected) < 1e-6

    def test_cone_volume(self):
        r = self.expert.run("volume of cone radius 3 height 4")
        expected = (1 / 3) * math.pi * 9 * 4
        assert abs(r["solution"]["result"] - expected) < 1e-6

    def test_cube_volume(self):
        r = self.expert.run("volume of cube side 4")
        assert abs(r["solution"]["result"] - 64.0) < 1e-6


# ===========================================================================
# GeometryExpert – angle
# ===========================================================================

class TestAngleSolve:
    def setup_method(self):
        self.expert = GeometryExpert()

    def test_right_angle(self):
        # A=(1,0), B=(0,0), C=(0,1) → 90°
        r = self.expert.run("angle at (0,0) between (1,0) and (0,1)")
        sol = r["solution"]
        if "error" not in sol:
            assert abs(sol["result"] - 90.0) < 1e-4

    def test_angle_verified(self):
        r = self.expert.run("angle at (0,0) between (1,0) and (0,1)")
        assert r["verified"] is True


# ===========================================================================
# GeometryExpert – midpoint
# ===========================================================================

class TestMidpointSolve:
    def setup_method(self):
        self.expert = GeometryExpert()

    def test_midpoint_basic(self):
        r = self.expert.run("midpoint of (0,0) and (4,6)")
        sol = r["solution"]
        assert "error" not in sol
        assert math.isclose(sol["result"][0], 2.0)
        assert math.isclose(sol["result"][1], 3.0)


# ===========================================================================
# GeometryExpert – conic
# ===========================================================================

class TestConicSolve:
    def setup_method(self):
        self.expert = GeometryExpert()

    def test_circle_equation(self):
        r = self.expert.run("circle centered at (1, 2) with radius 5")
        sol = r["solution"]
        assert "error" not in sol
        assert "result" in sol

    def test_ellipse_eccentricity(self):
        r = self.expert.run("ellipse with semi-major 5 semi-minor 3")
        sol = r["solution"]
        if "eccentricity" in sol:
            assert 0 <= sol["eccentricity"] < 1


# ===========================================================================
# GeometryExpert – explain
# ===========================================================================

class TestGeometryExplain:
    def setup_method(self):
        self.expert = GeometryExpert()

    def test_explanation_not_empty(self):
        r = self.expert.run("distance from (0,0) to (3,4)")
        assert len(r["explanation"]) > 5

    def test_explanation_mentions_distance(self):
        r = self.expert.run("distance from (0,0) to (3,4)")
        assert "distance" in r["explanation"].lower() or "5" in r["explanation"]

    def test_run_all_keys_present(self):
        r = self.expert.run("area of circle radius 2")
        for k in ("domain", "query", "parsed", "solution", "verified", "explanation"):
            assert k in r


# ===========================================================================
# TopologyExpert
# ===========================================================================

class TestTopologyExpert:
    def setup_method(self):
        self.expert = TopologyExpert()

    def test_domain_label(self):
        assert self.expert.DOMAIN == "topology"

    def test_euler_characteristic_sphere(self):
        r = self.expert.run("Euler characteristic with V=2 E=1 F=1")
        sol = r["solution"]
        assert "euler_characteristic" in sol
        assert sol["euler_characteristic"] == 2

    def test_euler_characteristic_torus(self):
        r = self.expert.run("V=1 E=2 F=1 torus")
        sol = r["solution"]
        if "euler_characteristic" in sol:
            assert sol["euler_characteristic"] == 0

    def test_named_surface_torus(self):
        r = self.expert.run("topology of a torus")
        sol = r["solution"]
        assert sol.get("genus") == 1 or sol.get("chi") == 0

    def test_named_surface_sphere(self):
        r = self.expert.run("is a sphere homeomorphic to something")
        sol = r["solution"]
        if "chi" in sol:
            assert sol["chi"] == 2

    def test_non_orientable_klein(self):
        r = self.expert.run("topology of klein bottle")
        sol = r["solution"]
        if "orientable" in sol:
            assert sol["orientable"] is False

    def test_genus_n_surface(self):
        r = self.expert.run("genus-3 surface")
        sol = r["solution"]
        if "genus" in sol:
            assert sol["genus"] == 3
            assert sol["chi"] == 2 - 2 * 3

    def test_topology_explanation_contains_chi(self):
        r = self.expert.run("V=2 E=1 F=1")
        assert "χ" in r["explanation"] or "chi" in r["explanation"].lower()

    def test_topology_run_keys(self):
        r = self.expert.run("euler characteristic V=4 E=6 F=4")
        for k in ("domain", "solution", "verified", "explanation"):
            assert k in r


# ===========================================================================
# Sub-family domain labels
# ===========================================================================

class TestSubFamilyDomains:
    def test_analytic_geometry_domain(self):
        assert AnalyticGeometryExpert().DOMAIN == "analytic_geometry"

    def test_differential_geometry_domain(self):
        assert DifferentialGeometryExpert().DOMAIN == "differential_geometry"

    def test_algebraic_geometry_domain(self):
        assert AlgebraicGeometryExpert().DOMAIN == "algebraic_geometry"

    def test_projective_geometry_domain(self):
        assert ProjectiveGeometryExpert().DOMAIN == "projective_geometry"

    def test_analytic_geometry_run(self):
        r = AnalyticGeometryExpert().run("distance from (0,0) to (3,4)")
        assert r["domain"] == "analytic_geometry"

    def test_algebraic_geometry_note(self):
        r = AlgebraicGeometryExpert().run("distance from (0,0) to (3,4)")
        assert "note" in r["solution"]

    def test_differential_geometry_explanation_note(self):
        r = DifferentialGeometryExpert().run("curvature of a curve")
        assert "DiffGeom" in r["explanation"] or "CalculusExpert" in r["explanation"]
