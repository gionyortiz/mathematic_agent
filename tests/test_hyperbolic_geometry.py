import math

from src.math_agent.expert.hyperbolic_geometry.expert import HyperbolicGeometryExpert


def test_define_hyperbolic_geometry():
    expert = HyperbolicGeometryExpert()
    result = expert.run("define hyperbolic geometry")
    assert result.ok
    assert "definition" in result.answer.result


def test_define_poincare_disk():
    expert = HyperbolicGeometryExpert()
    result = expert.run("define poincare disk")
    assert result.ok
    assert "definition" in result.answer.result


def test_curvature_from_radius():
    expert = HyperbolicGeometryExpert()
    result = expert.run("curvature from radius radius 2")
    assert result.ok
    assert result.answer.result["curvature"] == -0.25


def test_radius_from_curvature():
    expert = HyperbolicGeometryExpert()
    result = expert.run("radius from curvature curvature -0.25")
    assert result.ok
    assert result.answer.result["radius"] == 2


def test_poincare_disk_check():
    expert = HyperbolicGeometryExpert()
    result = expert.run("poincare disk check x 0.3 y 0.4")
    assert result.ok
    assert result.answer.result["inside"] is True
    assert math.isclose(result.answer.result["radius_squared"], 0.25)


def test_upper_half_plane_check():
    expert = HyperbolicGeometryExpert()
    result = expert.run("upper half plane check x 1 y 2")
    assert result.ok
    assert result.answer.result["inside"] is True


def test_poincare_metric_factor():
    expert = HyperbolicGeometryExpert()
    result = expert.run("poincare metric factor x 0.3 y 0.4")
    assert result.ok
    assert math.isclose(result.answer.result["factor"], 2 / 0.75)


def test_poincare_distance():
    expert = HyperbolicGeometryExpert()
    result = expert.run("poincare distance p1 0 0 p2 0.5 0")
    assert result.ok
    assert math.isclose(result.answer.result["distance"], 2 * math.atanh(0.5))


def test_upper_half_plane_distance():
    expert = HyperbolicGeometryExpert()
    result = expert.run("upper half plane distance p1 0 1 p2 0 2")
    assert result.ok
    assert math.isclose(result.answer.result["distance"], math.log(2))


def test_minkowski_inner():
    expert = HyperbolicGeometryExpert()
    result = expert.run("minkowski inner u 1 0 0 v 1 0 0")
    assert result.ok
    assert result.answer.result["inner"] == -1


def test_hyperboloid_check():
    expert = HyperbolicGeometryExpert()
    result = expert.run("hyperboloid check point 1 0 0")
    assert result.ok
    assert result.answer.result["on_hyperboloid"] is True


def test_hyperboloid_distance():
    expert = HyperbolicGeometryExpert()
    result = expert.run("hyperboloid distance p1 1 0 0 p2 1.5430806348 1.1752011936 0")
    assert result.ok
    assert math.isclose(result.answer.result["distance"], 1.0, rel_tol=1e-8)


def test_disk_to_hyperboloid():
    expert = HyperbolicGeometryExpert()
    result = expert.run("disk to hyperboloid x 0.5 y 0")
    assert result.ok
    assert math.isclose(result.answer.result["point"][0], 5 / 3)
    assert math.isclose(result.answer.result["point"][1], 4 / 3)
    assert math.isclose(result.answer.result["point"][2], 0)


def test_hyperboloid_to_disk():
    expert = HyperbolicGeometryExpert()
    result = expert.run("hyperboloid to disk point 1.6666666667 1.3333333333 0")
    assert result.ok
    assert math.isclose(result.answer.result["point"][0], 0.5, rel_tol=1e-8)
    assert math.isclose(result.answer.result["point"][1], 0.0, abs_tol=1e-8)


def test_poincare_to_klein():
    expert = HyperbolicGeometryExpert()
    result = expert.run("poincare to klein x 0.5 y 0")
    assert result.ok
    assert result.answer.result["point"] == [0.8, 0.0]


def test_klein_to_poincare():
    expert = HyperbolicGeometryExpert()
    result = expert.run("klein to poincare x 0.8 y 0")
    assert result.ok
    assert math.isclose(result.answer.result["point"][0], 0.5)
    assert math.isclose(result.answer.result["point"][1], 0.0)


def test_hyperbolic_circle_circumference():
    expert = HyperbolicGeometryExpert()
    result = expert.run("circle circumference radius 2 hyperbolic_radius 1")
    assert result.ok
    assert math.isclose(result.answer.result["circumference"], 4 * math.pi * math.sinh(0.5))


def test_hyperbolic_disk_area():
    expert = HyperbolicGeometryExpert()
    result = expert.run("disk area radius 2 hyperbolic_radius 1")
    assert result.ok
    assert math.isclose(result.answer.result["area"], 8 * math.pi * (math.cosh(0.5) - 1))


def test_angle_defect():
    expert = HyperbolicGeometryExpert()
    result = expert.run("angle defect angles 40 50 60")
    assert result.ok
    assert result.answer.result["defect_degrees"] == 30
    assert result.answer.result["valid_hyperbolic_triangle"] is True


def test_triangle_area_from_angles():
    expert = HyperbolicGeometryExpert()
    result = expert.run("triangle area angles 40 50 60 curvature_radius 1")
    assert result.ok
    assert math.isclose(result.answer.result["area"], math.radians(30))


def test_law_cosines_side():
    expert = HyperbolicGeometryExpert()
    result = expert.run("hyperbolic law cosine side a 1 b 1 angle_c 60 curvature_radius 1")
    assert result.ok
    assert result.answer.result["side_c"] > 0


def test_law_cosines_angle():
    expert = HyperbolicGeometryExpert()
    result = expert.run("hyperbolic law cosine angle a 1 b 1 c 1 curvature_radius 1")
    assert result.ok
    assert 0 < result.answer.result["angle_c"] < 180


def test_law_sines_side():
    expert = HyperbolicGeometryExpert()
    result = expert.run("hyperbolic law sine side side_a 1 angle_a 30 angle_b 45 curvature_radius 1")
    assert result.ok
    assert result.answer.result["side_b"] > 0


def test_angle_of_parallelism():
    expert = HyperbolicGeometryExpert()
    result = expert.run("parallel angle distance 1 curvature_radius 1")
    assert result.ok
    expected = math.degrees(2 * math.atan(math.exp(-1)))
    assert math.isclose(result.answer.result["angle_degrees"], expected)


def test_geodesic_circle_curvature():
    expert = HyperbolicGeometryExpert()
    result = expert.run("geodesic circle curvature radius 1 curvature_radius 1")
    assert result.ok
    assert math.isclose(result.answer.result["curvature"], 1 / math.tanh(1))


def test_isometry_classification():
    expert = HyperbolicGeometryExpert()
    assert expert.run("isometry classify trace 3").answer.result["classification"] == "hyperbolic"
    assert expert.run("isometry classify trace 1").answer.result["classification"] == "elliptic"
    assert expert.run("isometry classify trace 2").answer.result["classification"] == "parabolic"
