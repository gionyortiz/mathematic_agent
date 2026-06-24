import math

from math_agent.expert.integral_geometry.expert import IntegralGeometryExpert


def test_define_integral_geometry():
    expert = IntegralGeometryExpert()
    result = expert.run("define integral geometry")
    assert result.ok
    assert "definition" in result.answer.result


def test_define_crofton_formula():
    expert = IntegralGeometryExpert()
    result = expert.run("define crofton formula")
    assert result.ok
    assert "definition" in result.answer.result


def test_crofton_length():
    expert = IntegralGeometryExpert()
    result = expert.run("crofton length integral_count 40")
    assert result.ok
    assert result.answer.result["length"] == 10


def test_crofton_line_integral():
    expert = IntegralGeometryExpert()
    result = expert.run("crofton line integral length 10")
    assert result.ok
    assert result.answer.result["integral_count"] == 40


def test_mean_width_from_perimeter():
    expert = IntegralGeometryExpert()
    result = expert.run("mean width from perimeter perimeter 6.283185307179586")
    assert result.ok
    assert math.isclose(result.answer.result["mean_width"], 2.0)


def test_perimeter_from_mean_width():
    expert = IntegralGeometryExpert()
    result = expert.run("perimeter from mean width mean_width 2")
    assert result.ok
    assert math.isclose(result.answer.result["perimeter"], 2 * math.pi)


def test_surface_area_from_mean_projection():
    expert = IntegralGeometryExpert()
    result = expert.run("surface area from mean projection mean_projected_area 10")
    assert result.ok
    assert result.answer.result["surface_area"] == 40


def test_mean_projection_from_surface_area():
    expert = IntegralGeometryExpert()
    result = expert.run("mean projection from surface area surface_area 40")
    assert result.ok
    assert result.answer.result["mean_projected_area"] == 10


def test_radon_disk():
    expert = IntegralGeometryExpert()
    result = expert.run("radon disk radius 5 offset 3")
    assert result.ok
    assert result.answer.result["value"] == 8


def test_circle_chord_length():
    expert = IntegralGeometryExpert()
    result = expert.run("circle chord length radius 5 offset 3")
    assert result.ok
    assert result.answer.result["length"] == 8


def test_steiner_area():
    expert = IntegralGeometryExpert()
    result = expert.run("steiner area area 10 perimeter 6 radius 0.5 euler 1")
    assert result.ok
    assert math.isclose(result.answer.result["area"], 13 + math.pi * 0.25)


def test_steiner_perimeter():
    expert = IntegralGeometryExpert()
    result = expert.run("steiner perimeter perimeter 6 radius 0.5 euler 1")
    assert result.ok
    assert math.isclose(result.answer.result["perimeter"], 6 + math.pi)


def test_intrinsic_volumes_2d():
    expert = IntegralGeometryExpert()
    result = expert.run("intrinsic volumes 2d area 10 perimeter 6 euler 1")
    assert result.ok
    assert result.answer.result["v0"] == 1
    assert result.answer.result["v1"] == 3
    assert result.answer.result["v2"] == 10


def test_steiner_from_intrinsic():
    expert = IntegralGeometryExpert()
    result = expert.run("steiner from intrinsic v0 1 v1 3 v2 10 radius 0.5")
    assert result.ok
    assert math.isclose(result.answer.result["area"], 10 + 3 + math.pi * 0.25)


def test_tube_area():
    expert = IntegralGeometryExpert()
    result = expert.run("tube area curve_length 10 radius 0.5 caps 1")
    assert result.ok
    assert math.isclose(result.answer.result["area"], 10 + math.pi * 0.25)


def test_buffon_probability():
    expert = IntegralGeometryExpert()
    result = expert.run("buffon probability needle_length 1 spacing 2")
    assert result.ok
    assert math.isclose(result.answer.result["probability"], 1 / math.pi)


def test_mean_chord_length_planar():
    expert = IntegralGeometryExpert()
    result = expert.run("mean chord length planar area 10 perimeter 5")
    assert result.ok
    assert math.isclose(result.answer.result["mean_chord_length"], 2 * math.pi)


def test_mean_chord_length_3d():
    expert = IntegralGeometryExpert()
    result = expert.run("mean chord length 3d volume 100 surface_area 80")
    assert result.ok
    assert result.answer.result["mean_chord_length"] == 5


def test_isoperimetric_ratio():
    expert = IntegralGeometryExpert()
    result = expert.run("isoperimetric ratio area 10 perimeter 12")
    assert result.ok
    assert math.isclose(result.answer.result["ratio"], 144 / (40 * math.pi))


def test_isoperimetric_deficit():
    expert = IntegralGeometryExpert()
    result = expert.run("isoperimetric deficit area 10 perimeter 12")
    assert result.ok
    assert math.isclose(result.answer.result["deficit"], 144 - 40 * math.pi)


def test_euler_characteristic():
    expert = IntegralGeometryExpert()
    result = expert.run("euler characteristic components 3 holes 1")
    assert result.ok
    assert result.answer.result["euler_characteristic"] == 2


def test_valuation_union():
    expert = IntegralGeometryExpert()
    result = expert.run("valuation union measure_a 5 measure_b 7 intersection 2")
    assert result.ok
    assert result.answer.result["measure_union"] == 10


def test_rectangle_projection_width():
    expert = IntegralGeometryExpert()
    result = expert.run("projection width rectangle width 2 height 3 angle 0")
    assert result.ok
    assert result.answer.result["projection_width"] == 2


def test_sampled_transform_rank():
    expert = IntegralGeometryExpert()
    result = expert.run("sampled transform rank matrix 1 2;2 4")
    assert result.ok
    assert result.answer.result["rank"] == 1
