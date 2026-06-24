import math

from src.math_agent.expert.hyperbolic_trigonometry.expert import HyperbolicTrigonometryExpert


def test_define_hyperbolic_trigonometry():
    expert = HyperbolicTrigonometryExpert()
    result = expert.run("define hyperbolic trigonometry")
    assert result.ok
    assert "definition" in result.answer.result


def test_define_hyperbolic_law_of_cosines():
    expert = HyperbolicTrigonometryExpert()
    result = expert.run("define hyperbolic law of cosines")
    assert result.ok
    assert "definition" in result.answer.result


def test_basic_hyperbolic_functions():
    expert = HyperbolicTrigonometryExpert()

    assert math.isclose(expert.run("sinh x 1").answer.result["value"], math.sinh(1))
    assert math.isclose(expert.run("cosh x 1").answer.result["value"], math.cosh(1))
    assert math.isclose(expert.run("tanh x 1").answer.result["value"], math.tanh(1))
    assert math.isclose(expert.run("coth x 1").answer.result["value"], math.cosh(1) / math.sinh(1))
    assert math.isclose(expert.run("sech x 1").answer.result["value"], 1 / math.cosh(1))
    assert math.isclose(expert.run("csch x 1").answer.result["value"], 1 / math.sinh(1))


def test_inverse_hyperbolic_functions():
    expert = HyperbolicTrigonometryExpert()

    assert math.isclose(expert.run("arsinh value 1").answer.result["value"], math.asinh(1))
    assert math.isclose(expert.run("arcosh value 2").answer.result["value"], math.acosh(2))
    assert math.isclose(expert.run("artanh value 0.5").answer.result["value"], math.atanh(0.5))


def test_identity_cosh_sinh():
    expert = HyperbolicTrigonometryExpert()
    result = expert.run("identity cosh sinh x 1")
    assert result.ok
    assert math.isclose(result.answer.result["value"], 1)
    assert result.answer.result["matches_one"] is True


def test_addition_formulas():
    expert = HyperbolicTrigonometryExpert()

    sinh_result = expert.run("sinh addition x 1 y 2")
    cosh_result = expert.run("cosh addition x 1 y 2")
    tanh_result = expert.run("tanh addition x 0.2 y 0.3")

    assert sinh_result.ok
    assert cosh_result.ok
    assert tanh_result.ok
    assert math.isclose(sinh_result.answer.result["value"], math.sinh(3))
    assert math.isclose(cosh_result.answer.result["value"], math.cosh(3))
    assert math.isclose(tanh_result.answer.result["value"], math.tanh(0.5))


def test_double_angle_formulas():
    expert = HyperbolicTrigonometryExpert()

    sinh_result = expert.run("double angle sinh x 1")
    cosh_result = expert.run("double angle cosh x 1")
    tanh_result = expert.run("double angle tanh x 1")

    assert sinh_result.ok
    assert cosh_result.ok
    assert tanh_result.ok
    assert math.isclose(sinh_result.answer.result["value"], math.sinh(2))
    assert math.isclose(cosh_result.answer.result["value"], math.cosh(2))
    assert math.isclose(tanh_result.answer.result["value"], math.tanh(2))


def test_right_triangle_hypotenuse():
    expert = HyperbolicTrigonometryExpert()
    result = expert.run("right triangle hypotenuse legs a 1 b 2 curvature_radius 1")
    assert result.ok
    expected = math.acosh(math.cosh(1) * math.cosh(2))
    assert math.isclose(result.answer.result["hypotenuse"], expected)


def test_right_triangle_missing_leg():
    expert = HyperbolicTrigonometryExpert()
    result = expert.run("right triangle missing leg hypotenuse 2 leg 1 curvature_radius 1")
    assert result.ok
    expected = math.acosh(math.cosh(2) / math.cosh(1))
    assert math.isclose(result.answer.result["leg"], expected)


def test_right_triangle_angle():
    expert = HyperbolicTrigonometryExpert()
    result = expert.run("right triangle angle side_a 1 hypotenuse 2 curvature_radius 1")
    assert result.ok
    expected = math.degrees(math.asin(math.sinh(1) / math.sinh(2)))
    assert math.isclose(result.answer.result["angle_degrees"], expected)


def test_law_cosines_side():
    expert = HyperbolicTrigonometryExpert()
    result = expert.run("law cosine side a 1 b 1 angle_c 60 curvature_radius 1")
    assert result.ok
    expected = math.acosh(math.cosh(1) * math.cosh(1) - math.sinh(1) * math.sinh(1) * math.cos(math.radians(60)))
    assert math.isclose(result.answer.result["side_c"], expected)


def test_law_cosines_angle():
    expert = HyperbolicTrigonometryExpert()
    result = expert.run("law cosine angle a 1 b 1 c 1 curvature_radius 1")
    assert result.ok
    numerator = math.cosh(1) * math.cosh(1) - math.cosh(1)
    denominator = math.sinh(1) * math.sinh(1)
    expected = math.degrees(math.acos(numerator / denominator))
    assert math.isclose(result.answer.result["angle_c_degrees"], expected)


def test_law_sines_side():
    expert = HyperbolicTrigonometryExpert()
    result = expert.run("law sine side side_a 1 angle_a 30 angle_b 45 curvature_radius 1")
    assert result.ok
    expected = math.asinh(math.sinh(1) * math.sin(math.radians(45)) / math.sin(math.radians(30)))
    assert math.isclose(result.answer.result["side_b"], expected)


def test_law_sines_angle():
    expert = HyperbolicTrigonometryExpert()
    result = expert.run("law sine angle side_a 1 side_b 0.5 angle_a 30 curvature_radius 1")
    assert result.ok
    expected = math.degrees(math.asin(math.sinh(0.5) * math.sin(math.radians(30)) / math.sinh(1)))
    assert result.answer.result["possible"] is True
    assert math.isclose(result.answer.result["angle_b_degrees"], expected)


def test_triangle_defect():
    expert = HyperbolicTrigonometryExpert()
    result = expert.run("triangle defect angles 40 50 60")
    assert result.ok
    assert result.answer.result["defect_degrees"] == 30
    assert result.answer.result["valid_hyperbolic_triangle"] is True


def test_triangle_area():
    expert = HyperbolicTrigonometryExpert()
    result = expert.run("triangle area angles 40 50 60 curvature_radius 2")
    assert result.ok
    assert math.isclose(result.answer.result["area"], 4 * math.radians(30))


def test_angle_of_parallelism():
    expert = HyperbolicTrigonometryExpert()
    result = expert.run("parallel angle distance 1 curvature_radius 1")
    assert result.ok
    expected = math.degrees(2 * math.atan(math.exp(-1)))
    assert math.isclose(result.answer.result["angle_degrees"], expected)


def test_hyperbolic_circle_circumference():
    expert = HyperbolicTrigonometryExpert()
    result = expert.run("circle circumference curvature_radius 2 hyperbolic_radius 1")
    assert result.ok
    assert math.isclose(result.answer.result["circumference"], 4 * math.pi * math.sinh(0.5))


def test_hyperbolic_disk_area():
    expert = HyperbolicTrigonometryExpert()
    result = expert.run("disk area curvature_radius 2 hyperbolic_radius 1")
    assert result.ok
    assert math.isclose(result.answer.result["area"], 8 * math.pi * (math.cosh(0.5) - 1))
