import math

from math_agent.expert.integral_calculus.expert import IntegralCalculusExpert


def test_define_integral_calculus():
    expert = IntegralCalculusExpert()
    result = expert.run("define integral calculus")
    assert result.ok
    assert "definition" in result.answer.result


def test_define_definite_integral():
    expert = IntegralCalculusExpert()
    result = expert.run("define definite integral")
    assert result.ok
    assert "definition" in result.answer.result


def test_power_antiderivative():
    expert = IntegralCalculusExpert()
    result = expert.run("power antiderivative coefficient 3 power 2")
    assert result.ok
    assert result.answer.result["type"] == "power"
    assert result.answer.result["coefficient"] == 1
    assert result.answer.result["power"] == 3


def test_power_definite_integral():
    expert = IntegralCalculusExpert()
    result = expert.run("power definite integral coefficient 3 power 2 lower 0 upper 2")
    assert result.ok
    assert result.answer.result["integral"] == 8


def test_polynomial_antiderivative():
    expert = IntegralCalculusExpert()
    result = expert.run("polynomial antiderivative coefficients 1 2 3")
    assert result.ok
    assert result.answer.result["coefficients"] == [0.0, 1.0, 1.0, 1.0]


def test_polynomial_definite_integral():
    expert = IntegralCalculusExpert()
    result = expert.run("polynomial definite integral coefficients 1 2 3 lower 0 upper 1")
    assert result.ok
    assert result.answer.result["integral"] == 3


def test_exponential_definite_integral():
    expert = IntegralCalculusExpert()
    result = expert.run("exponential definite integral coefficient 2 rate 3 lower 0 upper 1")
    assert result.ok
    expected = 2 * (math.exp(3) - 1) / 3
    assert math.isclose(result.answer.result["integral"], expected)


def test_reciprocal_definite_integral():
    expert = IntegralCalculusExpert()
    result = expert.run("reciprocal definite integral coefficient 2 lower 1 upper 4")
    assert result.ok
    assert math.isclose(result.answer.result["integral"], 2 * math.log(4))


def test_linear_substitution_definite():
    expert = IntegralCalculusExpert()
    result = expert.run("linear substitution definite coefficient 3 a 2 b 1 power 2 lower 0 upper 1")
    assert result.ok
    expected = 3 * ((3**3) - (1**3)) / (2 * 3)
    assert math.isclose(result.answer.result["integral"], expected)


def test_left_and_right_riemann_sum():
    expert = IntegralCalculusExpert()

    left = expert.run("riemann sum left values 1 2 3 dx 0.5")
    right = expert.run("riemann sum right values 1 2 3 dx 0.5")

    assert left.ok
    assert right.ok
    assert left.answer.result["sum"] == 1.5
    assert right.answer.result["sum"] == 2.5


def test_midpoint_rule():
    expert = IntegralCalculusExpert()
    result = expert.run("midpoint rule values 1 2 3 dx 0.5")
    assert result.ok
    assert result.answer.result["estimate"] == 3


def test_trapezoidal_rule():
    expert = IntegralCalculusExpert()
    result = expert.run("trapezoidal rule values 1 2 3 dx 0.5")
    assert result.ok
    assert result.answer.result["estimate"] == 2


def test_simpson_rule():
    expert = IntegralCalculusExpert()
    result = expert.run("simpson rule values 1 4 1 dx 0.5")
    assert result.ok
    assert result.answer.result["estimate"] == 3


def test_average_value_from_integral():
    expert = IntegralCalculusExpert()
    result = expert.run("average value integral 10 lower 0 upper 2")
    assert result.ok
    assert result.answer.result["average_value"] == 5


def test_average_value_polynomial():
    expert = IntegralCalculusExpert()
    result = expert.run("average value polynomial coefficients 0 1 lower 0 upper 2")
    assert result.ok
    assert result.answer.result["integral"] == 2
    assert result.answer.result["average_value"] == 1


def test_area_between_polynomial_curves():
    expert = IntegralCalculusExpert()
    result = expert.run(
        "area between curves upper_coefficients 0 2 lower_coefficients 0 1 lower 0 upper 2"
    )
    assert result.ok
    assert result.answer.result["signed_area"] == 2


def test_disk_volume_polynomial():
    expert = IntegralCalculusExpert()
    result = expert.run("disk volume coefficients 0 1 lower 0 upper 1")
    assert result.ok
    assert math.isclose(result.answer.result["volume"], math.pi / 3)


def test_washer_volume_polynomials():
    expert = IntegralCalculusExpert()
    result = expert.run(
        "washer volume outer_coefficients 0 2 inner_coefficients 0 1 lower 0 upper 1"
    )
    assert result.ok
    expected = math.pi * ((4 / 3) - (1 / 3))
    assert math.isclose(result.answer.result["volume"], expected)


def test_arc_length_line():
    expert = IntegralCalculusExpert()
    result = expert.run("arc length line slope 3 lower 0 upper 4")
    assert result.ok
    assert math.isclose(result.answer.result["length"], 4 * math.sqrt(10))


def test_improper_p_integral_convergent():
    expert = IntegralCalculusExpert()
    result = expert.run("improper p integral coefficient 1 p 2 lower 1")
    assert result.ok
    assert result.answer.result["converges"] is True
    assert result.answer.result["integral"] == 1


def test_improper_p_integral_divergent():
    expert = IntegralCalculusExpert()
    result = expert.run("improper p integral coefficient 1 p 1 lower 1")
    assert result.ok
    assert result.answer.result["converges"] is False
    assert math.isinf(result.answer.result["integral"])


def test_ftc_net_change():
    expert = IntegralCalculusExpert()
    result = expert.run("ftc net change antiderivative_coefficients 0 0 1 lower 1 upper 3")
    assert result.ok
    assert result.answer.result["lower_value"] == 1
    assert result.answer.result["upper_value"] == 9
    assert result.answer.result["net_change"] == 8
