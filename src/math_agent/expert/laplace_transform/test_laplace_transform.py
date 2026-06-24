import math

from math_agent.expert.laplace_transform.expert import LaplaceTransformExpert


def test_definition():
    expert = LaplaceTransformExpert()
    result = expert.run("define laplace transform")
    assert result.ok
    assert "definition" in result.answer.result


def test_laplace_constant():
    expert = LaplaceTransformExpert()
    result = expert.run("laplace constant c 3")
    assert result.ok
    assert result.answer.result["transform"] == "3/s"


def test_laplace_power():
    expert = LaplaceTransformExpert()
    result = expert.run("laplace power n 2")
    assert result.ok
    assert result.answer.result["transform"] == "2/s^3"


def test_laplace_exponential():
    expert = LaplaceTransformExpert()
    result = expert.run("laplace exponential a 4")
    assert result.ok
    assert result.answer.result["transform"] == "1/(s-4)"


def test_laplace_sine():
    expert = LaplaceTransformExpert()
    result = expert.run("laplace sine omega 2")
    assert result.ok
    assert result.answer.result["transform"] == "2/(s^2+4)"


def test_laplace_cosine():
    expert = LaplaceTransformExpert()
    result = expert.run("laplace cosine omega 2")
    assert result.ok
    assert result.answer.result["transform"] == "s/(s^2+4)"


def test_laplace_hyperbolic_sine():
    expert = LaplaceTransformExpert()
    result = expert.run("laplace hyperbolic sine a 3")
    assert result.ok
    assert result.answer.result["transform"] == "3/(s^2-9)"


def test_laplace_hyperbolic_cosine():
    expert = LaplaceTransformExpert()
    result = expert.run("laplace hyperbolic cosine a 3")
    assert result.ok
    assert result.answer.result["transform"] == "s/(s^2-9)"


def test_derivative_property():
    expert = LaplaceTransformExpert()
    result = expert.run("laplace derivative property fs F f0 2")
    assert result.ok
    assert result.answer.result["transform"] == "s*(F)-2"


def test_integral_property():
    expert = LaplaceTransformExpert()
    result = expert.run("laplace integral property fs F")
    assert result.ok
    assert result.answer.result["transform"] == "(F)/s"


def test_time_shift():
    expert = LaplaceTransformExpert()
    result = expert.run("laplace time shift shift 2 fs 1/s")
    assert result.ok
    assert result.answer.result["transform"] == "exp(-2 s)*(1/s)"


def test_frequency_shift():
    expert = LaplaceTransformExpert()
    result = expert.run("laplace frequency shift shift 2 fs 1/s")
    assert result.ok
    assert result.answer.result["transform"] == "1/(s-2)"


def test_inverse_laplace_known_pairs():
    expert = LaplaceTransformExpert()
    r1 = expert.run("inverse laplace expression 1/s")
    r2 = expert.run("inverse laplace expression 1/s^2")
    r3 = expert.run("inverse laplace expression 1/(s+3)")
    assert r1.ok and r2.ok and r3.ok
    assert r1.answer.result["time_function"] == "1"
    assert r2.answer.result["time_function"] == "t"
    assert r3.answer.result["time_function"] == "exp(-3 t)"


def test_partial_fraction_linear():
    expert = LaplaceTransformExpert()
    result = expert.run("partial fraction linear a 2 b 3")
    assert result.ok
    assert result.answer.result["A_over_s_plus_a"] == "1"
    assert result.answer.result["B_over_s_plus_b"] == "-1"


def test_initial_value_theorem():
    expert = LaplaceTransformExpert()
    result = expert.run("initial value theorem limit 5")
    assert result.ok
    assert result.answer.result["f0_plus"] == 5


def test_final_value_theorem():
    expert = LaplaceTransformExpert()
    result = expert.run("final value theorem limit 2 stable true")
    assert result.ok
    assert result.answer.result["f_infinity"] == 2


def test_roc_exponential():
    expert = LaplaceTransformExpert()
    result = expert.run("roc exponential a 3")
    assert result.ok
    assert result.answer.result["roc"] == "Re(s)>3"


def test_damping_ratio():
    expert = LaplaceTransformExpert()
    result = expert.run("damping ratio from quadratic alpha 2 beta 3")
    assert result.ok
    assert math.isclose(result.answer.result["omega_n"], math.sqrt(13))
    assert math.isclose(result.answer.result["zeta"], 2 / math.sqrt(13))


def test_parser_specificity_inverse_before_laplace():
    expert = LaplaceTransformExpert()
    parsed = expert.parse("inverse laplace expression 1/s")
    assert parsed["kind"] == "inverse_laplace"
