import math

from math_agent.expert import DistributionTheoryExpert


def test_define_distribution_theory():
    expert = DistributionTheoryExpert()
    result = expert.run("define distribution theory")
    assert result.ok
    assert "definition" in result.answer.result


def test_define_test_function():
    expert = DistributionTheoryExpert()
    result = expert.run("define test function")
    assert result.ok
    assert "definition" in result.answer.result


def test_dirac_action():
    expert = DistributionTheoryExpert()
    result = expert.run("dirac action test x^2 + 1 at 3")
    assert result.ok
    assert result.answer.result["value"] == 10


def test_shifted_delta_action():
    expert = DistributionTheoryExpert()
    result = expert.run("shifted delta action shift 2 test x^3")
    assert result.ok
    assert result.answer.result["value"] == 8


def test_scaled_delta_action():
    expert = DistributionTheoryExpert()
    result = expert.run("scaled delta action coefficient 4 shift 2 test x^2")
    assert result.ok
    assert result.answer.result["value"] == 16


def test_delta_derivative_action_order_1():
    expert = DistributionTheoryExpert()
    result = expert.run("delta derivative action order 1 shift 2 test x^3")
    assert result.ok
    assert result.answer.result["value"] == -12


def test_delta_derivative_action_order_2():
    expert = DistributionTheoryExpert()
    result = expert.run("delta derivative action order 2 shift 1 test x^3")
    assert result.ok
    assert result.answer.result["value"] == 6


def test_heaviside_derivative():
    expert = DistributionTheoryExpert()
    result = expert.run("heaviside derivative")
    assert result.ok
    assert result.answer.result["derivative"] == "DiracDelta(x)"


def test_regular_distribution_action():
    expert = DistributionTheoryExpert()
    result = expert.run("regular distribution action function x test x^2 lower 0 upper 1")
    assert result.ok
    assert math.isclose(result.answer.result["value"], 0.25)


def test_weak_derivative_smooth_function():
    expert = DistributionTheoryExpert()
    result = expert.run("weak derivative function x^3")
    assert result.ok
    assert result.answer.result["weak_derivative"] == "3*x**2"


def test_distribution_derivative_regular():
    expert = DistributionTheoryExpert()
    result = expert.run("distribution derivative regular function x^3")
    assert result.ok
    assert result.answer.result["distribution_derivative"] == "T_(3*x**2)"


def test_convolution_delta_shifts():
    expert = DistributionTheoryExpert()
    result = expert.run("convolution delta shifts a 2 b 3")
    assert result.ok
    assert result.answer.result["shift"] == 5


def test_convolution_function_delta():
    expert = DistributionTheoryExpert()
    result = expert.run("convolution function with delta function x^2 shift 3")
    assert result.ok
    assert result.answer.result["shifted_function"] == "(x - 3)**2"


def test_singular_support_delta():
    expert = DistributionTheoryExpert()
    result = expert.run("singular support delta shift 5")
    assert result.ok
    assert result.answer.result["singular_support"] == [5]


def test_singular_support_smooth():
    expert = DistributionTheoryExpert()
    result = expert.run("singular support smooth function x^2")
    assert result.ok
    assert result.answer.result["singular_support"] == []


def test_fourier_delta_shift():
    expert = DistributionTheoryExpert()
    result = expert.run("fourier delta shift 3")
    assert result.ok
    assert result.answer.result["fourier_transform"] == "exp(-i*omega*3)"


def test_fourier_derivative_rule():
    expert = DistributionTheoryExpert()
    result = expert.run("fourier derivative order 2 transform F")
    assert result.ok
    assert result.answer.result["fourier_transform"] == "(i*omega)^2 * F"


def test_principal_value_definition():
    expert = DistributionTheoryExpert()
    result = expert.run("principal value definition")
    assert result.ok
    assert "definition" in result.answer.result
