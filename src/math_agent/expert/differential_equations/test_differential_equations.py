import math

from math_agent.expert import DifferentialEquationsExpert


def test_define_differential_equations() -> None:
    expert = DifferentialEquationsExpert()
    result = expert.run("define differential equations")
    assert result.ok
    assert "definition" in result.answer.result


def test_define_ode() -> None:
    expert = DifferentialEquationsExpert()
    result = expert.run("define ordinary differential equation")
    assert result.ok
    assert "definition" in result.answer.result


def test_classify_ode() -> None:
    expert = DifferentialEquationsExpert()
    result = expert.run("classify ode equation yprime = 3*y")
    assert result.ok
    assert result.answer.result["classification"]["type"] == "ODE"


def test_ode_order() -> None:
    expert = DifferentialEquationsExpert()
    result = expert.run("ode order equation y2 + 3*y1 + 2*y0")
    assert result.ok
    assert result.answer.result["order"] == 2


def test_ode_degree() -> None:
    expert = DifferentialEquationsExpert()
    result = expert.run("ode degree equation y2^2 + y1")
    assert result.ok
    assert result.answer.result["leader"] == "y2"
    assert result.answer.result["degree"] == 2


def test_exponential_growth_solution() -> None:
    expert = DifferentialEquationsExpert()
    result = expert.run("exponential solution rate 0.5 y0 10 time 4")
    assert result.ok
    assert math.isclose(result.answer.result["y"], 10 * math.exp(2))


def test_decay_solution() -> None:
    expert = DifferentialEquationsExpert()
    result = expert.run("decay solution rate 0.2 y0 100 time 5")
    assert result.ok
    assert math.isclose(result.answer.result["y"], 100 * math.exp(-1))


def test_logistic_solution() -> None:
    expert = DifferentialEquationsExpert()
    result = expert.run("logistic solution rate 1 k 10 y0 2 time 3")
    assert result.ok
    expected = 10 / (1 + ((10 - 2) / 2) * math.exp(-3))
    assert math.isclose(result.answer.result["y"], expected)


def test_euler_step() -> None:
    expert = DifferentialEquationsExpert()
    result = expert.run("euler step dydt y t0 0 y0 1 h 0.1")
    assert result.ok
    assert math.isclose(result.answer.result["y1"], 1.1)


def test_euler_solve() -> None:
    expert = DifferentialEquationsExpert()
    result = expert.run("euler solve dydt y t0 0 y0 1 h 0.1 steps 5")
    assert result.ok
    assert len(result.answer.result["trace"]) == 6


def test_rk4_step() -> None:
    expert = DifferentialEquationsExpert()
    result = expert.run("rk4 step dydt y t0 0 y0 1 h 0.1")
    assert result.ok
    assert math.isclose(result.answer.result["y1"], math.exp(0.1), rel_tol=1e-5)


def test_rk4_solve() -> None:
    expert = DifferentialEquationsExpert()
    result = expert.run("rk4 solve dydt y t0 0 y0 1 h 0.1 steps 5")
    assert result.ok
    assert len(result.answer.result["trace"]) == 6


def test_scalar_equilibria() -> None:
    expert = DifferentialEquationsExpert()
    result = expert.run("equilibrium scalar expression y*(1-y)")
    assert result.ok
    assert "0" in result.answer.result["equilibria"]
    assert "1" in result.answer.result["equilibria"]


def test_scalar_stability_unstable() -> None:
    expert = DifferentialEquationsExpert()
    result = expert.run("stability scalar expression y*(1-y) equilibrium 0")
    assert result.ok
    assert result.answer.result["stability"] == "unstable"


def test_scalar_stability_stable() -> None:
    expert = DifferentialEquationsExpert()
    result = expert.run("stability scalar expression y*(1-y) equilibrium 1")
    assert result.ok
    assert result.answer.result["stability"] == "stable"


def test_linear_first_order_solution() -> None:
    expert = DifferentialEquationsExpert()
    result = expert.run("linear first order solution a -2 b 10 y0 1 time 2")
    assert result.ok
    assert "y" in result.answer.result


def test_second_order_characteristic() -> None:
    expert = DifferentialEquationsExpert()
    result = expert.run("second order characteristic a 1 b 3 c 2")
    assert result.ok
    assert result.answer.result["equation"] == "1*r^2 + 3*r + 2 = 0"
    assert result.answer.result["discriminant"] == 1


def test_second_order_roots() -> None:
    expert = DifferentialEquationsExpert()
    result = expert.run("second order roots a 1 b 3 c 2")
    assert result.ok
    assert result.answer.result["roots"] == [-1.0, -2.0]


def test_damped_oscillator() -> None:
    expert = DifferentialEquationsExpert()
    result = expert.run("damped oscillator mass 1 damping 2 stiffness 5")
    assert result.ok
    assert result.answer.result["classification"] == "underdamped"


def test_harmonic_oscillator() -> None:
    expert = DifferentialEquationsExpert()
    result = expert.run("harmonic oscillator omega 3 amplitude 2 phase 0 time 1")
    assert result.ok
    assert math.isclose(result.answer.result["x"], 2 * math.cos(3))


def test_system_stability() -> None:
    expert = DifferentialEquationsExpert()
    result = expert.run("system stability trace -3 determinant 2")
    assert result.ok
    assert result.answer.result["stable"] is True
    assert result.answer.result["classification"] == "stable"
