import math

from math_agent.expert import DynamicalSystemsExpert


def test_define_dynamical_systems():
    expert = DynamicalSystemsExpert()
    result = expert.run("define dynamical systems")
    assert result.ok
    assert "definition" in result.answer.result


def test_define_phase_space():
    expert = DynamicalSystemsExpert()
    result = expert.run("define phase space")
    assert result.ok
    assert "definition" in result.answer.result


def test_classify_continuous():
    expert = DynamicalSystemsExpert()
    result = expert.run("classify system type continuous")
    assert result.ok
    assert result.answer.result["classification"] == "continuous-time dynamical system"


def test_classify_discrete():
    expert = DynamicalSystemsExpert()
    result = expert.run("classify system type discrete")
    assert result.ok
    assert result.answer.result["classification"] == "discrete-time dynamical system"


def test_orbit_map():
    expert = DynamicalSystemsExpert()
    result = expert.run("orbit map expression r*x*(1-x) x0 0.2 steps 5 r 3.2")
    assert result.ok
    assert len(result.answer.result["orbit"]) == 6


def test_fixed_points_map():
    expert = DynamicalSystemsExpert()
    result = expert.run("fixed points map expression x^2")
    assert result.ok
    assert "0" in result.answer.result["fixed_points"]
    assert "1" in result.answer.result["fixed_points"]


def test_fixed_point_stability_map_unstable():
    expert = DynamicalSystemsExpert()
    result = expert.run("fixed point stability map expression r*x*(1-x) point 0 r 2.5")
    assert result.ok
    assert result.answer.result["stability"] == "unstable"


def test_fixed_point_stability_map_stable():
    expert = DynamicalSystemsExpert()
    result = expert.run("fixed point stability map expression r*x*(1-x) point 0.6 r 2.5")
    assert result.ok
    assert result.answer.result["stability"] == "asymptotically stable"


def test_equilibria_ode():
    expert = DynamicalSystemsExpert()
    result = expert.run("equilibrium ode expression y*(1-y)")
    assert result.ok
    assert "0" in result.answer.result["equilibria"]
    assert "1" in result.answer.result["equilibria"]


def test_equilibrium_stability_ode_unstable():
    expert = DynamicalSystemsExpert()
    result = expert.run("equilibrium stability ode expression y*(1-y) point 0")
    assert result.ok
    assert result.answer.result["stability"] == "unstable"


def test_equilibrium_stability_ode_stable():
    expert = DynamicalSystemsExpert()
    result = expert.run("equilibrium stability ode expression y*(1-y) point 1")
    assert result.ok
    assert result.answer.result["stability"] == "stable"


def test_trace_determinant_stable():
    expert = DynamicalSystemsExpert()
    result = expert.run("trace determinant trace -3 determinant 2")
    assert result.ok
    assert result.answer.result["stable"] is True


def test_trace_determinant_unstable():
    expert = DynamicalSystemsExpert()
    result = expert.run("trace determinant trace 1 determinant 2")
    assert result.ok
    assert result.answer.result["stable"] is False


def test_eigen_stability_stable():
    expert = DynamicalSystemsExpert()
    result = expert.run("eigen stability eigenvalues -1 -2")
    assert result.ok
    assert result.answer.result["stable"] is True


def test_eigen_stability_unstable():
    expert = DynamicalSystemsExpert()
    result = expert.run("eigen stability eigenvalues 0.5 -1")
    assert result.ok
    assert result.answer.result["stable"] is False


def test_logistic_map():
    expert = DynamicalSystemsExpert()
    result = expert.run("logistic map r 3.2 x0 0.2 steps 10")
    assert result.ok
    assert len(result.answer.result["orbit"]) == 11


def test_logistic_fixed_points():
    expert = DynamicalSystemsExpert()
    result = expert.run("logistic fixed points r 3.2")
    assert result.ok
    assert result.answer.result["fixed_points"][0] == 0.0
    assert math.isclose(result.answer.result["fixed_points"][1], (3.2 - 1) / 3.2)


def test_logistic_stability():
    expert = DynamicalSystemsExpert()
    result = expert.run("logistic stability r 2.5")
    assert result.ok
    assert result.answer.result["nonzero_fixed_point_stable"] is True


def test_lyapunov_logistic():
    expert = DynamicalSystemsExpert()
    result = expert.run("lyapunov logistic r 4 x0 0.2 steps 100")
    assert result.ok
    assert "lyapunov" in result.answer.result


def test_cobweb_iteration():
    expert = DynamicalSystemsExpert()
    result = expert.run("cobweb map expression r*x*(1-x) x0 0.2 steps 5 r 3.2")
    assert result.ok
    assert len(result.answer.result["orbit"]) == 6
    assert len(result.answer.result["segments"]) == 5


def test_bifurcation_logistic():
    expert = DynamicalSystemsExpert()
    result = expert.run("bifurcation logistic r 3.2")
    assert result.ok
    assert "regime" in result.answer.result


def test_contraction_check():
    expert = DynamicalSystemsExpert()
    result = expert.run("contraction check lipschitz 0.8")
    assert result.ok
    assert result.answer.result["contraction"] is True


def test_invariant_interval():
    expert = DynamicalSystemsExpert()
    result = expert.run("invariant interval map expression r*x*(1-x) lower 0 upper 1 samples 20 r 3.2")
    assert result.ok
    assert result.answer.result["invariant_on_samples"] is True


def test_phase_line():
    expert = DynamicalSystemsExpert()
    result = expert.run("phase line expression y*(1-y) points -1 0.5 2")
    assert result.ok
    assert len(result.answer.result["signs"]) == 3
