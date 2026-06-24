"""Tests for the convex optimization expert."""

from __future__ import annotations

import math

from math_agent.expert import ConvexOptimizationExpert


def test_define_convex_optimization() -> None:
    expert = ConvexOptimizationExpert()
    result = expert.run("define convex optimization")
    assert result.ok
    assert "definition" in result.answer.result


def test_unconstrained_quadratic() -> None:
    expert = ConvexOptimizationExpert()
    result = expert.run("unconstrained quadratic a 2 b -8 c 1")
    assert result.ok
    assert math.isclose(result.answer.result["x_star"], 2.0)
    assert math.isclose(result.answer.result["f_star"], -7.0)


def test_constrained_quadratic_interval() -> None:
    expert = ConvexOptimizationExpert()
    result = expert.run("constrained quadratic interval a 2 b -8 c 1 lower 0 upper 1")
    assert result.ok
    assert math.isclose(result.answer.result["x_star"], 1.0)


def test_gradient_descent_step() -> None:
    expert = ConvexOptimizationExpert()
    result = expert.run("gradient descent step x 10 gradient 6 step 0.1")
    assert result.ok
    assert math.isclose(result.answer.result["x_next"], 9.4)


def test_projected_gradient_interval() -> None:
    expert = ConvexOptimizationExpert()
    result = expert.run("projected gradient interval x 10 gradient 6 step 0.1 lower 0 upper 5")
    assert result.ok
    assert math.isclose(result.answer.result["raw_step"], 9.4)
    assert math.isclose(result.answer.result["projected"], 5.0)


def test_projection_interval() -> None:
    expert = ConvexOptimizationExpert()
    result = expert.run("projection interval value 12 lower 0 upper 10")
    assert result.ok
    assert result.answer.result["projection"] == 10


def test_projection_box() -> None:
    expert = ConvexOptimizationExpert()
    result = expert.run("projection box point 3 -2 lower 0 0 upper 2 2")
    assert result.ok
    assert result.answer.result["projection"] == [2.0, 0.0]


def test_prox_l1_positive() -> None:
    expert = ConvexOptimizationExpert()
    result = expert.run("prox l1 value 3 lambda 0.5")
    assert result.ok
    assert math.isclose(result.answer.result["prox"], 2.5)


def test_prox_l1_thresholded() -> None:
    expert = ConvexOptimizationExpert()
    result = expert.run("prox l1 value -0.2 lambda 0.5")
    assert result.ok
    assert math.isclose(result.answer.result["prox"], 0.0)


def test_first_order_optimality() -> None:
    expert = ConvexOptimizationExpert()
    result = expert.run("first order optimality gradient norm 0.0001 tolerance 0.001")
    assert result.ok
    assert result.answer.result["approximately_optimal"] is True


def test_feasibility_interval() -> None:
    expert = ConvexOptimizationExpert()
    result = expert.run("feasibility interval value 5 lower 0 upper 10")
    assert result.ok
    assert result.answer.result["feasible"] is True
    assert result.answer.result["violation"] == 0.0


def test_primal_dual_gap() -> None:
    expert = ConvexOptimizationExpert()
    result = expert.run("primal dual gap primal 10 dual 9.5")
    assert result.ok
    assert math.isclose(result.answer.result["gap"], 0.5)


def test_relative_gap() -> None:
    expert = ConvexOptimizationExpert()
    result = expert.run("relative gap primal 10 dual 9.5")
    assert result.ok
    assert math.isclose(result.answer.result["relative_gap"], 0.05)


def test_strong_convex_quadratic() -> None:
    expert = ConvexOptimizationExpert()
    result = expert.run("strong convex quadratic a 2")
    assert result.ok
    assert result.answer.result["is_strongly_convex"] is True
    assert result.answer.result["mu"] == 4


def test_lipschitz_gradient_quadratic() -> None:
    expert = ConvexOptimizationExpert()
    result = expert.run("lipschitz gradient quadratic a 3")
    assert result.ok
    assert result.answer.result["L"] == 6


def test_safe_step_size() -> None:
    expert = ConvexOptimizationExpert()
    result = expert.run("safe step size lipschitz 6")
    assert result.ok
    assert math.isclose(result.answer.result["step"], 1 / 6)


def test_kkt_scalar_quadratic_interval() -> None:
    expert = ConvexOptimizationExpert()
    result = expert.run("kkt scalar quadratic a 2 b -8 lower 0 upper 10")
    assert result.ok
    assert result.answer.result["x_star"] == 2
    assert result.answer.result["active_lower"] is False
    assert result.answer.result["active_upper"] is False


def test_penalty_objective() -> None:
    expert = ConvexOptimizationExpert()
    result = expert.run("penalty objective original 10 violation 2 rho 100")
    assert result.ok
    assert result.answer.result["penalty_objective"] == 210


def test_log_barrier_interval() -> None:
    expert = ConvexOptimizationExpert()
    result = expert.run("log barrier value x 2 lower 0 upper 10 mu 0.1")
    assert result.ok
    expected = -0.1 * (math.log(2) + math.log(8))
    assert math.isclose(result.answer.result["barrier"], expected)
