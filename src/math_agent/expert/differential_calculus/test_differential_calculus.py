"""Tests for the differential calculus expert."""

from __future__ import annotations

import math

from math_agent.expert import DifferentialCalculusExpert


def test_define_differential_calculus() -> None:
    expert = DifferentialCalculusExpert()
    result = expert.run("define differential calculus")
    assert result.ok
    assert "definition" in result.answer.result


def test_derivative() -> None:
    expert = DifferentialCalculusExpert()
    result = expert.run("derivative expression x^3 + sin(x)")
    assert result.ok
    assert result.answer.result["derivative"] == "3*x**2 + cos(x)"


def test_second_derivative() -> None:
    expert = DifferentialCalculusExpert()
    result = expert.run("second derivative expression x^4 + x^2")
    assert result.ok
    assert result.answer.result["second_derivative"] == "2*(6*x**2 + 1)"


def test_nth_derivative() -> None:
    expert = DifferentialCalculusExpert()
    result = expert.run("nth derivative expression x^5 order 3")
    assert result.ok
    assert result.answer.result["derivative"] == "60*x**2"


def test_power_rule() -> None:
    expert = DifferentialCalculusExpert()
    result = expert.run("power rule coefficient 3 power 4")
    assert result.ok
    assert result.answer.result["coefficient"] == 12
    assert result.answer.result["power"] == 3


def test_product_rule() -> None:
    expert = DifferentialCalculusExpert()
    result = expert.run("product rule f x^2 g sin(x)")
    assert result.ok
    assert "derivative" in result.answer.result


def test_quotient_rule() -> None:
    expert = DifferentialCalculusExpert()
    result = expert.run("quotient rule f x^2 g x+1")
    assert result.ok
    assert "derivative" in result.answer.result


def test_chain_rule() -> None:
    expert = DifferentialCalculusExpert()
    result = expert.run("chain rule outer u^2 inner sin(x)")
    assert result.ok
    assert result.answer.result["composed"] == "sin(x)**2"


def test_evaluate_derivative() -> None:
    expert = DifferentialCalculusExpert()
    result = expert.run("evaluate derivative expression x^3 at 2")
    assert result.ok
    assert math.isclose(result.answer.result["value"], 12.0)


def test_tangent_line() -> None:
    expert = DifferentialCalculusExpert()
    result = expert.run("tangent line expression x^2 point 3")
    assert result.ok
    assert result.answer.result["slope"] == "6"


def test_normal_line() -> None:
    expert = DifferentialCalculusExpert()
    result = expert.run("normal line expression x^2 point 3")
    assert result.ok
    assert result.answer.result["normal_slope"] == "-1/6"


def test_critical_points() -> None:
    expert = DifferentialCalculusExpert()
    result = expert.run("critical points expression x^3 - 3*x")
    assert result.ok
    assert "-1" in result.answer.result["critical_points"]
    assert "1" in result.answer.result["critical_points"]


def test_increasing_check() -> None:
    expert = DifferentialCalculusExpert()
    result = expert.run("increasing check expression x^2 point 3")
    assert result.ok
    assert result.answer.result["behavior"] == "increasing"


def test_concavity_check() -> None:
    expert = DifferentialCalculusExpert()
    result = expert.run("concavity check expression x^3 point 2")
    assert result.ok
    assert result.answer.result["concavity"] == "concave up"


def test_inflection_candidates() -> None:
    expert = DifferentialCalculusExpert()
    result = expert.run("inflection candidates expression x^3 - 3*x")
    assert result.ok
    assert "0" in result.answer.result["candidates"]


def test_linearization() -> None:
    expert = DifferentialCalculusExpert()
    result = expert.run("linearization expression sqrt(x) point 4")
    assert result.ok
    assert "linearization" in result.answer.result


def test_newton_step() -> None:
    expert = DifferentialCalculusExpert()
    result = expert.run("newton step expression x^2-2 point 1")
    assert result.ok
    assert math.isclose(result.answer.result["x_next"], 1.5)


def test_optimize_quadratic() -> None:
    expert = DifferentialCalculusExpert()
    result = expert.run("optimize quadratic a 2 b -8 c 1")
    assert result.ok
    assert result.answer.result["kind"] == "minimum"
    assert math.isclose(result.answer.result["x_star"], 2.0)


def test_implicit_derivative() -> None:
    expert = DifferentialCalculusExpert()
    result = expert.run("implicit derivative equation x^2 + y^2 - 1")
    assert result.ok
    assert "dy_dx" in result.answer.result


def test_related_rate_circle() -> None:
    expert = DifferentialCalculusExpert()
    result = expert.run("related rate circle radius 3 drdt 2")
    assert result.ok
    assert math.isclose(result.answer.result["dA_dt"], 12 * math.pi)
