"""Focused tests for the calculus expert package."""

from __future__ import annotations

from math_agent.expert.calculus.expert import CalculusExpert


def test_define_derivative() -> None:
    expert = CalculusExpert()
    result = expert.run("define derivative")
    assert result.ok
    assert "definition" in result.answer.result


def test_limit_sin_over_x() -> None:
    expert = CalculusExpert()
    result = expert.run("limit sin(x)/x as x to 0")
    assert result.ok
    assert result.answer.result["limit"] == "1"


def test_derivative() -> None:
    expert = CalculusExpert()
    result = expert.run("derivative x^3 + 2*x")
    assert result.ok
    assert result.answer.result["derivative"] == "3*x**2 + 2"


def test_second_derivative() -> None:
    expert = CalculusExpert()
    result = expert.run("second derivative x^4")
    assert result.ok
    assert result.answer.result["derivative"] == "12*x**2"


def test_indefinite_integral() -> None:
    expert = CalculusExpert()
    result = expert.run("integral x^2")
    assert result.ok
    assert result.answer.result["integral"] == "x**3/3 + C"


def test_definite_integral() -> None:
    expert = CalculusExpert()
    result = expert.run("definite integral x^2 from 0 to 3")
    assert result.ok
    assert result.answer.result["value"] == "9"


def test_critical_points() -> None:
    expert = CalculusExpert()
    result = expert.run("critical points x^3 - 3*x")
    assert result.ok
    assert "-1" in result.answer.result["critical_points"]
    assert "1" in result.answer.result["critical_points"]


def test_tangent_line() -> None:
    expert = CalculusExpert()
    result = expert.run("tangent line x^2 at x 3")
    assert result.ok
    assert result.answer.result["slope"] == "6"


def test_normal_line() -> None:
    expert = CalculusExpert()
    result = expert.run("normal line x^2 at x 3")
    assert result.ok
    assert "line" in result.answer.result


def test_average_rate() -> None:
    expert = CalculusExpert()
    result = expert.run("average rate x^2 from 1 to 3")
    assert result.ok
    assert result.answer.result["average_rate"] == "4"


def test_motion_kinematics() -> None:
    expert = CalculusExpert()
    result = expert.run("motion position t^3 - 6*t^2 + 9*t at t 2")
    assert result.ok
    assert result.answer.result["velocity"] == "-3"
    assert result.answer.result["acceleration"] == "0"


def test_partial_derivative() -> None:
    expert = CalculusExpert()
    result = expert.run("partial derivative x^2*y + y^3 with respect to x")
    assert result.ok
    assert result.answer.result["partial_derivative"] == "2*x*y"


def test_gradient() -> None:
    expert = CalculusExpert()
    result = expert.run("gradient x^2 + y^2")
    assert result.ok
    assert result.answer.result["gradient"] == ["2*x", "2*y"]


def test_jacobian() -> None:
    expert = CalculusExpert()
    result = expert.run("jacobian functions x^2+y, x*y variables x y")
    assert result.ok
    assert result.answer.result["jacobian"] == [["2*x", "1"], ["y", "x"]]


def test_taylor_polynomial() -> None:
    expert = CalculusExpert()
    result = expert.run("taylor polynomial sin(x) around 0 order 5")
    assert result.ok
    assert "x**5" in result.answer.result["taylor_polynomial"]
