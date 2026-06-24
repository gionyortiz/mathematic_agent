"""Focused tests for the computational mathematics expert package."""

from __future__ import annotations

import math

from math_agent.expert.computational_mathematics.expert import ComputationalMathematicsExpert


def test_define_computational_mathematics() -> None:
    expert = ComputationalMathematicsExpert()
    result = expert.run("define computational mathematics")
    assert result.ok
    assert "definition" in result.answer.result


def test_absolute_error() -> None:
    expert = ComputationalMathematicsExpert()
    result = expert.run("absolute error true 100 approx 98")
    assert result.ok
    assert result.answer.result["absolute_error"] == 2


def test_relative_error() -> None:
    expert = ComputationalMathematicsExpert()
    result = expert.run("relative error true 100 approx 98")
    assert result.ok
    assert result.answer.result["relative_error"] == 0.02


def test_percent_error() -> None:
    expert = ComputationalMathematicsExpert()
    result = expert.run("percent error true 100 approx 98")
    assert result.ok
    assert result.answer.result["percent_error"] == 2


def test_round_value() -> None:
    expert = ComputationalMathematicsExpert()
    result = expert.run("round value 3.14159265 digits 3")
    assert result.ok
    assert result.answer.result["rounded"] == 3.142


def test_bisection() -> None:
    expert = ComputationalMathematicsExpert()
    result = expert.run("bisection function x^2-2 lower 1 upper 2 iterations 20")
    assert result.ok
    assert math.isclose(result.answer.result["root"], math.sqrt(2), rel_tol=1e-5)


def test_newton() -> None:
    expert = ComputationalMathematicsExpert()
    result = expert.run("newton function x^2-2 x0 1 iterations 10")
    assert result.ok
    assert math.isclose(result.answer.result["root"], math.sqrt(2), rel_tol=1e-9)


def test_secant() -> None:
    expert = ComputationalMathematicsExpert()
    result = expert.run("secant function x^2-2 x0 1 x1 2 iterations 10")
    assert result.ok
    assert math.isclose(result.answer.result["root"], math.sqrt(2), rel_tol=1e-9)


def test_fixed_point() -> None:
    expert = ComputationalMathematicsExpert()
    result = expert.run("fixed point function cos(x) x0 1 iterations 10")
    assert result.ok
    assert "fixed_point" in result.answer.result


def test_numerical_derivative() -> None:
    expert = ComputationalMathematicsExpert()
    result = expert.run("numerical derivative function sin(x) x 0 h 0.001")
    assert result.ok
    assert math.isclose(result.answer.result["derivative"], 1.0, rel_tol=1e-6)


def test_trapezoidal() -> None:
    expert = ComputationalMathematicsExpert()
    result = expert.run("trapezoidal function x^2 from 0 to 1 n 100")
    assert result.ok
    assert math.isclose(result.answer.result["integral"], 1 / 3, rel_tol=1e-4)


def test_simpson() -> None:
    expert = ComputationalMathematicsExpert()
    result = expert.run("simpson function x^2 from 0 to 1 n 100")
    assert result.ok
    assert math.isclose(result.answer.result["integral"], 1 / 3, rel_tol=1e-9)


def test_euler_step() -> None:
    expert = ComputationalMathematicsExpert()
    result = expert.run("euler step dydt y t0 0 y0 1 h 0.1")
    assert result.ok
    assert math.isclose(result.answer.result["y1"], 1.1)


def test_rk4_step() -> None:
    expert = ComputationalMathematicsExpert()
    result = expert.run("rk4 step dydt y t0 0 y0 1 h 0.1")
    assert result.ok
    assert math.isclose(result.answer.result["y1"], math.exp(0.1), rel_tol=1e-5)


def test_linear_interpolation() -> None:
    expert = ComputationalMathematicsExpert()
    result = expert.run("linear interpolation x0 0 y0 0 x1 10 y1 100 x 4")
    assert result.ok
    assert result.answer.result["y"] == 40


def test_lagrange_interpolation() -> None:
    expert = ComputationalMathematicsExpert()
    result = expert.run("lagrange interpolation points 0 1;1 3;2 7 x 1.5")
    assert result.ok
    assert "y" in result.answer.result


def test_gaussian_solve() -> None:
    expert = ComputationalMathematicsExpert()
    result = expert.run("gaussian solve matrix 2 1;1 3 vector 5 6")
    assert result.ok
    assert math.isclose(result.answer.result["solution"][0], 1.8)
    assert math.isclose(result.answer.result["solution"][1], 1.4)


def test_jacobi_solve() -> None:
    expert = ComputationalMathematicsExpert()
    result = expert.run("jacobi solve matrix 4 1;2 3 vector 1 2 iterations 10")
    assert result.ok
    assert "solution" in result.answer.result
