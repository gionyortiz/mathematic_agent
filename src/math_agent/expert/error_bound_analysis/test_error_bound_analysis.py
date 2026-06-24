"""Tests for the Error Bound Analysis expert."""

from __future__ import annotations

import math

import pytest

from math_agent.expert import ErrorBoundAnalysisExpert


@pytest.fixture()
def expert() -> ErrorBoundAnalysisExpert:
    return ErrorBoundAnalysisExpert()


def test_define_error_bound_analysis(expert: ErrorBoundAnalysisExpert) -> None:
    result = expert.run("define error bound analysis")
    assert result.ok
    assert "definition" in result.answer.result


def test_absolute_bound(expert: ErrorBoundAnalysisExpert) -> None:
    result = expert.run("absolute bound approx 98 true 100")
    assert result.ok
    assert result.answer.result["bound"] == 2


def test_absolute_interval(expert: ErrorBoundAnalysisExpert) -> None:
    result = expert.run("absolute interval center 100 bound 2")
    assert result.ok
    assert result.answer.result["lower"] == 98
    assert result.answer.result["upper"] == 102


def test_relative_bound(expert: ErrorBoundAnalysisExpert) -> None:
    result = expert.run("relative bound absolute_error 2 true 100")
    assert result.ok
    assert result.answer.result["relative_bound"] == 0.02


def test_relative_interval(expert: ErrorBoundAnalysisExpert) -> None:
    result = expert.run("relative interval center 100 relative_bound 0.02")
    assert result.ok
    assert result.answer.result["absolute_bound"] == 2
    assert result.answer.result["lower"] == 98
    assert result.answer.result["upper"] == 102


def test_percent_bound(expert: ErrorBoundAnalysisExpert) -> None:
    result = expert.run("percent bound relative_bound 0.02")
    assert result.ok
    assert result.answer.result["percent_bound"] == 2


def test_tolerance_bound(expert: ErrorBoundAnalysisExpert) -> None:
    result = expert.run("tolerance bound error_bound 0.03 tolerance 0.05")
    assert result.ok
    assert result.answer.result["guaranteed"] is True


def test_triangle_bound(expert: ErrorBoundAnalysisExpert) -> None:
    result = expert.run("triangle bound a_bound 0.1 b_bound 0.2")
    assert result.ok
    assert math.isclose(result.answer.result["bound"], 0.3)


def test_sum_difference_bounds(expert: ErrorBoundAnalysisExpert) -> None:
    sum_result = expert.run("sum bound errors 0.1 0.2 0.3")
    diff_result = expert.run("difference bound errors 0.1 0.2")
    assert sum_result.ok
    assert diff_result.ok
    assert math.isclose(sum_result.answer.result["worst_case_bound"], 0.6)
    assert math.isclose(diff_result.answer.result["bound"], 0.3)


def test_product_relative_bound(expert: ErrorBoundAnalysisExpert) -> None:
    result = expert.run("product relative bound relative_errors 0.01 0.02 0.03")
    assert result.ok
    assert math.isclose(result.answer.result["linear_bound"], 0.06)


def test_quotient_relative_bound(expert: ErrorBoundAnalysisExpert) -> None:
    result = expert.run("quotient relative bound numerator_error 0.01 denominator_error 0.02")
    assert result.ok
    assert result.answer.result["rigorous_bound"] > result.answer.result["linear_bound"]


def test_power_relative_bound(expert: ErrorBoundAnalysisExpert) -> None:
    result = expert.run("power relative bound relative_error 0.02 exponent 3")
    assert result.ok
    assert math.isclose(result.answer.result["linear_bound"], 0.06)


def test_condition_bound(expert: ErrorBoundAnalysisExpert) -> None:
    result = expert.run("condition bound condition 100 input_relative_error 0.001")
    assert result.ok
    assert result.answer.result["output_relative_error_bound"] == 0.1


def test_contraction_bound(expert: ErrorBoundAnalysisExpert) -> None:
    result = expert.run("contraction bound lipschitz 0.5 step_error 0.01")
    assert result.ok
    assert result.answer.result["bound"] == 0.01


def test_geometric_tail_bound(expert: ErrorBoundAnalysisExpert) -> None:
    result = expert.run("geometric tail bound first_omitted 0.01 ratio 0.5")
    assert result.ok
    assert result.answer.result["bound"] == 0.02


def test_alternating_series_bound(expert: ErrorBoundAnalysisExpert) -> None:
    result = expert.run("alternating series bound next_term 0.001")
    assert result.ok
    assert result.answer.result["bound"] == 0.001


def test_taylor_lagrange_bound(expert: ErrorBoundAnalysisExpert) -> None:
    result = expert.run("taylor lagrange bound m 2 interval_radius 0.1 order 3")
    assert result.ok
    assert math.isclose(result.answer.result["bound"], 2 * (0.1**4) / math.factorial(4))


def test_trapezoidal_error_bound(expert: ErrorBoundAnalysisExpert) -> None:
    result = expert.run("trapezoidal error bound m2 10 a 0 b 1 n 100")
    assert result.ok
    assert math.isclose(result.answer.result["bound"], 10 / (12 * 10000))


def test_simpson_error_bound(expert: ErrorBoundAnalysisExpert) -> None:
    result = expert.run("simpson error bound m4 10 a 0 b 1 n 100")
    assert result.ok
    assert math.isclose(result.answer.result["bound"], 10 / (180 * 100**4))


def test_bisection_bound(expert: ErrorBoundAnalysisExpert) -> None:
    result = expert.run("bisection bound interval_length 10 iterations 20")
    assert result.ok
    assert math.isclose(result.answer.result["bound"], 10 / (2**20))


def test_bisection_iterations_needed(expert: ErrorBoundAnalysisExpert) -> None:
    result = expert.run("bisection iterations interval_length 10 tolerance 0.001")
    assert result.ok
    assert result.answer.result["iterations"] == math.ceil(math.log(10 / 0.001, 2))


def test_newton_residual_bound(expert: ErrorBoundAnalysisExpert) -> None:
    result = expert.run("newton residual bound residual 0.001 derivative_lower 2")
    assert result.ok
    assert result.answer.result["bound"] == 0.0005