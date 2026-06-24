"""Tests for the Error Analysis expert."""

from __future__ import annotations

import math

import pytest

from math_agent.expert import ErrorAnalysisExpert


@pytest.fixture()
def expert() -> ErrorAnalysisExpert:
    return ErrorAnalysisExpert()


def test_define_error_analysis(expert: ErrorAnalysisExpert) -> None:
    result = expert.run("define error analysis")
    assert result.ok
    assert "definition" in result.answer.result


def test_absolute_error(expert: ErrorAnalysisExpert) -> None:
    result = expert.run("absolute error measured 98 true 100")
    assert result.ok
    assert result.answer.result["absolute_error"] == 2


def test_signed_error(expert: ErrorAnalysisExpert) -> None:
    result = expert.run("signed error measured 98 true 100")
    assert result.ok
    assert result.answer.result["signed_error"] == -2


def test_relative_error(expert: ErrorAnalysisExpert) -> None:
    result = expert.run("relative error measured 98 true 100")
    assert result.ok
    assert result.answer.result["relative_error"] == 0.02


def test_percent_error(expert: ErrorAnalysisExpert) -> None:
    result = expert.run("percent error measured 98 true 100")
    assert result.ok
    assert result.answer.result["percent_error"] == 2


def test_mae_mse_rmse(expert: ErrorAnalysisExpert) -> None:
    mae = expert.run("mae actual 1 2 3 predicted 1.1 1.9 2.5")
    mse = expert.run("mse actual 1 2 3 predicted 1.1 1.9 2.5")
    rmse = expert.run("rmse actual 1 2 3 predicted 1.1 1.9 2.5")
    assert mae.ok
    assert mse.ok
    assert rmse.ok
    assert math.isclose(mae.answer.result["mae"], (0.1 + 0.1 + 0.5) / 3)
    assert math.isclose(rmse.answer.result["rmse"], math.sqrt(mse.answer.result["mse"]))


def test_max_absolute_error(expert: ErrorAnalysisExpert) -> None:
    result = expert.run("max absolute error actual 1 2 3 predicted 1.1 1.9 2.5")
    assert result.ok
    assert math.isclose(result.answer.result["max_error"], 0.5)


def test_tolerance_check(expert: ErrorAnalysisExpert) -> None:
    result = expert.run("tolerance check measured 9.98 target 10 tolerance 0.05")
    assert result.ok
    assert result.answer.result["passes"] is True


def test_rounding_error_bound(expert: ErrorAnalysisExpert) -> None:
    result = expert.run("rounding error bound unit 0.01")
    assert result.ok
    assert result.answer.result["bound"] == 0.005


def test_truncation_error_concept(expert: ErrorAnalysisExpert) -> None:
    result = expert.run("truncation error concept")
    assert result.ok
    assert "concept" in result.answer.result
    assert "finite approximation" in result.answer.result["concept"].lower()


def test_significant_figures(expert: ErrorAnalysisExpert) -> None:
    result = expert.run("significant figures true 100 measured 99.8")
    assert result.ok
    assert "significant_figures" in result.answer.result


def test_propagate_sum_errors(expert: ErrorAnalysisExpert) -> None:
    result = expert.run("propagate sum errors 0.1 0.2 0.3")
    assert result.ok
    assert math.isclose(result.answer.result["worst_case_error"], 0.6)


def test_propagate_product_relative_errors(expert: ErrorAnalysisExpert) -> None:
    result = expert.run("propagate product relative_errors 0.01 0.02")
    assert result.ok
    assert result.answer.result["worst_case_relative_error"] == 0.03


def test_propagate_power_relative_error(expert: ErrorAnalysisExpert) -> None:
    result = expert.run("propagate power relative_error 0.02 exponent 3")
    assert result.ok
    assert result.answer.result["relative_error"] == 0.06


def test_residuals(expert: ErrorAnalysisExpert) -> None:
    result = expert.run("residuals actual 2 4 6 predicted 2 5 5")
    assert result.ok
    assert result.answer.result["residuals"] == [0.0, -1.0, 1.0]


def test_condition_amplification(expert: ErrorAnalysisExpert) -> None:
    result = expert.run("condition amplification condition 100 input_relative_error 0.001")
    assert result.ok
    assert result.answer.result["output_relative_error_bound"] == 0.1


def test_convergence_order(expert: ErrorAnalysisExpert) -> None:
    result = expert.run("convergence order errors 0.1 0.025 0.00625 ratio 2")
    assert result.ok
    assert math.isclose(result.answer.result["average_order"], 2.0)


def test_absolute_error_interval(expert: ErrorAnalysisExpert) -> None:
    result = expert.run("absolute bound true 100 absolute_error 2")
    assert result.ok
    assert result.answer.result["lower"] == 98
    assert result.answer.result["upper"] == 102


def test_relative_error_interval(expert: ErrorAnalysisExpert) -> None:
    result = expert.run("relative bound true 100 relative_error 0.02")
    assert result.ok
    assert result.answer.result["lower"] == 98
    assert result.answer.result["upper"] == 102


def test_define_numerical_stability(expert: ErrorAnalysisExpert) -> None:
    result = expert.run("define numerical stability")
    assert result.ok
    assert "definition" in result.answer.result
    assert "stability" in result.answer.result["definition"].lower()


def test_define_measurement_reliability(expert: ErrorAnalysisExpert) -> None:
    result = expert.run("define measurement reliability")
    assert result.ok
    assert "definition" in result.answer.result
    assert "repeatability" in result.answer.result["definition"].lower()


def test_measurement_reliability_metrics(expert: ErrorAnalysisExpert) -> None:
    result = expert.run("measurement reliability samples 10 10.1 9.9 10.0")
    assert result.ok
    assert result.answer.result["count"] == 4
    assert math.isclose(result.answer.result["mean"], 10.0)
    assert math.isclose(result.answer.result["sample_std"], 0.08164965809277258)
    assert math.isclose(result.answer.result["coefficient_of_variation"], 0.008164965809277258)