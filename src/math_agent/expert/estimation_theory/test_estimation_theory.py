"""Tests for the Estimation Theory expert."""

from __future__ import annotations

import math

import pytest

from math_agent.expert import EstimationTheoryExpert


@pytest.fixture()
def expert() -> EstimationTheoryExpert:
    return EstimationTheoryExpert()


def test_define_estimation_theory(expert: EstimationTheoryExpert) -> None:
    result = expert.run("define estimation theory")
    assert result.ok
    assert "definition" in result.answer.result


def test_bias(expert: EstimationTheoryExpert) -> None:
    result = expert.run("bias expected_estimator 10 true_parameter 8")
    assert result.ok
    assert result.answer.result["bias"] == 2


def test_variance_estimates(expert: EstimationTheoryExpert) -> None:
    result = expert.run("variance estimates 1 2 3 4")
    assert result.ok
    assert math.isclose(result.answer.result["variance"], 1.6666666666666667)


def test_mse_bias_variance(expert: EstimationTheoryExpert) -> None:
    result = expert.run("mse bias 2 variance 5")
    assert result.ok
    assert result.answer.result["mse"] == 9


def test_sample_mean(expert: EstimationTheoryExpert) -> None:
    result = expert.run("sample mean values 1 2 3 4")
    assert result.ok
    assert result.answer.result["mean"] == 2.5


def test_sample_variance(expert: EstimationTheoryExpert) -> None:
    result = expert.run("sample variance values 1 2 3 4")
    assert result.ok
    assert math.isclose(result.answer.result["variance"], 1.6666666666666667)


def test_standard_error(expert: EstimationTheoryExpert) -> None:
    result = expert.run("standard error sigma 10 n 25")
    assert result.ok
    assert result.answer.result["se"] == 2


def test_confidence_interval(expert: EstimationTheoryExpert) -> None:
    result = expert.run("confidence interval estimate 50 se 2 critical 1.96")
    assert result.ok
    assert math.isclose(result.answer.result["lower"], 46.08)
    assert math.isclose(result.answer.result["upper"], 53.92)


def test_gaussian_mle_mean_variance(expert: EstimationTheoryExpert) -> None:
    mean_result = expert.run("gaussian mle mean values 1 2 3 4")
    var_result = expert.run("gaussian mle variance values 1 2 3 4")
    assert mean_result.ok
    assert var_result.ok
    assert mean_result.answer.result["mean_mle"] == 2.5
    assert var_result.answer.result["variance_mle"] == 1.25


def test_bernoulli_mle(expert: EstimationTheoryExpert) -> None:
    result = expert.run("bernoulli mle successes 7 trials 10")
    assert result.ok
    assert result.answer.result["p_mle"] == 0.7


def test_poisson_mle(expert: EstimationTheoryExpert) -> None:
    result = expert.run("poisson mle counts 2 3 4 1")
    assert result.ok
    assert result.answer.result["lambda_mle"] == 2.5


def test_method_of_moments_mean(expert: EstimationTheoryExpert) -> None:
    result = expert.run("method moments mean values 1 2 3 4")
    assert result.ok
    assert result.answer.result["moment_estimate"] == 2.5


def test_fisher_normal_mean(expert: EstimationTheoryExpert) -> None:
    result = expert.run("fisher normal mean n 25 sigma 2")
    assert result.ok
    assert result.answer.result["information"] == 6.25


def test_crlb_normal_mean(expert: EstimationTheoryExpert) -> None:
    result = expert.run("crlb normal mean n 25 sigma 2")
    assert result.ok
    assert result.answer.result["crlb"] == 0.16


def test_fisher_bernoulli(expert: EstimationTheoryExpert) -> None:
    result = expert.run("fisher bernoulli n 10 p 0.5")
    assert result.ok
    assert result.answer.result["information"] == 40


def test_crlb_bernoulli(expert: EstimationTheoryExpert) -> None:
    result = expert.run("crlb bernoulli n 10 p 0.5")
    assert result.ok
    assert result.answer.result["crlb"] == 0.025


def test_beta_bernoulli_posterior(expert: EstimationTheoryExpert) -> None:
    result = expert.run("beta bernoulli posterior alpha 2 beta 3 successes 7 failures 3")
    assert result.ok
    assert result.answer.result["alpha_posterior"] == 9
    assert result.answer.result["beta_posterior"] == 6


def test_beta_bernoulli_posterior_mean(expert: EstimationTheoryExpert) -> None:
    result = expert.run("beta bernoulli posterior mean alpha 2 beta 3 successes 7 failures 3")
    assert result.ok
    assert result.answer.result["posterior_mean"] == 0.6


def test_beta_bernoulli_map(expert: EstimationTheoryExpert) -> None:
    result = expert.run("beta bernoulli map alpha 2 beta 3 successes 7 failures 3")
    assert result.ok
    assert math.isclose(result.answer.result["map"], 8 / 13)


def test_weighted_mean(expert: EstimationTheoryExpert) -> None:
    result = expert.run("weighted mean values 10 20 30 weights 0.2 0.3 0.5")
    assert result.ok
    assert result.answer.result["weighted_mean"] == 23


def test_kalman_predict(expert: EstimationTheoryExpert) -> None:
    result = expert.run("kalman predict mean 10 variance 2 process_variance 0.5")
    assert result.ok
    assert result.answer.result["predicted_mean"] == 10
    assert result.answer.result["predicted_variance"] == 2.5


def test_kalman_update(expert: EstimationTheoryExpert) -> None:
    result = expert.run("kalman update prior_mean 10 prior_variance 2 measurement 12 measurement_variance 1")
    assert result.ok
    assert math.isclose(result.answer.result["kalman_gain"], 2 / 3)
    assert math.isclose(result.answer.result["posterior_mean"], 11.333333333333334)
    assert math.isclose(result.answer.result["posterior_variance"], 2 / 3)