"""Focused tests for the bayesian statistics expert package."""

from __future__ import annotations

import math

from math_agent.expert.bayesian_statistics.expert import BayesianStatisticsExpert


def test_beta_posterior() -> None:
    expert = BayesianStatisticsExpert()
    result = expert.run("beta posterior alpha 2 beta 3 successes 8 failures 2")
    assert result.ok
    assert result.answer.result["posterior_alpha"] == 10
    assert result.answer.result["posterior_beta"] == 5
    assert math.isclose(result.answer.result["posterior_mean"], 10 / 15)


def test_beta_mean() -> None:
    expert = BayesianStatisticsExpert()
    result = expert.run("beta mean alpha 10 beta 5")
    assert result.ok
    assert math.isclose(result.answer.result["mean"], 10 / 15)


def test_beta_variance() -> None:
    expert = BayesianStatisticsExpert()
    result = expert.run("beta variance alpha 10 beta 5")
    assert result.ok
    expected = 10 * 5 / (((10 + 5) ** 2) * (10 + 5 + 1))
    assert math.isclose(result.answer.result["variance"], expected)


def test_beta_map() -> None:
    expert = BayesianStatisticsExpert()
    result = expert.run("beta map alpha 10 beta 5")
    assert result.ok
    expected = (10 - 1) / (10 + 5 - 2)
    assert math.isclose(result.answer.result["map_estimate"], expected)


def test_beta_predictive() -> None:
    expert = BayesianStatisticsExpert()
    result = expert.run("beta predictive alpha 2 beta 3 successes 8 failures 2")
    assert result.ok
    assert math.isclose(result.answer.result["predictive_success_probability"], 10 / 15)


def test_normal_posterior() -> None:
    expert = BayesianStatisticsExpert()
    result = expert.run("normal posterior prior mean 0 prior sd 10 data mean 5 data sd 2 n 25")
    assert result.ok
    assert result.answer.result["posterior_mean"] > 0


def test_normal_credible_interval() -> None:
    expert = BayesianStatisticsExpert()
    result = expert.run("normal credible interval mean 5 sd 0.4 confidence 0.95")
    assert result.ok
    assert result.answer.result["lower"] < 5
    assert result.answer.result["upper"] > 5


def test_gamma_poisson_posterior() -> None:
    expert = BayesianStatisticsExpert()
    result = expert.run("gamma poisson posterior alpha 2 beta 1 count 20 exposure 5")
    assert result.ok
    assert result.answer.result["posterior_alpha"] == 22
    assert result.answer.result["posterior_beta"] == 6
    assert math.isclose(result.answer.result["posterior_mean_rate"], 22 / 6)


def test_poisson_predictive_mean() -> None:
    expert = BayesianStatisticsExpert()
    result = expert.run("poisson predictive alpha 22 beta 6")
    assert result.ok
    assert math.isclose(result.answer.result["predictive_mean"], 22 / 6)


def test_posterior_odds() -> None:
    expert = BayesianStatisticsExpert()
    result = expert.run("posterior odds prior odds 0.25 bayes factor 8")
    assert result.ok
    assert math.isclose(result.answer.result["posterior_odds"], 2.0)


def test_define_credible_interval() -> None:
    expert = BayesianStatisticsExpert()
    result = expert.run("define credible interval")
    assert result.ok
    assert "definition" in result.answer.result
