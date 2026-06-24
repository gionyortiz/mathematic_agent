"""Focused tests for the bayesian probability expert package."""

from __future__ import annotations

import math

from math_agent.expert.bayesian_probability.expert import BayesianProbabilityExpert


def test_bayes_binary_positive_test() -> None:
    expert = BayesianProbabilityExpert()
    result = expert.run("bayes prior 0.01 likelihood 0.99 false positive 0.05")
    assert result.ok
    expected = 0.99 * 0.01 / (0.99 * 0.01 + 0.05 * 0.99)
    assert math.isclose(result.answer.result["posterior"], expected)


def test_posterior_from_evidence() -> None:
    expert = BayesianProbabilityExpert()
    result = expert.run("posterior prior 0.2 likelihood 0.8 evidence 0.5")
    assert result.ok
    assert math.isclose(result.answer.result["posterior"], 0.32)


def test_conditional_probability() -> None:
    expert = BayesianProbabilityExpert()
    result = expert.run("conditional probability intersection 0.12 given 0.3")
    assert result.ok
    assert math.isclose(result.answer.result["conditional_probability"], 0.4)


def test_diagnostic_test() -> None:
    expert = BayesianProbabilityExpert()
    result = expert.run("diagnostic test prevalence 0.01 sensitivity 0.99 specificity 0.95")
    assert result.ok
    assert result.answer.result["posterior_given_positive"] > 0


def test_likelihood_ratio() -> None:
    expert = BayesianProbabilityExpert()
    result = expert.run("likelihood ratio sensitivity 0.99 false positive 0.05")
    assert result.ok
    assert math.isclose(result.answer.result["likelihood_ratio"], 19.8)


def test_odds_update() -> None:
    expert = BayesianProbabilityExpert()
    result = expert.run("odds update prior 0.2 likelihood ratio 5")
    assert result.ok
    prior_odds = 0.2 / 0.8
    posterior_odds = prior_odds * 5
    expected = posterior_odds / (1 + posterior_odds)
    assert math.isclose(result.answer.result["posterior"], expected)


def test_bayes_factor_update() -> None:
    expert = BayesianProbabilityExpert()
    result = expert.run("bayes factor prior odds 0.25 bayes factor 10")
    assert result.ok
    assert math.isclose(result.answer.result["posterior_odds"], 2.5)


def test_sequential_update() -> None:
    expert = BayesianProbabilityExpert()
    result = expert.run("sequential update prior 0.1 likelihood ratios 3 2 0.5")
    assert result.ok
    odds = 0.1 / 0.9
    odds *= 3 * 2 * 0.5
    expected = odds / (1 + odds)
    assert math.isclose(result.answer.result["posterior"], expected)


def test_beta_posterior() -> None:
    expert = BayesianProbabilityExpert()
    result = expert.run("beta posterior alpha 2 beta 3 successes 8 failures 2")
    assert result.ok
    assert result.answer.result["posterior_alpha"] == 10
    assert result.answer.result["posterior_beta"] == 5
    assert math.isclose(result.answer.result["posterior_mean"], 10 / 15)


def test_beta_predictive() -> None:
    expert = BayesianProbabilityExpert()
    result = expert.run("beta predictive alpha 2 beta 3 successes 8 failures 2")
    assert result.ok
    assert math.isclose(result.answer.result["predictive_success_probability"], 10 / 15)


def test_beta_map() -> None:
    expert = BayesianProbabilityExpert()
    result = expert.run("map beta alpha 10 beta 5")
    assert result.ok
    expected = (10 - 1) / (10 + 5 - 2)
    assert math.isclose(result.answer.result["map_estimate"], expected)


def test_define_prior() -> None:
    expert = BayesianProbabilityExpert()
    result = expert.run("define prior")
    assert result.ok
    assert "definition" in result.answer.result
