from __future__ import annotations

import math

from math_agent.expert.computational_statistics.expert import ComputationalStatisticsExpert


def test_define_computational_statistics() -> None:
    expert = ComputationalStatisticsExpert()
    result = expert.run("define computational statistics")
    assert result.ok
    assert "definition" in result.answer.result


def test_mean() -> None:
    expert = ComputationalStatisticsExpert()
    result = expert.run("mean data 1 2 3 4 5")
    assert result.ok
    assert result.answer.result["mean"] == 3


def test_variance_sample() -> None:
    expert = ComputationalStatisticsExpert()
    result = expert.run("variance data 1 2 3 4 5 sample true")
    assert result.ok
    assert math.isclose(result.answer.result["variance"], 2.5)


def test_standard_deviation_sample() -> None:
    expert = ComputationalStatisticsExpert()
    result = expert.run("standard deviation data 1 2 3 4 5 sample true")
    assert result.ok
    assert math.isclose(result.answer.result["standard_deviation"], math.sqrt(2.5))


def test_z_scores() -> None:
    expert = ComputationalStatisticsExpert()
    result = expert.run("z scores data 1 2 3 4 5")
    assert result.ok
    assert len(result.answer.result["z_scores"]) == 5
    assert math.isclose(sum(result.answer.result["z_scores"]), 0.0, abs_tol=1e-9)


def test_covariance() -> None:
    expert = ComputationalStatisticsExpert()
    result = expert.run("covariance x 1 2 3 y 2 4 6 sample true")
    assert result.ok
    assert math.isclose(result.answer.result["covariance"], 2.0)


def test_correlation() -> None:
    expert = ComputationalStatisticsExpert()
    result = expert.run("correlation x 1 2 3 y 2 4 6")
    assert result.ok
    assert math.isclose(result.answer.result["correlation"], 1.0)


def test_linear_regression() -> None:
    expert = ComputationalStatisticsExpert()
    result = expert.run("linear regression x 1 2 3 y 2 4 6")
    assert result.ok
    assert math.isclose(result.answer.result["slope"], 2.0)
    assert math.isclose(result.answer.result["intercept"], 0.0)


def test_mse() -> None:
    expert = ComputationalStatisticsExpert()
    result = expert.run("mse predictions 2 4 6 actual 2 5 5")
    assert result.ok
    assert math.isclose(result.answer.result["mse"], 2 / 3)


def test_binomial_likelihood() -> None:
    expert = ComputationalStatisticsExpert()
    result = expert.run("binomial likelihood successes 7 trials 10 p 0.6")
    assert result.ok
    expected = math.comb(10, 7) * (0.6**7) * (0.4**3)
    assert math.isclose(result.answer.result["likelihood"], expected)


def test_normal_log_likelihood() -> None:
    expert = ComputationalStatisticsExpert()
    result = expert.run("normal log likelihood data 1 2 3 mean 2 sd 1")
    assert result.ok
    assert "log_likelihood" in result.answer.result


def test_mle_bernoulli() -> None:
    expert = ComputationalStatisticsExpert()
    result = expert.run("mle bernoulli successes 7 trials 10")
    assert result.ok
    assert math.isclose(result.answer.result["p_hat"], 0.7)


def test_mle_normal() -> None:
    expert = ComputationalStatisticsExpert()
    result = expert.run("mle normal data 1 2 3 4 5")
    assert result.ok
    assert math.isclose(result.answer.result["mu_hat"], 3.0)
    assert math.isclose(result.answer.result["variance_mle"], 2.0)


def test_histogram() -> None:
    expert = ComputationalStatisticsExpert()
    result = expert.run("histogram data 1 2 2 3 4 5 bins 2")
    assert result.ok
    assert sum(result.answer.result["counts"]) == 6


def test_empirical_cdf() -> None:
    expert = ComputationalStatisticsExpert()
    result = expert.run("empirical cdf data 1 2 3 4 5 value 3")
    assert result.ok
    assert math.isclose(result.answer.result["cdf"], 0.6)


def test_bootstrap_mean_ci() -> None:
    expert = ComputationalStatisticsExpert()
    result = expert.run("bootstrap mean ci data 1 2 3 4 5 samples 100 confidence 0.95 seed 42")
    assert result.ok
    assert result.answer.result["lower"] <= result.answer.result["mean"] <= result.answer.result["upper"]


def test_monte_carlo_pi() -> None:
    expert = ComputationalStatisticsExpert()
    result = expert.run("monte carlo pi samples 1000 seed 42")
    assert result.ok
    assert 2.5 < result.answer.result["pi_estimate"] < 3.8


def test_permutation_test() -> None:
    expert = ComputationalStatisticsExpert()
    result = expert.run("permutation test mean difference group1 1 2 3 group2 4 5 6 permutations 100 seed 42")
    assert result.ok
    assert 0 <= result.answer.result["p_value"] <= 1


def test_train_test_split() -> None:
    expert = ComputationalStatisticsExpert()
    result = expert.run("train test split data 1 2 3 4 5 6 test fraction 0.33 seed 42")
    assert result.ok
    assert result.answer.result["train_size"] + result.answer.result["test_size"] == 6
