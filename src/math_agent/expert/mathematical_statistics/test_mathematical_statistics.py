"""Tests for Mathematical Statistics expert."""

from __future__ import annotations

import math

import pytest

from src.math_agent.expert.mathematical_statistics.expert import MathematicalStatisticsExpert


@pytest.fixture
def expert() -> MathematicalStatisticsExpert:
    return MathematicalStatisticsExpert()


def test_definition(expert: MathematicalStatisticsExpert) -> None:
    result = expert.run("definition mathematical statistics")
    assert result.ok
    assert result.verified
    assert result.answer.result["topic"] == "mathematical_statistics"


def test_mean(expert: MathematicalStatisticsExpert) -> None:
    result = expert.run("mean data 1 2 3 4 5")
    assert result.ok
    assert result.verified
    assert result.answer.result["mean"] == 3.0


def test_median(expert: MathematicalStatisticsExpert) -> None:
    result = expert.run("median data 1 9 3 5 7")
    assert result.ok
    assert result.verified
    assert result.answer.result["median"] == 5.0


def test_mode(expert: MathematicalStatisticsExpert) -> None:
    result = expert.run("mode data 1 2 2 3 4")
    assert result.ok
    assert result.verified
    assert result.answer.result["mode"] == 2.0


def test_population_variance(expert: MathematicalStatisticsExpert) -> None:
    result = expert.run("population variance data 2 4 4 4 5 5 7 9")
    assert result.ok
    assert result.verified
    assert math.isclose(result.answer.result["variance_population"], 4.0)


def test_sample_variance(expert: MathematicalStatisticsExpert) -> None:
    result = expert.run("sample variance data 1 2 3 4 5")
    assert result.ok
    assert result.verified
    assert math.isclose(result.answer.result["variance_sample"], 2.5)


def test_population_stddev(expert: MathematicalStatisticsExpert) -> None:
    result = expert.run("population stddev data 2 4 4 4 5 5 7 9")
    assert result.ok
    assert result.verified
    assert math.isclose(result.answer.result["stddev_population"], 2.0)


def test_sample_stddev(expert: MathematicalStatisticsExpert) -> None:
    result = expert.run("sample stddev data 1 2 3 4 5")
    assert result.ok
    assert result.verified
    assert math.isclose(result.answer.result["stddev_sample"], math.sqrt(2.5))


def test_z_score(expert: MathematicalStatisticsExpert) -> None:
    result = expert.run("z score x 85 mean 70 std 10")
    assert result.ok
    assert result.verified
    assert math.isclose(result.answer.result["z_score"], 1.5)


def test_binomial_probability(expert: MathematicalStatisticsExpert) -> None:
    result = expert.run("binomial probability n 5 k 2 p 0.4")
    assert result.ok
    assert result.verified
    assert math.isclose(result.answer.result["binomial_probability"], 0.3456)


def test_poisson_probability(expert: MathematicalStatisticsExpert) -> None:
    result = expert.run("poisson probability lambda 3 k 2")
    assert result.ok
    assert result.verified
    assert math.isclose(result.answer.result["poisson_probability"], 0.22404180765538775)


def test_confidence_interval(expert: MathematicalStatisticsExpert) -> None:
    result = expert.run("confidence interval mean 100 sigma 15 n 25 z 1.96")
    assert result.ok
    assert result.verified
    assert math.isclose(result.answer.result["ci_margin"], 5.88)
    assert math.isclose(result.answer.result["ci_lower"], 94.12)
    assert math.isclose(result.answer.result["ci_upper"], 105.88)


def test_covariance(expert: MathematicalStatisticsExpert) -> None:
    result = expert.run("covariance x 1 2 3 y 2 4 6")
    assert result.ok
    assert result.verified
    assert math.isclose(result.answer.result["covariance"], 2.0)


def test_correlation(expert: MathematicalStatisticsExpert) -> None:
    result = expert.run("correlation x 1 2 3 y 2 4 6")
    assert result.ok
    assert result.verified
    assert math.isclose(result.answer.result["correlation"], 1.0)


def test_t_score(expert: MathematicalStatisticsExpert) -> None:
    result = expert.run("t score xbar 52 mu 50 s 4 n 16")
    assert result.ok
    assert result.verified
    assert math.isclose(result.answer.result["t_score"], 2.0)


def test_invalid_statistics_query(expert: MathematicalStatisticsExpert) -> None:
    result = expert.run("unknown statistics concept without values")
    assert result.ok
    assert not result.verified
