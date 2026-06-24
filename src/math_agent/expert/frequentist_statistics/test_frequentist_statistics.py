"""Tests for FrequentistStatisticsExpert."""

from __future__ import annotations

import math

import pytest

from math_agent.expert import FrequentistStatisticsExpert


@pytest.fixture()
def expert() -> FrequentistStatisticsExpert:
    return FrequentistStatisticsExpert()


def test_define_frequentist_statistics(expert: FrequentistStatisticsExpert) -> None:
    result = expert.run("define frequentist statistics")
    assert result.ok
    assert "definition" in result.answer.result


def test_one_sample_t_test(expert: FrequentistStatisticsExpert) -> None:
    result = expert.run("one sample t test mean 5 hypothesized 4.5 sd 1.2 n 25")
    assert result.ok
    expected = (5 - 4.5) / (1.2 / math.sqrt(25))
    assert math.isclose(result.answer.result["t_statistic"], expected)


def test_two_sample_t_test(expert: FrequentistStatisticsExpert) -> None:
    result = expert.run("two sample t test mean1 5 mean2 4.5 sd1 1.0 sd2 1.1 n1 20 n2 25")
    assert result.ok
    assert "t_statistic" in result.answer.result
    assert "p_value" in result.answer.result


def test_confidence_interval(expert: FrequentistStatisticsExpert) -> None:
    result = expert.run("confidence interval mean 5.5 sd 0.8 n 30 level 0.95")
    assert result.ok
    assert "lower" in result.answer.result
    assert "upper" in result.answer.result


def test_z_test(expert: FrequentistStatisticsExpert) -> None:
    result = expert.run("z test mean 10 hypothesized 9.8 sd 2.0 n 100")
    assert result.ok
    expected = (10 - 9.8) / (2.0 / math.sqrt(100))
    assert math.isclose(result.answer.result["z_statistic"], expected)


def test_cohen_d(expert: FrequentistStatisticsExpert) -> None:
    result = expert.run("cohen d mean1 10 mean2 8.5 sd1 1.5 sd2 1.6")
    assert result.ok
    s_p = math.sqrt(((1.5**2 + 1.6**2) / 2))
    expected = (10 - 8.5) / s_p
    assert math.isclose(result.answer.result["cohen_d"], expected)


def test_power_analysis(expert: FrequentistStatisticsExpert) -> None:
    result = expert.run("power analysis d 0.5 n 64 alpha 0.05")
    assert result.ok
    assert "power" in result.answer.result
    assert 0 < result.answer.result["power"] < 1


def test_linear_regression(expert: FrequentistStatisticsExpert) -> None:
    result = expert.run("linear regression slope 0.75 intercept 2.0 x_val 4.0")
    assert result.ok
    expected = 2.0 + 0.75 * 4.0
    assert math.isclose(result.answer.result["y_predicted"], expected)
