"""Tests for the descriptive statistics expert."""

from __future__ import annotations

import math

from math_agent.expert import DescriptiveStatisticsExpert


def test_define_descriptive_statistics() -> None:
    expert = DescriptiveStatisticsExpert()
    result = expert.run("define descriptive statistics")
    assert result.ok
    assert "definition" in result.answer.result


def test_mean() -> None:
    expert = DescriptiveStatisticsExpert()
    result = expert.run("mean data 1 2 3 4 5")
    assert result.ok
    assert result.answer.result["mean"] == 3


def test_median() -> None:
    expert = DescriptiveStatisticsExpert()
    result = expert.run("median data 1 2 3 4 5")
    assert result.ok
    assert result.answer.result["median"] == 3


def test_mode() -> None:
    expert = DescriptiveStatisticsExpert()
    result = expert.run("mode data 1 2 2 3 3 3")
    assert result.ok
    assert result.answer.result["modes"] == [3.0]
    assert result.answer.result["frequency"] == 3


def test_range() -> None:
    expert = DescriptiveStatisticsExpert()
    result = expert.run("range data 1 2 3 4 5")
    assert result.ok
    assert result.answer.result["range"] == 4


def test_minimum() -> None:
    expert = DescriptiveStatisticsExpert()
    result = expert.run("minimum data 1 2 3 4 5")
    assert result.ok
    assert result.answer.result["minimum"] == 1


def test_maximum() -> None:
    expert = DescriptiveStatisticsExpert()
    result = expert.run("maximum data 1 2 3 4 5")
    assert result.ok
    assert result.answer.result["maximum"] == 5


def test_sample_variance() -> None:
    expert = DescriptiveStatisticsExpert()
    result = expert.run("variance data 1 2 3 4 5 sample true")
    assert result.ok
    assert math.isclose(result.answer.result["variance"], 2.5)


def test_population_variance() -> None:
    expert = DescriptiveStatisticsExpert()
    result = expert.run("variance data 1 2 3 4 5 sample false")
    assert result.ok
    assert math.isclose(result.answer.result["variance"], 2.0)


def test_standard_deviation() -> None:
    expert = DescriptiveStatisticsExpert()
    result = expert.run("standard deviation data 1 2 3 4 5 sample true")
    assert result.ok
    assert math.isclose(result.answer.result["standard_deviation"], math.sqrt(2.5))


def test_quartiles() -> None:
    expert = DescriptiveStatisticsExpert()
    result = expert.run("quartiles data 1 2 3 4 5 6 7 8")
    assert result.ok
    assert result.answer.result["q1"] == 2.5
    assert result.answer.result["q2"] == 4.5
    assert result.answer.result["q3"] == 6.5


def test_iqr() -> None:
    expert = DescriptiveStatisticsExpert()
    result = expert.run("iqr data 1 2 3 4 5 6 7 8")
    assert result.ok
    assert result.answer.result["iqr"] == 4.0


def test_five_number_summary() -> None:
    expert = DescriptiveStatisticsExpert()
    result = expert.run("five number summary data 1 2 3 4 5 6 7 8")
    assert result.ok
    assert result.answer.result["summary"]["minimum"] == 1.0
    assert result.answer.result["summary"]["maximum"] == 8.0


def test_z_scores() -> None:
    expert = DescriptiveStatisticsExpert()
    result = expert.run("z scores data 1 2 3 4 5")
    assert result.ok
    assert len(result.answer.result["z_scores"]) == 5
    assert math.isclose(sum(result.answer.result["z_scores"]), 0.0, abs_tol=1e-9)


def test_coefficient_of_variation() -> None:
    expert = DescriptiveStatisticsExpert()
    result = expert.run("coefficient variation data 10 12 14 16")
    assert result.ok
    assert result.answer.result["cv"] > 0


def test_skewness() -> None:
    expert = DescriptiveStatisticsExpert()
    result = expert.run("skewness data 1 2 3 4 10")
    assert result.ok
    assert result.answer.result["skewness"] > 0


def test_kurtosis() -> None:
    expert = DescriptiveStatisticsExpert()
    result = expert.run("kurtosis data 1 2 3 4 10")
    assert result.ok
    assert result.answer.result["kurtosis"] > 0


def test_frequency_table() -> None:
    expert = DescriptiveStatisticsExpert()
    result = expert.run("frequency table data 1 2 2 3 3 3")
    assert result.ok
    assert result.answer.result["table"] == [
        {"value": 1.0, "frequency": 1},
        {"value": 2.0, "frequency": 2},
        {"value": 3.0, "frequency": 3},
    ]


def test_relative_frequency() -> None:
    expert = DescriptiveStatisticsExpert()
    result = expert.run("relative frequency data 1 2 2 3 3 3")
    assert result.ok
    assert math.isclose(result.answer.result["table"][2]["relative_frequency"], 0.5)


def test_outliers_iqr() -> None:
    expert = DescriptiveStatisticsExpert()
    result = expert.run("outliers iqr data 1 2 3 4 100")
    assert result.ok
    assert 100.0 in result.answer.result["outliers"]


def test_summary_report() -> None:
    expert = DescriptiveStatisticsExpert()
    result = expert.run("summary report data 1 2 3 4 5")
    assert result.ok
    assert result.answer.result["report"]["count"] == 5
    assert result.answer.result["report"]["mean"] == 3
