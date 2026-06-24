from __future__ import annotations

import math

from math_agent.expert.continuous_probability.expert import ContinuousProbabilityExpert


def test_define_continuous_probability() -> None:
    expert = ContinuousProbabilityExpert()
    result = expert.run("define continuous probability")
    assert result.ok
    assert "definition" in result.answer.result


def test_density_normalization() -> None:
    expert = ContinuousProbabilityExpert()
    result = expert.run("normalize density expression 2*x from 0 to 1")
    assert result.ok
    assert math.isclose(result.answer.result["integral"], 1.0)
    assert result.answer.result["is_normalized"] is True


def test_density_interval_probability() -> None:
    expert = ContinuousProbabilityExpert()
    result = expert.run("interval probability density expression 2*x from 0 to 1 interval 0.2 0.8")
    assert result.ok
    assert math.isclose(result.answer.result["probability"], 0.6)


def test_cdf_from_density() -> None:
    expert = ContinuousProbabilityExpert()
    result = expert.run("cdf from density expression 2*x from 0 to 1 value 0.5")
    assert result.ok
    assert math.isclose(result.answer.result["cdf"], 0.25)


def test_expected_value_density() -> None:
    expert = ContinuousProbabilityExpert()
    result = expert.run("expected value density expression 2*x from 0 to 1")
    assert result.ok
    assert math.isclose(result.answer.result["expected_value"], 2 / 3)


def test_variance_density() -> None:
    expert = ContinuousProbabilityExpert()
    result = expert.run("variance density expression 2*x from 0 to 1")
    assert result.ok
    assert math.isclose(result.answer.result["variance"], 1 / 18)


def test_uniform_probability() -> None:
    expert = ContinuousProbabilityExpert()
    result = expert.run("uniform probability a 0 b 10 lower 2 upper 5")
    assert result.ok
    assert math.isclose(result.answer.result["probability"], 0.3)


def test_uniform_mean() -> None:
    expert = ContinuousProbabilityExpert()
    result = expert.run("uniform mean a 0 b 10")
    assert result.ok
    assert math.isclose(result.answer.result["mean"], 5.0)


def test_uniform_variance() -> None:
    expert = ContinuousProbabilityExpert()
    result = expert.run("uniform variance a 0 b 10")
    assert result.ok
    assert math.isclose(result.answer.result["variance"], 100 / 12)


def test_normal_probability() -> None:
    expert = ContinuousProbabilityExpert()
    result = expert.run("normal probability mean 0 sd 1 lower -1 upper 1")
    assert result.ok
    assert 0.68 < result.answer.result["probability"] < 0.69


def test_normal_cdf() -> None:
    expert = ContinuousProbabilityExpert()
    result = expert.run("normal cdf mean 0 sd 1 value 1.96")
    assert result.ok
    assert 0.97 < result.answer.result["cdf"] < 0.98


def test_normal_quantile() -> None:
    expert = ContinuousProbabilityExpert()
    result = expert.run("normal quantile mean 0 sd 1 probability 0.975")
    assert result.ok
    assert 1.95 < result.answer.result["quantile"] < 1.97


def test_z_score() -> None:
    expert = ContinuousProbabilityExpert()
    result = expert.run("z score value 85 mean 70 sd 10")
    assert result.ok
    assert math.isclose(result.answer.result["z_score"], 1.5)


def test_standard_normal_probability() -> None:
    expert = ContinuousProbabilityExpert()
    result = expert.run("standard normal probability lower -1 upper 1")
    assert result.ok
    assert 0.68 < result.answer.result["probability"] < 0.69


def test_exponential_probability() -> None:
    expert = ContinuousProbabilityExpert()
    result = expert.run("exponential probability rate 2 lower 0 upper 1")
    assert result.ok
    expected = 1 - math.exp(-2)
    assert math.isclose(result.answer.result["probability"], expected)


def test_exponential_survival() -> None:
    expert = ContinuousProbabilityExpert()
    result = expert.run("exponential survival rate 2 value 1")
    assert result.ok
    assert math.isclose(result.answer.result["survival"], math.exp(-2))


def test_exponential_mean() -> None:
    expert = ContinuousProbabilityExpert()
    result = expert.run("exponential mean rate 2")
    assert result.ok
    assert math.isclose(result.answer.result["mean"], 0.5)


def test_exponential_variance() -> None:
    expert = ContinuousProbabilityExpert()
    result = expert.run("exponential variance rate 2")
    assert result.ok
    assert math.isclose(result.answer.result["variance"], 0.25)


def test_exponential_memoryless() -> None:
    expert = ContinuousProbabilityExpert()
    result = expert.run("memoryless exponential rate 2 s 1 t 3")
    assert result.ok
    assert math.isclose(result.answer.result["conditional_probability"], math.exp(-6))


def test_linear_transformation() -> None:
    expert = ContinuousProbabilityExpert()
    result = expert.run("transform linear mean 10 variance 4 a 3 b 2")
    assert result.ok
    assert math.isclose(result.answer.result["mean"], 32)
    assert math.isclose(result.answer.result["variance"], 36)
