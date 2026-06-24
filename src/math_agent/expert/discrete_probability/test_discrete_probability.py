import math

from math_agent.expert import DiscreteProbabilityExpert


def test_define_discrete_probability():
    expert = DiscreteProbabilityExpert()
    result = expert.run("define discrete probability")
    assert result.ok
    assert "definition" in result.answer.result


def test_complement():
    expert = DiscreteProbabilityExpert()
    result = expert.run("complement probability p 0.3")
    assert result.ok
    assert math.isclose(result.answer.result["probability"], 0.7)


def test_union():
    expert = DiscreteProbabilityExpert()
    result = expert.run("union probability a 0.4 b 0.5 intersection 0.2")
    assert result.ok
    assert math.isclose(result.answer.result["probability"], 0.7)


def test_independent_intersection():
    expert = DiscreteProbabilityExpert()
    result = expert.run("intersection independent a 0.4 b 0.5")
    assert result.ok
    assert math.isclose(result.answer.result["probability"], 0.2)


def test_conditional_probability():
    expert = DiscreteProbabilityExpert()
    result = expert.run("conditional probability intersection 0.2 given 0.5")
    assert result.ok
    assert math.isclose(result.answer.result["probability"], 0.4)


def test_bayes():
    expert = DiscreteProbabilityExpert()
    result = expert.run("bayes prior 0.01 likelihood 0.95 evidence 0.05")
    assert result.ok
    assert math.isclose(result.answer.result["posterior"], 0.19)


def test_independence_check():
    expert = DiscreteProbabilityExpert()
    result = expert.run("independence check intersection 0.2 a 0.4 b 0.5")
    assert result.ok
    assert result.answer.result["independent"] is True


def test_pmf_normalize():
    expert = DiscreteProbabilityExpert()
    result = expert.run("pmf normalize probs 0.2 0.3 0.5")
    assert result.ok
    assert result.answer.result["valid"] is True


def test_pmf_expected():
    expert = DiscreteProbabilityExpert()
    result = expert.run("pmf expected values 1 2 3 probs 0.2 0.3 0.5")
    assert result.ok
    assert math.isclose(result.answer.result["expected_value"], 2.3)


def test_pmf_variance():
    expert = DiscreteProbabilityExpert()
    result = expert.run("pmf variance values 1 2 3 probs 0.2 0.3 0.5")
    assert result.ok
    assert math.isclose(result.answer.result["variance"], 0.61)


def test_pmf_cdf():
    expert = DiscreteProbabilityExpert()
    result = expert.run("pmf cdf values 1 2 3 probs 0.2 0.3 0.5 at 2")
    assert result.ok
    assert math.isclose(result.answer.result["cdf"], 0.5)


def test_discrete_uniform_probability():
    expert = DiscreteProbabilityExpert()
    result = expert.run("discrete uniform probability outcomes 6")
    assert result.ok
    assert math.isclose(result.answer.result["probability"], 1 / 6)


def test_discrete_uniform_mean():
    expert = DiscreteProbabilityExpert()
    result = expert.run("discrete uniform mean a 1 b 6")
    assert result.ok
    assert math.isclose(result.answer.result["mean"], 3.5)


def test_discrete_uniform_variance():
    expert = DiscreteProbabilityExpert()
    result = expert.run("discrete uniform variance a 1 b 6")
    assert result.ok
    assert math.isclose(result.answer.result["variance"], 35 / 12)


def test_bernoulli():
    expert = DiscreteProbabilityExpert()
    assert expert.run("bernoulli mean p 0.7").answer.result["mean"] == 0.7
    assert math.isclose(expert.run("bernoulli variance p 0.7").answer.result["variance"], 0.21)
    assert expert.run("bernoulli pmf k 1 p 0.7").answer.result["probability"] == 0.7


def test_binomial():
    expert = DiscreteProbabilityExpert()
    result = expert.run("binomial pmf n 10 k 3 p 0.4")
    expected = math.comb(10, 3) * (0.4 ** 3) * (0.6 ** 7)
    assert result.ok
    assert math.isclose(result.answer.result["probability"], expected)
    assert expert.run("binomial mean n 10 p 0.4").answer.result["mean"] == 4
    assert math.isclose(expert.run("binomial variance n 10 p 0.4").answer.result["variance"], 2.4)


def test_binomial_cdf():
    expert = DiscreteProbabilityExpert()
    result = expert.run("binomial cdf n 10 k 3 p 0.4")
    assert result.ok
    assert 0 <= result.answer.result["cdf"] <= 1


def test_geometric():
    expert = DiscreteProbabilityExpert()
    pmf = expert.run("geometric pmf k 3 p 0.2").answer.result["probability"]
    assert math.isclose(pmf, (0.8 ** 2) * 0.2)
    assert math.isclose(expert.run("geometric mean p 0.2").answer.result["mean"], 5.0)
    assert math.isclose(expert.run("geometric variance p 0.2").answer.result["variance"], 0.8 / 0.04)


def test_probability_table():
    expert = DiscreteProbabilityExpert()
    result = expert.run("probability table outcomes heads tails probs 0.5 0.5")
    assert result.ok
    assert result.answer.result["valid"] is True
    assert result.answer.result["table"] == [
        {"outcome": "heads", "probability": 0.5},
        {"outcome": "tails", "probability": 0.5},
    ]
