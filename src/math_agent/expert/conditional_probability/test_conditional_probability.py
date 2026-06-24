from __future__ import annotations

import math

from math_agent.expert.conditional_probability.expert import ConditionalProbabilityExpert


def test_define_conditional_probability() -> None:
    expert = ConditionalProbabilityExpert()
    result = expert.run("define conditional probability")
    assert result.ok
    assert "definition" in result.answer.result


def test_conditional_probability() -> None:
    expert = ConditionalProbabilityExpert()
    result = expert.run("conditional probability intersection 0.12 given 0.30")
    assert result.ok
    assert math.isclose(result.answer.result["conditional_probability"], 0.4)


def test_intersection_from_conditional() -> None:
    expert = ConditionalProbabilityExpert()
    result = expert.run("intersection from conditional p_a_given_b 0.4 p_b 0.3")
    assert result.ok
    assert math.isclose(result.answer.result["intersection"], 0.12)


def test_reverse_conditional() -> None:
    expert = ConditionalProbabilityExpert()
    result = expert.run("reverse conditional p_a_given_b 0.4 p_b 0.3 p_a 0.5")
    assert result.ok
    assert math.isclose(result.answer.result["p_b_given_a"], 0.24)


def test_bayes_theorem() -> None:
    expert = ConditionalProbabilityExpert()
    result = expert.run("bayes p_b_given_a 0.8 p_a 0.2 p_b 0.5")
    assert result.ok
    assert math.isclose(result.answer.result["p_a_given_b"], 0.32)


def test_total_probability() -> None:
    expert = ConditionalProbabilityExpert()
    result = expert.run("total probability p_a_given_b 0.8 p_b 0.3 p_a_given_not_b 0.2")
    assert result.ok
    assert math.isclose(result.answer.result["p_a"], 0.38)


def test_independence_check() -> None:
    expert = ConditionalProbabilityExpert()
    result = expert.run("independence check p_a_given_b 0.5 p_a 0.5")
    assert result.ok
    assert result.answer.result["independent"] is True


def test_multiplication_rule() -> None:
    expert = ConditionalProbabilityExpert()
    result = expert.run("multiplication rule p_a 0.5 p_b_given_a 0.4")
    assert result.ok
    assert math.isclose(result.answer.result["intersection"], 0.2)


def test_union_conditional() -> None:
    expert = ConditionalProbabilityExpert()
    result = expert.run("union conditional p_a 0.5 p_b 0.3 p_a_given_b 0.4")
    assert result.ok
    assert math.isclose(result.answer.result["union"], 0.68)


def test_complement_probability() -> None:
    expert = ConditionalProbabilityExpert()
    result = expert.run("complement probability p 0.73")
    assert result.ok
    assert math.isclose(result.answer.result["complement"], 0.27)


def test_table_probability() -> None:
    expert = ConditionalProbabilityExpert()
    result = expert.run("table probability a_and_b 20 b_total 50 total 100")
    assert result.ok
    assert math.isclose(result.answer.result["conditional_probability"], 0.4)
    assert math.isclose(result.answer.result["joint_probability"], 0.2)


def test_diagnostic_probability() -> None:
    expert = ConditionalProbabilityExpert()
    result = expert.run("diagnostic probability prevalence 0.01 sensitivity 0.99 false positive 0.05")
    assert result.ok
    expected = 0.99 * 0.01 / (0.99 * 0.01 + 0.05 * 0.99)
    assert math.isclose(result.answer.result["posterior_given_positive"], expected)


def test_odds_from_probability() -> None:
    expert = ConditionalProbabilityExpert()
    result = expert.run("odds from probability p 0.2")
    assert result.ok
    assert math.isclose(result.answer.result["odds"], 0.25)


def test_probability_from_odds() -> None:
    expert = ConditionalProbabilityExpert()
    result = expert.run("probability from odds odds 0.25")
    assert result.ok
    assert math.isclose(result.answer.result["probability"], 0.2)


def test_probability_tree_branch() -> None:
    expert = ConditionalProbabilityExpert()
    result = expert.run("tree branch p_first 0.3 p_second_given_first 0.8")
    assert result.ok
    assert math.isclose(result.answer.result["branch_probability"], 0.24)
