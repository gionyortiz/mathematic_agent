"""Tests for measure-theoretic probability expert."""

from __future__ import annotations

import math

import pytest

from src.math_agent.expert.measure_theoretic_probability.expert import MeasureTheoreticProbabilityExpert


@pytest.fixture
def expert() -> MeasureTheoreticProbabilityExpert:
    return MeasureTheoreticProbabilityExpert()


def test_definition(expert: MeasureTheoreticProbabilityExpert) -> None:
    result = expert.run("definition measure theoretic probability")
    assert result.ok
    assert result.verified
    assert result.answer.result["topic"] == "measure_theoretic_probability"


def test_probability_space(expert: MeasureTheoreticProbabilityExpert) -> None:
    result = expert.run("probability space")
    assert result.ok
    assert result.verified
    assert result.answer.result["valid"] is True


def test_sigma_algebra_membership(expert: MeasureTheoreticProbabilityExpert) -> None:
    result = expert.run("sigma algebra membership contains_empty true closed_complement true closed_countable_unions true")
    assert result.ok
    assert result.verified
    assert result.answer.result["is_sigma_algebra"] is True


def test_event_probability(expert: MeasureTheoreticProbabilityExpert) -> None:
    result = expert.run("event probability p_a 0.3")
    assert result.ok
    assert result.verified
    assert math.isclose(result.answer.result["probability"], 0.3)


def test_complement_probability(expert: MeasureTheoreticProbabilityExpert) -> None:
    result = expert.run("complement probability p_a 0.3")
    assert result.ok
    assert result.verified
    assert math.isclose(result.answer.result["complement_probability"], 0.7)


def test_union_probability(expert: MeasureTheoreticProbabilityExpert) -> None:
    result = expert.run("union probability p_a 0.4 p_b 0.5 p_ab 0.2")
    assert result.ok
    assert result.verified
    assert math.isclose(result.answer.result["union_probability"], 0.7)


def test_conditional_probability(expert: MeasureTheoreticProbabilityExpert) -> None:
    result = expert.run("conditional probability p_ab 0.2 p_b 0.5")
    assert result.ok
    assert result.verified
    assert math.isclose(result.answer.result["conditional_probability"], 0.4)


def test_independence_check(expert: MeasureTheoreticProbabilityExpert) -> None:
    result = expert.run("independence p_a 0.4 p_b 0.5 p_ab 0.2")
    assert result.ok
    assert result.verified
    assert result.answer.result["is_independent"] is True


def test_bayes_theorem(expert: MeasureTheoreticProbabilityExpert) -> None:
    result = expert.run("bayes theorem p_b_a 0.8 p_a 0.3 p_b 0.4")
    assert result.ok
    assert result.verified
    assert math.isclose(result.answer.result["bayes_probability"], 0.6)


def test_law_total_probability(expert: MeasureTheoreticProbabilityExpert) -> None:
    result = expert.run("law total probability conds 0.2 0.8 priors 0.3 0.7")
    assert result.ok
    assert result.verified
    assert math.isclose(result.answer.result["total_probability"], 0.62)


def test_expectation_discrete(expert: MeasureTheoreticProbabilityExpert) -> None:
    result = expert.run("expectation discrete values 1 2 3 probs 0.2 0.3 0.5")
    assert result.ok
    assert result.verified
    assert math.isclose(result.answer.result["expectation"], 2.3)


def test_variance_discrete(expert: MeasureTheoreticProbabilityExpert) -> None:
    result = expert.run("variance discrete values 1 2 3 probs 0.2 0.3 0.5")
    assert result.ok
    assert result.verified
    assert math.isclose(result.answer.result["variance"], 0.61)


def test_indicator_expectation(expert: MeasureTheoreticProbabilityExpert) -> None:
    result = expert.run("indicator expectation p_a 0.25")
    assert result.ok
    assert result.verified
    assert math.isclose(result.answer.result["indicator_expectation"], 0.25)


def test_linearity_expectation(expert: MeasureTheoreticProbabilityExpert) -> None:
    result = expert.run("linearity expectation a 2 ex 3 b -1 ey 4 c 5")
    assert result.ok
    assert result.verified
    assert math.isclose(result.answer.result["linear_expectation"], 7.0)


def test_markov_inequality(expert: MeasureTheoreticProbabilityExpert) -> None:
    result = expert.run("markov inequality ex 10 a 25")
    assert result.ok
    assert result.verified
    assert math.isclose(result.answer.result["markov_upper_bound"], 0.4)


def test_invalid_query(expert: MeasureTheoreticProbabilityExpert) -> None:
    result = expert.run("unknown measure theoretic concept")
    assert result.ok
    assert not result.verified
