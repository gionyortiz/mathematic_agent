"""Tests for the decision theory expert."""

from __future__ import annotations

import math

from math_agent.expert import DecisionTheoryExpert


def test_define_decision_theory() -> None:
    expert = DecisionTheoryExpert()
    result = expert.run("define decision theory")
    assert result.ok
    assert "definition" in result.answer.result


def test_expected_value() -> None:
    expert = DecisionTheoryExpert()
    result = expert.run("expected value outcomes 10 20 30 probabilities 0.2 0.3 0.5")
    assert result.ok
    assert math.isclose(result.answer.result["expected_value"], 23.0)


def test_expected_utility() -> None:
    expert = DecisionTheoryExpert()
    result = expert.run("expected utility utilities 1 2 5 probabilities 0.2 0.3 0.5")
    assert result.ok
    assert math.isclose(result.answer.result["expected_utility"], 3.3)


def test_expected_loss() -> None:
    expert = DecisionTheoryExpert()
    result = expert.run("expected loss losses 1 4 9 probabilities 0.2 0.3 0.5")
    assert result.ok
    assert math.isclose(result.answer.result["expected_loss"], 5.9)


def test_bayes_posterior() -> None:
    expert = DecisionTheoryExpert()
    result = expert.run("bayes posterior prior 0.01 likelihood 0.95 false positive 0.05")
    assert result.ok
    expected = (0.95 * 0.01) / ((0.95 * 0.01) + (0.05 * 0.99))
    assert math.isclose(result.answer.result["posterior"], expected)


def test_decision_expected_value() -> None:
    expert = DecisionTheoryExpert()
    result = expert.run("decision expected value payoffs 10 5;3 8 probabilities 0.6 0.4")
    assert result.ok
    assert result.answer.result["best_action_index"] == 0
    assert len(result.answer.result["row_expected_values"]) == 2


def test_maximin() -> None:
    expert = DecisionTheoryExpert()
    result = expert.run("maximin payoffs 10 5;3 8")
    assert result.ok
    assert result.answer.result["best_action_index"] == 0


def test_maximax() -> None:
    expert = DecisionTheoryExpert()
    result = expert.run("maximax payoffs 10 5;3 8")
    assert result.ok
    assert result.answer.result["best_action_index"] == 0


def test_laplace() -> None:
    expert = DecisionTheoryExpert()
    result = expert.run("laplace payoffs 10 5;3 8")
    assert result.ok
    assert result.answer.result["best_action_index"] == 0


def test_hurwicz() -> None:
    expert = DecisionTheoryExpert()
    result = expert.run("hurwicz alpha 0.7 payoffs 10 5;3 8")
    assert result.ok
    assert result.answer.result["best_action_index"] == 0


def test_regret_table() -> None:
    expert = DecisionTheoryExpert()
    result = expert.run("regret table payoffs 10 5;3 8")
    assert result.ok
    assert result.answer.result["regret_matrix"] == [[0.0, 3.0], [7.0, 0.0]]


def test_minimax_regret() -> None:
    expert = DecisionTheoryExpert()
    result = expert.run("minimax regret payoffs 10 5;3 8")
    assert result.ok
    assert result.answer.result["best_action_index"] == 0


def test_evpi() -> None:
    expert = DecisionTheoryExpert()
    result = expert.run("evpi payoffs 10 5;3 8 probabilities 0.6 0.4")
    assert result.ok
    assert math.isclose(result.answer.result["evpi"], 1.2)


def test_probability_percent_input() -> None:
    expert = DecisionTheoryExpert()
    result = expert.run("expected value outcomes 10 20 30 probabilities 20 30 50")
    assert result.ok
    assert math.isclose(result.answer.result["expected_value"], 23.0)


def test_invalid_probability_sum_fails() -> None:
    expert = DecisionTheoryExpert()
    result = expert.run("expected value outcomes 10 20 30 probabilities 0.2 0.2 0.2")
    assert not result.ok
    assert "sum to 1" in (result.error or "")
