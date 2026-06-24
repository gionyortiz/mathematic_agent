"""Focused tests for the cognitive_mathematics expert package."""

from __future__ import annotations

import math

from math_agent.expert.cognitive_mathematics.expert import CognitiveMathematicsExpert


def test_define_cognitive_mathematics() -> None:
    expert = CognitiveMathematicsExpert()
    result = expert.run("define cognitive mathematics")
    assert result.ok
    assert "definition" in result.answer.result


def test_cognitive_load_score() -> None:
    expert = CognitiveMathematicsExpert()
    result = expert.run("cognitive load intrinsic 5 extraneous 2 germane 1")
    assert result.ok
    assert math.isclose(result.answer.result["load_score"], 6.0)


def test_working_memory_capacity() -> None:
    expert = CognitiveMathematicsExpert()
    result = expert.run("working memory capacity chunks 4 chunk size 3")
    assert result.ok
    assert math.isclose(result.answer.result["capacity"], 12.0)


def test_attention_weighting() -> None:
    expert = CognitiveMathematicsExpert()
    result = expert.run("attention weighting scores 1 2 3 temperature 1")
    assert result.ok
    weights = result.answer.result["weights"]
    assert len(weights) == 3
    assert math.isclose(sum(weights), 1.0)


def test_softmax_decision_probabilities() -> None:
    expert = CognitiveMathematicsExpert()
    result = expert.run("softmax decision probabilities utilities 2 1 0 temperature 1")
    assert result.ok
    probs = result.answer.result["probabilities"]
    assert len(probs) == 3
    assert math.isclose(sum(probs), 1.0)
    assert probs[0] > probs[1] > probs[2]


def test_utility_choice() -> None:
    expert = CognitiveMathematicsExpert()
    result = expert.run("utility choice utilities 0.2 1.4 1.1")
    assert result.ok
    assert result.answer.result["best_index"] == 1


def test_expected_utility() -> None:
    expert = CognitiveMathematicsExpert()
    result = expert.run("expected utility probabilities 0.7 0.3 outcomes 10 -2")
    assert result.ok
    assert math.isclose(result.answer.result["expected_utility"], 6.4)


def test_bayesian_belief_update() -> None:
    expert = CognitiveMathematicsExpert()
    result = expert.run("belief update prior 0.3 likelihood 0.8 evidence 0.5")
    assert result.ok
    assert math.isclose(result.answer.result["posterior"], 0.48)


def test_cosine_similarity() -> None:
    expert = CognitiveMathematicsExpert()
    result = expert.run("cosine similarity a 1 0 1 b 1 1 0")
    assert result.ok
    expected = 1 / 2
    assert math.isclose(result.answer.result["similarity"], expected)


def test_forgetting_retention() -> None:
    expert = CognitiveMathematicsExpert()
    result = expert.run("forgetting retention r0 1 time 3 tau 5")
    assert result.ok
    expected = math.exp(-3 / 5)
    assert math.isclose(result.answer.result["retention"], expected)
