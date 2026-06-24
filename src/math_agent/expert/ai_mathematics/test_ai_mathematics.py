"""Focused tests for the AI mathematics expert package."""

from __future__ import annotations

import math

from math_agent.expert.ai_mathematics.expert import AIMathematicsExpert


def test_gradient_descent() -> None:
    expert = AIMathematicsExpert()
    result = expert.run("gradient descent weight 10 gradient 0.5 learning rate 0.1")
    assert result.ok
    assert math.isclose(result.answer.result["new_weight"], 9.95)


def test_mse() -> None:
    expert = AIMathematicsExpert()
    result = expert.run("mse actual 1 2 3 predicted 1 2 4")
    assert result.ok
    assert math.isclose(result.answer.result["mse"], 1 / 3)


def test_mae() -> None:
    expert = AIMathematicsExpert()
    result = expert.run("mae actual 1 2 3 predicted 1 2 4")
    assert result.ok
    assert math.isclose(result.answer.result["mae"], 1 / 3)


def test_sigmoid() -> None:
    expert = AIMathematicsExpert()
    result = expert.run("sigmoid 2")
    assert result.ok
    assert math.isclose(result.answer.result["sigmoid"], 1 / (1 + math.exp(-2)))


def test_softmax() -> None:
    expert = AIMathematicsExpert()
    result = expert.run("softmax 1 2 3")
    assert result.ok
    probs = result.answer.result["softmax"]
    assert math.isclose(sum(probs), 1.0)


def test_entropy() -> None:
    expert = AIMathematicsExpert()
    result = expert.run("entropy probabilities 0.5 0.5")
    assert result.ok
    assert math.isclose(result.answer.result["entropy"], 1.0)


def test_binary_cross_entropy() -> None:
    expert = AIMathematicsExpert()
    result = expert.run("binary cross entropy y 1 p 0.9")
    assert result.ok
    assert math.isclose(result.answer.result["binary_cross_entropy"], -math.log(0.9))


def test_dot_product() -> None:
    expert = AIMathematicsExpert()
    result = expert.run("dot product 1 2 3 and 4 5 6")
    assert result.ok
    assert result.answer.result["dot_product"] == 32


def test_vector_norm() -> None:
    expert = AIMathematicsExpert()
    result = expert.run("vector norm 3 4")
    assert result.ok
    assert math.isclose(result.answer.result["norm"], 5)


def test_cosine_similarity() -> None:
    expert = AIMathematicsExpert()
    result = expert.run("cosine similarity 1 0 and 0 1")
    assert result.ok
    assert math.isclose(result.answer.result["cosine_similarity"], 0)


def test_classification_metrics() -> None:
    expert = AIMathematicsExpert()
    result = expert.run("classification metrics tp 50 fp 10 tn 100 fn 5")
    assert result.ok
    assert math.isclose(result.answer.result["precision"], 50 / 60)
    assert math.isclose(result.answer.result["recall"], 50 / 55)
