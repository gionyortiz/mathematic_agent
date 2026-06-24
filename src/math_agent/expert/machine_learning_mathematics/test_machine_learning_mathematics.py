"""Tests for Machine Learning Mathematics expert."""

from __future__ import annotations

import math

import pytest

from src.math_agent.expert.machine_learning_mathematics.expert import MachineLearningMathematicsExpert


@pytest.fixture
def expert() -> MachineLearningMathematicsExpert:
    return MachineLearningMathematicsExpert()


def test_definition(expert: MachineLearningMathematicsExpert) -> None:
    result = expert.run("define machine learning mathematics")
    assert result.ok
    assert result.verified
    assert "definition" in result.answer.result


def test_gradient_descent_step(expert: MachineLearningMathematicsExpert) -> None:
    result = expert.run("gradient descent step w 5 grad 0.5 alpha 0.01")
    assert result.ok
    assert result.verified
    assert result.answer.result["w_new"] == pytest.approx(4.995)


def test_sigmoid_derivative(expert: MachineLearningMathematicsExpert) -> None:
    result = expert.run("sigmoid derivative z 0")
    assert result.ok
    assert result.verified
    assert result.answer.result["derivative"] == pytest.approx(0.25)


def test_softmax(expert: MachineLearningMathematicsExpert) -> None:
    result = expert.run("softmax logits [1,2,3]")
    assert result.ok
    assert result.verified
    probs = result.answer.result["probabilities"]
    assert len(probs) == 3
    assert sum(probs) == pytest.approx(1.0)
    assert probs[0] < probs[1] < probs[2]


def test_binary_cross_entropy(expert: MachineLearningMathematicsExpert) -> None:
    result = expert.run("binary cross entropy y 1 p 0.99")
    assert result.ok
    assert result.verified
    assert 0.0 < result.answer.result["loss"] < 0.1


def test_f1_score(expert: MachineLearningMathematicsExpert) -> None:
    result = expert.run("f1 score tp 70 fp 10 fn 15")
    assert result.ok
    assert result.verified
    assert result.answer.result["f1"] == pytest.approx(0.84848, rel=1e-4)


def test_entropy_uniform(expert: MachineLearningMathematicsExpert) -> None:
    result = expert.run("entropy p [0.25,0.25,0.25,0.25]")
    assert result.ok
    assert result.verified
    assert result.answer.result["entropy"] == pytest.approx(math.log(4.0), rel=1e-6)


def test_kl_divergence_same(expert: MachineLearningMathematicsExpert) -> None:
    result = expert.run("kl divergence p [0.5,0.5] q [0.5,0.5]")
    assert result.ok
    assert result.verified
    assert result.answer.result["kl"] == pytest.approx(0.0, abs=1e-10)


def test_gini_index(expert: MachineLearningMathematicsExpert) -> None:
    result = expert.run("gini index p [0.5,0.5]")
    assert result.ok
    assert result.verified
    assert result.answer.result["gini"] == pytest.approx(0.5)


def test_information_gain(expert: MachineLearningMathematicsExpert) -> None:
    result = expert.run("information gain parent 1 h1 0.5 h2 0.5 w1 0.5")
    assert result.ok
    assert result.verified
    assert result.answer.result["ig"] == pytest.approx(0.5)


def test_r_squared(expert: MachineLearningMathematicsExpert) -> None:
    result = expert.run("r squared ss_res 0 ss_tot 100")
    assert result.ok
    assert result.verified
    assert result.answer.result["r2"] == pytest.approx(1.0)


def test_l2_regularization(expert: MachineLearningMathematicsExpert) -> None:
    result = expert.run("l2 regularization lambda 0.1 w [1,2,3]")
    assert result.ok
    assert result.verified
    assert result.answer.result["l2_term"] == pytest.approx(0.7)


def test_momentum_update(expert: MachineLearningMathematicsExpert) -> None:
    result = expert.run("momentum update v 0.5 grad 0.1 beta 0.9 lr 0.01")
    assert result.ok
    assert result.verified
    assert result.answer.result["v_new"] == pytest.approx(0.449)


def test_adam_first_moment(expert: MachineLearningMathematicsExpert) -> None:
    result = expert.run("adam first moment m 0.1 grad 0.5 beta1 0.9")
    assert result.ok
    assert result.verified
    assert result.answer.result["m_new"] == pytest.approx(0.14)
