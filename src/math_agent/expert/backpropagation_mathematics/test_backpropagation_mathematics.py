"""Focused tests for the backpropagation mathematics expert package."""

from __future__ import annotations

import math

from math_agent.expert.backpropagation_mathematics.expert import BackpropagationMathematicsExpert


def test_chain_rule() -> None:
    expert = BackpropagationMathematicsExpert()
    result = expert.run("chain rule outer 3 inner 4")
    assert result.ok
    assert result.answer.result["gradient"] == 12


def test_sigmoid_derivative() -> None:
    expert = BackpropagationMathematicsExpert()
    result = expert.run("sigmoid derivative x 2")
    assert result.ok
    s = 1 / (1 + math.exp(-2))
    assert math.isclose(result.answer.result["derivative"], s * (1 - s))


def test_tanh_derivative() -> None:
    expert = BackpropagationMathematicsExpert()
    result = expert.run("tanh derivative x 1")
    assert result.ok
    t = math.tanh(1)
    assert math.isclose(result.answer.result["derivative"], 1 - t * t)


def test_relu_derivative() -> None:
    expert = BackpropagationMathematicsExpert()
    result = expert.run("relu derivative x -3")
    assert result.ok
    assert result.answer.result["derivative"] == 0.0


def test_linear_neuron_forward() -> None:
    expert = BackpropagationMathematicsExpert()
    result = expert.run("linear neuron weights 2 3 inputs 4 5 bias 1")
    assert result.ok
    assert result.answer.result["output"] == 24


def test_linear_neuron_gradients() -> None:
    expert = BackpropagationMathematicsExpert()
    result = expert.run("linear neuron gradients weights 2 3 inputs 4 5 bias 1 upstream 0.5")
    assert result.ok
    assert result.answer.result["dw"] == [2.0, 2.5]
    assert result.answer.result["dx"] == [1.0, 1.5]
    assert result.answer.result["db"] == 0.5


def test_mse_gradient() -> None:
    expert = BackpropagationMathematicsExpert()
    result = expert.run("mse gradient prediction 4 target 3")
    assert result.ok
    assert result.answer.result["gradient"] == 2


def test_bce_gradient() -> None:
    expert = BackpropagationMathematicsExpert()
    result = expert.run("binary cross entropy gradient y 1 p 0.9")
    assert result.ok
    expected = (0.9 - 1) / (0.9 * 0.1)
    assert math.isclose(result.answer.result["gradient"], expected)


def test_softmax_cross_entropy_gradient() -> None:
    expert = BackpropagationMathematicsExpert()
    result = expert.run("softmax cross entropy logits 1 2 3 true 0 0 1")
    assert result.ok
    gradient = result.answer.result["gradient"]
    assert len(gradient) == 3
    assert math.isclose(sum(gradient), 0.0, abs_tol=1e-9)


def test_gradient_descent() -> None:
    expert = BackpropagationMathematicsExpert()
    result = expert.run("gradient descent weight 10 gradient 0.5 learning rate 0.1")
    assert result.ok
    assert math.isclose(result.answer.result["new_weight"], 9.95)


def test_one_neuron_update() -> None:
    expert = BackpropagationMathematicsExpert()
    result = expert.run("one neuron update weights 2 3 inputs 4 5 bias 1 target 20 learning rate 0.01")
    assert result.ok
    assert result.answer.result["prediction"] == 24
    assert result.answer.result["loss"] == 16
