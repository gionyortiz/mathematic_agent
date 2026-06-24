"""Tests for the deep learning mathematics expert."""

from __future__ import annotations

import math

from math_agent.expert import DeepLearningMathematicsExpert


def test_define_deep_learning_mathematics() -> None:
    expert = DeepLearningMathematicsExpert()
    result = expert.run("define deep learning mathematics")
    assert result.ok
    assert "definition" in result.answer.result


def test_dense_params() -> None:
    expert = DeepLearningMathematicsExpert()
    result = expert.run("dense params input 784 output 128 bias true")
    assert result.ok
    assert result.answer.result["total_params"] == 100480


def test_matmul_shape() -> None:
    expert = DeepLearningMathematicsExpert()
    result = expert.run("matmul shape a 32 784 b 784 128")
    assert result.ok
    assert result.answer.result["shape"] == [32, 128]


def test_sigmoid() -> None:
    expert = DeepLearningMathematicsExpert()
    result = expert.run("sigmoid x 0")
    assert result.ok
    assert math.isclose(result.answer.result["value"], 0.5)


def test_tanh() -> None:
    expert = DeepLearningMathematicsExpert()
    result = expert.run("tanh x 1")
    assert result.ok
    assert math.isclose(result.answer.result["value"], math.tanh(1))


def test_relu() -> None:
    expert = DeepLearningMathematicsExpert()
    result = expert.run("relu x -3")
    assert result.ok
    assert result.answer.result["value"] == 0


def test_leaky_relu() -> None:
    expert = DeepLearningMathematicsExpert()
    result = expert.run("leaky relu x -3 alpha 0.01")
    assert result.ok
    assert math.isclose(result.answer.result["value"], -0.03)


def test_softmax() -> None:
    expert = DeepLearningMathematicsExpert()
    result = expert.run("softmax logits 1 2 3")
    assert result.ok
    assert math.isclose(sum(result.answer.result["softmax"]), 1.0)


def test_cross_entropy() -> None:
    expert = DeepLearningMathematicsExpert()
    result = expert.run("cross entropy probs 0.1 0.7 0.2 target 1")
    assert result.ok
    assert math.isclose(result.answer.result["loss"], -math.log(0.7))


def test_binary_cross_entropy() -> None:
    expert = DeepLearningMathematicsExpert()
    result = expert.run("binary cross entropy pred 0.9 target 1")
    assert result.ok
    assert math.isclose(result.answer.result["loss"], -math.log(0.9))


def test_mse() -> None:
    expert = DeepLearningMathematicsExpert()
    result = expert.run("mse predictions 2 4 6 targets 2 5 5")
    assert result.ok
    assert math.isclose(result.answer.result["loss"], 2 / 3)


def test_gradient_descent() -> None:
    expert = DeepLearningMathematicsExpert()
    result = expert.run("gradient descent weight 10 gradient 2 lr 0.1")
    assert result.ok
    assert math.isclose(result.answer.result["updated_weight"], 9.8)


def test_adam_step() -> None:
    expert = DeepLearningMathematicsExpert()
    result = expert.run("adam step weight 1 gradient 0.1 m 0 v 0 lr 0.001 beta1 0.9 beta2 0.999 t 1")
    assert result.ok
    assert "updated_weight" in result.answer.result


def test_conv_output_size() -> None:
    expert = DeepLearningMathematicsExpert()
    result = expert.run("conv output size input 32 kernel 3 padding 1 stride 1")
    assert result.ok
    assert result.answer.result["output_size"] == 32


def test_conv2d_params() -> None:
    expert = DeepLearningMathematicsExpert()
    result = expert.run("conv2d params in_channels 3 out_channels 64 kernel 3 bias true")
    assert result.ok
    assert result.answer.result["total_params"] == 1792


def test_pool_output_size() -> None:
    expert = DeepLearningMathematicsExpert()
    result = expert.run("pool output size input 32 kernel 2 padding 0 stride 2")
    assert result.ok
    assert result.answer.result["output_size"] == 16


def test_attention_scale() -> None:
    expert = DeepLearningMathematicsExpert()
    result = expert.run("attention scale dot 24 dk 64")
    assert result.ok
    assert math.isclose(result.answer.result["scaled_score"], 3.0)


def test_dropout() -> None:
    expert = DeepLearningMathematicsExpert()
    result = expert.run("dropout train activation 10 keep_prob 0.8")
    assert result.ok
    assert math.isclose(result.answer.result["scaled_active"], 12.5)


def test_learning_rate_decay() -> None:
    expert = DeepLearningMathematicsExpert()
    result = expert.run("learning rate decay initial 0.1 decay 0.95 step 10")
    assert result.ok
    assert math.isclose(result.answer.result["learning_rate"], 0.1 * (0.95 ** 10))


def test_batch_norm() -> None:
    expert = DeepLearningMathematicsExpert()
    result = expert.run("batch norm value 10 mean 8 variance 4 gamma 1 beta 0 epsilon 0.00001")
    assert result.ok
    assert "output" in result.answer.result


def test_layer_norm() -> None:
    expert = DeepLearningMathematicsExpert()
    result = expert.run("layer norm values 1 2 3 gamma 1 beta 0 epsilon 0.00001")
    assert result.ok
    assert len(result.answer.result["outputs"]) == 3
