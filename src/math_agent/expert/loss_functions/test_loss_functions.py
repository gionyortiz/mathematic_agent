import math

from math_agent.expert.loss_functions.expert import LossFunctionsExpert


def test_definition():
    expert = LossFunctionsExpert()
    result = expert.run("define loss functions")
    assert result.ok
    assert "definition" in result.answer.result


def test_mse():
    expert = LossFunctionsExpert()
    result = expert.run("mse y [1,2,3] yhat [1,2,4]")
    assert result.ok
    assert math.isclose(result.answer.result["mse"], 1.0 / 3.0)


def test_mae():
    expert = LossFunctionsExpert()
    result = expert.run("mae y [1,2,3] yhat [1,2,4]")
    assert result.ok
    assert math.isclose(result.answer.result["mae"], 1.0 / 3.0)


def test_huber():
    expert = LossFunctionsExpert()
    result = expert.run("huber y [1,2,3] yhat [1.5,1.5,3] delta 1")
    assert result.ok
    assert math.isclose(result.answer.result["huber"], (0.125 + 0.125 + 0.0) / 3.0)


def test_binary_cross_entropy():
    expert = LossFunctionsExpert()
    result = expert.run("binary cross entropy y 1 p 0.9")
    assert result.ok
    assert math.isclose(result.answer.result["bce"], -math.log(0.9))


def test_categorical_cross_entropy():
    expert = LossFunctionsExpert()
    result = expert.run("categorical cross entropy y [1,0,0] p [0.8,0.1,0.1]")
    assert result.ok
    assert math.isclose(result.answer.result["cce"], -math.log(0.8))


def test_hinge_and_squared_hinge():
    expert = LossFunctionsExpert()
    hinge = expert.run("hinge y -1 score 0.2")
    squared = expert.run("squared hinge y -1 score 0.2")
    assert hinge.ok and squared.ok
    assert math.isclose(hinge.answer.result["hinge"], 1.2)
    assert math.isclose(squared.answer.result["squared_hinge"], 1.44)


def test_log_cosh():
    expert = LossFunctionsExpert()
    result = expert.run("log cosh y [1,2] yhat [1.1,1.9]")
    assert result.ok
    expected = (math.log(math.cosh(0.1)) + math.log(math.cosh(-0.1))) / 2.0
    assert math.isclose(result.answer.result["log_cosh"], expected)


def test_rmse():
    expert = LossFunctionsExpert()
    result = expert.run("rmse y [1,2,3] yhat [1,2,4]")
    assert result.ok
    assert math.isclose(result.answer.result["rmse"], math.sqrt(1.0 / 3.0))


def test_residuals():
    expert = LossFunctionsExpert()
    result = expert.run("residuals y [1,2,3] yhat [1,2,4]")
    assert result.ok
    assert result.answer.result["residuals"] == [0.0, 0.0, 1.0]


def test_l2_regularized_objective():
    expert = LossFunctionsExpert()
    result = expert.run("l2 regularized objective mse 0.5 lambda 0.1 w [3,4]")
    assert result.ok
    assert math.isclose(result.answer.result["objective"], 0.5 + 0.5 * 0.1 * 25.0)


def test_parser_specificity_categorical_before_binary_cross_entropy():
    expert = LossFunctionsExpert()
    parsed = expert.parse("categorical cross entropy y [1,0,0] p [0.8,0.1,0.1]")
    assert parsed["kind"] == "categorical_cross_entropy"
