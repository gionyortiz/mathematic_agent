import math

from math_agent.expert.logistic_regression.expert import LogisticRegressionExpert


def test_definition():
    expert = LogisticRegressionExpert()
    result = expert.run("define logistic regression")
    assert result.ok
    assert "definition" in result.answer.result


def test_sigmoid():
    expert = LogisticRegressionExpert()
    result = expert.run("sigmoid z 2")
    assert result.ok
    assert math.isclose(result.answer.result["sigmoid"], 1.0 / (1.0 + math.exp(-2.0)))


def test_logit():
    expert = LogisticRegressionExpert()
    result = expert.run("logit p 0.8")
    assert result.ok
    assert math.isclose(result.answer.result["logit"], math.log(4.0))


def test_probability():
    expert = LogisticRegressionExpert()
    result = expert.run("probability w [1,-1] x [2,1] b 0")
    assert result.ok
    assert math.isclose(result.answer.result["z"], 1.0)
    assert math.isclose(result.answer.result["p"], 1.0 / (1.0 + math.exp(-1.0)))


def test_predict():
    expert = LogisticRegressionExpert()
    result = expert.run("predict w [1,-1] x [2,1] b 0 threshold 0.5")
    assert result.ok
    assert result.answer.result["y_hat"] == 1


def test_binary_cross_entropy():
    expert = LogisticRegressionExpert()
    result = expert.run("binary cross entropy y 1 p 0.9")
    assert result.ok
    assert math.isclose(result.answer.result["loss"], -math.log(0.9))


def test_gradient_sample():
    expert = LogisticRegressionExpert()
    result = expert.run("gradient sample w [1,-1] x [2,1] b 0 y 1")
    assert result.ok
    p = 1.0 / (1.0 + math.exp(-1.0))
    dz = p - 1.0
    assert math.isclose(result.answer.result["grad_w"][0], dz * 2.0)
    assert math.isclose(result.answer.result["grad_w"][1], dz * 1.0)
    assert math.isclose(result.answer.result["grad_b"], dz)


def test_update_step():
    expert = LogisticRegressionExpert()
    result = expert.run("update step w [1,-1] b 0 grad_w [-0.5,-0.25] grad_b -0.25 lr 0.1")
    assert result.ok
    assert math.isclose(result.answer.result["w_new"][0], 1.05)
    assert math.isclose(result.answer.result["w_new"][1], -0.975)
    assert math.isclose(result.answer.result["b_new"], 0.025)


def test_odds_from_probability():
    expert = LogisticRegressionExpert()
    result = expert.run("odds from probability p 0.8")
    assert result.ok
    assert math.isclose(result.answer.result["odds"], 4.0)


def test_probability_from_odds():
    expert = LogisticRegressionExpert()
    result = expert.run("probability from odds odds 4")
    assert result.ok
    assert math.isclose(result.answer.result["p"], 0.8)


def test_decision_boundary_x2():
    expert = LogisticRegressionExpert()
    result = expert.run("decision boundary x2 w1 2 w2 -1 b 1 x1 3")
    assert result.ok
    assert math.isclose(result.answer.result["x2"], 7.0)


def test_classification_metrics():
    expert = LogisticRegressionExpert()
    result = expert.run("classification metrics tp 8 fp 2 fn 1 tn 9")
    assert result.ok
    assert math.isclose(result.answer.result["accuracy"], 17.0 / 20.0)
    assert math.isclose(result.answer.result["precision"], 8.0 / 10.0)
    assert math.isclose(result.answer.result["recall"], 8.0 / 9.0)


def test_parser_specificity_probability_from_odds_before_probability():
    expert = LogisticRegressionExpert()
    parsed = expert.parse("probability from odds odds 4")
    assert parsed["kind"] == "probability_from_odds"
