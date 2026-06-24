import math

from math_agent.expert import EconometricsExpert


def test_define_econometrics():
    expert = EconometricsExpert()
    result = expert.run("define econometrics")
    assert result.ok
    assert "definition" in result.answer.result


def test_define_endogeneity():
    expert = EconometricsExpert()
    result = expert.run("define endogeneity")
    assert result.ok
    assert "definition" in result.answer.result


def test_ols_simple():
    expert = EconometricsExpert()
    result = expert.run("ols simple x 1 2 3 y 2 4 6")
    assert result.ok
    assert math.isclose(result.answer.result["slope"], 2)
    assert math.isclose(result.answer.result["intercept"], 0)


def test_ols_predict():
    expert = EconometricsExpert()
    result = expert.run("ols predict slope 2 intercept 1 x 5")
    assert result.ok
    assert result.answer.result["prediction"] == 11


def test_residuals():
    expert = EconometricsExpert()
    result = expert.run("residuals actual 2 4 6 predicted 2 5 5")
    assert result.ok
    assert result.answer.result["residuals"] == [0.0, -1.0, 1.0]


def test_sse():
    expert = EconometricsExpert()
    result = expert.run("sse actual 2 4 6 predicted 2 5 5")
    assert result.ok
    assert result.answer.result["sse"] == 2


def test_r_squared():
    expert = EconometricsExpert()
    result = expert.run("r squared actual 2 4 6 predicted 2 5 5")
    assert result.ok
    assert "r2" in result.answer.result


def test_adjusted_r_squared():
    expert = EconometricsExpert()
    result = expert.run("adjusted r squared r2 0.8 n 100 k 3")
    assert result.ok
    assert result.answer.result["adjusted_r2"] < 0.8


def test_t_statistic():
    expert = EconometricsExpert()
    result = expert.run("t statistic estimate 2 null 0 se 0.5")
    assert result.ok
    assert result.answer.result["t"] == 4


def test_confidence_interval():
    expert = EconometricsExpert()
    result = expert.run("confidence interval estimate 2 se 0.5 critical 1.96")
    assert result.ok
    assert math.isclose(result.answer.result["lower"], 2 - 1.96 * 0.5)
    assert math.isclose(result.answer.result["upper"], 2 + 1.96 * 0.5)


def test_hypothesis_decision_reject():
    expert = EconometricsExpert()
    result = expert.run("hypothesis decision t 2.5 critical 1.96")
    assert result.ok
    assert result.answer.result["reject_null"] is True


def test_hypothesis_decision_fail_to_reject():
    expert = EconometricsExpert()
    result = expert.run("hypothesis decision t 1.5 critical 1.96")
    assert result.ok
    assert result.answer.result["reject_null"] is False


def test_omitted_variable_bias():
    expert = EconometricsExpert()
    result = expert.run("omitted variable bias beta_z 2 corr_xz 0.5")
    assert result.ok
    assert result.answer.result["direction"] == "upward bias"


def test_wald_iv():
    expert = EconometricsExpert()
    result = expert.run("wald iv reduced_form 0.8 first_stage 0.4")
    assert result.ok
    assert result.answer.result["iv_estimate"] == 2


def test_first_stage_f():
    expert = EconometricsExpert()
    result = expert.run("first stage f r2 0.2 n 100 k 2")
    assert result.ok
    assert result.answer.result["f"] > 0


def test_did():
    expert = EconometricsExpert()
    result = expert.run("did before_treat 10 after_treat 15 before_control 8 after_control 9")
    assert result.ok
    assert result.answer.result["did"] == 4
    assert result.answer.result["treat_change"] == 5
    assert result.answer.result["control_change"] == 1


def test_elasticity():
    expert = EconometricsExpert()
    result = expert.run("elasticity percent_y 5 percent_x 2")
    assert result.ok
    assert result.answer.result["elasticity"] == 2.5


def test_point_elasticity():
    expert = EconometricsExpert()
    result = expert.run("point elasticity slope 3 x 10 y 50")
    assert result.ok
    assert result.answer.result["elasticity"] == 0.6


def test_log_growth():
    expert = EconometricsExpert()
    result = expert.run("log growth start 100 end 110")
    assert result.ok
    assert math.isclose(result.answer.result["log_growth"], math.log(110) - math.log(100))


def test_autocorrelation():
    expert = EconometricsExpert()
    result = expert.run("autocorrelation series 1 2 3 4 lag 1")
    assert result.ok
    assert "autocorrelation" in result.answer.result


def test_durbin_watson():
    expert = EconometricsExpert()
    result = expert.run("durbin watson residuals 1 -1 1 -1")
    assert result.ok
    assert result.answer.result["durbin_watson"] > 0


def test_fixed_effect_demean():
    expert = EconometricsExpert()
    result = expert.run("fixed effect demean values 10 12 20 22 groups a a b b")
    assert result.ok
    assert result.answer.result["demeaned"] == [-1.0, 1.0, -1.0, 1.0]


def test_forecast_mae():
    expert = EconometricsExpert()
    result = expert.run("forecast mae actual 10 12 14 forecast 11 11 15")
    assert result.ok
    assert math.isclose(result.answer.result["mae"], 1.0)


def test_forecast_rmse():
    expert = EconometricsExpert()
    result = expert.run("forecast rmse actual 10 12 14 forecast 11 11 15")
    assert result.ok
    assert math.isclose(result.answer.result["rmse"], 1.0)


def test_forecast_mape():
    expert = EconometricsExpert()
    result = expert.run("forecast mape actual 10 12 14 forecast 11 11 15")
    assert result.ok
    assert result.answer.result["mape"] > 0
