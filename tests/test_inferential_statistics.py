import math

from src.math_agent.expert.inferential_statistics.expert import InferentialStatisticsExpert


def test_define_inferential_statistics():
    expert = InferentialStatisticsExpert()
    result = expert.run("define inferential statistics")
    assert result.ok
    assert "definition" in result.answer.result


def test_define_confidence_interval():
    expert = InferentialStatisticsExpert()
    result = expert.run("define confidence interval")
    assert result.ok
    assert "definition" in result.answer.result


def test_sample_mean_variance_sd():
    expert = InferentialStatisticsExpert()

    mean = expert.run("sample mean values 1 2 3 4")
    variance = expert.run("sample variance values 1 2 3 4")
    sd = expert.run("sample standard deviation values 1 2 3 4")

    assert mean.ok
    assert variance.ok
    assert sd.ok
    assert mean.answer.result["mean"] == 2.5
    assert math.isclose(variance.answer.result["variance"], 1.6666666666666667)
    assert math.isclose(sd.answer.result["sd"], math.sqrt(1.6666666666666667))


def test_standard_error_mean():
    expert = InferentialStatisticsExpert()
    result = expert.run("standard error mean sd 10 n 25")
    assert result.ok
    assert result.answer.result["se"] == 2


def test_standard_error_proportion():
    expert = InferentialStatisticsExpert()
    result = expert.run("standard error proportion p 0.5 n 100")
    assert result.ok
    assert result.answer.result["se"] == 0.05


def test_clt_sampling_distribution():
    expert = InferentialStatisticsExpert()
    result = expert.run("clt sampling distribution mu 50 sigma 10 n 25")
    assert result.ok
    assert result.answer.result["mean"] == 50
    assert result.answer.result["se"] == 2


def test_z_statistic():
    expert = InferentialStatisticsExpert()
    result = expert.run("z statistic estimate 105 null 100 se 2.5")
    assert result.ok
    assert result.answer.result["z"] == 2


def test_p_value_z():
    expert = InferentialStatisticsExpert()
    result = expert.run("p value z z 1.96 alternative two_sided")
    assert result.ok
    expected = 2 * (1 - expert._normal_cdf(1.96))
    assert math.isclose(result.answer.result["p_value"], expected)


def test_confidence_interval_generic():
    expert = InferentialStatisticsExpert()
    result = expert.run("confidence interval estimate 10 se 2 critical 1.96")
    assert result.ok
    assert math.isclose(result.answer.result["lower"], 6.08)
    assert math.isclose(result.answer.result["upper"], 13.92)


def test_confidence_interval_mean():
    expert = InferentialStatisticsExpert()
    result = expert.run("confidence interval mean sample_mean 50 sigma 10 n 25 critical 1.96")
    assert result.ok
    assert math.isclose(result.answer.result["lower"], 46.08)
    assert math.isclose(result.answer.result["upper"], 53.92)


def test_confidence_interval_proportion():
    expert = InferentialStatisticsExpert()
    result = expert.run("confidence interval proportion successes 55 trials 100 critical 1.96")
    assert result.ok
    p_hat = 0.55
    se = math.sqrt(p_hat * (1 - p_hat) / 100)
    assert math.isclose(result.answer.result["p_hat"], p_hat)
    assert math.isclose(result.answer.result["lower"], p_hat - 1.96 * se)


def test_margin_error_mean():
    expert = InferentialStatisticsExpert()
    result = expert.run("margin error mean sigma 10 n 25 critical 1.96")
    assert result.ok
    assert result.answer.result["margin"] == 3.92


def test_margin_error_proportion():
    expert = InferentialStatisticsExpert()
    result = expert.run("margin error proportion p 0.5 n 100 critical 1.96")
    assert result.ok
    assert result.answer.result["margin"] == 0.098


def test_sample_size_mean():
    expert = InferentialStatisticsExpert()
    result = expert.run("sample size mean margin 2 sigma 10 critical 1.96")
    assert result.ok
    assert result.answer.result["n"] == math.ceil((1.96 * 10 / 2) ** 2)


def test_sample_size_proportion():
    expert = InferentialStatisticsExpert()
    result = expert.run("sample size proportion p 0.5 margin 0.03 critical 1.96")
    assert result.ok
    assert result.answer.result["n"] == math.ceil((1.96**2) * 0.25 / (0.03**2))


def test_one_sample_z_test_mean():
    expert = InferentialStatisticsExpert()
    result = expert.run("one sample z test sample_mean 105 null_mean 100 sigma 15 n 36 alternative greater")
    assert result.ok
    assert result.answer.result["se"] == 2.5
    assert result.answer.result["z"] == 2


def test_one_sample_t_statistic():
    expert = InferentialStatisticsExpert()
    result = expert.run("one sample t statistic sample_mean 105 null_mean 100 sample_sd 15 n 36")
    assert result.ok
    assert result.answer.result["se"] == 2.5
    assert result.answer.result["t"] == 2
    assert result.answer.result["df"] == 35


def test_two_mean_standard_error():
    expert = InferentialStatisticsExpert()
    result = expert.run("two mean standard error sd1 10 n1 25 sd2 8 n2 16")
    assert result.ok
    expected = math.sqrt(100 / 25 + 64 / 16)
    assert math.isclose(result.answer.result["se"], expected)


def test_two_mean_confidence_interval():
    expert = InferentialStatisticsExpert()
    result = expert.run("two mean confidence interval mean1 10 mean2 8 sd1 4 n1 16 sd2 6 n2 36 critical 1.96")
    assert result.ok
    expected_se = math.sqrt(16 / 16 + 36 / 36)
    assert result.answer.result["difference"] == 2
    assert math.isclose(result.answer.result["se"], expected_se)


def test_one_proportion_z_test():
    expert = InferentialStatisticsExpert()
    result = expert.run("one proportion z test successes 55 trials 100 p0 0.5 alternative greater")
    assert result.ok
    assert result.answer.result["p_hat"] == 0.55
    assert math.isclose(result.answer.result["z"], 1.0)


def test_pooled_proportion():
    expert = InferentialStatisticsExpert()
    result = expert.run("pooled proportion x1 60 n1 100 x2 50 n2 100")
    assert result.ok
    assert result.answer.result["pooled"] == 0.55


def test_two_proportion_z_test():
    expert = InferentialStatisticsExpert()
    result = expert.run("two proportion z test x1 60 n1 100 x2 50 n2 100 alternative two_sided")
    assert result.ok
    assert result.answer.result["p1"] == 0.6
    assert result.answer.result["p2"] == 0.5
    assert result.answer.result["pooled"] == 0.55


def test_covariance_and_correlation():
    expert = InferentialStatisticsExpert()

    cov = expert.run("covariance x 1 2 3 y 2 4 6")
    corr = expert.run("correlation x 1 2 3 y 2 4 6")

    assert cov.ok
    assert corr.ok
    assert cov.answer.result["covariance"] == 2
    assert math.isclose(corr.answer.result["correlation"], 1.0)


def test_correlation_t_statistic():
    expert = InferentialStatisticsExpert()
    result = expert.run("correlation t r 0.5 n 30")
    assert result.ok
    expected = 0.5 * math.sqrt(28 / 0.75)
    assert math.isclose(result.answer.result["t"], expected)
    assert result.answer.result["df"] == 28


def test_linear_regression():
    expert = InferentialStatisticsExpert()
    result = expert.run("linear regression x 1 2 3 y 2 4 5")
    assert result.ok
    assert math.isclose(result.answer.result["slope"], 1.5)
    assert math.isclose(result.answer.result["intercept"], 2 / 3)


def test_predict_regression():
    expert = InferentialStatisticsExpert()
    result = expert.run("predict regression x 1 2 3 y 2 4 5 x0 4")
    assert result.ok
    assert math.isclose(result.answer.result["prediction"], (2 / 3) + 1.5 * 4)


def test_chi_square_goodness():
    expert = InferentialStatisticsExpert()
    result = expert.run("chi square goodness observed 10 20 30 expected 15 15 30")
    assert result.ok
    expected = (10 - 15) ** 2 / 15 + (20 - 15) ** 2 / 15 + (30 - 30) ** 2 / 30
    assert math.isclose(result.answer.result["chi_square"], expected)
    assert result.answer.result["df"] == 2


def test_chi_square_independence():
    expert = InferentialStatisticsExpert()
    result = expert.run("chi square independence table 10 20;30 40")
    assert result.ok
    assert result.answer.result["df"] == 1
    assert result.answer.result["chi_square"] >= 0


def test_anova_one_way():
    expert = InferentialStatisticsExpert()
    result = expert.run("anova one way groups 1 2 3;2 3 4;5 6 7")
    assert result.ok
    assert result.answer.result["df_between"] == 2
    assert result.answer.result["df_within"] == 6
    assert result.answer.result["f"] > 0


def test_bootstrap_se():
    expert = InferentialStatisticsExpert()
    result = expert.run("bootstrap se estimates 1 2 3 4")
    assert result.ok
    assert math.isclose(result.answer.result["se"], math.sqrt(1.6666666666666667))


def test_finite_population_correction():
    expert = InferentialStatisticsExpert()
    result = expert.run("finite population correction population 1000 sample 100")
    assert result.ok
    expected = math.sqrt((1000 - 100) / (1000 - 1))
    assert math.isclose(result.answer.result["fpc"], expected)


def test_cohen_d():
    expert = InferentialStatisticsExpert()
    result = expert.run("cohen d mean1 10 mean2 8 sd_pooled 4")
    assert result.ok
    assert result.answer.result["cohen_d"] == 0.5


def test_odds_ratio():
    expert = InferentialStatisticsExpert()
    result = expert.run("odds ratio a 10 b 20 c 30 d 40")
    assert result.ok
    assert math.isclose(result.answer.result["odds_ratio"], (10 * 40) / (20 * 30))


def test_relative_risk():
    expert = InferentialStatisticsExpert()
    result = expert.run("relative risk exposed_events 10 exposed_total 100 control_events 5 control_total 100")
    assert result.ok
    assert result.answer.result["relative_risk"] == 2
