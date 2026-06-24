import math

from src.math_agent.expert.hypothesis_testing.expert import HypothesisTestingExpert


def test_define_hypothesis_testing():
    expert = HypothesisTestingExpert()
    result = expert.run("define hypothesis testing")
    assert result.ok
    assert "definition" in result.answer.result


def test_define_p_value():
    expert = HypothesisTestingExpert()
    result = expert.run("define p value")
    assert result.ok
    assert "definition" in result.answer.result


def test_z_statistic():
    expert = HypothesisTestingExpert()
    result = expert.run("z statistic estimate 5 null 3 se 1")
    assert result.ok
    assert result.answer.result["z"] == 2


def test_p_value_z_two_sided():
    expert = HypothesisTestingExpert()
    result = expert.run("p value z statistic 1.96 alternative two_sided")
    assert result.ok
    expected = 2 * (1 - expert._normal_cdf(1.96))
    assert math.isclose(result.answer.result["p_value"], expected)


def test_critical_z():
    expert = HypothesisTestingExpert()
    result = expert.run("critical z alpha 0.05 alternative two_sided")
    assert result.ok
    assert math.isclose(result.answer.result["critical_z"], 1.959963986120195, rel_tol=1e-6)


def test_reject_decision():
    expert = HypothesisTestingExpert()
    result = expert.run("reject p_value 0.03 alpha 0.05")
    assert result.ok
    assert result.answer.result["reject_null"] is True
    assert result.answer.result["decision"] == "reject"


def test_confidence_interval():
    expert = HypothesisTestingExpert()
    result = expert.run("confidence interval estimate 10 se 2 critical 1.96")
    assert result.ok
    assert math.isclose(result.answer.result["lower"], 6.08)
    assert math.isclose(result.answer.result["upper"], 13.92)


def test_one_sample_z_test_mean():
    expert = HypothesisTestingExpert()
    result = expert.run("one sample z test sample_mean 105 null_mean 100 sigma 15 n 36 alternative greater")
    assert result.ok
    assert result.answer.result["se"] == 2.5
    assert result.answer.result["z"] == 2


def test_one_sample_t_statistic():
    expert = HypothesisTestingExpert()
    result = expert.run("one sample t statistic sample_mean 105 null_mean 100 sample_sd 15 n 36")
    assert result.ok
    assert result.answer.result["se"] == 2.5
    assert result.answer.result["t"] == 2
    assert result.answer.result["df"] == 35


def test_two_sample_z_test_mean():
    expert = HypothesisTestingExpert()
    result = expert.run("two sample z test mean1 105 mean2 100 sigma1 15 sigma2 12 n1 36 n2 49 null_diff 0")
    assert result.ok
    expected_se = math.sqrt(15**2 / 36 + 12**2 / 49)
    assert math.isclose(result.answer.result["se"], expected_se)
    assert math.isclose(result.answer.result["z"], 5 / expected_se)


def test_welch_two_sample_t_statistic():
    expert = HypothesisTestingExpert()
    result = expert.run("two sample t statistic mean1 105 mean2 100 sd1 15 sd2 12 n1 36 n2 49 null_diff 0")
    assert result.ok
    expected_se = math.sqrt(15**2 / 36 + 12**2 / 49)
    assert math.isclose(result.answer.result["se"], expected_se)
    assert math.isclose(result.answer.result["t"], 5 / expected_se)
    assert result.answer.result["df"] > 0


def test_one_proportion_z_test():
    expert = HypothesisTestingExpert()
    result = expert.run("one proportion z test successes 55 trials 100 p0 0.5 alternative greater")
    assert result.ok
    assert result.answer.result["p_hat"] == 0.55
    assert math.isclose(result.answer.result["z"], 1.0)


def test_two_proportion_z_test():
    expert = HypothesisTestingExpert()
    result = expert.run("two proportion z test x1 60 n1 100 x2 50 n2 100 alternative two_sided")
    assert result.ok
    assert result.answer.result["p1"] == 0.6
    assert result.answer.result["p2"] == 0.5
    assert result.answer.result["pooled"] == 0.55


def test_pooled_proportion():
    expert = HypothesisTestingExpert()
    result = expert.run("pooled proportion x1 60 n1 100 x2 50 n2 100")
    assert result.ok
    assert result.answer.result["pooled"] == 0.55


def test_cohen_d():
    expert = HypothesisTestingExpert()
    result = expert.run("cohen d mean1 10 mean2 8 sd_pooled 4")
    assert result.ok
    assert result.answer.result["cohen_d"] == 0.5


def test_chi_square_goodness_statistic():
    expert = HypothesisTestingExpert()
    result = expert.run("chi square statistic observed 10 20 30 expected 15 15 30")
    assert result.ok
    expected = (10 - 15) ** 2 / 15 + (20 - 15) ** 2 / 15 + (30 - 30) ** 2 / 30
    assert math.isclose(result.answer.result["chi_square"], expected)
    assert result.answer.result["df"] == 2


def test_chi_square_independence():
    expert = HypothesisTestingExpert()
    result = expert.run("chi square independence table 10 20;30 40")
    assert result.ok
    assert result.answer.result["df"] == 1
    assert result.answer.result["chi_square"] >= 0


def test_chi_square_independence_df():
    expert = HypothesisTestingExpert()
    result = expert.run("degrees freedom table rows 2 cols 3")
    assert result.ok
    assert result.answer.result["df"] == 2


def test_one_way_anova():
    expert = HypothesisTestingExpert()
    result = expert.run("anova one way groups 1 2 3;2 3 4;5 6 7")
    assert result.ok
    assert result.answer.result["df_between"] == 2
    assert result.answer.result["df_within"] == 6
    assert result.answer.result["f"] > 0


def test_bonferroni_alpha():
    expert = HypothesisTestingExpert()
    result = expert.run("bonferroni alpha alpha 0.05 tests 5")
    assert result.ok
    assert result.answer.result["adjusted_alpha"] == 0.01


def test_benjamini_hochberg():
    expert = HypothesisTestingExpert()
    result = expert.run("fdr bh pvalues 0.01 0.04 0.03 0.2 alpha 0.05")
    assert result.ok
    assert result.answer.result["discoveries"] == [0]
    assert result.answer.result["cutoff"] == 0.01


def test_sample_size_mean_z():
    expert = HypothesisTestingExpert()
    result = expert.run("sample size mean effect 5 sigma 10 z_alpha 1.96 z_beta 0.84")
    assert result.ok
    expected = math.ceil(((1.96 + 0.84) * 10 / 5) ** 2)
    assert result.answer.result["n"] == expected


def test_power_z_approx():
    expert = HypothesisTestingExpert()
    result = expert.run("power z effect 5 se 2 z_alpha 1.96 alternative greater")
    assert result.ok
    assert 0 <= result.answer.result["power"] <= 1
