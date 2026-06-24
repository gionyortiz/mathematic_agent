import math

from src.math_agent.expert.insurance_mathematics.expert import InsuranceMathematicsExpert


def test_define_insurance_mathematics():
    expert = InsuranceMathematicsExpert()
    result = expert.run("define insurance mathematics")
    assert result.ok
    assert "definition" in result.answer.result


def test_define_pure_premium():
    expert = InsuranceMathematicsExpert()
    result = expert.run("define pure premium")
    assert result.ok
    assert "definition" in result.answer.result


def test_expected_loss():
    expert = InsuranceMathematicsExpert()
    result = expert.run("expected loss losses 0 100 500 probs 0.2 0.5 0.3")
    assert result.ok
    assert result.answer.result["expected_loss"] == 200


def test_loss_variance():
    expert = InsuranceMathematicsExpert()
    result = expert.run("loss variance losses 0 100 500 probs 0.2 0.5 0.3")
    assert result.ok
    expected = 0.2 * (0 - 200) ** 2 + 0.5 * (100 - 200) ** 2 + 0.3 * (500 - 200) ** 2
    assert result.answer.result["mean"] == 200
    assert result.answer.result["variance"] == expected


def test_pure_premium():
    expert = InsuranceMathematicsExpert()
    result = expert.run("pure premium losses 0 100 500 probs 0.2 0.5 0.3 exposure 2")
    assert result.ok
    assert result.answer.result["expected_loss"] == 200
    assert result.answer.result["pure_premium"] == 100


def test_gross_premium():
    expert = InsuranceMathematicsExpert()
    result = expert.run("gross premium expected_loss 100 expense_ratio 0.2 profit_ratio 0.05")
    assert result.ok
    assert math.isclose(result.answer.result["gross_premium"], 100 / 0.75)


def test_premium_principles():
    expert = InsuranceMathematicsExpert()
    assert expert.run("premium loading expected_loss 100 loading 0.25").answer.result["premium"] == 125
    assert expert.run("variance premium mean 100 variance 400 loading 0.1").answer.result["premium"] == 140
    assert expert.run("stddev premium mean 100 sd 20 loading 0.5").answer.result["premium"] == 110


def test_ratios():
    expert = InsuranceMathematicsExpert()

    loss_ratio = expert.run("loss ratio losses 80 premium 100")
    expense_ratio = expert.run("expense ratio expenses 25 premium 100")
    combined = expert.run("combined ratio losses 80 expenses 25 premium 100")

    assert loss_ratio.ok
    assert expense_ratio.ok
    assert combined.ok
    assert loss_ratio.answer.result["loss_ratio"] == 0.8
    assert expense_ratio.answer.result["expense_ratio"] == 0.25
    assert combined.answer.result["combined_ratio"] == 1.05
    assert math.isclose(combined.answer.result["underwriting_margin"], -0.05)


def test_frequency_severity_burning_cost():
    expert = InsuranceMathematicsExpert()

    frequency = expert.run("claim frequency claims 50 exposures 1000")
    severity = expert.run("claim severity losses 100000 claims 50")
    burning = expert.run("burning cost losses 100000 exposures 1000")

    assert frequency.ok
    assert severity.ok
    assert burning.ok
    assert frequency.answer.result["frequency"] == 0.05
    assert severity.answer.result["severity"] == 2000
    assert burning.answer.result["burning_cost"] == 100


def test_aggregate_mean():
    expert = InsuranceMathematicsExpert()
    result = expert.run("aggregate mean frequency 0.1 severity 1000")
    assert result.ok
    assert result.answer.result["aggregate_mean"] == 100


def test_poisson_aggregate_moments():
    expert = InsuranceMathematicsExpert()
    result = expert.run("poisson aggregate lambda 10 severity_mean 100 severity_second_moment 15000")
    assert result.ok
    assert result.answer.result["mean"] == 1000
    assert result.answer.result["variance"] == 150000


def test_deductible_limit_indemnity():
    expert = InsuranceMathematicsExpert()

    deductible = expert.run("deductible payment loss 1000 deductible 250")
    limit = expert.run("limit payment loss 1000 limit 700")
    indemnity = expert.run("indemnity payment loss 1000 deductible 100 limit 700 coinsurance 0.8")

    assert deductible.ok
    assert limit.ok
    assert indemnity.ok
    assert deductible.answer.result["payment"] == 750
    assert limit.answer.result["payment"] == 700
    assert indemnity.answer.result["covered_loss"] == 700
    assert indemnity.answer.result["payment"] == 560


def test_expected_deductible_payment():
    expert = InsuranceMathematicsExpert()
    result = expert.run("expected deductible payment losses 0 100 500 probs 0.2 0.5 0.3 deductible 100")
    assert result.ok
    assert result.answer.result["payments"] == [0.0, 0.0, 400.0]
    assert result.answer.result["expected_payment"] == 120


def test_expected_limited_payment():
    expert = InsuranceMathematicsExpert()
    result = expert.run("expected limited payment losses 0 100 500 probs 0.2 0.5 0.3 limit 250")
    assert result.ok
    assert result.answer.result["payments"] == [0.0, 100.0, 250.0]
    assert result.answer.result["expected_payment"] == 125


def test_stop_loss_payment():
    expert = InsuranceMathematicsExpert()
    result = expert.run("stop loss payment aggregate_loss 1000 retention 800")
    assert result.ok
    assert result.answer.result["payment"] == 200


def test_expected_stop_loss():
    expert = InsuranceMathematicsExpert()
    result = expert.run("expected stop loss losses 500 1000 1500 probs 0.2 0.5 0.3 retention 1000")
    assert result.ok
    assert result.answer.result["payments"] == [0.0, 0.0, 500.0]
    assert result.answer.result["expected_payment"] == 150


def test_increased_limit_factor():
    expert = InsuranceMathematicsExpert()
    result = expert.run("increased limit factor losses 0 100 500 probs 0.2 0.5 0.3 old_limit 100 new_limit 250")
    assert result.ok
    assert result.answer.result["old_lev"] == 80
    assert result.answer.result["new_lev"] == 125
    assert math.isclose(result.answer.result["factor"], 125 / 80)


def test_credibility():
    expert = InsuranceMathematicsExpert()

    factor = expert.run("credibility factor exposure 100 k 400")
    premium = expert.run("credibility premium z 0.2 experience 120 manual 100")

    assert factor.ok
    assert premium.ok
    assert factor.answer.result["z"] == 0.2
    assert premium.answer.result["premium"] == 104


def test_present_and_future_value():
    expert = InsuranceMathematicsExpert()

    pv = expert.run("present value amount 1000 interest 0.05 time 2")
    fv = expert.run("future value amount 1000 interest 0.05 time 2")

    assert pv.ok
    assert fv.ok
    assert math.isclose(pv.answer.result["present_value"], 1000 / 1.05**2)
    assert math.isclose(fv.answer.result["future_value"], 1000 * 1.05**2)


def test_annuities():
    expert = InsuranceMathematicsExpert()

    immediate = expert.run("annuity immediate payment 100 interest 0.05 periods 10")
    due = expert.run("annuity due payment 100 interest 0.05 periods 10")

    expected_immediate = 100 * (1 - (1 / 1.05) ** 10) / 0.05

    assert immediate.ok
    assert due.ok
    assert math.isclose(immediate.answer.result["present_value"], expected_immediate)
    assert math.isclose(due.answer.result["present_value"], 1.05 * expected_immediate)


def test_survival_probability():
    expert = InsuranceMathematicsExpert()
    result = expert.run("survival probability q 0.01")
    assert result.ok
    assert result.answer.result["p"] == 0.99


def test_one_year_term_premium():
    expert = InsuranceMathematicsExpert()
    result = expert.run("one year term premium benefit 100000 q 0.01 interest 0.05")
    assert result.ok
    assert math.isclose(result.answer.result["premium"], 100000 * (1 / 1.05) * 0.01)


def test_n_year_term_premium():
    expert = InsuranceMathematicsExpert()
    result = expert.run("n year term premium benefit 100000 qs 0.01 0.02 0.03 interest 0.05")
    assert result.ok
    v = 1 / 1.05
    expected = 100000 * v * 0.01 + 100000 * v**2 * 0.99 * 0.02 + 100000 * v**3 * 0.99 * 0.98 * 0.03
    assert math.isclose(result.answer.result["premium"], expected)


def test_empirical_var_tvar():
    expert = InsuranceMathematicsExpert()

    var = expert.run("empirical var losses 10 20 30 alpha 0.8")
    tvar = expert.run("empirical tvar losses 10 20 30 alpha 0.8")

    assert var.ok
    assert tvar.ok
    assert var.answer.result["var"] == 30
    assert tvar.answer.result["var"] == 30
    assert tvar.answer.result["tvar"] == 30


def test_coefficient_of_variation():
    expert = InsuranceMathematicsExpert()
    result = expert.run("coefficient variation mean 100 sd 20")
    assert result.ok
    assert result.answer.result["coefficient_of_variation"] == 0.2
