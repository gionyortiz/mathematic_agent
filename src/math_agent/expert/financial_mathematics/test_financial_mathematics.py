"""Tests for FinancialMathematicsExpert."""

from __future__ import annotations

import math

import pytest

from math_agent.expert import FinancialMathematicsExpert


@pytest.fixture()
def expert() -> FinancialMathematicsExpert:
    return FinancialMathematicsExpert()


def test_define_financial_mathematics(expert: FinancialMathematicsExpert) -> None:
    result = expert.run("define financial mathematics")
    assert result.ok
    assert "definition" in result.answer.result


def test_present_value(expert: FinancialMathematicsExpert) -> None:
    result = expert.run("present value amount 1000 rate 0.05 years 3")
    assert result.ok
    assert math.isclose(result.answer.result["present_value"], 1000 / (1.05**3))


def test_future_value(expert: FinancialMathematicsExpert) -> None:
    result = expert.run("future value amount 1000 rate 0.05 years 3")
    assert result.ok
    assert math.isclose(result.answer.result["future_value"], 1000 * (1.05**3))


def test_compound_interest(expert: FinancialMathematicsExpert) -> None:
    result = expert.run("compound interest principal 1000 rate 0.05 years 3 compounded 4")
    assert result.ok
    expected = 1000 * ((1 + 0.05 / 4) ** 12)
    assert math.isclose(result.answer.result["future_value"], expected)


def test_effective_annual_rate(expert: FinancialMathematicsExpert) -> None:
    result = expert.run("effective annual rate nominal 0.06 compounded 12")
    assert result.ok
    expected = (1 + 0.06 / 12) ** 12 - 1
    assert math.isclose(result.answer.result["effective_rate"], expected)


def test_annuity_present_value(expert: FinancialMathematicsExpert) -> None:
    result = expert.run("annuity present value payment 500 rate 0.04 years 10")
    assert result.ok
    expected = 500 * (1 - (1.04) ** -10) / 0.04
    assert math.isclose(result.answer.result["present_value"], expected)


def test_loan_payment(expert: FinancialMathematicsExpert) -> None:
    result = expert.run("loan payment principal 200000 rate 0.05 years 30 compounded 12")
    assert result.ok
    assert result.answer.result["payment"] > 0
    assert result.answer.result["periods"] == 360


def test_remaining_loan_balance(expert: FinancialMathematicsExpert) -> None:
    result = expert.run("remaining loan balance principal 200000 rate 0.05 years 30 payments 60 compounded 12")
    assert result.ok
    assert result.answer.result["balance"] > 0


def test_bond_price(expert: FinancialMathematicsExpert) -> None:
    result = expert.run("bond price face 1000 coupon 0.05 yield 0.04 years 5 freq 2")
    assert result.ok
    assert result.answer.result["price"] > 1000


def test_yield_to_maturity(expert: FinancialMathematicsExpert) -> None:
    result = expert.run("yield to maturity price 950 face 1000 coupon 0.05 years 5 freq 2")
    assert result.ok
    assert result.answer.result["yield_rate"] > 0


def test_duration(expert: FinancialMathematicsExpert) -> None:
    result = expert.run("duration face 1000 coupon 0.05 yield 0.04 years 5 freq 2")
    assert result.ok
    assert result.answer.result["macaulay_duration"] > 0
    assert result.answer.result["modified_duration"] > 0


def test_npv(expert: FinancialMathematicsExpert) -> None:
    result = expert.run("net present value initial -1000 cashflows 300 400 500 rate 0.1")
    assert result.ok
    expected = -1000 + 300 / 1.1 + 400 / (1.1**2) + 500 / (1.1**3)
    assert math.isclose(result.answer.result["npv"], expected)


def test_irr(expert: FinancialMathematicsExpert) -> None:
    result = expert.run("internal rate of return initial -1000 cashflows 300 400 500")
    assert result.ok
    assert 0 < result.answer.result["irr"] < 1


def test_cagr(expert: FinancialMathematicsExpert) -> None:
    result = expert.run("cagr beginning 100 ending 121 years 3")
    assert result.ok
    assert math.isclose(result.answer.result["cagr"], 0.0656022367666107)