"""Tests for Mathematical Economics expert."""

from __future__ import annotations

import pytest

from src.math_agent.expert.mathematical_economics.expert import MathematicalEconomicsExpert


@pytest.fixture
def expert() -> MathematicalEconomicsExpert:
    return MathematicalEconomicsExpert()


def test_definition(expert: MathematicalEconomicsExpert) -> None:
    result = expert.run("define mathematical economics")
    assert result.ok
    assert result.verified
    assert "definition" in result.answer.result


def test_cobb_douglas_output(expert: MathematicalEconomicsExpert) -> None:
    result = expert.run("cobb douglas output a 2 k 9 l 4 alpha 0.5")
    assert result.ok
    assert result.verified
    assert result.answer.result["output"] == pytest.approx(12.0)


def test_price_elasticity_midpoint(expert: MathematicalEconomicsExpert) -> None:
    result = expert.run("price elasticity midpoint q1 100 q2 80 p1 10 p2 12")
    assert result.ok
    assert result.verified
    assert result.answer.result["elasticity"] == pytest.approx(-1.2222222222)


def test_consumer_surplus_linear(expert: MathematicalEconomicsExpert) -> None:
    result = expert.run("consumer surplus linear a 20 b 2 p 8")
    assert result.ok
    assert result.verified
    assert result.answer.result["consumer_surplus"] == pytest.approx(36.0)


def test_cournot_duopoly_quantity(expert: MathematicalEconomicsExpert) -> None:
    result = expert.run("cournot duopoly quantity a 100 b 2 c 40")
    assert result.ok
    assert result.verified
    assert result.answer.result["q_firm"] == pytest.approx(10.0)
    assert result.answer.result["q_total"] == pytest.approx(20.0)


def test_fisher_real_rate(expert: MathematicalEconomicsExpert) -> None:
    result = expert.run("fisher real rate nominal 0.08 inflation 0.03")
    assert result.ok
    assert result.verified
    assert result.answer.result["real_rate"] == pytest.approx((1.08 / 1.03) - 1.0)


def test_present_value_annuity(expert: MathematicalEconomicsExpert) -> None:
    result = expert.run("present value annuity payment 100 r 0.05 n 3")
    assert result.ok
    assert result.verified
    expected = 100.0 * (1.0 - (1.0 + 0.05) ** (-3)) / 0.05
    assert result.answer.result["pv"] == pytest.approx(expected)


def test_crra_utility(expert: MathematicalEconomicsExpert) -> None:
    result = expert.run("crra utility c 2 gamma 2")
    assert result.ok
    assert result.verified
    assert result.answer.result["utility"] == pytest.approx(-0.5)


def test_solow_steady_state(expert: MathematicalEconomicsExpert) -> None:
    result = expert.run("solow steady state s 0.2 delta 0.05 alpha 0.3")
    assert result.ok
    assert result.verified
    expected = (0.2 / 0.05) ** (1.0 / (1.0 - 0.3))
    assert result.answer.result["k_star"] == pytest.approx(expected)


def test_gdp_deflator_inflation(expert: MathematicalEconomicsExpert) -> None:
    result = expert.run("gdp deflator inflation d0 110 d1 121")
    assert result.ok
    assert result.verified
    assert result.answer.result["inflation_rate"] == pytest.approx(0.1)


def test_invalid_crra_gamma_one(expert: MathematicalEconomicsExpert) -> None:
    result = expert.run("crra utility c 2 gamma 1")
    assert not result.ok
    assert result.error is not None


def test_invalid_elasticity_no_price_change(expert: MathematicalEconomicsExpert) -> None:
    result = expert.run("price elasticity midpoint q1 100 q2 80 p1 10 p2 10")
    assert not result.ok
    assert result.error is not None
