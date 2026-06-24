"""Focused tests for the black-scholes mathematics expert package."""

from __future__ import annotations

import math

from math_agent.expert.black_scholes_mathematics.expert import BlackScholesMathematicsExpert


def test_call_price() -> None:
    expert = BlackScholesMathematicsExpert()
    result = expert.run("black scholes call spot 100 strike 100 rate 0.05 volatility 0.2 time 1")
    assert result.ok
    assert result.answer.result["call_price"] > 0


def test_put_price() -> None:
    expert = BlackScholesMathematicsExpert()
    result = expert.run("black scholes put spot 100 strike 100 rate 0.05 volatility 0.2 time 1")
    assert result.ok
    assert result.answer.result["put_price"] > 0


def test_d1_d2() -> None:
    expert = BlackScholesMathematicsExpert()
    result = expert.run("d1 d2 spot 100 strike 100 rate 0.05 volatility 0.2 time 1")
    assert result.ok
    assert math.isclose(result.answer.result["d1"], 0.35)
    assert math.isclose(result.answer.result["d2"], 0.15)


def test_call_delta() -> None:
    expert = BlackScholesMathematicsExpert()
    result = expert.run("call delta spot 100 strike 100 rate 0.05 volatility 0.2 time 1")
    assert result.ok
    assert 0 < result.answer.result["delta"] < 1


def test_put_delta() -> None:
    expert = BlackScholesMathematicsExpert()
    result = expert.run("put delta spot 100 strike 100 rate 0.05 volatility 0.2 time 1")
    assert result.ok
    assert -1 < result.answer.result["delta"] < 0


def test_gamma() -> None:
    expert = BlackScholesMathematicsExpert()
    result = expert.run("gamma spot 100 strike 100 rate 0.05 volatility 0.2 time 1")
    assert result.ok
    assert result.answer.result["gamma"] > 0


def test_vega() -> None:
    expert = BlackScholesMathematicsExpert()
    result = expert.run("vega spot 100 strike 100 rate 0.05 volatility 0.2 time 1")
    assert result.ok
    assert result.answer.result["vega"] > 0


def test_put_call_parity() -> None:
    expert = BlackScholesMathematicsExpert()
    result = expert.run("put call parity call 10 put 5 spot 100 strike 95 rate 0.05 time 1")
    assert result.ok
    assert "difference" in result.answer.result


def test_implied_volatility() -> None:
    expert = BlackScholesMathematicsExpert()
    result = expert.run("implied volatility call market price 10 spot 100 strike 100 rate 0.05 time 1")
    assert result.ok
    assert result.answer.result["implied_volatility"] > 0


def test_intrinsic_call() -> None:
    expert = BlackScholesMathematicsExpert()
    result = expert.run("intrinsic value call spot 120 strike 100")
    assert result.ok
    assert result.answer.result["intrinsic_value"] == 20


def test_intrinsic_put() -> None:
    expert = BlackScholesMathematicsExpert()
    result = expert.run("intrinsic value put spot 80 strike 100")
    assert result.ok
    assert result.answer.result["intrinsic_value"] == 20


def test_time_value_call() -> None:
    expert = BlackScholesMathematicsExpert()
    result = expert.run("time value call premium 12 spot 120 strike 100")
    assert result.ok
    assert result.answer.result["time_value"] == -8


def test_moneyness() -> None:
    expert = BlackScholesMathematicsExpert()
    result = expert.run("moneyness spot 120 strike 100")
    assert result.ok
    assert result.answer.result["moneyness"] == 1.2


def test_break_even_call() -> None:
    expert = BlackScholesMathematicsExpert()
    result = expert.run("break even call premium 5 strike 100")
    assert result.ok
    assert result.answer.result["break_even"] == 105


def test_break_even_put() -> None:
    expert = BlackScholesMathematicsExpert()
    result = expert.run("break even put premium 5 strike 100")
    assert result.ok
    assert result.answer.result["break_even"] == 95


def test_risk_neutral_probability() -> None:
    expert = BlackScholesMathematicsExpert()
    result = expert.run("risk neutral probability spot 100 strike 100 rate 0.05 volatility 0.2 time 1")
    assert result.ok
    assert 0 < result.answer.result["risk_neutral_probability"] < 1


def test_define_black_scholes() -> None:
    expert = BlackScholesMathematicsExpert()
    result = expert.run("define black scholes")
    assert result.ok
    assert "definition" in result.answer.result
