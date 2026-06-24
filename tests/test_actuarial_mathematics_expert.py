"""Tests for the actuarial mathematics expert."""

from __future__ import annotations

import math

from math_agent.expert import ActuarialMathematicsExpert


def test_present_value() -> None:
    expert = ActuarialMathematicsExpert()
    result = expert.run("present value of 1000 after 5 years at 4%")
    assert result.ok
    assert math.isclose(result.answer.result["present_value"], 1000 / (1.04 ** 5), rel_tol=1e-9)
    assert result.verified


def test_annuity_present_value() -> None:
    expert = ActuarialMathematicsExpert()
    result = expert.run("annuity immediate payment 500 for 10 years at 3%")
    assert result.ok
    v = 1 / 1.03
    expected = 500 * (1 - v**10) / 0.03
    assert math.isclose(result.answer.result["present_value"], expected, rel_tol=1e-9)
    assert result.verified


def test_premium() -> None:
    expert = ActuarialMathematicsExpert()
    result = expert.run("life insurance premium benefit 100000 q 0.002 i 0.04")
    assert result.ok
    expected = 100000 * 0.002 * (1 / 1.04)
    assert math.isclose(result.answer.result["premium"], expected, rel_tol=1e-9)
    assert result.verified


def test_survival_probability() -> None:
    expert = ActuarialMathematicsExpert()
    result = expert.run("survival probability q 0.01 for 5 years")
    assert result.ok
    assert math.isclose(result.answer.result["survival_probability"], (0.99) ** 5, rel_tol=1e-9)
    assert result.verified


def test_reserve() -> None:
    expert = ActuarialMathematicsExpert()
    result = expert.run("reserve benefit 100000 premium 1200 after 3 years at 4% q 0.01")
    assert result.ok
    assert "reserve" in result.answer.result
    assert result.verified


def test_examples() -> None:
    expert = ActuarialMathematicsExpert()
    for query in expert.examples():
        assert expert.run(query).ok
