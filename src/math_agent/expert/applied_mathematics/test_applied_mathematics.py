"""Focused tests for the applied mathematics expert package."""

from __future__ import annotations

import math

from math_agent.expert.applied_mathematics.expert import AppliedMathematicsExpert


def test_linear_model() -> None:
    expert = AppliedMathematicsExpert()
    result = expert.run("linear model slope 3 intercept 5 x 10")
    assert result.ok
    assert result.answer.result["y"] == 35


def test_exponential_growth() -> None:
    expert = AppliedMathematicsExpert()
    result = expert.run("exponential growth initial 100 rate 0.05 time 10")
    assert result.ok
    assert math.isclose(result.answer.result["value"], 100 * math.exp(0.5))


def test_compound_interest() -> None:
    expert = AppliedMathematicsExpert()
    result = expert.run("compound interest principal 1000 rate 5% years 10")
    assert result.ok
    assert math.isclose(result.answer.result["amount"], 1000 * 1.05**10)


def test_safety_factor() -> None:
    expert = AppliedMathematicsExpert()
    result = expert.run("safety factor strength 500 load 125")
    assert result.ok
    assert result.answer.result["safety_factor"] == 4


def test_force() -> None:
    expert = AppliedMathematicsExpert()
    result = expert.run("force mass 10 acceleration 9.8")
    assert result.ok
    assert math.isclose(result.answer.result["force"], 98)


def test_work() -> None:
    expert = AppliedMathematicsExpert()
    result = expert.run("work force 100 distance 20")
    assert result.ok
    assert result.answer.result["work"] == 2000


def test_power() -> None:
    expert = AppliedMathematicsExpert()
    result = expert.run("power work 2000 time 10")
    assert result.ok
    assert result.answer.result["power"] == 200


def test_kinetic_energy() -> None:
    expert = AppliedMathematicsExpert()
    result = expert.run("kinetic energy mass 5 velocity 12")
    assert result.ok
    assert result.answer.result["kinetic_energy"] == 360


def test_density() -> None:
    expert = AppliedMathematicsExpert()
    result = expert.run("density mass 100 volume 25")
    assert result.ok
    assert result.answer.result["density"] == 4


def test_heat_transfer() -> None:
    expert = AppliedMathematicsExpert()
    result = expert.run("heat transfer q k 200 area 2 deltaT 50 thickness 0.1")
    assert result.ok
    assert result.answer.result["heat_transfer_rate"] == 200000


def test_percent_error() -> None:
    expert = AppliedMathematicsExpert()
    result = expert.run("percent error measured 98 actual 100")
    assert result.ok
    assert result.answer.result["percent_error"] == 2
