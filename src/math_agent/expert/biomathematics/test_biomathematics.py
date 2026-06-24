"""Focused tests for the biomathematics expert package."""

from __future__ import annotations

import math

from math_agent.expert.biomathematics.expert import BiomathematicsExpert


def test_exponential_growth() -> None:
    expert = BiomathematicsExpert()
    result = expert.run("exponential growth initial 100 rate 0.05 time 10")
    assert result.ok
    assert math.isclose(result.answer.result["population"], 100 * math.exp(0.5))


def test_logistic_growth() -> None:
    expert = BiomathematicsExpert()
    result = expert.run("logistic growth initial 100 rate 0.1 carrying capacity 1000 time 20")
    assert result.ok
    assert result.answer.result["population"] > 0
    assert result.answer.result["population"] < 1000


def test_doubling_time() -> None:
    expert = BiomathematicsExpert()
    result = expert.run("doubling time rate 0.05")
    assert result.ok
    assert math.isclose(result.answer.result["doubling_time"], math.log(2) / 0.05)


def test_half_life() -> None:
    expert = BiomathematicsExpert()
    result = expert.run("half life decay rate 0.02")
    assert result.ok
    assert math.isclose(result.answer.result["half_life"], math.log(2) / 0.02)


def test_birth_death_growth() -> None:
    expert = BiomathematicsExpert()
    result = expert.run("birth death growth birth rate 0.04 death rate 0.01 population 1000")
    assert result.ok
    assert math.isclose(result.answer.result["population_change_rate"], 30)


def test_sir_r0() -> None:
    expert = BiomathematicsExpert()
    result = expert.run("sir r0 beta 0.3 gamma 0.1")
    assert result.ok
    assert math.isclose(result.answer.result["r0"], 3.0)


def test_herd_immunity() -> None:
    expert = BiomathematicsExpert()
    result = expert.run("herd immunity r0 3")
    assert result.ok
    assert math.isclose(result.answer.result["threshold"], 2 / 3)


def test_sir_step() -> None:
    expert = BiomathematicsExpert()
    result = expert.run("sir step s 990 i 10 r 0 beta 0.3 gamma 0.1 population 1000 dt 1")
    assert result.ok
    assert result.answer.result["S_next"] < 990
    assert result.answer.result["R_next"] > 0


def test_lotka_volterra_equilibrium() -> None:
    expert = BiomathematicsExpert()
    result = expert.run("predator prey equilibrium alpha 1 beta 0.1 delta 0.075 gamma 1.5")
    assert result.ok
    assert math.isclose(result.answer.result["prey_equilibrium"], 20)
    assert math.isclose(result.answer.result["predator_equilibrium"], 10)


def test_michaelis_menten() -> None:
    expert = BiomathematicsExpert()
    result = expert.run("michaelis menten vmax 100 substrate 5 km 2")
    assert result.ok
    assert math.isclose(result.answer.result["rate"], 100 * 5 / 7)


def test_drug_concentration() -> None:
    expert = BiomathematicsExpert()
    result = expert.run("drug concentration initial 100 half life 6 time 12")
    assert result.ok
    assert math.isclose(result.answer.result["concentration"], 25)


def test_population_density() -> None:
    expert = BiomathematicsExpert()
    result = expert.run("population density population 10000 area 250")
    assert result.ok
    assert math.isclose(result.answer.result["density"], 40)


def test_define_biomathematics() -> None:
    expert = BiomathematicsExpert()
    result = expert.run("define biomathematics")
    assert result.ok
    assert "definition" in result.answer.result
