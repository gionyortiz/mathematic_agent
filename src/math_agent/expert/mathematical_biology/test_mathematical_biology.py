"""Tests for Mathematical Biology expert."""

from __future__ import annotations

import math

import pytest

from src.math_agent.expert.mathematical_biology.expert import MathematicalBiologyExpert


@pytest.fixture
def expert() -> MathematicalBiologyExpert:
    return MathematicalBiologyExpert()


def test_definition(expert: MathematicalBiologyExpert) -> None:
    result = expert.run("define mathematical biology")
    assert result.ok
    assert result.verified
    assert "definition" in result.answer.result


def test_logistic_growth_next(expert: MathematicalBiologyExpert) -> None:
    result = expert.run("logistic growth next n 50 r 0.2 k 200")
    assert result.ok
    assert result.verified
    assert result.answer.result["n_next"] == pytest.approx(57.5)


def test_logistic_growth_derivative(expert: MathematicalBiologyExpert) -> None:
    result = expert.run("logistic growth derivative n 50 r 0.2 k 200")
    assert result.ok
    assert result.verified
    assert result.answer.result["dndt"] == pytest.approx(7.5)


def test_basic_reproduction_number(expert: MathematicalBiologyExpert) -> None:
    result = expert.run("basic reproduction number beta 0.4 gamma 0.2")
    assert result.ok
    assert result.verified
    assert result.answer.result["r0"] == pytest.approx(2.0)


def test_herd_immunity_threshold(expert: MathematicalBiologyExpert) -> None:
    result = expert.run("herd immunity threshold r0 3")
    assert result.ok
    assert result.verified
    assert result.answer.result["threshold"] == pytest.approx(2.0 / 3.0)


def test_sir_one_step_euler(expert: MathematicalBiologyExpert) -> None:
    result = expert.run("sir one step euler s 0.9 i 0.1 r 0 beta 0.5 gamma 0.2 dt 1")
    assert result.ok
    assert result.verified
    assert result.answer.result["s_next"] == pytest.approx(0.855)
    assert result.answer.result["i_next"] == pytest.approx(0.125)
    assert result.answer.result["r_next"] == pytest.approx(0.02)


def test_michaelis_menten_velocity(expert: MathematicalBiologyExpert) -> None:
    result = expert.run("michaelis menten velocity vmax 2 km 1 s 3")
    assert result.ok
    assert result.verified
    assert result.answer.result["velocity"] == pytest.approx(1.5)


def test_doubling_time_exponential(expert: MathematicalBiologyExpert) -> None:
    result = expert.run("doubling time exponential r 0.1")
    assert result.ok
    assert result.verified
    assert result.answer.result["doubling_time"] == pytest.approx(math.log(2.0) / 0.1)


def test_hardy_weinberg_genotype(expert: MathematicalBiologyExpert) -> None:
    result = expert.run("hardy weinberg genotype p 0.7")
    assert result.ok
    assert result.verified
    f = result.answer.result["frequencies"]
    assert f[0] == pytest.approx(0.49)
    assert f[1] == pytest.approx(0.42)
    assert f[2] == pytest.approx(0.09)


def test_predator_prey_equilibrium_lv(expert: MathematicalBiologyExpert) -> None:
    result = expert.run("predator prey equilibrium lv alpha 1 beta 0.1 gamma 1.5 delta 0.075")
    assert result.ok
    assert result.verified
    assert result.answer.result["prey_star"] == pytest.approx(20.0)
    assert result.answer.result["predator_star"] == pytest.approx(10.0)


def test_invalid_gamma(expert: MathematicalBiologyExpert) -> None:
    result = expert.run("basic reproduction number beta 0.4 gamma 0")
    assert not result.ok
    assert result.error is not None


def test_invalid_allele_frequency(expert: MathematicalBiologyExpert) -> None:
    result = expert.run("hardy weinberg genotype p 1.2")
    assert not result.ok
    assert result.error is not None
