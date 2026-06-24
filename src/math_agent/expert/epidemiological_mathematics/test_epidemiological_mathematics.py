"""Tests for the Epidemiological Mathematics expert."""

from __future__ import annotations

import math

import pytest

from math_agent.expert import EpidemiologicalMathematicsExpert


@pytest.fixture()
def expert() -> EpidemiologicalMathematicsExpert:
    return EpidemiologicalMathematicsExpert()


def test_define_epidemiological_mathematics(expert: EpidemiologicalMathematicsExpert) -> None:
    result = expert.run("define epidemiological mathematics")
    assert result.ok
    assert "definition" in result.answer.result


def test_incidence(expert: EpidemiologicalMathematicsExpert) -> None:
    result = expert.run("incidence new_cases 50 population 10000 multiplier 100000")
    assert result.ok
    assert result.answer.result["incidence"] == 500


def test_prevalence(expert: EpidemiologicalMathematicsExpert) -> None:
    result = expert.run("prevalence current_cases 200 population 10000 multiplier 100000")
    assert result.ok
    assert result.answer.result["prevalence"] == 2000


def test_attack_rate(expert: EpidemiologicalMathematicsExpert) -> None:
    result = expert.run("attack rate cases 80 exposed 400")
    assert result.ok
    assert result.answer.result["attack_rate"] == 0.2


def test_fatality_ratios(expert: EpidemiologicalMathematicsExpert) -> None:
    assert expert.run("case fatality deaths 10 confirmed_cases 500").answer.result["cfr"] == 0.02
    assert expert.run("infection fatality deaths 10 infections 1000").answer.result["ifr"] == 0.01


def test_reproduction_numbers(expert: EpidemiologicalMathematicsExpert) -> None:
    assert expert.run("r0 beta 0.3 gamma 0.1").answer.result["r0"] == 3
    assert expert.run("rt r0 3 susceptible_fraction 0.4").answer.result["rt"] == 1.2


def test_herd_immunity_threshold(expert: EpidemiologicalMathematicsExpert) -> None:
    result = expert.run("herd immunity threshold r0 3")
    assert result.ok
    assert math.isclose(result.answer.result["threshold"], 2 / 3)


def test_vaccine_effectiveness(expert: EpidemiologicalMathematicsExpert) -> None:
    result = expert.run("vaccine effectiveness risk_unvaccinated 0.2 risk_vaccinated 0.05")
    assert result.ok
    assert result.answer.result["ve"] == 0.75


def test_exponential_cases(expert: EpidemiologicalMathematicsExpert) -> None:
    result = expert.run("exponential cases initial 100 growth_rate 0.2 time 10")
    assert result.ok
    assert math.isclose(result.answer.result["cases"], 100 * math.exp(2))


def test_growth_rate_and_doubling_time(expert: EpidemiologicalMathematicsExpert) -> None:
    growth = expert.run("growth rate from r r 2 generation_time 5")
    doubling = expert.run("doubling time growth_rate 0.2")
    assert growth.ok
    assert doubling.ok
    assert math.isclose(growth.answer.result["growth_rate"], math.log(2) / 5)
    assert math.isclose(doubling.answer.result["doubling_time"], math.log(2) / 0.2)


def test_sir_step(expert: EpidemiologicalMathematicsExpert) -> None:
    result = expert.run("sir step s 990 i 10 r 0 beta 0.3 gamma 0.1 dt 1")
    assert result.ok
    assert "s" in result.answer.result
    assert "i" in result.answer.result
    assert "r" in result.answer.result


def test_seir_step(expert: EpidemiologicalMathematicsExpert) -> None:
    result = expert.run("seir step s 990 e 5 i 5 r 0 beta 0.3 sigma 0.2 gamma 0.1 dt 1")
    assert result.ok
    assert "e" in result.answer.result
    assert "new_exposures" in result.answer.result


def test_force_of_infection(expert: EpidemiologicalMathematicsExpert) -> None:
    result = expert.run("force infection beta 0.3 infected 10 population 1000")
    assert result.ok
    assert result.answer.result["lambda"] == 0.003


def test_secondary_attack_rate(expert: EpidemiologicalMathematicsExpert) -> None:
    result = expert.run("secondary attack rate secondary_cases 20 susceptible_contacts 100")
    assert result.ok
    assert result.answer.result["secondary_attack_rate"] == 0.2


def test_sensitivity_specificity(expert: EpidemiologicalMathematicsExpert) -> None:
    assert expert.run("sensitivity true_positive 90 false_negative 10").answer.result["sensitivity"] == 0.9
    assert expert.run("specificity true_negative 950 false_positive 50").answer.result["specificity"] == 0.95


def test_ppv_npv(expert: EpidemiologicalMathematicsExpert) -> None:
    ppv = expert.run("ppv sensitivity 0.9 specificity 0.95 prevalence 0.02")
    npv = expert.run("npv sensitivity 0.9 specificity 0.95 prevalence 0.02")
    assert ppv.ok
    assert npv.ok
    assert 0 <= ppv.answer.result["ppv"] <= 1
    assert 0 <= npv.answer.result["npv"] <= 1


def test_screening_expected(expert: EpidemiologicalMathematicsExpert) -> None:
    result = expert.run("screening expected population 10000 prevalence 0.02 sensitivity 0.9 specificity 0.95")
    assert result.ok
    assert math.isclose(result.answer.result["diseased"], 200)
    assert math.isclose(result.answer.result["true_positive"], 180)
    assert math.isclose(result.answer.result["false_positive"], 490)