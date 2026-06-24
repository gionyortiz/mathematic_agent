"""Tests for the Fuzzy Logic expert."""

from __future__ import annotations

import math

import pytest

from math_agent.expert import FuzzyLogicExpert


@pytest.fixture()
def expert() -> FuzzyLogicExpert:
    return FuzzyLogicExpert()


def test_definition(expert: FuzzyLogicExpert) -> None:
    result = expert.run("define fuzzy logic")
    assert result.ok
    assert "definition" in result.answer.result


def test_memberships(expert: FuzzyLogicExpert) -> None:
    tri = expert.run("triangular membership x 4 a 0 b 5 c 10")
    assert tri.ok
    assert math.isclose(tri.answer.result["mu"], 0.8)

    trap = expert.run("trapezoidal membership x 6 a 0 b 3 c 7 d 10")
    assert trap.ok
    assert math.isclose(trap.answer.result["mu"], 1.0)

    gauss = expert.run("gaussian membership x 1 mean 0 sigma 2")
    assert gauss.ok
    assert 0 < gauss.answer.result["mu"] < 1


def test_basic_fuzzy_operators(expert: FuzzyLogicExpert) -> None:
    fand = expert.run("fuzzy and mu1 0.3 mu2 0.8")
    assert fand.ok
    assert math.isclose(fand.answer.result["value"], 0.3)

    forr = expert.run("fuzzy or mu1 0.3 mu2 0.8")
    assert forr.ok
    assert math.isclose(forr.answer.result["value"], 0.8)

    fnot = expert.run("fuzzy not mu 0.2")
    assert fnot.ok
    assert math.isclose(fnot.answer.result["value"], 0.8)

    prod = expert.run("algebraic product mu1 0.4 mu2 0.5")
    assert prod.ok
    assert math.isclose(prod.answer.result["value"], 0.2)

    ssum = expert.run("algebraic sum mu1 0.4 mu2 0.5")
    assert ssum.ok
    assert math.isclose(ssum.answer.result["value"], 0.7)


def test_mamdani_and_defuzzification(expert: FuzzyLogicExpert) -> None:
    mamdani = expert.run("mamdani rule antecedent 0.7 consequent 0.9")
    assert mamdani.ok
    assert math.isclose(mamdani.answer.result["activation"], 0.7)

    centroid = expert.run("centroid defuzzification x 0 1 2 mu 0.2 0.6 0.2")
    assert centroid.ok
    assert math.isclose(centroid.answer.result["value"], 1.0)

    weighted = expert.run("weighted average defuzzification values 10 20 30 weights 1 2 1")
    assert weighted.ok
    assert math.isclose(weighted.answer.result["value"], 20.0)


def test_composition_similarity_alpha_entropy(expert: FuzzyLogicExpert) -> None:
    comp = expert.run("max min composition matrix_a 0.2 0.7 ; 0.5 0.9 matrix_b 0.6 0.1 ; 0.8 0.4")
    assert comp.ok
    assert comp.answer.result["composition"] == [[0.7, 0.4], [0.8, 0.4]]

    jac = expert.run("jaccard similarity a 0.2 0.8 0.4 b 0.1 0.7 0.6")
    assert jac.ok
    assert math.isclose(jac.answer.result["value"], 0.75)

    alpha = expert.run("alpha cut alpha 0.5 set 0.2 0.8 0.5")
    assert alpha.ok
    assert alpha.answer.result["indices"] == [1, 2]

    entropy = expert.run("fuzzy entropy set 0.1 0.5 0.9")
    assert entropy.ok
    assert 0 < entropy.answer.result["value"] <= 1
