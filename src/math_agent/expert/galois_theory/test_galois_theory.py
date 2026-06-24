"""Tests for the Galois Theory expert."""

from __future__ import annotations

import math

import pytest

from math_agent.expert import GaloisTheoryExpert


@pytest.fixture()
def expert() -> GaloisTheoryExpert:
    return GaloisTheoryExpert()


def test_definition(expert: GaloisTheoryExpert) -> None:
    result = expert.run("define galois theory")
    assert result.ok
    assert "definition" in result.answer.result


def test_quadratic_discriminant(expert: GaloisTheoryExpert) -> None:
    result = expert.run("quadratic discriminant a 1 b -3 c 2")
    assert result.ok
    assert result.answer.result["discriminant"] == 1


def test_cubic_discriminant(expert: GaloisTheoryExpert) -> None:
    result = expert.run("cubic discriminant a 1 b 0 c -1 d 1")
    assert result.ok
    assert result.answer.result["discriminant"] == -23


def test_quadratic_irreducibility_and_group(expert: GaloisTheoryExpert) -> None:
    irr = expert.run("quadratic irreducible over q a 1 b 0 c 1")
    assert irr.ok
    assert irr.answer.result["irreducible"] is True

    grp = expert.run("quadratic galois group a 1 b 0 c -1")
    assert grp.ok
    assert grp.answer.result["group"] == "trivial"


def test_finite_field_and_frobenius_order(expert: GaloisTheoryExpert) -> None:
    size = expert.run("finite field size p 3 n 4")
    assert size.ok
    assert size.answer.result["size"] == 81

    order = expert.run("frobenius group order p 5 n 2")
    assert order.ok
    assert order.answer.result["order"] == 2


def test_fixed_field_subgroup_and_cyclotomic(expert: GaloisTheoryExpert) -> None:
    fixed = expert.run("fixed field degree extension_degree 12 subgroup_order 3")
    assert fixed.ok
    assert fixed.answer.result["fixed_degree"] == 4

    subgroup = expert.run("subgroup order extension_degree 12 fixed_degree 4")
    assert subgroup.ok
    assert subgroup.answer.result["subgroup_order"] == 3

    cyclo = expert.run("cyclotomic degree n 10")
    assert cyclo.ok
    assert cyclo.answer.result["degree"] == 4


def test_explanation_and_knowledge(expert: GaloisTheoryExpert) -> None:
    result = expert.run("quadratic discriminant a 1 b 0 c 1")
    assert result.ok
    assert "Galois Theory Expert Decision" in result.explanation
    assert result.knowledge
    assert any("discriminant" in item.lower() for item in result.knowledge)
