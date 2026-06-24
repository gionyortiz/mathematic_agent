"""Tests for FieldTheoryExpert."""

from __future__ import annotations

import pytest

from math_agent.expert import FieldTheoryExpert


@pytest.fixture()
def expert() -> FieldTheoryExpert:
    return FieldTheoryExpert()


def test_define_field_theory(expert: FieldTheoryExpert) -> None:
    result = expert.run("define field theory")
    assert result.ok
    assert "definition" in result.answer.result


def test_field_axioms_check(expert: FieldTheoryExpert) -> None:
    result = expert.run("field axioms check")
    assert result.ok
    assert result.answer.result["count"] == 3


def test_prime_field_characteristic_prime(expert: FieldTheoryExpert) -> None:
    result = expert.run("prime field characteristic 7")
    assert result.ok
    assert result.answer.result["valid"] is True
    assert result.answer.result["prime_field"] == "F_7"


def test_prime_field_characteristic_zero(expert: FieldTheoryExpert) -> None:
    result = expert.run("prime field characteristic 0")
    assert result.ok
    assert result.answer.result["prime_field"] == "Q"


def test_finite_field_size_check(expert: FieldTheoryExpert) -> None:
    result = expert.run("finite field size check q 81")
    assert result.ok
    assert result.answer.result["is_valid"] is True
    assert result.answer.result["prime"] == 3
    assert result.answer.result["exponent"] == 4


def test_finite_field_order(expert: FieldTheoryExpert) -> None:
    result = expert.run("finite field order p 3 n 4")
    assert result.ok
    assert result.answer.result["order"] == 81


def test_extension_degree_tower(expert: FieldTheoryExpert) -> None:
    result = expert.run("extension degree tower m_l 2 l_k 3")
    assert result.ok
    assert result.answer.result["m_k"] == 6


def test_quadratic_irreducible_true(expert: FieldTheoryExpert) -> None:
    result = expert.run("quadratic irreducible over q b 1 c 1")
    assert result.ok
    assert result.answer.result["irreducible"] is True


def test_quadratic_irreducible_false(expert: FieldTheoryExpert) -> None:
    result = expert.run("quadratic irreducible over q b 2 c 1")
    assert result.ok
    assert result.answer.result["irreducible"] is False


def test_multiplicative_group_order(expert: FieldTheoryExpert) -> None:
    result = expert.run("multiplicative group order q 49")
    assert result.ok
    assert result.answer.result["group_order"] == 48


def test_frobenius_map_mod_p(expert: FieldTheoryExpert) -> None:
    result = expert.run("frobenius map mod p x 5 p 7")
    assert result.ok
    assert result.answer.result["image"] == 5