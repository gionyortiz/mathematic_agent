"""Tests for NumberTheoryExpert and related family package exports."""

from __future__ import annotations

import pytest

from math_agent.expert.number_theory import NumberTheoryExpert
from math_agent.expert.modular_arithmetic import ModularArithmeticExpert
from math_agent.expert.prime_number_theory import PrimeNumberTheoryExpert


@pytest.fixture
def expert() -> NumberTheoryExpert:
    return NumberTheoryExpert()


def test_gcd(expert: NumberTheoryExpert) -> None:
    result = expert.run("gcd of 48 and 36")
    assert result.ok
    assert result.answer == 12
    assert result.verified


def test_lcm(expert: NumberTheoryExpert) -> None:
    result = expert.run("lcm of 12 and 18")
    assert result.ok
    assert result.answer == 36
    assert result.verified


def test_prime(expert: NumberTheoryExpert) -> None:
    result = expert.run("is 97 prime")
    assert result.ok
    assert result.answer is True
    assert result.verified


def test_next_prime(expert: NumberTheoryExpert) -> None:
    result = expert.run("next prime after 100")
    assert result.ok
    assert result.answer == 101
    assert result.verified


def test_factorization(expert: NumberTheoryExpert) -> None:
    result = expert.run("factorize 360")
    assert result.ok
    assert result.answer == {2: 3, 3: 2, 5: 1}
    assert result.verified


def test_primes_up_to(expert: NumberTheoryExpert) -> None:
    result = expert.run("primes up to 20")
    assert result.ok
    assert result.answer == [2, 3, 5, 7, 11, 13, 17, 19]
    assert result.verified


def test_mod_pow(expert: NumberTheoryExpert) -> None:
    result = expert.run("mod pow 7 128 13")
    assert result.ok
    assert result.answer == pow(7, 128, 13)
    assert result.verified


def test_mod_inverse(expert: NumberTheoryExpert) -> None:
    result = expert.run("mod inverse 3 mod 11")
    assert result.ok
    assert result.answer == 4
    assert result.verified


def test_examples(expert: NumberTheoryExpert) -> None:
    for query in expert.examples():
        assert expert.run(query).ok


def test_family_exports_are_real_experts() -> None:
    mod_exp = ModularArithmeticExpert()
    prime_exp = PrimeNumberTheoryExpert()
    assert mod_exp.can_handle("mod inverse 7 mod 29") > 0.0
    assert prime_exp.can_handle("is 101 prime") > 0.0
