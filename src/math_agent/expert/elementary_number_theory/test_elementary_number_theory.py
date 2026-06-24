"""Tests for the Elementary Number Theory expert."""

from __future__ import annotations

import pytest

from math_agent.expert import ElementaryNumberTheoryExpert


@pytest.fixture()
def expert():
    return ElementaryNumberTheoryExpert()


def test_define_elementary_number_theory(expert):
    result = expert.run("define elementary number theory")
    assert result.ok
    assert "definition" in result.answer.result


def test_divisibility(expert):
    result = expert.run("divisibility a 36 b 6")
    assert result.ok
    assert result.answer.result["divisible"] is True


def test_gcd_lcm(expert):
    assert expert.run("gcd a 48 b 18").answer.result["gcd"] == 6
    assert expert.run("lcm a 12 b 18").answer.result["lcm"] == 36


def test_euclidean_algorithm(expert):
    result = expert.run("euclidean algorithm a 1071 b 462")
    assert result.ok
    assert result.answer.result["gcd"] == 21
    assert len(result.answer.result["steps"]) > 0


def test_extended_gcd(expert):
    result = expert.run("extended gcd a 240 b 46")
    assert result.ok
    assert result.answer.result["gcd"] == 2
    x = result.answer.result["x"]
    y = result.answer.result["y"]
    assert 240 * x + 46 * y == 2


def test_bezout(expert):
    result = expert.run("bezout a 240 b 46")
    assert result.ok
    assert "identity" in result.answer.result


def test_prime_check(expert):
    result = expert.run("prime check n 97")
    assert result.ok
    assert result.answer.result["is_prime"] is True


def test_prime_factorization(expert):
    result = expert.run("prime factorization n 360")
    assert result.ok
    assert result.answer.result["factors"] == {2: 3, 3: 2, 5: 1}


def test_divisor_count(expert):
    result = expert.run("divisor count n 360")
    assert result.ok
    assert result.answer.result["count"] == 24


def test_sum_divisors(expert):
    result = expert.run("sum divisors n 12")
    assert result.ok
    assert result.answer.result["sum"] == 28


def test_mod_reduce(expert):
    result = expert.run("mod reduce a 100 m 7")
    assert result.ok
    assert result.answer.result["value"] == 2


def test_mod_arithmetic(expert):
    assert expert.run("mod add a 17 b 20 m 7").answer.result["value"] == 2
    assert expert.run("mod multiply a 6 b 8 m 5").answer.result["value"] == 3
    assert expert.run("mod power base 3 exponent 4 m 7").answer.result["value"] == 4


def test_mod_inverse(expert):
    result = expert.run("mod inverse a 3 m 11")
    assert result.ok
    assert result.answer.result["inverse"] == 4


def test_linear_congruence(expert):
    result = expert.run("linear congruence a 14 b 30 m 100")
    assert result.ok
    assert result.answer.result["solutions"] == [45, 95]


def test_coprime_check(expert):
    result = expert.run("coprime check a 35 b 64")
    assert result.ok
    assert result.answer.result["coprime"] is True


def test_euler_phi(expert):
    result = expert.run("euler phi n 36")
    assert result.ok
    assert result.answer.result["phi"] == 12


def test_fermat_check(expert):
    result = expert.run("fermat check a 3 p 7")
    assert result.ok
    assert result.answer.result["passes"] is True
    assert result.answer.result["value"] == 1


def test_crt_two(expert):
    result = expert.run("crt two a1 2 m1 3 a2 3 m2 5")
    assert result.ok
    assert result.answer.result["solution"] == 8
    assert result.answer.result["modulus"] == 15


def test_perfect_square(expert):
    result = expert.run("perfect square n 144")
    assert result.ok
    assert result.answer.result["is_square"] is True
    assert result.answer.result["root"] == 12


def test_parity(expert):
    result = expert.run("parity n 27")
    assert result.ok
    assert result.answer.result["parity"] == "odd"