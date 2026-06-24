"""Focused tests for the commutative algebra expert package."""

from __future__ import annotations

from math_agent.expert.commutative_algebra.expert import CommutativeAlgebraExpert


def test_define_commutative_algebra() -> None:
    expert = CommutativeAlgebraExpert()
    result = expert.run("define commutative algebra")
    assert result.ok
    assert "definition" in result.answer.result


def test_prime_ideal_z_true() -> None:
    expert = CommutativeAlgebraExpert()
    result = expert.run("is prime ideal in Z p 5")
    assert result.ok
    assert result.answer.result["is_prime_ideal"] is True


def test_prime_ideal_z_false() -> None:
    expert = CommutativeAlgebraExpert()
    result = expert.run("is prime ideal in Z p 6")
    assert result.ok
    assert result.answer.result["is_prime_ideal"] is False


def test_maximal_ideal_z() -> None:
    expert = CommutativeAlgebraExpert()
    result = expert.run("is maximal ideal in Z p 7")
    assert result.ok
    assert result.answer.result["is_maximal_ideal"] is True


def test_field_zn_true() -> None:
    expert = CommutativeAlgebraExpert()
    result = expert.run("is field Zn n 11")
    assert result.ok
    assert result.answer.result["is_field"] is True


def test_integral_domain_zn_false() -> None:
    expert = CommutativeAlgebraExpert()
    result = expert.run("is integral domain Zn n 12")
    assert result.ok
    assert result.answer.result["is_integral_domain"] is False


def test_units_mod_n() -> None:
    expert = CommutativeAlgebraExpert()
    result = expert.run("units mod n 12")
    assert result.ok
    assert result.answer.result["units"] == [1, 5, 7, 11]


def test_zero_divisors_mod_n() -> None:
    expert = CommutativeAlgebraExpert()
    result = expert.run("zero divisors mod n 12")
    assert result.ok
    assert 2 in result.answer.result["zero_divisors"]
    assert 6 in result.answer.result["zero_divisors"]


def test_nilpotents_mod_n() -> None:
    expert = CommutativeAlgebraExpert()
    result = expert.run("nilpotents mod n 12")
    assert result.ok
    assert 0 in result.answer.result["nilpotents"]


def test_ideal_membership_z() -> None:
    expert = CommutativeAlgebraExpert()
    result = expert.run("ideal membership Z generator 4 element 20")
    assert result.ok
    assert result.answer.result["is_member"] is True


def test_principal_ideal_sum() -> None:
    expert = CommutativeAlgebraExpert()
    result = expert.run("principal ideal sum generators 6 10")
    assert result.ok
    assert result.answer.result["generator"] == 2


def test_principal_ideal_intersection() -> None:
    expert = CommutativeAlgebraExpert()
    result = expert.run("principal ideal intersection generators 6 10")
    assert result.ok
    assert result.answer.result["generator"] == 30


def test_quotient_ring_zn() -> None:
    expert = CommutativeAlgebraExpert()
    result = expert.run("quotient ring Z mod n 5")
    assert result.ok
    assert result.answer.result["quotient_ring"] == "Z/5Z"
    assert result.answer.result["is_field"] is True


def test_gcd() -> None:
    expert = CommutativeAlgebraExpert()
    result = expert.run("gcd 84 30")
    assert result.ok
    assert result.answer.result["gcd"] == 6


def test_lcm() -> None:
    expert = CommutativeAlgebraExpert()
    result = expert.run("lcm 84 30")
    assert result.ok
    assert result.answer.result["lcm"] == 420


def test_groebner_basis() -> None:
    expert = CommutativeAlgebraExpert()
    result = expert.run("groebner basis polynomials x^2-y, x*y-1 variables x y")
    assert result.ok
    assert "basis" in result.answer.result
