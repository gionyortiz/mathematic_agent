"""Focused tests for the algebraic number theory expert package."""

from __future__ import annotations

from math_agent.expert.algebraic_number_theory.expert import AlgebraicNumberTheoryExpert


def test_define_algebraic_integer() -> None:
    expert = AlgebraicNumberTheoryExpert()
    result = expert.run("define algebraic integer")
    assert result.ok
    assert "definition" in result.answer.result


def test_minimal_polynomial_sqrt() -> None:
    expert = AlgebraicNumberTheoryExpert()
    result = expert.run("minimal polynomial root sqrt 2")
    assert result.ok
    assert result.answer.result["polynomial"] == "x^2 - 2"


def test_quadratic_field() -> None:
    expert = AlgebraicNumberTheoryExpert()
    result = expert.run("quadratic field d 5")
    assert result.ok
    assert result.answer.result["field"] == "Q(sqrt(5))"
    assert result.answer.result["field_discriminant"] == 5


def test_quadratic_discriminant() -> None:
    expert = AlgebraicNumberTheoryExpert()
    result = expert.run("quadratic discriminant d 2")
    assert result.ok
    assert result.answer.result["field_discriminant"] == 8


def test_quadratic_norm() -> None:
    expert = AlgebraicNumberTheoryExpert()
    result = expert.run("norm quadratic a 3 b 2 d 5")
    assert result.ok
    assert result.answer.result["norm"] == -11


def test_quadratic_trace() -> None:
    expert = AlgebraicNumberTheoryExpert()
    result = expert.run("trace quadratic a 3 b 2 d 5")
    assert result.ok
    assert result.answer.result["trace"] == 6


def test_unit_from_norm() -> None:
    expert = AlgebraicNumberTheoryExpert()
    result = expert.run("is unit norm -1")
    assert result.ok
    assert result.answer.result["is_unit"] is True


def test_legendre_symbol() -> None:
    expert = AlgebraicNumberTheoryExpert()
    result = expert.run("legendre symbol a 2 p 7")
    assert result.ok
    assert result.answer.result["legendre_symbol"] == 1


def test_quadratic_residue() -> None:
    expert = AlgebraicNumberTheoryExpert()
    result = expert.run("quadratic residue a 5 p 11")
    assert result.ok
    assert result.answer.result["is_quadratic_residue"] is True


def test_prime_splitting() -> None:
    expert = AlgebraicNumberTheoryExpert()
    result = expert.run("prime splitting p 11 discriminant 5")
    assert result.ok
    assert result.answer.result["behavior"] in {"split", "inert", "ramified"}


def test_euler_phi() -> None:
    expert = AlgebraicNumberTheoryExpert()
    result = expert.run("euler phi 36")
    assert result.ok
    assert result.answer.result["phi"] == 12


def test_modular_inverse() -> None:
    expert = AlgebraicNumberTheoryExpert()
    result = expert.run("mod inverse a 7 m 40")
    assert result.ok
    assert result.answer.result["inverse"] == 23


def test_pell_small_search() -> None:
    expert = AlgebraicNumberTheoryExpert()
    result = expert.run("pell d 2 limit 20")
    assert result.ok
    assert result.answer.result["solution"] == {"x": 3, "y": 2}
