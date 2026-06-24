"""Tests for FiniteFieldsExpert."""

from __future__ import annotations

import math

import pytest

from math_agent.expert import FiniteFieldsExpert


@pytest.fixture()
def expert() -> FiniteFieldsExpert:
    return FiniteFieldsExpert()


def test_define_finite_fields(expert: FiniteFieldsExpert) -> None:
    result = expert.run("define finite fields")
    assert result.ok
    assert "definition" in result.answer.result


def test_field_add(expert: FiniteFieldsExpert) -> None:
    result = expert.run("finite field add p 7 a 3 b 5")
    assert result.ok
    assert result.answer.result["value"] == 1


def test_field_multiply(expert: FiniteFieldsExpert) -> None:
    result = expert.run("finite field multiply p 7 a 3 b 5")
    assert result.ok
    assert result.answer.result["value"] == 1


def test_field_inverse(expert: FiniteFieldsExpert) -> None:
    result = expert.run("finite field inverse p 7 a 3")
    assert result.ok
    assert result.answer.result["inverse"] == 5


def test_field_divide(expert: FiniteFieldsExpert) -> None:
    result = expert.run("finite field divide p 7 a 3 b 5")
    assert result.ok
    assert result.answer.result["value"] == 2


def test_field_power(expert: FiniteFieldsExpert) -> None:
    result = expert.run("finite field power p 7 a 3 exponent 4")
    assert result.ok
    assert result.answer.result["value"] == 4


def test_primitive_elements(expert: FiniteFieldsExpert) -> None:
    result = expert.run("primitive elements p 7")
    assert result.ok
    assert result.answer.result["primitive_elements"] == [3, 5]


def test_non_prime_modulus_errors(expert: FiniteFieldsExpert) -> None:
    result = expert.run("finite field add p 8 a 3 b 5")
    assert not result.ok
    assert "p must be prime" in (result.error or "")


def test_field_subtract(expert: FiniteFieldsExpert) -> None:
    result = expert.run("finite field subtract p 7 a 3 b 5")
    assert result.ok
    assert result.answer.result["value"] == 5


def test_field_negate(expert: FiniteFieldsExpert) -> None:
    result = expert.run("finite field negate p 7 a 3")
    assert result.ok
    assert result.answer.result["value"] == 4


def test_multiplicative_order(expert: FiniteFieldsExpert) -> None:
    result = expert.run("multiplicative order p 7 a 3")
    assert result.ok
    assert result.answer.result["order"] == 6


def test_is_generator(expert: FiniteFieldsExpert) -> None:
    result = expert.run("is generator p 7 a 3")
    assert result.ok
    assert result.answer.result["is_generator"] is True


def test_legendre_symbol(expert: FiniteFieldsExpert) -> None:
    result = expert.run("legendre symbol p 7 a 3")
    assert result.ok
    assert result.answer.result["value"] == -1


def test_quadratic_residue_check(expert: FiniteFieldsExpert) -> None:
    result = expert.run("quadratic residue p 7 a 2")
    assert result.ok
    assert result.answer.result["is_residue"] is True


def test_solve_linear_congruence(expert: FiniteFieldsExpert) -> None:
    result = expert.run("solve congruence p 11 a 3 b 5")
    assert result.ok
    assert result.answer.result["x"] == 9


def test_affine_map_eval(expert: FiniteFieldsExpert) -> None:
    result = expert.run("affine map p 11 alpha 4 beta 3 x 2")
    assert result.ok
    assert result.answer.result["value"] == 0


def test_poly_add(expert: FiniteFieldsExpert) -> None:
    result = expert.run("poly add p 5 a_coeffs 1 2 3 b_coeffs 4 0 1")
    assert result.ok
    assert result.answer.result["coeffs"] == [0, 2, 4]


def test_poly_subtract(expert: FiniteFieldsExpert) -> None:
    result = expert.run("poly subtract p 5 a_coeffs 1 2 3 b_coeffs 4 0 1")
    assert result.ok
    assert result.answer.result["coeffs"] == [2, 2, 2]


def test_poly_multiply(expert: FiniteFieldsExpert) -> None:
    result = expert.run("poly multiply p 5 a_coeffs 1 1 b_coeffs 1 4 1")
    assert result.ok
    assert result.answer.result["coeffs"] == [1, 0, 0, 1]


def test_poly_divmod(expert: FiniteFieldsExpert) -> None:
    result = expert.run("poly divmod p 5 numerator_coeffs 1 0 1 denominator_coeffs 1 1")
    assert result.ok
    assert result.answer.result["quotient"] == [4, 1]
    assert result.answer.result["remainder"] == [2]


def test_poly_mod(expert: FiniteFieldsExpert) -> None:
    result = expert.run("poly mod p 5 numerator_coeffs 1 0 1 denominator_coeffs 1 1")
    assert result.ok
    assert result.answer.result["remainder"] == [2]


def test_poly_gcd(expert: FiniteFieldsExpert) -> None:
    result = expert.run("poly gcd p 5 a_coeffs 1 0 1 b_coeffs 1 1")
    assert result.ok
    assert result.answer.result["gcd"] == [1]


def test_poly_eval(expert: FiniteFieldsExpert) -> None:
    result = expert.run("poly eval p 5 coeffs 1 2 3 x 2")
    assert result.ok
    assert result.answer.result["value"] == 2


def test_irreducible_root_test(expert: FiniteFieldsExpert) -> None:
    result = expert.run("irreducible root test p 5 coeffs 1 0 1")
    assert result.ok
    assert result.answer.result["is_irreducible_by_root_test"] is False


def test_irreducible_quadratic(expert: FiniteFieldsExpert) -> None:
    result = expert.run("irreducible quadratic p 7 a 1 b 0 c 1")
    assert result.ok
    assert result.answer.result["is_irreducible"] is True


def test_discrete_log_table(expert: FiniteFieldsExpert) -> None:
    result = expert.run("discrete log table p 11 generator 2")
    assert result.ok
    table = result.answer.result["table"]
    assert table[1] == 0
    assert table[2] == 1
    assert table[10] == 5


def test_addition_table_row(expert: FiniteFieldsExpert) -> None:
    result = expert.run("add row p 7 a 3")
    assert result.ok
    assert result.answer.result["row"] == [3, 4, 5, 6, 0, 1, 2]


def test_multiplication_table_row(expert: FiniteFieldsExpert) -> None:
    result = expert.run("multiply row p 7 a 3")
    assert result.ok
    assert result.answer.result["row"] == [0, 3, 6, 2, 5, 1, 4]