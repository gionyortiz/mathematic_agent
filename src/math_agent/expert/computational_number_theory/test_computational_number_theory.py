"""Focused tests for the computational number theory expert package."""

from __future__ import annotations

from math_agent.expert.computational_number_theory.expert import ComputationalNumberTheoryExpert


def test_define_computational_number_theory() -> None:
    expert = ComputationalNumberTheoryExpert()
    result = expert.run("define computational number theory")
    assert result.ok
    assert "definition" in result.answer.result


def test_gcd() -> None:
    expert = ComputationalNumberTheoryExpert()
    result = expert.run("gcd 84 30")
    assert result.ok
    assert result.answer.result["gcd"] == 6


def test_extended_gcd() -> None:
    expert = ComputationalNumberTheoryExpert()
    result = expert.run("extended gcd 240 46")
    assert result.ok
    assert result.answer.result["gcd"] == 2
    assert 240 * result.answer.result["x"] + 46 * result.answer.result["y"] == 2


def test_lcm() -> None:
    expert = ComputationalNumberTheoryExpert()
    result = expert.run("lcm 84 30")
    assert result.ok
    assert result.answer.result["lcm"] == 420


def test_mod_add() -> None:
    expert = ComputationalNumberTheoryExpert()
    result = expert.run("mod add a 17 b 29 m 11")
    assert result.ok
    assert result.answer.result["value"] == 2


def test_mod_multiply() -> None:
    expert = ComputationalNumberTheoryExpert()
    result = expert.run("mod multiply a 17 b 29 m 11")
    assert result.ok
    assert result.answer.result["value"] == 9


def test_mod_power() -> None:
    expert = ComputationalNumberTheoryExpert()
    result = expert.run("mod power base 7 exponent 128 modulus 13")
    assert result.ok
    assert result.answer.result["value"] == pow(7, 128, 13)


def test_mod_inverse() -> None:
    expert = ComputationalNumberTheoryExpert()
    result = expert.run("mod inverse a 17 modulus 3120")
    assert result.ok
    assert result.answer.result["inverse"] == 2753


def test_is_prime() -> None:
    expert = ComputationalNumberTheoryExpert()
    result = expert.run("is prime n 97")
    assert result.ok
    assert result.answer.result["is_prime"] is True


def test_next_prime() -> None:
    expert = ComputationalNumberTheoryExpert()
    result = expert.run("next prime n 100")
    assert result.ok
    assert result.answer.result["next_prime"] == 101


def test_factorization() -> None:
    expert = ComputationalNumberTheoryExpert()
    result = expert.run("factor n 360")
    assert result.ok
    assert result.answer.result["factors"] == {2: 3, 3: 2, 5: 1}


def test_euler_phi() -> None:
    expert = ComputationalNumberTheoryExpert()
    result = expert.run("euler phi n 36")
    assert result.ok
    assert result.answer.result["phi"] == 12


def test_carmichael_lambda() -> None:
    expert = ComputationalNumberTheoryExpert()
    result = expert.run("carmichael lambda n 36")
    assert result.ok
    assert result.answer.result["lambda"] == 6


def test_crt() -> None:
    expert = ComputationalNumberTheoryExpert()
    result = expert.run("crt residues 2 3 moduli 3 5")
    assert result.ok
    assert result.answer.result["solution"] == 8
    assert result.answer.result["modulus"] == 15


def test_quadratic_residue() -> None:
    expert = ComputationalNumberTheoryExpert()
    result = expert.run("quadratic residue a 4 p 7")
    assert result.ok
    assert result.answer.result["is_residue"] is True


def test_legendre() -> None:
    expert = ComputationalNumberTheoryExpert()
    result = expert.run("legendre a 5 p 11")
    assert result.ok
    assert result.answer.result["legendre"] == 1


def test_primitive_root_check() -> None:
    expert = ComputationalNumberTheoryExpert()
    result = expert.run("primitive root check g 2 p 5")
    assert result.ok
    assert result.answer.result["is_primitive_root"] is True


def test_discrete_log() -> None:
    expert = ComputationalNumberTheoryExpert()
    result = expert.run("discrete log base 2 value 3 modulus 5")
    assert result.ok
    assert result.answer.result["discrete_log"] == 3


def test_rsa_key_math() -> None:
    expert = ComputationalNumberTheoryExpert()
    result = expert.run("rsa key p 61 q 53 e 17")
    assert result.ok
    assert result.answer.result["n"] == 3233
    assert result.answer.result["phi"] == 3120
    assert result.answer.result["d"] == 2753


def test_rsa_encrypt() -> None:
    expert = ComputationalNumberTheoryExpert()
    result = expert.run("rsa encrypt message 65 e 17 n 3233")
    assert result.ok
    assert result.answer.result["cipher"] == 2790


def test_rsa_decrypt() -> None:
    expert = ComputationalNumberTheoryExpert()
    result = expert.run("rsa decrypt cipher 2790 d 2753 n 3233")
    assert result.ok
    assert result.answer.result["message"] == 65


def test_fermat_check() -> None:
    expert = ComputationalNumberTheoryExpert()
    result = expert.run("fermat check a 2 p 11")
    assert result.ok
    assert result.answer.result["holds"] is True


def test_linear_congruence() -> None:
    expert = ComputationalNumberTheoryExpert()
    result = expert.run("linear congruence a 14 b 30 modulus 100")
    assert result.ok
    assert result.answer.result["solutions"] == [45, 95]
