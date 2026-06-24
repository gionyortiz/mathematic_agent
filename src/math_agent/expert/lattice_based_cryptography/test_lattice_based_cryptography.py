import math

from math_agent.expert.lattice_based_cryptography.expert import LatticeBasedCryptographyExpert


def test_definition():
    expert = LatticeBasedCryptographyExpert()
    result = expert.run("define lattice based cryptography")
    assert result.ok
    assert "definition" in result.answer.result


def test_mod_reduce():
    expert = LatticeBasedCryptographyExpert()
    result = expert.run("mod reduce q 17 x -3")
    assert result.ok
    assert result.answer.result["value"] == 14


def test_centered_mod():
    expert = LatticeBasedCryptographyExpert()
    result = expert.run("centered mod q 17 x 15")
    assert result.ok
    assert result.answer.result["value"] == -2


def test_vector_add_mod():
    expert = LatticeBasedCryptographyExpert()
    result = expert.run("vector add mod q 7 a 1 2 3 b 6 6 6")
    assert result.ok
    assert result.answer.result["vector"] == [0, 1, 2]


def test_dot_mod():
    expert = LatticeBasedCryptographyExpert()
    result = expert.run("dot mod q 13 a 1 2 3 b 4 5 6")
    assert result.ok
    assert result.answer.result["value"] == 6


def test_hamming_weight():
    expert = LatticeBasedCryptographyExpert()
    result = expert.run("hamming weight vector 0 1 2 0 3")
    assert result.ok
    assert result.answer.result["weight"] == 3


def test_gaussian_variance():
    expert = LatticeBasedCryptographyExpert()
    result = expert.run("gaussian variance sigma 3")
    assert result.ok
    assert result.answer.result["variance"] == 9


def test_ntt_prime_check():
    expert = LatticeBasedCryptographyExpert()
    good = expert.run("ntt prime check q 17 n 8")
    bad = expert.run("ntt prime check q 19 n 8")
    assert good.ok and bad.ok
    assert good.answer.result["ntt_friendly"] is True
    assert bad.answer.result["ntt_friendly"] is False


def test_poly_cyclic_mul_mod():
    expert = LatticeBasedCryptographyExpert()
    result = expert.run("poly cyclic mul mod q 17 a 1 2 0 0 b 3 1 0 0")
    assert result.ok
    assert result.answer.result["poly"] == [3, 7, 2, 0]


def test_lwe_sample():
    expert = LatticeBasedCryptographyExpert()
    result = expert.run("lwe sample q 17 a 3 5 2 s 1 0 1 e 1")
    assert result.ok
    assert result.answer.result["b"] == 6


def test_lwe_decrypt():
    expert = LatticeBasedCryptographyExpert()
    zero = expert.run("lwe decrypt q 17 phase 1")
    one = expert.run("lwe decrypt q 17 phase 8")
    assert zero.ok and one.ok
    assert zero.answer.result["bit"] == 0
    assert one.answer.result["bit"] == 1


def test_security_ratio():
    expert = LatticeBasedCryptographyExpert()
    result = expert.run("security ratio q 3329 sigma 3.2")
    assert result.ok
    assert math.isclose(result.answer.result["ratio"], 3329 / 3.2)


def test_ring_rotate():
    expert = LatticeBasedCryptographyExpert()
    result = expert.run("ring rotate poly 1 2 3 4 k 1")
    assert result.ok
    assert result.answer.result["poly"] == [4, 1, 2, 3]


def test_parser_specificity_centered_before_mod_reduce():
    expert = LatticeBasedCryptographyExpert()
    parsed = expert.parse("centered mod q 17 x 15")
    assert parsed["kind"] == "centered_mod"
