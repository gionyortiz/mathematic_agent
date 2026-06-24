import math

from math_agent.expert.hash_mathematics.expert import HashMathematicsExpert


def test_define_hash_mathematics():
    expert = HashMathematicsExpert()
    result = expert.run("define hash mathematics")
    assert result.ok
    assert "definition" in result.answer.result


def test_modular_hash():
    expert = HashMathematicsExpert()
    result = expert.run("modular hash value 123 modulus 10")
    assert result.ok
    assert result.answer.result["hash"] == 3


def test_division_hash():
    expert = HashMathematicsExpert()
    result = expert.run("division hash key 123 buckets 10")
    assert result.ok
    assert result.answer.result["index"] == 3


def test_birthday_probability():
    expert = HashMathematicsExpert()
    result = expert.run("collision probability samples 2 buckets 365")
    assert result.ok
    assert result.answer.result["probability"] > 0


def test_hamming_distance():
    expert = HashMathematicsExpert()
    result = expert.run("hamming distance a 1010 b 1110")
    assert result.ok
    assert result.answer.result["distance"] == 1
