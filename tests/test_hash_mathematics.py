import math

from src.math_agent.expert.hash_mathematics.expert import HashMathematicsExpert


def test_define_hash_mathematics():
    expert = HashMathematicsExpert()
    result = expert.run("define hash mathematics")
    assert result.ok
    assert "definition" in result.answer.result


def test_define_birthday_bound():
    expert = HashMathematicsExpert()
    result = expert.run("define birthday bound")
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


def test_multiplicative_hash():
    expert = HashMathematicsExpert()
    result = expert.run("multiplicative hash key 123 buckets 100 multiplier 0.61803398875")
    assert result.ok
    assert 0 <= result.answer.result["index"] < 100


def test_polynomial_string_hash():
    expert = HashMathematicsExpert()
    result = expert.run("polynomial hash text abc base 31 modulus 1000000007")
    assert result.ok
    assert isinstance(result.answer.result["hash"], int)


def test_polynomial_vector_hash():
    expert = HashMathematicsExpert()
    result = expert.run("polynomial vector hash values 1 2 3 base 10 modulus 1000")
    assert result.ok
    assert result.answer.result["hash"] == 123


def test_rolling_append():
    expert = HashMathematicsExpert()
    result = expert.run("rolling append old_hash 12 value 3 base 10 modulus 100")
    assert result.ok
    assert result.answer.result["hash"] == 23


def test_rolling_slide():
    expert = HashMathematicsExpert()
    result = expert.run("rolling slide old_hash 123 old_value 1 new_value 4 base 10 modulus 1000 window_length 3")
    assert result.ok
    assert result.answer.result["hash"] == 234


def test_universal_hash():
    expert = HashMathematicsExpert()
    result = expert.run("universal hash key 10 a 3 b 7 prime 101 buckets 10")
    assert result.ok
    assert 0 <= result.answer.result["index"] < 10


def test_checksum_mod():
    expert = HashMathematicsExpert()
    result = expert.run("checksum mod values 1 2 3 modulus 5")
    assert result.ok
    assert result.answer.result["checksum"] == 1


def test_load_factor():
    expert = HashMathematicsExpert()
    result = expert.run("load factor items 75 buckets 100")
    assert result.ok
    assert math.isclose(result.answer.result["load_factor"], 0.75)


def test_expected_collisions():
    expert = HashMathematicsExpert()
    result = expert.run("expected collisions samples 10 buckets 100")
    assert result.ok
    assert math.isclose(result.answer.result["expected_collisions"], 0.45)


def test_collision_probability():
    expert = HashMathematicsExpert()
    result = expert.run("collision probability samples 2 buckets 365")
    assert result.ok
    assert math.isclose(result.answer.result["probability"], 1 / 365)


def test_birthday_samples():
    expert = HashMathematicsExpert()
    result = expert.run("birthday samples buckets 365 probability 0.5")
    assert result.ok
    assert result.answer.result["samples"] > 0


def test_bloom_false_positive():
    expert = HashMathematicsExpert()
    result = expert.run("bloom false positive bits 1000 hash_count 3 items 100")
    assert result.ok
    assert 0 < result.answer.result["false_positive_probability"] < 1


def test_bloom_optimal_k():
    expert = HashMathematicsExpert()
    result = expert.run("bloom optimal k bits 1000 items 100")
    assert result.ok
    assert result.answer.result["rounded_k"] == 7


def test_minhash_estimate():
    expert = HashMathematicsExpert()
    result = expert.run("minhash estimate matches 42 permutations 100")
    assert result.ok
    assert math.isclose(result.answer.result["jaccard_estimate"], 0.42)


def test_avalanche_score():
    expert = HashMathematicsExpert()
    result = expert.run("avalanche score bits_changed 31 total_bits 64")
    assert result.ok
    assert math.isclose(result.answer.result["score"], 31 / 64)


def test_hamming_distance():
    expert = HashMathematicsExpert()
    result = expert.run("hamming distance a 1010 b 1110")
    assert result.ok
    assert result.answer.result["distance"] == 1


def test_linear_probe_sequence():
    expert = HashMathematicsExpert()
    result = expert.run("linear probe sequence start 7 table_size 10 count 5")
    assert result.ok
    assert result.answer.result["sequence"] == [7, 8, 9, 0, 1]


def test_double_hash_sequence():
    expert = HashMathematicsExpert()
    result = expert.run("double hash sequence h1 7 h2 3 table_size 10 count 4")
    assert result.ok
    assert result.answer.result["sequence"] == [7, 0, 3, 6]


def test_perfect_hash_check():
    expert = HashMathematicsExpert()
    result = expert.run("perfect hash check values 1 2 3 2")
    assert result.ok
    assert result.answer.result["perfect_for_sample"] is False
    assert result.answer.result["duplicates"] == [2]


def test_index_range_check():
    expert = HashMathematicsExpert()
    result = expert.run("index range check hash_value 7 buckets 10")
    assert result.ok
    assert result.answer.result["valid"] is True
    assert result.answer.result["normalized_index"] == 7
