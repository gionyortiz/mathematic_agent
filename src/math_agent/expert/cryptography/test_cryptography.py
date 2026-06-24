"""Tests for the cryptography expert."""

from __future__ import annotations

import hashlib
import hmac
import math

from math_agent.expert import CryptographyExpert


def test_define_cryptography() -> None:
    expert = CryptographyExpert()
    result = expert.run("define cryptography")
    assert result.ok
    assert "definition" in result.answer.result


def test_caesar_encrypt() -> None:
    expert = CryptographyExpert()
    result = expert.run("caesar encrypt text hello shift 3")
    assert result.ok
    assert result.answer.result["ciphertext"] == "khoor"


def test_caesar_decrypt() -> None:
    expert = CryptographyExpert()
    result = expert.run("caesar decrypt text khoor shift 3")
    assert result.ok
    assert result.answer.result["plaintext"] == "hello"


def test_vigenere_encrypt() -> None:
    expert = CryptographyExpert()
    result = expert.run("vigenere encrypt text attackatdawn key lemon")
    assert result.ok
    assert result.answer.result["ciphertext"] == "lxfopvefrnhr"


def test_vigenere_decrypt() -> None:
    expert = CryptographyExpert()
    result = expert.run("vigenere decrypt text lxfopvefrnhr key lemon")
    assert result.ok
    assert result.answer.result["plaintext"] == "attackatdawn"


def test_xor_encrypt() -> None:
    expert = CryptographyExpert()
    result = expert.run("xor encrypt text hello key 42")
    assert result.ok
    assert result.answer.result["ciphertext_hex"] == "424f464645"


def test_xor_decrypt() -> None:
    expert = CryptographyExpert()
    result = expert.run("xor decrypt hex 424f464645 key 42")
    assert result.ok
    assert result.answer.result["plaintext"] == "hello"


def test_hash_sha256() -> None:
    expert = CryptographyExpert()
    result = expert.run("hash sha256 text hello")
    assert result.ok
    assert result.answer.result["digest"] == hashlib.sha256(b"hello").hexdigest()


def test_hash_md5() -> None:
    expert = CryptographyExpert()
    result = expert.run("hash md5 text hello")
    assert result.ok
    assert result.answer.result["digest"] == hashlib.md5(b"hello").hexdigest()


def test_hmac_sha256() -> None:
    expert = CryptographyExpert()
    result = expert.run("hmac sha256 text hello key secret")
    assert result.ok
    expected = hmac.new(b"secret", b"hello", hashlib.sha256).hexdigest()
    assert result.answer.result["digest"] == expected


def test_mod_inverse() -> None:
    expert = CryptographyExpert()
    result = expert.run("mod inverse a 17 modulus 3120")
    assert result.ok
    assert result.answer.result["inverse"] == 2753


def test_rsa_key_math() -> None:
    expert = CryptographyExpert()
    result = expert.run("rsa key p 61 q 53 e 17")
    assert result.ok
    assert result.answer.result["n"] == 3233
    assert result.answer.result["phi"] == 3120
    assert result.answer.result["d"] == 2753


def test_rsa_encrypt() -> None:
    expert = CryptographyExpert()
    result = expert.run("rsa encrypt message 65 e 17 n 3233")
    assert result.ok
    assert result.answer.result["cipher"] == 2790


def test_rsa_decrypt() -> None:
    expert = CryptographyExpert()
    result = expert.run("rsa decrypt cipher 2790 d 2753 n 3233")
    assert result.ok
    assert result.answer.result["message"] == 65


def test_diffie_hellman() -> None:
    expert = CryptographyExpert()
    result = expert.run("diffie hellman p 23 g 5 private_a 6 private_b 15")
    assert result.ok
    assert result.answer.result["public_a"] == 8
    assert result.answer.result["public_b"] == 19
    assert result.answer.result["shared_secret"] == 2
    assert result.answer.result["matches"] is True


def test_entropy_bits() -> None:
    expert = CryptographyExpert()
    result = expert.run("entropy bits alphabet 62 length 12")
    assert result.ok
    assert math.isclose(result.answer.result["bits"], 12 * math.log2(62))


def test_bruteforce_keyspace() -> None:
    expert = CryptographyExpert()
    result = expert.run("bruteforce keyspace alphabet 62 length 12")
    assert result.ok
    assert result.answer.result["keyspace"] == 62**12


def test_security_property() -> None:
    expert = CryptographyExpert()
    result = expert.run("security property confidentiality")
    assert result.ok
    assert "unauthorized" in result.answer.result["meaning"]
