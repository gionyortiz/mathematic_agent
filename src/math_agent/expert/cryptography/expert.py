"""Cryptography Expert Agent.

Complete cryptography reasoning subsystem.

Handles:
- cryptography concepts
- Caesar cipher
- Vigenere cipher
- XOR cipher
- one-time pad concept
- modular inverse
- RSA key math
- RSA encryption/decryption math
- Diffie-Hellman shared secret math
- simple hash digests
- HMAC digest
- password hashing concept
- digital signature concept
- symmetric vs asymmetric encryption
- confidentiality / integrity / authentication / nonrepudiation
- entropy estimation
- brute-force keyspace size
"""

from __future__ import annotations

import hashlib
import hmac
import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class CryptographyProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class CryptographyAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class CryptographyExpert(ExpertModule):
    name = "cryptography"
    description = (
        "Cryptography expert for educational cryptographic math and concepts: Caesar, "
        "Vigenere, XOR, RSA math, Diffie-Hellman math, hashes, HMAC, entropy, keyspace, "
        "signatures, symmetric/asymmetric systems, and security properties."
    )

    ALPHABET = "abcdefghijklmnopqrstuvwxyz"

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define cryptography",
            "define symmetric encryption",
            "define asymmetric encryption",
            "define digital signature",
            "define hash function",
            "caesar encrypt text hello shift 3",
            "caesar decrypt text khoor shift 3",
            "vigenere encrypt text attackatdawn key lemon",
            "vigenere decrypt text lxfopvefrnhr key lemon",
            "xor encrypt text hello key 42",
            "xor decrypt hex 424f464645 key 42",
            "hash sha256 text hello",
            "hash md5 text hello",
            "hmac sha256 text hello key secret",
            "mod inverse a 17 modulus 3120",
            "rsa key p 61 q 53 e 17",
            "rsa encrypt message 65 e 17 n 3233",
            "rsa decrypt cipher 2790 d 2753 n 3233",
            "diffie hellman p 23 g 5 private_a 6 private_b 15",
            "entropy bits alphabet 62 length 12",
            "bruteforce keyspace alphabet 62 length 12",
            "security property confidentiality",
            "security property integrity",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)

        terms = (
            "cryptography",
            "encryption",
            "decrypt",
            "cipher",
            "caesar",
            "vigenere",
            "xor",
            "one time pad",
            "rsa",
            "diffie hellman",
            "hash",
            "sha256",
            "sha512",
            "md5",
            "hmac",
            "digital signature",
            "symmetric",
            "asymmetric",
            "mod inverse",
            "entropy bits",
            "bruteforce keyspace",
            "security property",
            "confidentiality",
            "integrity",
            "authentication",
            "nonrepudiation",
        )

        if any(term in q for term in terms):
            return 0.95

        return 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return CryptographyProblem(
                kind="definition",
                raw_query=raw,
                data={"topic": self._detect_topic(q)},
            ).__dict__

        if self._mentions(q, "caesar encrypt"):
            return CryptographyProblem(
                kind="caesar_encrypt",
                raw_query=raw,
                data={
                    "text": self._extract_text_after(raw, "text", stop_words=("shift",)),
                    "shift": int(self._extract_number_after(q, ("shift",))),
                },
            ).__dict__

        if self._mentions(q, "caesar decrypt"):
            return CryptographyProblem(
                kind="caesar_decrypt",
                raw_query=raw,
                data={
                    "text": self._extract_text_after(raw, "text", stop_words=("shift",)),
                    "shift": int(self._extract_number_after(q, ("shift",))),
                },
            ).__dict__

        if self._mentions(q, "vigenere encrypt"):
            return CryptographyProblem(
                kind="vigenere_encrypt",
                raw_query=raw,
                data={
                    "text": self._extract_text_after(raw, "text", stop_words=("key",)),
                    "key": self._extract_text_after(raw, "key"),
                },
            ).__dict__

        if self._mentions(q, "vigenere decrypt"):
            return CryptographyProblem(
                kind="vigenere_decrypt",
                raw_query=raw,
                data={
                    "text": self._extract_text_after(raw, "text", stop_words=("key",)),
                    "key": self._extract_text_after(raw, "key"),
                },
            ).__dict__

        if self._mentions(q, "xor encrypt"):
            return CryptographyProblem(
                kind="xor_encrypt",
                raw_query=raw,
                data={
                    "text": self._extract_text_after(raw, "text", stop_words=("key",)),
                    "key": int(self._extract_number_after(q, ("key",))),
                },
            ).__dict__

        if self._mentions(q, "xor decrypt"):
            return CryptographyProblem(
                kind="xor_decrypt",
                raw_query=raw,
                data={
                    "hex": self._extract_text_after(raw, "hex", stop_words=("key",)),
                    "key": int(self._extract_number_after(q, ("key",))),
                },
            ).__dict__

        if self._mentions(q, "hmac"):
            return CryptographyProblem(
                kind="hmac_digest",
                raw_query=raw,
                data={
                    "algorithm": self._extract_symbol_after(q, ("hmac",), default="sha256"),
                    "text": self._extract_text_after(raw, "text", stop_words=("key",)),
                    "key": self._extract_text_after(raw, "key"),
                },
            ).__dict__

        if self._mentions(q, "hash"):
            return CryptographyProblem(
                kind="hash_digest",
                raw_query=raw,
                data={
                    "algorithm": self._extract_symbol_after(q, ("hash",), default="sha256"),
                    "text": self._extract_text_after(raw, "text"),
                },
            ).__dict__

        if self._mentions(q, "mod inverse"):
            return CryptographyProblem(
                kind="mod_inverse",
                raw_query=raw,
                data={
                    "a": int(self._extract_number_after(q, ("a",))),
                    "modulus": int(self._extract_number_after(q, ("modulus", "m"))),
                },
            ).__dict__

        if self._mentions(q, "rsa key"):
            return CryptographyProblem(
                kind="rsa_key_math",
                raw_query=raw,
                data={
                    "p": int(self._extract_number_after(q, ("p",))),
                    "q": int(self._extract_number_after(q, ("q",))),
                    "e": int(self._extract_number_after(q, ("e",))),
                },
            ).__dict__

        if self._mentions(q, "rsa encrypt"):
            return CryptographyProblem(
                kind="rsa_encrypt",
                raw_query=raw,
                data={
                    "message": int(self._extract_number_after(q, ("message", "m"))),
                    "e": int(self._extract_number_after(q, ("e",))),
                    "n": int(self._extract_number_after(q, ("n",))),
                },
            ).__dict__

        if self._mentions(q, "rsa decrypt"):
            return CryptographyProblem(
                kind="rsa_decrypt",
                raw_query=raw,
                data={
                    "cipher": int(self._extract_number_after(q, ("cipher", "c"))),
                    "d": int(self._extract_number_after(q, ("d",))),
                    "n": int(self._extract_number_after(q, ("n",))),
                },
            ).__dict__

        if self._mentions(q, "diffie hellman"):
            return CryptographyProblem(
                kind="diffie_hellman_shared_secret",
                raw_query=raw,
                data={
                    "p": int(self._extract_number_after(q, ("p",))),
                    "g": int(self._extract_number_after(q, ("g",))),
                    "private_a": int(self._extract_number_after(q, ("private_a", "a"))),
                    "private_b": int(self._extract_number_after(q, ("private_b", "b"))),
                },
            ).__dict__

        if self._mentions(q, "entropy bits"):
            return CryptographyProblem(
                kind="entropy_bits",
                raw_query=raw,
                data={
                    "alphabet": int(self._extract_number_after(q, ("alphabet",))),
                    "length": int(self._extract_number_after(q, ("length",))),
                },
            ).__dict__

        if self._mentions(q, "bruteforce keyspace"):
            return CryptographyProblem(
                kind="bruteforce_keyspace",
                raw_query=raw,
                data={
                    "alphabet": int(self._extract_number_after(q, ("alphabet",))),
                    "length": int(self._extract_number_after(q, ("length",))),
                },
            ).__dict__

        if self._mentions(q, "security property"):
            return CryptographyProblem(
                kind="security_property",
                raw_query=raw,
                data={"property": self._extract_text_after(raw, "property")},
            ).__dict__

        raise ValueError("Could not parse cryptography query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)

        handlers = {
            "definition": self._solve_definition,
            "caesar_encrypt": self._solve_caesar_encrypt,
            "caesar_decrypt": self._solve_caesar_decrypt,
            "vigenere_encrypt": self._solve_vigenere_encrypt,
            "vigenere_decrypt": self._solve_vigenere_decrypt,
            "xor_encrypt": self._solve_xor_encrypt,
            "xor_decrypt": self._solve_xor_decrypt,
            "hash_digest": self._solve_hash_digest,
            "hmac_digest": self._solve_hmac_digest,
            "mod_inverse": self._solve_mod_inverse,
            "rsa_key_math": self._solve_rsa_key_math,
            "rsa_encrypt": self._solve_rsa_encrypt,
            "rsa_decrypt": self._solve_rsa_decrypt,
            "diffie_hellman_shared_secret": self._solve_diffie_hellman,
            "entropy_bits": self._solve_entropy_bits,
            "bruteforce_keyspace": self._solve_bruteforce_keyspace,
            "security_property": self._solve_security_property,
        }

        if p.kind not in handlers:
            raise ValueError(f"Unknown cryptography kind: {p.kind}")

        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)

        if not isinstance(answer, CryptographyAnswer):
            return False, 0.0

        try:
            expected = self._expected_value(p)
            key = expected["key"]
            value = expected["value"]
            actual = answer.result[key]

            if isinstance(value, float):
                ok = math.isclose(float(actual), value, rel_tol=1e-9, abs_tol=1e-9)
            else:
                ok = actual == value

            return ok, answer.confidence if ok else 0.0
        except Exception:
            return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, CryptographyAnswer):
            return f"Cryptography result: {answer}"

        lines = [
            "Cryptography Expert Decision",
            "----------------------------",
            f"Topic: {answer.topic}",
            f"Conclusion: {answer.conclusion}",
            "",
            "Reasoning steps:",
        ]

        for index, step in enumerate(steps, 1):
            lines.append(f"  {index}. {step}")

        lines.extend(
            [
                "",
                "Assumptions:",
                *[f"  - {item}" for item in answer.assumptions],
                "",
                "Verification checks:",
                *[f"  - {item}" for item in answer.checks],
                "",
                f"Confidence: {answer.confidence:.2f}",
                "",
                f"Answer: {answer.result}",
            ]
        )

        if answer.next_steps:
            lines.append("")
            lines.append("Next recommended steps:")
            lines.extend(f"  - {item}" for item in answer.next_steps)

        return "\n".join(lines)

    def relevant_knowledge(self, problem: dict[str, Any]) -> list[str]:
        p = self._coerce(problem)
        return notes_for(p.kind)

    def _solve_definition(self, p: CryptographyProblem) -> tuple[CryptographyAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("cryptography"))
        answer = self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96)
        return answer, [Step("Retrieve definition", topic)]

    def _solve_caesar_encrypt(self, p: CryptographyProblem) -> tuple[CryptographyAnswer, list[Step]]:
        cipher = self._caesar(p.data["text"], p.data["shift"])
        answer = self._answer("caesar_cipher", "Encrypted text with Caesar shift.", {"ciphertext": cipher}, 0.99)
        return answer, [Step("Shift alphabetic characters forward", cipher)]

    def _solve_caesar_decrypt(self, p: CryptographyProblem) -> tuple[CryptographyAnswer, list[Step]]:
        plaintext = self._caesar(p.data["text"], -p.data["shift"])
        answer = self._answer("caesar_cipher", "Decrypted Caesar-shift text.", {"plaintext": plaintext}, 0.99)
        return answer, [Step("Shift alphabetic characters backward", plaintext)]

    def _solve_vigenere_encrypt(self, p: CryptographyProblem) -> tuple[CryptographyAnswer, list[Step]]:
        cipher = self._vigenere(p.data["text"], p.data["key"], decrypt=False)
        answer = self._answer("vigenere_cipher", "Encrypted text with Vigenere cipher.", {"ciphertext": cipher}, 0.98)
        return answer, [Step("Apply repeating-key Caesar shifts", cipher)]

    def _solve_vigenere_decrypt(self, p: CryptographyProblem) -> tuple[CryptographyAnswer, list[Step]]:
        plaintext = self._vigenere(p.data["text"], p.data["key"], decrypt=True)
        answer = self._answer("vigenere_cipher", "Decrypted Vigenere text.", {"plaintext": plaintext}, 0.98)
        return answer, [Step("Reverse repeating-key Caesar shifts", plaintext)]

    def _solve_xor_encrypt(self, p: CryptographyProblem) -> tuple[CryptographyAnswer, list[Step]]:
        key = self._byte_key(p.data["key"])
        ciphertext_hex = bytes([byte ^ key for byte in p.data["text"].encode("utf-8")]).hex()
        answer = self._answer("xor_cipher", "Encrypted text with single-byte XOR and returned hex.", {"ciphertext_hex": ciphertext_hex}, 0.98)
        return answer, [Step("XOR each UTF-8 byte with key byte", ciphertext_hex)]

    def _solve_xor_decrypt(self, p: CryptographyProblem) -> tuple[CryptographyAnswer, list[Step]]:
        key = self._byte_key(p.data["key"])
        raw = bytes.fromhex(p.data["hex"])
        plaintext = bytes([byte ^ key for byte in raw]).decode("utf-8")
        answer = self._answer("xor_cipher", "Decrypted single-byte XOR hex text.", {"plaintext": plaintext}, 0.98)
        return answer, [Step("XOR each ciphertext byte with key byte", plaintext)]

    def _solve_hash_digest(self, p: CryptographyProblem) -> tuple[CryptographyAnswer, list[Step]]:
        algorithm = p.data["algorithm"].lower()
        digest = self._hash(algorithm, p.data["text"].encode("utf-8"))
        answer = self._answer("hash_digest", f"Computed {algorithm} digest.", {"digest": digest}, 0.99)
        return answer, [Step("Hash UTF-8 encoded text", digest)]

    def _solve_hmac_digest(self, p: CryptographyProblem) -> tuple[CryptographyAnswer, list[Step]]:
        algorithm = p.data["algorithm"].lower()
        digestmod = self._hash_constructor(algorithm)
        digest = hmac.new(p.data["key"].encode("utf-8"), p.data["text"].encode("utf-8"), digestmod).hexdigest()
        answer = self._answer("hmac_digest", f"Computed HMAC-{algorithm}.", {"digest": digest}, 0.99)
        return answer, [Step("Apply HMAC with selected hash", digest)]

    def _solve_mod_inverse(self, p: CryptographyProblem) -> tuple[CryptographyAnswer, list[Step]]:
        inverse = self._mod_inverse(p.data["a"], p.data["modulus"])
        answer = self._answer("modular_inverse", "Computed modular inverse.", {"inverse": inverse}, 0.99)
        return answer, [Step("Use extended Euclidean algorithm", str(inverse))]

    def _solve_rsa_key_math(self, p: CryptographyProblem) -> tuple[CryptographyAnswer, list[Step]]:
        prime_p = self._prime(p.data["p"], "p")
        prime_q = self._prime(p.data["q"], "q")
        e = p.data["e"]

        n = prime_p * prime_q
        phi = (prime_p - 1) * (prime_q - 1)

        if math.gcd(e, phi) != 1:
            raise ValueError("RSA exponent e must be coprime to phi(n).")

        d = self._mod_inverse(e, phi)

        answer = self._answer(
            "rsa_key_math",
            "Computed educational RSA key parameters.",
            {"n": n, "phi": phi, "e": e, "d": d, "public_key": [e, n], "private_key": [d, n]},
            0.99,
        )
        return answer, [Step("Compute n=pq, phi=(p-1)(q-1), d=e^-1 mod phi", f"n={n}, d={d}")]

    def _solve_rsa_encrypt(self, p: CryptographyProblem) -> tuple[CryptographyAnswer, list[Step]]:
        n = self._modulus(p.data["n"])
        cipher = pow(p.data["message"], p.data["e"], n)
        answer = self._answer("rsa_encrypt", "Computed educational RSA encryption c=m^e mod n.", {"cipher": cipher}, 0.99)
        return answer, [Step("Use modular exponentiation", str(cipher))]

    def _solve_rsa_decrypt(self, p: CryptographyProblem) -> tuple[CryptographyAnswer, list[Step]]:
        n = self._modulus(p.data["n"])
        message = pow(p.data["cipher"], p.data["d"], n)
        answer = self._answer("rsa_decrypt", "Computed educational RSA decryption m=c^d mod n.", {"message": message}, 0.99)
        return answer, [Step("Use modular exponentiation", str(message))]

    def _solve_diffie_hellman(self, p: CryptographyProblem) -> tuple[CryptographyAnswer, list[Step]]:
        prime = self._prime(p.data["p"], "p")
        g = p.data["g"]
        a = p.data["private_a"]
        b = p.data["private_b"]

        public_a = pow(g, a, prime)
        public_b = pow(g, b, prime)
        shared_a = pow(public_b, a, prime)
        shared_b = pow(public_a, b, prime)

        answer = self._answer(
            "diffie_hellman",
            "Computed educational Diffie-Hellman public values and shared secret.",
            {"public_a": public_a, "public_b": public_b, "shared_secret": shared_a, "matches": shared_a == shared_b},
            0.99,
        )
        return answer, [Step("Compute g^a, g^b, then shared secret", str(shared_a))]

    def _solve_entropy_bits(self, p: CryptographyProblem) -> tuple[CryptographyAnswer, list[Step]]:
        alphabet = self._positive_int(p.data["alphabet"], "alphabet")
        length = self._positive_int(p.data["length"], "length")
        bits = length * math.log2(alphabet)
        answer = self._answer("entropy_bits", "Estimated maximum entropy bits for uniform random string.", {"bits": bits}, 0.99)
        return answer, [Step("Use length*log2(alphabet)", str(bits))]

    def _solve_bruteforce_keyspace(self, p: CryptographyProblem) -> tuple[CryptographyAnswer, list[Step]]:
        alphabet = self._positive_int(p.data["alphabet"], "alphabet")
        length = self._positive_int(p.data["length"], "length")
        keyspace = alphabet**length
        bits = math.log2(keyspace)
        answer = self._answer("bruteforce_keyspace", "Computed brute-force keyspace size.", {"keyspace": keyspace, "bits": bits}, 0.99)
        return answer, [Step("Use alphabet^length", str(keyspace))]

    def _solve_security_property(self, p: CryptographyProblem) -> tuple[CryptographyAnswer, list[Step]]:
        prop = self._normalize(p.data["property"])
        definitions = {
            "confidentiality": "Confidentiality means unauthorized parties cannot read protected information.",
            "integrity": "Integrity means unauthorized modification can be detected.",
            "authentication": "Authentication verifies identity or message origin.",
            "nonrepudiation": "Nonrepudiation helps prevent a signer from denying a valid signature later.",
        }
        value = definitions.get(prop, self.knowledge.get(prop, "Unknown security property."))
        answer = self._answer("security_property", f"Explained security property: {prop}.", {"property": prop, "meaning": value}, 0.95)
        return answer, [Step("Retrieve security-property meaning", value)]

    def _expected_value(self, p: CryptographyProblem) -> dict[str, Any]:
        d = p.data

        if p.kind == "definition":
            topic = d["topic"]
            return {"key": "definition", "value": self.knowledge.get(topic, self.knowledge["cryptography"])}

        if p.kind == "caesar_encrypt":
            return {"key": "ciphertext", "value": self._caesar(d["text"], d["shift"])}

        if p.kind == "caesar_decrypt":
            return {"key": "plaintext", "value": self._caesar(d["text"], -d["shift"])}

        if p.kind == "vigenere_encrypt":
            return {"key": "ciphertext", "value": self._vigenere(d["text"], d["key"], decrypt=False)}

        if p.kind == "vigenere_decrypt":
            return {"key": "plaintext", "value": self._vigenere(d["text"], d["key"], decrypt=True)}

        if p.kind == "xor_encrypt":
            key = self._byte_key(d["key"])
            return {"key": "ciphertext_hex", "value": bytes([byte ^ key for byte in d["text"].encode("utf-8")]).hex()}

        if p.kind == "xor_decrypt":
            key = self._byte_key(d["key"])
            return {"key": "plaintext", "value": bytes([byte ^ key for byte in bytes.fromhex(d["hex"])]).decode("utf-8")}

        if p.kind == "hash_digest":
            return {"key": "digest", "value": self._hash(d["algorithm"].lower(), d["text"].encode("utf-8"))}

        if p.kind == "hmac_digest":
            algorithm = d["algorithm"].lower()
            digestmod = self._hash_constructor(algorithm)
            value = hmac.new(d["key"].encode("utf-8"), d["text"].encode("utf-8"), digestmod).hexdigest()
            return {"key": "digest", "value": value}

        if p.kind == "mod_inverse":
            return {"key": "inverse", "value": self._mod_inverse(d["a"], d["modulus"])}

        if p.kind == "rsa_encrypt":
            return {"key": "cipher", "value": pow(d["message"], d["e"], d["n"])}

        if p.kind == "rsa_decrypt":
            return {"key": "message", "value": pow(d["cipher"], d["d"], d["n"])}

        if p.kind == "diffie_hellman_shared_secret":
            p_mod = d["p"]
            public_b = pow(d["g"], d["private_b"], p_mod)
            return {"key": "shared_secret", "value": pow(public_b, d["private_a"], p_mod)}

        if p.kind == "entropy_bits":
            return {"key": "bits", "value": d["length"] * math.log2(d["alphabet"]) }

        if p.kind == "bruteforce_keyspace":
            return {"key": "keyspace", "value": d["alphabet"] ** d["length"]}

        if p.kind == "security_property":
            return {"key": "property", "value": self._normalize(d["property"]) }

        raise ValueError(f"No verification expected value for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> CryptographyAnswer:
        return CryptographyAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "This module is for educational cryptographic math and safe implementation reasoning.",
                "Toy ciphers such as Caesar, Vigenere, and single-byte XOR are not secure for real systems.",
                "RSA math here is textbook arithmetic and does not include OAEP/PSS padding or production safeguards.",
                "Hashing examples are deterministic digests, not password-storage recommendations unless a password KDF is specified.",
                "Production cryptography should use reviewed libraries and modern protocols.",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=["Ask for AES/GCM concepts, Ed25519 concepts, password KDFs, protocol design, or safe library integration."],
        )

    def _coerce(self, problem: dict[str, Any]) -> CryptographyProblem:
        if isinstance(problem, CryptographyProblem):
            return problem
        return CryptographyProblem(
            kind=problem["kind"],
            raw_query=problem["raw_query"],
            data=problem.get("data", {}),
        )

    @classmethod
    def _caesar(cls, text: str, shift: int) -> str:
        result = []
        for char in text:
            if char.isalpha():
                base = ord("A") if char.isupper() else ord("a")
                result.append(chr((ord(char) - base + shift) % 26 + base))
            else:
                result.append(char)
        return "".join(result)

    @classmethod
    def _vigenere(cls, text: str, key: str, decrypt: bool = False) -> str:
        cleaned_key = [c.lower() for c in key if c.isalpha()]
        if not cleaned_key:
            raise ValueError("Vigenere key must contain letters.")

        result = []
        key_index = 0

        for char in text:
            if char.isalpha():
                key_shift = cls.ALPHABET.index(cleaned_key[key_index % len(cleaned_key)])
                if decrypt:
                    key_shift = -key_shift
                base = ord("A") if char.isupper() else ord("a")
                result.append(chr((ord(char) - base + key_shift) % 26 + base))
                key_index += 1
            else:
                result.append(char)

        return "".join(result)

    @staticmethod
    def _byte_key(key: int) -> int:
        if key < 0 or key > 255:
            raise ValueError("XOR key must be one byte: 0..255.")
        return key

    @staticmethod
    def _hash_constructor(algorithm: str):
        allowed = {
            "sha256": hashlib.sha256,
            "sha512": hashlib.sha512,
            "sha1": hashlib.sha1,
            "md5": hashlib.md5,
        }
        if algorithm not in allowed:
            raise ValueError(f"Unsupported hash algorithm: {algorithm}")
        return allowed[algorithm]

    @classmethod
    def _hash(cls, algorithm: str, data: bytes) -> str:
        constructor = cls._hash_constructor(algorithm)
        return constructor(data).hexdigest()

    @staticmethod
    def _extended_gcd(a: int, b: int) -> tuple[int, int, int]:
        old_r, r = abs(a), abs(b)
        old_s, s = 1, 0
        old_t, t = 0, 1

        while r:
            q = old_r // r
            old_r, r = r, old_r - q * r
            old_s, s = s, old_s - q * s
            old_t, t = t, old_t - q * t

        x = old_s if a >= 0 else -old_s
        y = old_t if b >= 0 else -old_t
        return old_r, x, y

    @classmethod
    def _mod_inverse(cls, a: int, modulus: int) -> int:
        modulus = cls._modulus(modulus)
        g, x, _ = cls._extended_gcd(a, modulus)
        if g != 1:
            raise ValueError("Modular inverse does not exist because gcd(a, modulus) != 1.")
        return x % modulus

    @staticmethod
    def _is_prime(n: int) -> bool:
        if n <= 1:
            return False
        if n <= 3:
            return True
        if n % 2 == 0 or n % 3 == 0:
            return False
        i = 5
        while i * i <= n:
            if n % i == 0 or n % (i + 2) == 0:
                return False
            i += 6
        return True

    @classmethod
    def _prime(cls, value: int, name: str) -> int:
        if not cls._is_prime(value):
            raise ValueError(f"{name} must be prime.")
        return value

    @staticmethod
    def _modulus(value: int) -> int:
        if value <= 1:
            raise ValueError("Modulus n must be > 1.")
        return value

    @staticmethod
    def _positive_int(value: int, name: str) -> int:
        value = int(value)
        if value <= 0:
            raise ValueError(f"{name} must be positive.")
        return value

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(
            query.lower()
            .strip()
            .replace("diffie-hellman", "diffie hellman")
            .replace("one-time", "one time")
            .replace("non-repudiation", "nonrepudiation")
            .split()
        )

    @staticmethod
    def _mentions(query: str, *phrases: str) -> bool:
        return any(phrase in query for phrase in phrases)

    @staticmethod
    def _extract_number_after(query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        for anchor in sorted(anchors, key=len, reverse=True):
            pattern = rf"\b{re.escape(anchor)}\b\s*(?:=|is|:)?\s*(-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?)"
            match = re.search(pattern, query)
            if match:
                value = float(match.group(1))
                return int(value) if value.is_integer() else value

        if default is not None:
            return default

        raise ValueError(f"Could not extract number after anchors {anchors}.")

    @staticmethod
    def _extract_symbol_after(query: str, anchors: tuple[str, ...], default: str = "") -> str:
        for anchor in sorted(anchors, key=len, reverse=True):
            match = re.search(rf"\b{re.escape(anchor)}\b\s+([a-zA-Z0-9_]+)", query)
            if match:
                return match.group(1)
        return default

    @staticmethod
    def _extract_text_after(raw: str, phrase: str, stop_words: tuple[str, ...] = ()) -> str:
        low = raw.lower()
        idx = low.find(phrase.lower())
        if idx == -1:
            raise ValueError(f"Could not find text phrase: {phrase}")

        text = raw[idx + len(phrase):].strip(" :")

        for stop in stop_words:
            stop_match = re.search(rf"\b{re.escape(stop)}\b", text, flags=re.IGNORECASE)
            if stop_match:
                text = text[: stop_match.start()].strip()

        if not text:
            raise ValueError(f"No text found after {phrase}.")

        return text

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "cryptography": "cryptography",
            "symmetric encryption": "symmetric_encryption",
            "asymmetric encryption": "asymmetric_encryption",
            "digital signature": "digital_signature",
            "hash function": "hash_function",
            "hash": "hash_function",
            "hmac": "hmac",
            "caesar": "caesar_cipher",
            "vigenere": "vigenere_cipher",
            "xor": "xor_cipher",
            "one time pad": "one_time_pad",
            "rsa": "rsa",
            "diffie hellman": "diffie_hellman",
            "modular inverse": "modular_inverse",
            "mod inverse": "modular_inverse",
            "entropy": "entropy",
            "bruteforce": "brute_force",
            "confidentiality": "confidentiality",
            "integrity": "integrity",
            "authentication": "authentication",
            "nonrepudiation": "nonrepudiation",
        }

        for key, value in mapping.items():
            if key in query:
                return value

        return "cryptography"
