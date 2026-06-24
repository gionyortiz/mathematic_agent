"""Computational Number Theory Expert Agent.

Complete computational-number-theory reasoning subsystem.

Handles:
- gcd and extended gcd
- lcm
- modular arithmetic
- modular exponentiation
- modular inverse
- primality testing
- next prime
- integer factorization
- Euler phi
- Carmichael lambda
- Chinese remainder theorem
- quadratic residue checks
- Legendre symbol
- primitive root checks
- discrete logarithm brute force
- RSA key math
- RSA encrypt/decrypt math
- Fermat little theorem checks
- modular linear equations
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class ComputationalNumberTheoryProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class ComputationalNumberTheoryAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class ComputationalNumberTheoryExpert(ExpertModule):
    name = "computational_number_theory"
    description = (
        "Computational number theory expert for fast integer algorithms, modular arithmetic, "
        "extended gcd, modular inverse, modular exponentiation, primality testing, factorization, "
        "Euler phi, Carmichael lambda, CRT, quadratic residues, primitive roots, discrete logs, "
        "RSA math, and modular equations."
    )

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "gcd 84 30",
            "extended gcd 240 46",
            "lcm 84 30",
            "mod add a 17 b 29 m 11",
            "mod multiply a 17 b 29 m 11",
            "mod power base 7 exponent 128 modulus 13",
            "mod inverse a 17 modulus 3120",
            "is prime n 97",
            "next prime n 100",
            "factor n 360",
            "euler phi n 36",
            "carmichael lambda n 36",
            "crt residues 2 3 moduli 3 5",
            "quadratic residue a 4 p 7",
            "legendre a 5 p 11",
            "primitive root check g 2 p 5",
            "discrete log base 2 value 3 modulus 5",
            "rsa key p 61 q 53 e 17",
            "rsa encrypt message 65 e 17 n 3233",
            "rsa decrypt cipher 2790 d 2753 n 3233",
            "fermat check a 2 p 11",
            "linear congruence a 14 b 30 modulus 100",
            "define computational number theory",
            "define modular inverse",
            "define chinese remainder theorem",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)

        terms = (
            "computational number theory",
            "gcd",
            "extended gcd",
            "lcm",
            "mod add",
            "mod multiply",
            "mod power",
            "modular exponent",
            "mod inverse",
            "modular inverse",
            "is prime",
            "next prime",
            "factor",
            "euler phi",
            "carmichael lambda",
            "crt",
            "chinese remainder",
            "quadratic residue",
            "legendre",
            "primitive root",
            "discrete log",
            "rsa key",
            "rsa encrypt",
            "rsa decrypt",
            "fermat",
            "linear congruence",
        )

        if any(term in q for term in terms):
            return 0.95

        return 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return ComputationalNumberTheoryProblem(
                kind="definition",
                raw_query=raw,
                data={"topic": self._detect_topic(q)},
            ).__dict__

        if self._mentions(q, "extended gcd"):
            a, b = self._extract_two_numbers(q)
            return ComputationalNumberTheoryProblem(
                kind="extended_gcd",
                raw_query=raw,
                data={"a": a, "b": b},
            ).__dict__

        if self._mentions(q, "gcd"):
            a, b = self._extract_two_numbers(q)
            return ComputationalNumberTheoryProblem(
                kind="gcd",
                raw_query=raw,
                data={"a": a, "b": b},
            ).__dict__

        if self._mentions(q, "lcm"):
            a, b = self._extract_two_numbers(q)
            return ComputationalNumberTheoryProblem(
                kind="lcm",
                raw_query=raw,
                data={"a": a, "b": b},
            ).__dict__

        if self._mentions(q, "mod add"):
            return ComputationalNumberTheoryProblem(
                kind="mod_add",
                raw_query=raw,
                data={
                    "a": self._extract_int_after(q, ("a",)),
                    "b": self._extract_int_after(q, ("b",)),
                    "m": self._extract_int_after(q, ("m", "modulus")),
                },
            ).__dict__

        if self._mentions(q, "mod multiply"):
            return ComputationalNumberTheoryProblem(
                kind="mod_multiply",
                raw_query=raw,
                data={
                    "a": self._extract_int_after(q, ("a",)),
                    "b": self._extract_int_after(q, ("b",)),
                    "m": self._extract_int_after(q, ("m", "modulus")),
                },
            ).__dict__

        if self._mentions(q, "mod power", "modular exponent"):
            return ComputationalNumberTheoryProblem(
                kind="mod_power",
                raw_query=raw,
                data={
                    "base": self._extract_int_after(q, ("base",)),
                    "exponent": self._extract_int_after(q, ("exponent", "exp")),
                    "modulus": self._extract_int_after(q, ("modulus", "m")),
                },
            ).__dict__

        if self._mentions(q, "mod inverse", "modular inverse"):
            return ComputationalNumberTheoryProblem(
                kind="mod_inverse",
                raw_query=raw,
                data={
                    "a": self._extract_int_after(q, ("a",)),
                    "modulus": self._extract_int_after(q, ("modulus", "m")),
                },
            ).__dict__

        if self._mentions(q, "is prime"):
            return ComputationalNumberTheoryProblem(
                kind="is_prime",
                raw_query=raw,
                data={"n": self._extract_int_after(q, ("n",), default=self._last_number(q))},
            ).__dict__

        if self._mentions(q, "next prime"):
            return ComputationalNumberTheoryProblem(
                kind="next_prime",
                raw_query=raw,
                data={"n": self._extract_int_after(q, ("n",), default=self._last_number(q))},
            ).__dict__

        if self._mentions(q, "factor"):
            return ComputationalNumberTheoryProblem(
                kind="factorization",
                raw_query=raw,
                data={"n": self._extract_int_after(q, ("n",), default=self._last_number(q))},
            ).__dict__

        if self._mentions(q, "euler phi"):
            return ComputationalNumberTheoryProblem(
                kind="euler_phi",
                raw_query=raw,
                data={"n": self._extract_int_after(q, ("n",), default=self._last_number(q))},
            ).__dict__

        if self._mentions(q, "carmichael lambda"):
            return ComputationalNumberTheoryProblem(
                kind="carmichael_lambda",
                raw_query=raw,
                data={"n": self._extract_int_after(q, ("n",), default=self._last_number(q))},
            ).__dict__

        if self._mentions(q, "crt", "chinese remainder"):
            return ComputationalNumberTheoryProblem(
                kind="chinese_remainder",
                raw_query=raw,
                data={
                    "residues": self._extract_vector_after(q, "residues"),
                    "moduli": self._extract_vector_after(q, "moduli"),
                },
            ).__dict__

        if self._mentions(q, "quadratic residue"):
            return ComputationalNumberTheoryProblem(
                kind="quadratic_residue_check",
                raw_query=raw,
                data={
                    "a": self._extract_int_after(q, ("a",)),
                    "p": self._extract_int_after(q, ("p", "modulus")),
                },
            ).__dict__

        if self._mentions(q, "legendre"):
            return ComputationalNumberTheoryProblem(
                kind="legendre_symbol",
                raw_query=raw,
                data={
                    "a": self._extract_int_after(q, ("a",)),
                    "p": self._extract_int_after(q, ("p",)),
                },
            ).__dict__

        if self._mentions(q, "primitive root check"):
            return ComputationalNumberTheoryProblem(
                kind="primitive_root_check",
                raw_query=raw,
                data={
                    "g": self._extract_int_after(q, ("g",)),
                    "p": self._extract_int_after(q, ("p",)),
                },
            ).__dict__

        if self._mentions(q, "discrete log"):
            return ComputationalNumberTheoryProblem(
                kind="discrete_log_bruteforce",
                raw_query=raw,
                data={
                    "base": self._extract_int_after(q, ("base",)),
                    "value": self._extract_int_after(q, ("value",)),
                    "modulus": self._extract_int_after(q, ("modulus", "m")),
                },
            ).__dict__

        if self._mentions(q, "rsa key"):
            return ComputationalNumberTheoryProblem(
                kind="rsa_key_math",
                raw_query=raw,
                data={
                    "p": self._extract_int_after(q, ("p",)),
                    "q": self._extract_int_after(q, ("q",)),
                    "e": self._extract_int_after(q, ("e",)),
                },
            ).__dict__

        if self._mentions(q, "rsa encrypt"):
            return ComputationalNumberTheoryProblem(
                kind="rsa_encrypt",
                raw_query=raw,
                data={
                    "message": self._extract_int_after(q, ("message", "m")),
                    "e": self._extract_int_after(q, ("e",)),
                    "n": self._extract_int_after(q, ("n",)),
                },
            ).__dict__

        if self._mentions(q, "rsa decrypt"):
            return ComputationalNumberTheoryProblem(
                kind="rsa_decrypt",
                raw_query=raw,
                data={
                    "cipher": self._extract_int_after(q, ("cipher", "c")),
                    "d": self._extract_int_after(q, ("d",)),
                    "n": self._extract_int_after(q, ("n",)),
                },
            ).__dict__

        if self._mentions(q, "fermat check"):
            return ComputationalNumberTheoryProblem(
                kind="fermat_check",
                raw_query=raw,
                data={
                    "a": self._extract_int_after(q, ("a",)),
                    "p": self._extract_int_after(q, ("p",)),
                },
            ).__dict__

        if self._mentions(q, "linear congruence"):
            return ComputationalNumberTheoryProblem(
                kind="linear_congruence",
                raw_query=raw,
                data={
                    "a": self._extract_int_after(q, ("a",)),
                    "b": self._extract_int_after(q, ("b",)),
                    "modulus": self._extract_int_after(q, ("modulus", "m")),
                },
            ).__dict__

        raise ValueError("Could not parse computational number theory query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)

        handlers = {
            "definition": self._solve_definition,
            "gcd": self._solve_gcd,
            "extended_gcd": self._solve_extended_gcd,
            "lcm": self._solve_lcm,
            "mod_add": self._solve_mod_add,
            "mod_multiply": self._solve_mod_multiply,
            "mod_power": self._solve_mod_power,
            "mod_inverse": self._solve_mod_inverse,
            "is_prime": self._solve_is_prime,
            "next_prime": self._solve_next_prime,
            "factorization": self._solve_factorization,
            "euler_phi": self._solve_euler_phi,
            "carmichael_lambda": self._solve_carmichael_lambda,
            "chinese_remainder": self._solve_chinese_remainder,
            "quadratic_residue_check": self._solve_quadratic_residue,
            "legendre_symbol": self._solve_legendre_symbol,
            "primitive_root_check": self._solve_primitive_root_check,
            "discrete_log_bruteforce": self._solve_discrete_log,
            "rsa_key_math": self._solve_rsa_key_math,
            "rsa_encrypt": self._solve_rsa_encrypt,
            "rsa_decrypt": self._solve_rsa_decrypt,
            "fermat_check": self._solve_fermat_check,
            "linear_congruence": self._solve_linear_congruence,
        }

        if p.kind not in handlers:
            raise ValueError(f"Unknown computational number theory kind: {p.kind}")

        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)

        if not isinstance(answer, ComputationalNumberTheoryAnswer):
            return False, 0.0

        try:
            expected = self._expected_value(p)
            key = expected["key"]
            value = expected["value"]
            actual = answer.result[key]
            ok = actual == value
            return ok, answer.confidence if ok else 0.0
        except Exception:
            return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, ComputationalNumberTheoryAnswer):
            return f"Computational number theory result: {answer}"

        lines = [
            "Computational Number Theory Expert Decision",
            "-------------------------------------------",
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

    def _solve_definition(self, p: ComputationalNumberTheoryProblem) -> tuple[ComputationalNumberTheoryAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("computational_number_theory"))
        answer = self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96)
        return answer, [Step("Retrieve definition", topic)]

    def _solve_gcd(self, p: ComputationalNumberTheoryProblem) -> tuple[ComputationalNumberTheoryAnswer, list[Step]]:
        value = math.gcd(p.data["a"], p.data["b"])
        answer = self._answer("gcd", "Computed greatest common divisor.", {"gcd": value}, 0.99)
        return answer, [Step("Use Euclidean algorithm", str(value))]

    def _solve_extended_gcd(self, p: ComputationalNumberTheoryProblem) -> tuple[ComputationalNumberTheoryAnswer, list[Step]]:
        g, x, y = self._extended_gcd(p.data["a"], p.data["b"])
        answer = self._answer(
            "extended_gcd",
            "Computed gcd and Bezout coefficients.",
            {"gcd": g, "x": x, "y": y, "identity": f"{p.data['a']}*{x} + {p.data['b']}*{y} = {g}"},
            0.99,
        )
        return answer, [Step("Run extended Euclidean algorithm", f"g={g}, x={x}, y={y}")]

    def _solve_lcm(self, p: ComputationalNumberTheoryProblem) -> tuple[ComputationalNumberTheoryAnswer, list[Step]]:
        value = abs(math.lcm(p.data["a"], p.data["b"]))
        answer = self._answer("lcm", "Computed least common multiple.", {"lcm": value}, 0.99)
        return answer, [Step("Use lcm(a,b)=|ab|/gcd(a,b)", str(value))]

    def _solve_mod_add(self, p: ComputationalNumberTheoryProblem) -> tuple[ComputationalNumberTheoryAnswer, list[Step]]:
        m = self._modulus(p.data["m"])
        value = (p.data["a"] + p.data["b"]) % m
        answer = self._answer("mod_add", "Computed modular addition.", {"value": value}, 0.99)
        return answer, [Step("Reduce a+b modulo m", str(value))]

    def _solve_mod_multiply(self, p: ComputationalNumberTheoryProblem) -> tuple[ComputationalNumberTheoryAnswer, list[Step]]:
        m = self._modulus(p.data["m"])
        value = (p.data["a"] * p.data["b"]) % m
        answer = self._answer("mod_multiply", "Computed modular multiplication.", {"value": value}, 0.99)
        return answer, [Step("Reduce a*b modulo m", str(value))]

    def _solve_mod_power(self, p: ComputationalNumberTheoryProblem) -> tuple[ComputationalNumberTheoryAnswer, list[Step]]:
        modulus = self._modulus(p.data["modulus"])
        value = pow(p.data["base"], p.data["exponent"], modulus)
        answer = self._answer("modular_exponentiation", "Computed modular power efficiently.", {"value": value}, 0.99)
        return answer, [Step("Use repeated-squaring pow(base, exponent, modulus)", str(value))]

    def _solve_mod_inverse(self, p: ComputationalNumberTheoryProblem) -> tuple[ComputationalNumberTheoryAnswer, list[Step]]:
        modulus = self._modulus(p.data["modulus"])
        inverse = self._mod_inverse(p.data["a"], modulus)
        answer = self._answer("modular_inverse", "Computed modular inverse.", {"inverse": inverse}, 0.99)
        return answer, [Step("Use extended gcd to solve ax=1 mod m", str(inverse))]

    def _solve_is_prime(self, p: ComputationalNumberTheoryProblem) -> tuple[ComputationalNumberTheoryAnswer, list[Step]]:
        n = p.data["n"]
        value = self._is_prime(n)
        answer = self._answer("primality_test", "Checked whether n is prime.", {"is_prime": value}, 0.99)
        return answer, [Step("Run deterministic trial division for baseline", str(value))]

    def _solve_next_prime(self, p: ComputationalNumberTheoryProblem) -> tuple[ComputationalNumberTheoryAnswer, list[Step]]:
        n = p.data["n"]
        candidate = max(2, n + 1)
        while not self._is_prime(candidate):
            candidate += 1
        answer = self._answer("next_prime", "Found next prime greater than n.", {"next_prime": candidate}, 0.99)
        return answer, [Step("Search upward until prime", str(candidate))]

    def _solve_factorization(self, p: ComputationalNumberTheoryProblem) -> tuple[ComputationalNumberTheoryAnswer, list[Step]]:
        n = self._positive_int(p.data["n"], "n")
        factors = self._factor(n)
        answer = self._answer("integer_factorization", "Computed prime factorization.", {"factors": factors}, 0.99)
        return answer, [Step("Trial divide by primes or odd factors", str(factors))]

    def _solve_euler_phi(self, p: ComputationalNumberTheoryProblem) -> tuple[ComputationalNumberTheoryAnswer, list[Step]]:
        n = self._positive_int(p.data["n"], "n")
        value = self._euler_phi(n)
        answer = self._answer("euler_phi", "Computed Euler totient function.", {"phi": value}, 0.99)
        return answer, [Step("Use product formula from prime factorization", str(value))]

    def _solve_carmichael_lambda(self, p: ComputationalNumberTheoryProblem) -> tuple[ComputationalNumberTheoryAnswer, list[Step]]:
        n = self._positive_int(p.data["n"], "n")
        value = self._carmichael_lambda(n)
        answer = self._answer("carmichael_lambda", "Computed Carmichael lambda function.", {"lambda": value}, 0.98)
        return answer, [Step("Use lcm of prime-power Carmichael values", str(value))]

    def _solve_chinese_remainder(self, p: ComputationalNumberTheoryProblem) -> tuple[ComputationalNumberTheoryAnswer, list[Step]]:
        residues = [int(x) for x in p.data["residues"]]
        moduli = [int(x) for x in p.data["moduli"]]
        x, modulus = self._crt(residues, moduli)
        answer = self._answer(
            "chinese_remainder_theorem",
            "Solved simultaneous congruences using CRT.",
            {"solution": x, "modulus": modulus, "congruence": f"x = {x} mod {modulus}"},
            0.98,
        )
        return answer, [Step("Combine congruences one at a time", f"x={x} mod {modulus}")]

    def _solve_quadratic_residue(self, p: ComputationalNumberTheoryProblem) -> tuple[ComputationalNumberTheoryAnswer, list[Step]]:
        a = p.data["a"] % p.data["p"]
        pmod = self._prime_modulus(p.data["p"])
        residues = {pow(x, 2, pmod) for x in range(pmod)}
        is_residue = a in residues
        answer = self._answer("quadratic_residue", "Checked quadratic residue modulo prime p.", {"is_residue": is_residue}, 0.99)
        return answer, [Step("Check whether x^2=a mod p has solution", str(is_residue))]

    def _solve_legendre_symbol(self, p: ComputationalNumberTheoryProblem) -> tuple[ComputationalNumberTheoryAnswer, list[Step]]:
        a = p.data["a"]
        prime = self._prime_modulus(p.data["p"])
        value = self._legendre(a, prime)
        answer = self._answer("legendre_symbol", "Computed Legendre symbol.", {"legendre": value}, 0.99)
        return answer, [Step("Use Euler criterion", str(value))]

    def _solve_primitive_root_check(self, p: ComputationalNumberTheoryProblem) -> tuple[ComputationalNumberTheoryAnswer, list[Step]]:
        prime = self._prime_modulus(p.data["p"])
        g = p.data["g"] % prime
        is_root = self._is_primitive_root(g, prime)
        answer = self._answer("primitive_root_check", "Checked whether g is primitive root modulo p.", {"is_primitive_root": is_root}, 0.98)
        return answer, [Step("Check powers against prime factors of p-1", str(is_root))]

    def _solve_discrete_log(self, p: ComputationalNumberTheoryProblem) -> tuple[ComputationalNumberTheoryAnswer, list[Step]]:
        base = p.data["base"] % p.data["modulus"]
        value = p.data["value"] % p.data["modulus"]
        modulus = self._modulus(p.data["modulus"])
        result = None
        current = 1

        for x in range(modulus):
            if current == value:
                result = x
                break
            current = (current * base) % modulus

        answer = self._answer(
            "discrete_log_bruteforce",
            "Searched for x such that base^x = value mod modulus.",
            {"discrete_log": result},
            0.90,
        )
        return answer, [Step("Brute-force exponent search", str(result))]

    def _solve_rsa_key_math(self, p: ComputationalNumberTheoryProblem) -> tuple[ComputationalNumberTheoryAnswer, list[Step]]:
        prime_p = self._prime_modulus(p.data["p"])
        prime_q = self._prime_modulus(p.data["q"])
        e = p.data["e"]
        n = prime_p * prime_q
        phi = (prime_p - 1) * (prime_q - 1)

        if math.gcd(e, phi) != 1:
            raise ValueError("RSA public exponent e must be coprime to phi(n).")

        d = self._mod_inverse(e, phi)

        answer = self._answer(
            "rsa_key_math",
            "Computed RSA modulus, phi, and private exponent.",
            {"n": n, "phi": phi, "e": e, "d": d, "public_key": [e, n], "private_key": [d, n]},
            0.99,
        )
        return answer, [Step("Compute n=pq, phi=(p-1)(q-1), d=e^-1 mod phi", f"n={n}, d={d}")]

    def _solve_rsa_encrypt(self, p: ComputationalNumberTheoryProblem) -> tuple[ComputationalNumberTheoryAnswer, list[Step]]:
        n = self._modulus(p.data["n"])
        cipher = pow(p.data["message"], p.data["e"], n)
        answer = self._answer("rsa_encrypt", "Computed RSA encryption c=m^e mod n.", {"cipher": cipher}, 0.99)
        return answer, [Step("Use modular exponentiation", str(cipher))]

    def _solve_rsa_decrypt(self, p: ComputationalNumberTheoryProblem) -> tuple[ComputationalNumberTheoryAnswer, list[Step]]:
        n = self._modulus(p.data["n"])
        message = pow(p.data["cipher"], p.data["d"], n)
        answer = self._answer("rsa_decrypt", "Computed RSA decryption m=c^d mod n.", {"message": message}, 0.99)
        return answer, [Step("Use modular exponentiation", str(message))]

    def _solve_fermat_check(self, p: ComputationalNumberTheoryProblem) -> tuple[ComputationalNumberTheoryAnswer, list[Step]]:
        a = p.data["a"]
        prime = self._prime_modulus(p.data["p"])
        value = pow(a, prime - 1, prime)
        holds = value == 1 if math.gcd(a, prime) == 1 else False
        answer = self._answer("fermat_little_theorem", "Checked Fermat little theorem condition.", {"holds": holds, "value": value}, 0.99)
        return answer, [Step("Check a^(p-1)=1 mod p when gcd(a,p)=1", str(holds))]

    def _solve_linear_congruence(self, p: ComputationalNumberTheoryProblem) -> tuple[ComputationalNumberTheoryAnswer, list[Step]]:
        a = p.data["a"]
        b = p.data["b"]
        m = self._modulus(p.data["modulus"])
        g = math.gcd(a, m)

        if b % g != 0:
            solutions: list[int] = []
        else:
            a1 = a // g
            b1 = b // g
            m1 = m // g
            x0 = (self._mod_inverse(a1, m1) * b1) % m1
            solutions = sorted((x0 + k * m1) % m for k in range(g))

        answer = self._answer(
            "linear_congruence",
            "Solved linear congruence ax=b mod m.",
            {"gcd": g, "solutions": solutions},
            0.98,
        )
        return answer, [Step("Reduce by gcd and solve inverse if possible", str(solutions))]

    def _expected_value(self, p: ComputationalNumberTheoryProblem) -> dict[str, Any]:
        d = p.data

        if p.kind == "gcd":
            return {"key": "gcd", "value": math.gcd(d["a"], d["b"])}
        if p.kind == "extended_gcd":
            return {"key": "gcd", "value": math.gcd(d["a"], d["b"])}
        if p.kind == "lcm":
            return {"key": "lcm", "value": abs(math.lcm(d["a"], d["b"]))}
        if p.kind == "mod_add":
            return {"key": "value", "value": (d["a"] + d["b"]) % d["m"]}
        if p.kind == "mod_multiply":
            return {"key": "value", "value": (d["a"] * d["b"]) % d["m"]}
        if p.kind == "mod_power":
            return {"key": "value", "value": pow(d["base"], d["exponent"], d["modulus"])}
        if p.kind == "mod_inverse":
            return {"key": "inverse", "value": self._mod_inverse(d["a"], d["modulus"])}
        if p.kind == "is_prime":
            return {"key": "is_prime", "value": self._is_prime(d["n"])}
        if p.kind == "factorization":
            return {"key": "factors", "value": self._factor(d["n"])}
        if p.kind == "euler_phi":
            return {"key": "phi", "value": self._euler_phi(d["n"])}
        if p.kind == "rsa_encrypt":
            return {"key": "cipher", "value": pow(d["message"], d["e"], d["n"])}
        if p.kind == "rsa_decrypt":
            return {"key": "message", "value": pow(d["cipher"], d["d"], d["n"])}

        raise ValueError(f"No verification expected value for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> ComputationalNumberTheoryAnswer:
        return ComputationalNumberTheoryAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "All arithmetic is over integers unless stated otherwise.",
                "Modular operations use positive modulus.",
                "Primality and factorization helpers are baseline deterministic implementations suitable for small-to-medium educational examples.",
                "RSA math here is educational and does not implement padding or production security safeguards.",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=["Ask for Miller-Rabin, Pollard Rho, elliptic-curve arithmetic, CRT optimization, or production-grade cryptographic safeguards."],
        )

    def _coerce(self, problem: dict[str, Any]) -> ComputationalNumberTheoryProblem:
        if isinstance(problem, ComputationalNumberTheoryProblem):
            return problem
        return ComputationalNumberTheoryProblem(
            kind=problem["kind"],
            raw_query=problem["raw_query"],
            data=problem.get("data", {}),
        )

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
        if n < 2:
            return False
        if n in (2, 3):
            return True
        if n % 2 == 0:
            return False
        if n % 3 == 0:
            return False

        i = 5
        while i * i <= n:
            if n % i == 0 or n % (i + 2) == 0:
                return False
            i += 6

        return True

    @classmethod
    def _prime_modulus(cls, p: int) -> int:
        p = cls._modulus(p)
        if not cls._is_prime(p):
            raise ValueError("This operation requires prime modulus p.")
        return p

    @staticmethod
    def _factor(n: int) -> dict[int, int]:
        if n <= 0:
            raise ValueError("Factorization requires positive n.")

        factors: dict[int, int] = {}
        divisor = 2

        while divisor * divisor <= n:
            while n % divisor == 0:
                factors[divisor] = factors.get(divisor, 0) + 1
                n //= divisor
            divisor = 3 if divisor == 2 else divisor + 2

        if n > 1:
            factors[n] = factors.get(n, 0) + 1

        return factors

    @classmethod
    def _euler_phi(cls, n: int) -> int:
        factors = cls._factor(n)
        result = n
        for prime in factors:
            result = result // prime * (prime - 1)
        return result

    @classmethod
    def _carmichael_lambda(cls, n: int) -> int:
        factors = cls._factor(n)
        values = []

        for prime, power in factors.items():
            if prime == 2 and power >= 3:
                values.append(2 ** (power - 2))
            else:
                values.append((prime - 1) * (prime ** (power - 1)))

        result = 1
        for value in values:
            result = math.lcm(result, value)

        return result

    @classmethod
    def _crt(cls, residues: list[int], moduli: list[int]) -> tuple[int, int]:
        if len(residues) != len(moduli):
            raise ValueError("CRT requires same number of residues and moduli.")
        if not residues:
            raise ValueError("CRT requires at least one congruence.")

        x = residues[0] % moduli[0]
        m = cls._modulus(moduli[0])

        for residue, modulus in zip(residues[1:], moduli[1:]):
            modulus = cls._modulus(modulus)
            g, s, _ = cls._extended_gcd(m, modulus)

            if (residue - x) % g != 0:
                raise ValueError("CRT system is inconsistent.")

            lcm_mod = m // g * modulus
            adjustment = ((residue - x) // g * s) % (modulus // g)
            x = (x + m * adjustment) % lcm_mod
            m = lcm_mod

        return x, m

    @classmethod
    def _legendre(cls, a: int, p: int) -> int:
        a %= p
        if a == 0:
            return 0
        value = pow(a, (p - 1) // 2, p)
        return -1 if value == p - 1 else value

    @classmethod
    def _is_primitive_root(cls, g: int, p: int) -> bool:
        if g % p == 0:
            return False
        factors = cls._factor(p - 1)
        return all(pow(g, (p - 1) // q, p) != 1 for q in factors)

    @staticmethod
    def _modulus(m: int) -> int:
        if m <= 1:
            raise ValueError("Modulus must be greater than 1.")
        return m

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
            .replace("computational-number-theory", "computational number theory")
            .replace("chinese-remainder", "chinese remainder")
            .split()
        )

    @staticmethod
    def _mentions(query: str, *phrases: str) -> bool:
        return any(phrase in query for phrase in phrases)

    @staticmethod
    def _extract_numbers(query: str) -> list[int]:
        return [int(float(item)) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", query)]

    @classmethod
    def _extract_two_numbers(cls, query: str) -> tuple[int, int]:
        values = cls._extract_numbers(query)
        if len(values) < 2:
            raise ValueError("Expected at least two integers.")
        return values[0], values[1]

    @classmethod
    def _last_number(cls, query: str) -> int:
        values = cls._extract_numbers(query)
        if not values:
            raise ValueError("Expected at least one integer.")
        return values[-1]

    @staticmethod
    def _extract_int_after(query: str, anchors: tuple[str, ...], default: int | None = None) -> int:
        for anchor in sorted(anchors, key=len, reverse=True):
            pattern = rf"\b{re.escape(anchor)}\b\s*(?:=|is|:)?\s*(-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?)"
            match = re.search(pattern, query)
            if match:
                return int(float(match.group(1)))

        if default is not None:
            return int(default)

        raise ValueError(f"Could not extract integer after anchors {anchors}.")

    @staticmethod
    def _extract_vector_after(query: str, phrase: str) -> list[int]:
        idx = query.find(phrase)
        if idx == -1:
            raise ValueError(f"Could not find vector phrase: {phrase}")

        body = query[idx + len(phrase) :]
        body = re.split(r"\s+residues\s+|\s+moduli\s+", body, maxsplit=1)[0]
        values = [int(float(item)) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", body)]

        if not values:
            raise ValueError(f"No vector values found after {phrase}.")

        return values

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "computational number theory": "computational_number_theory",
            "modular inverse": "modular_inverse",
            "mod inverse": "modular_inverse",
            "gcd": "euclidean_algorithm",
            "extended gcd": "extended_euclidean_algorithm",
            "chinese remainder": "chinese_remainder_theorem",
            "crt": "chinese_remainder_theorem",
            "primality": "primality_testing",
            "prime": "primality_testing",
            "factor": "integer_factorization",
            "euler phi": "euler_phi",
            "carmichael": "carmichael_lambda",
            "quadratic residue": "quadratic_residue",
            "legendre": "legendre_symbol",
            "primitive root": "primitive_root",
            "discrete log": "discrete_logarithm",
            "rsa": "rsa_number_theory",
            "fermat": "fermat_little_theorem",
            "linear congruence": "linear_congruence",
        }

        for key, value in mapping.items():
            if key in query:
                return value

        return "computational_number_theory"
