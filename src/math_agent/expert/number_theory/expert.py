"""Number theory expert with parse/solve/verify/explain pipeline."""

from __future__ import annotations

import re
from typing import Any

from ...core.number_theory import NumberTheory
from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


class NumberTheoryExpert(ExpertModule):
    """Expert for integer arithmetic, primality, and modular operations."""

    name = "number_theory"
    description = (
        "Handles gcd/lcm, primality, factorization, prime ranges, modular power, "
        "and modular inverses."
    )

    def __init__(self, memory=None) -> None:
        super().__init__(memory=memory)
        self.kernel = NumberTheory()

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "gcd of 48 and 36",
            "lcm of 12 and 18",
            "is 97 prime",
            "next prime after 100",
            "factorize 360",
            "primes up to 20",
            "mod pow 7 128 13",
            "mod inverse 3 mod 11",
        ]

    def can_handle(self, query: str) -> float:
        q = query.lower()
        if re.search(r"\b(gcd|lcm|prime|factor|mod|inverse|diophantine)\b", q):
            return 0.9
        if re.search(r"\b(number theory|modular arithmetic)\b", q):
            return 0.85
        return 0.0

    def parse(self, query: str) -> dict[str, Any]:
        q = query.strip()
        low = q.lower()

        m = re.search(r"gcd\D+(-?\d+)\D+(-?\d+)", low)
        if m:
            return {"kind": "gcd", "args": [int(m.group(1)), int(m.group(2))]}

        m = re.search(r"lcm\D+(-?\d+)\D+(-?\d+)", low)
        if m:
            return {"kind": "lcm", "args": [int(m.group(1)), int(m.group(2))]}

        m = re.search(r"(?:is\s+)?(-?\d+)\s+prime", low)
        if m:
            return {"kind": "is_prime", "args": [int(m.group(1))]}

        m = re.search(r"next\s+prime\s+(?:after\s+)?(-?\d+)", low)
        if m:
            return {"kind": "next_prime", "args": [int(m.group(1))]}

        m = re.search(r"(?:factorize|factorise|factor)\s+(-?\d+)", low)
        if m:
            return {"kind": "factorize", "args": [int(m.group(1))]}

        m = re.search(r"primes\s+(?:up\s+to|<=?)\s*(-?\d+)", low)
        if m:
            return {"kind": "primes_up_to", "args": [int(m.group(1))]}

        m = re.search(
            r"(?:mod\s*pow|pow\s*mod|modular\s*power)\D+(-?\d+)\D+(-?\d+)\D+(-?\d+)",
            low,
        )
        if m:
            return {
                "kind": "mod_pow",
                "args": [int(m.group(1)), int(m.group(2)), int(m.group(3))],
            }

        m = re.search(r"mod\s*inverse\D+(-?\d+)\D+(-?\d+)", low)
        if m:
            return {"kind": "mod_inverse", "args": [int(m.group(1)), int(m.group(2))]}

        raise ValueError("Could not parse number theory query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        kind = problem["kind"]

        if kind == "gcd":
            a, b = problem["args"]
            ans = self.kernel.gcd(a, b)
            return ans, [Step("Compute gcd", f"gcd({a}, {b}) = {ans}")]

        if kind == "lcm":
            a, b = problem["args"]
            g = self.kernel.gcd(a, b)
            ans = self.kernel.lcm(a, b)
            return ans, [
                Step("Compute gcd", f"gcd({a}, {b}) = {g}"),
                Step("Apply formula", f"lcm({a}, {b}) = |{a}*{b}|/{g} = {ans}"),
            ]

        if kind == "is_prime":
            (n,) = problem["args"]
            ans = self.kernel.is_prime(n)
            verdict = "prime" if ans else "composite"
            return ans, [Step("Primality test", f"{n} is {verdict}")]

        if kind == "next_prime":
            (n,) = problem["args"]
            ans = self.kernel.next_prime(n)
            return ans, [Step("Find next prime", f"nextprime({n}) = {ans}")]

        if kind == "factorize":
            (n,) = problem["args"]
            ans = self.kernel.factorize(n)
            decomposition = " * ".join(f"{p}^{e}" for p, e in ans.items()) if ans else str(n)
            return ans, [Step("Prime factorization", f"{n} = {decomposition}")]

        if kind == "primes_up_to":
            (n,) = problem["args"]
            ans = self.kernel.primes_up_to(n)
            return ans, [Step("Enumerate primes", f"primes <= {n}: {ans}")]

        if kind == "mod_pow":
            base, exponent, modulus = problem["args"]
            if modulus == 0:
                raise ZeroDivisionError("modulus must be non-zero")
            ans = self.kernel.mod_pow(base, exponent, modulus)
            return ans, [Step("Modular exponentiation", f"({base}^{exponent}) mod {modulus} = {ans}")]

        if kind == "mod_inverse":
            a, modulus = problem["args"]
            if modulus == 0:
                raise ZeroDivisionError("modulus must be non-zero")
            ans = self.kernel.mod_inverse(a, modulus)
            return ans, [Step("Modular inverse", f"{a}^-1 mod {modulus} = {ans}")]

        raise ValueError(f"Unknown number theory problem kind: {kind}")

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        kind = problem["kind"]
        try:
            if kind == "gcd":
                a, b = problem["args"]
                ok = self.kernel.gcd(a, b) == answer
                return ok, 1.0 if ok else 0.0
            if kind == "lcm":
                a, b = problem["args"]
                ok = self.kernel.lcm(a, b) == answer
                return ok, 1.0 if ok else 0.0
            if kind == "is_prime":
                (n,) = problem["args"]
                ok = self.kernel.is_prime(n) == answer
                return ok, 1.0 if ok else 0.0
            if kind == "next_prime":
                (n,) = problem["args"]
                ok = self.kernel.next_prime(n) == answer
                return ok, 1.0 if ok else 0.0
            if kind == "factorize":
                (n,) = problem["args"]
                factors = self.kernel.factorize(n)
                ok = factors == answer
                return ok, 1.0 if ok else 0.0
            if kind == "primes_up_to":
                (n,) = problem["args"]
                ok = self.kernel.primes_up_to(n) == answer
                return ok, 1.0 if ok else 0.0
            if kind == "mod_pow":
                base, exponent, modulus = problem["args"]
                ok = pow(base, exponent, modulus) == answer
                return ok, 1.0 if ok else 0.0
            if kind == "mod_inverse":
                a, modulus = problem["args"]
                ok = (a * answer) % modulus == 1
                return ok, 1.0 if ok else 0.0
        except Exception:
            return False, 0.0
        return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        lines = ["I solved this using number theory operations and validated the result:"]
        for index, step in enumerate(steps, 1):
            lines.append(f"  {index}. {step}")
        lines.append(f"Answer: {answer}")
        return "\n".join(lines)

    def relevant_knowledge(self, problem: dict[str, Any]) -> list[str]:
        return notes_for(problem["kind"])


class ElementaryNumberTheoryExpert(NumberTheoryExpert):
    name = "elementary_number_theory"
    description = "Elementary number theory over integers, divisibility, and primes."


class AnalyticNumberTheoryExpert(NumberTheoryExpert):
    name = "analytic_number_theory"
    description = "Analytic number theory interface over core integer tools."


class AlgebraicNumberTheoryExpert(NumberTheoryExpert):
    name = "algebraic_number_theory"
    description = "Algebraic number theory interface over core integer tools."


class GeometricNumberTheoryExpert(NumberTheoryExpert):
    name = "geometric_number_theory"
    description = "Geometric number theory interface over core integer tools."


class ComputationalNumberTheoryExpert(NumberTheoryExpert):
    name = "computational_number_theory"
    description = "Computational number theory using algorithmic integer methods."


class PrimeNumberTheoryExpert(NumberTheoryExpert):
    name = "prime_number_theory"
    description = "Prime-focused number theory expert."


class ModularArithmeticExpert(NumberTheoryExpert):
    name = "modular_arithmetic"
    description = "Modular arithmetic expert for residue classes and inverses."


class DiophantineEquationsExpert(NumberTheoryExpert):
    name = "diophantine_equations"
    description = "Integer equation solving interface using number theory primitives."
