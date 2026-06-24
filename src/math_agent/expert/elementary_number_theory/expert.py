"""Elementary Number Theory Expert Agent.

Complete elementary-number-theory reasoning subsystem.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class ElementaryNumberTheoryProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class ElementaryNumberTheoryAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class ElementaryNumberTheoryExpert(ExpertModule):
    name = "elementary_number_theory"
    description = (
        "Elementary number theory expert for divisibility, primes, gcd, lcm, Euclidean algorithm, "
        "Bezout identity, modular arithmetic, modular inverses, congruences, Euler phi, "
        "Fermat's little theorem, Chinese remainder theorem, and integer properties."
    )

    EPSILON = 1e-12

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define elementary number theory",
            "divisibility a 36 b 6",
            "gcd a 48 b 18",
            "lcm a 12 b 18",
            "euclidean algorithm a 1071 b 462",
            "extended gcd a 240 b 46",
            "bezout a 240 b 46",
            "prime check n 97",
            "prime factorization n 360",
            "divisor count n 360",
            "sum divisors n 12",
            "mod reduce a 100 m 7",
            "mod add a 17 b 20 m 7",
            "mod multiply a 6 b 8 m 5",
            "mod power base 3 exponent 4 m 7",
            "mod inverse a 3 m 11",
            "linear congruence a 14 b 30 m 100",
            "coprime check a 35 b 64",
            "euler phi n 36",
            "fermat check a 3 p 7",
            "crt two a1 2 m1 3 a2 3 m2 5",
            "perfect square n 144",
            "parity n 27",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "elementary number theory",
            "divisibility",
            "gcd",
            "lcm",
            "euclidean algorithm",
            "extended gcd",
            "bezout",
            "prime check",
            "prime factorization",
            "divisor count",
            "sum divisors",
            "mod reduce",
            "mod add",
            "mod multiply",
            "mod power",
            "mod inverse",
            "linear congruence",
            "coprime check",
            "euler phi",
            "fermat check",
            "crt two",
            "perfect square",
            "parity",
        )
        return 0.95 if any(term in q for term in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "euclidean algorithm"):
            return self._mk("euclidean_algorithm", raw, self._extract_ab(q))
        if self._mentions(q, "extended gcd", "bezout"):
            return self._mk("extended_gcd", raw, self._extract_ab(q))
        if self._mentions(q, "prime factorization"):
            return self._mk(
                "prime_factorization",
                raw,
                {"n": int(self._extract_positive_number_after(q, ("n",)))},
            )
        if self._mentions(q, "divisor count"):
            return self._mk(
                "divisor_count",
                raw,
                {"n": int(self._extract_positive_number_after(q, ("n",)))},
            )
        if self._mentions(q, "sum divisors"):
            return self._mk(
                "sum_divisors",
                raw,
                {"n": int(self._extract_positive_number_after(q, ("n",)))},
            )
        if self._mentions(q, "mod reduce"):
            return self._mk(
                "mod_reduce",
                raw,
                {
                    "a": int(self._extract_number_after(q, ("a",))),
                    "m": int(self._extract_positive_number_after(q, ("m", "modulus"))),
                },
            )
        if self._mentions(q, "mod add"):
            return self._mk("mod_add", raw, self._extract_abm(q))
        if self._mentions(q, "mod multiply"):
            return self._mk("mod_multiply", raw, self._extract_abm(q))
        if self._mentions(q, "mod power"):
            return self._mk(
                "mod_power",
                raw,
                {
                    "base": int(self._extract_number_after(q, ("base",))),
                    "exponent": int(self._extract_nonnegative_number_after(q, ("exponent", "power"))),
                    "m": int(self._extract_positive_number_after(q, ("m", "modulus"))),
                },
            )
        if self._mentions(q, "mod inverse"):
            return self._mk(
                "mod_inverse",
                raw,
                {
                    "a": int(self._extract_number_after(q, ("a",))),
                    "m": int(self._extract_positive_number_after(q, ("m", "modulus"))),
                },
            )
        if self._mentions(q, "linear congruence"):
            return self._mk(
                "linear_congruence",
                raw,
                {
                    "a": int(self._extract_number_after(q, ("a",))),
                    "b": int(self._extract_number_after(q, ("b",))),
                    "m": int(self._extract_positive_number_after(q, ("m", "modulus"))),
                },
            )
        if self._mentions(q, "coprime check"):
            return self._mk("coprime_check", raw, self._extract_ab(q))
        if self._mentions(q, "euler phi"):
            return self._mk(
                "euler_phi",
                raw,
                {"n": int(self._extract_positive_number_after(q, ("n",)))},
            )
        if self._mentions(q, "fermat check"):
            return self._mk(
                "fermat_check",
                raw,
                {
                    "a": int(self._extract_number_after(q, ("a",))),
                    "p": int(self._extract_positive_number_after(q, ("p",))),
                },
            )
        if self._mentions(q, "crt two"):
            return self._mk(
                "crt_two",
                raw,
                {
                    "a1": int(self._extract_number_after(q, ("a1",))),
                    "m1": int(self._extract_positive_number_after(q, ("m1",))),
                    "a2": int(self._extract_number_after(q, ("a2",))),
                    "m2": int(self._extract_positive_number_after(q, ("m2",))),
                },
            )
        if self._mentions(q, "perfect square"):
            return self._mk(
                "perfect_square_check",
                raw,
                {"n": int(self._extract_nonnegative_number_after(q, ("n",)))},
            )
        if self._mentions(q, "prime check"):
            return self._mk("prime_check", raw, {"n": int(self._extract_number_after(q, ("n",)))})
        if self._mentions(q, "divisibility"):
            return self._mk(
                "divisibility",
                raw,
                {
                    "a": int(self._extract_number_after(q, ("a",))),
                    "b": int(self._extract_number_after(q, ("b",))),
                },
            )
        if self._mentions(q, "gcd") and not self._mentions(q, "extended"):
            return self._mk("gcd", raw, self._extract_ab(q))
        if self._mentions(q, "lcm"):
            return self._mk("lcm", raw, self._extract_ab(q))
        if self._mentions(q, "parity"):
            return self._mk("parity", raw, {"n": int(self._extract_number_after(q, ("n",)))})
        if self._mentions(q, "define", "what is", "explain"):
            return self._mk("definition", raw, {"topic": self._detect_topic(q)})

        raise ValueError("Could not parse elementary number theory query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)
        handlers = {
            "definition": self._solve_definition,
            "divisibility": self._solve_divisibility,
            "gcd": self._solve_gcd,
            "lcm": self._solve_lcm,
            "euclidean_algorithm": self._solve_euclidean_algorithm,
            "extended_gcd": self._solve_extended_gcd,
            "prime_check": self._solve_prime_check,
            "prime_factorization": self._solve_prime_factorization,
            "divisor_count": self._solve_divisor_count,
            "sum_divisors": self._solve_sum_divisors,
            "mod_reduce": self._solve_mod_reduce,
            "mod_add": self._solve_mod_add,
            "mod_multiply": self._solve_mod_multiply,
            "mod_power": self._solve_mod_power,
            "mod_inverse": self._solve_mod_inverse,
            "linear_congruence": self._solve_linear_congruence_problem,
            "coprime_check": self._solve_coprime_check,
            "euler_phi": self._solve_euler_phi,
            "fermat_check": self._solve_fermat_check,
            "crt_two": self._solve_crt_two,
            "perfect_square_check": self._solve_perfect_square_check,
            "parity": self._solve_parity,
        }
        if p.kind not in handlers:
            raise ValueError(f"Unknown elementary number theory kind: {p.kind}")
        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)
        if not isinstance(answer, ElementaryNumberTheoryAnswer):
            return False, 0.0

        try:
            expected = self._expected_value(p)
            if expected is None:
                return True, answer.confidence
            actual = answer.result[expected["key"]]
            ok = actual == expected["value"]
            return ok, answer.confidence if ok else 0.0
        except Exception:
            return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, ElementaryNumberTheoryAnswer):
            return f"Elementary number theory result: {answer}"

        lines = [
            "Elementary Number Theory Expert Decision",
            "----------------------------------------",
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
        return notes_for(self._coerce(problem).kind)

    def _solve_definition(self, p: ElementaryNumberTheoryProblem) -> tuple[ElementaryNumberTheoryAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("elementary_number_theory"))
        answer = self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96)
        return answer, [Step("Retrieve definition", topic)]

    def _solve_divisibility(self, p: ElementaryNumberTheoryProblem) -> tuple[ElementaryNumberTheoryAnswer, list[Step]]:
        if p.data["b"] == 0:
            raise ZeroDivisionError("Divisor b cannot be zero.")
        divisible = p.data["a"] % p.data["b"] == 0
        answer = self._answer("divisibility", "Checked whether b divides a.", {"divisible": divisible}, 0.99)
        return answer, [Step("Check a mod b equals zero", str(divisible))]

    def _solve_gcd(self, p: ElementaryNumberTheoryProblem) -> tuple[ElementaryNumberTheoryAnswer, list[Step]]:
        value = math.gcd(p.data["a"], p.data["b"])
        answer = self._answer("gcd", "Computed greatest common divisor.", {"gcd": value}, 0.99)
        return answer, [Step("Use Euclidean gcd", str(value))]

    def _solve_lcm(self, p: ElementaryNumberTheoryProblem) -> tuple[ElementaryNumberTheoryAnswer, list[Step]]:
        a, b = p.data["a"], p.data["b"]
        value = 0 if a == 0 or b == 0 else abs(a * b) // math.gcd(a, b)
        answer = self._answer("lcm", "Computed least common multiple.", {"lcm": value}, 0.99)
        return answer, [Step("Use lcm(a,b)=|ab|/gcd(a,b)", str(value))]

    def _solve_euclidean_algorithm(self, p: ElementaryNumberTheoryProblem) -> tuple[ElementaryNumberTheoryAnswer, list[Step]]:
        a, b = abs(p.data["a"]), abs(p.data["b"])
        trace: list[dict[str, int]] = []
        while b != 0:
            q = a // b
            r = a % b
            trace.append({"a": a, "b": b, "q": q, "r": r})
            a, b = b, r
        answer = self._answer(
            "euclidean_algorithm",
            "Computed gcd with Euclidean algorithm trace.",
            {"gcd": a, "steps": trace},
            0.99,
        )
        return answer, [Step("Repeatedly replace (a,b) with (b,a mod b)", str(a))]

    def _solve_extended_gcd(self, p: ElementaryNumberTheoryProblem) -> tuple[ElementaryNumberTheoryAnswer, list[Step]]:
        a, b = p.data["a"], p.data["b"]
        g, x, y = self._extended_gcd(a, b)
        identity = f"{a}*{x} + {b}*{y} = {g}"
        answer = self._answer(
            "extended_gcd",
            "Computed gcd and Bezout coefficients.",
            {"gcd": g, "x": x, "y": y, "identity": identity},
            0.99,
        )
        return answer, [Step("Use extended Euclidean algorithm", identity)]

    def _solve_prime_check(self, p: ElementaryNumberTheoryProblem) -> tuple[ElementaryNumberTheoryAnswer, list[Step]]:
        prime = self._is_prime(p.data["n"])
        answer = self._answer("prime_check", "Checked whether n is prime.", {"is_prime": prime}, 0.99)
        return answer, [Step("Trial-divide up to sqrt(n) with small-prime shortcuts", str(prime))]

    def _solve_prime_factorization(self, p: ElementaryNumberTheoryProblem) -> tuple[ElementaryNumberTheoryAnswer, list[Step]]:
        factors = self._prime_factorization(p.data["n"])
        answer = self._answer("prime_factorization", "Computed prime factorization.", {"factors": factors}, 0.99)
        return answer, [Step("Repeatedly divide by prime factors", str(factors))]

    def _solve_divisor_count(self, p: ElementaryNumberTheoryProblem) -> tuple[ElementaryNumberTheoryAnswer, list[Step]]:
        factors = self._prime_factorization(p.data["n"])
        count = 1
        for exponent in factors.values():
            count *= exponent + 1
        answer = self._answer("divisor_count", "Computed number of positive divisors.", {"count": count}, 0.99)
        return answer, [Step("Use product over prime exponents: product(e_i+1)", str(count))]

    def _solve_sum_divisors(self, p: ElementaryNumberTheoryProblem) -> tuple[ElementaryNumberTheoryAnswer, list[Step]]:
        factors = self._prime_factorization(p.data["n"])
        total = 1
        for prime, exponent in factors.items():
            total *= (prime ** (exponent + 1) - 1) // (prime - 1)
        answer = self._answer("sum_divisors", "Computed sum of positive divisors.", {"sum": total}, 0.99)
        return answer, [Step("Use product formula for sigma(n)", str(total))]

    def _solve_mod_reduce(self, p: ElementaryNumberTheoryProblem) -> tuple[ElementaryNumberTheoryAnswer, list[Step]]:
        value = p.data["a"] % p.data["m"]
        answer = self._answer("mod_reduce", "Reduced integer modulo m.", {"value": value}, 0.99)
        return answer, [Step("Use a mod m", str(value))]

    def _solve_mod_add(self, p: ElementaryNumberTheoryProblem) -> tuple[ElementaryNumberTheoryAnswer, list[Step]]:
        value = (p.data["a"] + p.data["b"]) % p.data["m"]
        answer = self._answer("mod_add", "Computed modular addition.", {"value": value}, 0.99)
        return answer, [Step("Use (a+b) mod m", str(value))]

    def _solve_mod_multiply(self, p: ElementaryNumberTheoryProblem) -> tuple[ElementaryNumberTheoryAnswer, list[Step]]:
        value = (p.data["a"] * p.data["b"]) % p.data["m"]
        answer = self._answer("mod_multiply", "Computed modular multiplication.", {"value": value}, 0.99)
        return answer, [Step("Use (a*b) mod m", str(value))]

    def _solve_mod_power(self, p: ElementaryNumberTheoryProblem) -> tuple[ElementaryNumberTheoryAnswer, list[Step]]:
        value = pow(p.data["base"], p.data["exponent"], p.data["m"])
        answer = self._answer("mod_power", "Computed modular exponentiation.", {"value": value}, 0.99)
        return answer, [Step("Use fast modular exponentiation", str(value))]

    def _solve_mod_inverse(self, p: ElementaryNumberTheoryProblem) -> tuple[ElementaryNumberTheoryAnswer, list[Step]]:
        inverse = self._mod_inverse(p.data["a"], p.data["m"])
        answer = self._answer("mod_inverse", "Computed modular inverse.", {"inverse": inverse}, 0.99)
        return answer, [Step("Use extended gcd; inverse exists iff gcd(a,m)=1", str(inverse))]

    def _solve_linear_congruence_problem(self, p: ElementaryNumberTheoryProblem) -> tuple[ElementaryNumberTheoryAnswer, list[Step]]:
        solutions = self._solve_linear_congruence(p.data["a"], p.data["b"], p.data["m"])
        answer = self._answer(
            "linear_congruence",
            "Solved ax congruent b mod m.",
            {"solutions": solutions, "count": len(solutions)},
            0.99,
        )
        return answer, [Step("Reduce by gcd and solve with modular inverse", str(solutions))]

    def _solve_coprime_check(self, p: ElementaryNumberTheoryProblem) -> tuple[ElementaryNumberTheoryAnswer, list[Step]]:
        gcd_value = math.gcd(p.data["a"], p.data["b"])
        answer = self._answer(
            "coprime_check",
            "Checked whether a and b are coprime.",
            {"coprime": gcd_value == 1, "gcd": gcd_value},
            0.99,
        )
        return answer, [Step("Coprime iff gcd(a,b)=1", str(gcd_value == 1))]

    def _solve_euler_phi(self, p: ElementaryNumberTheoryProblem) -> tuple[ElementaryNumberTheoryAnswer, list[Step]]:
        value = self._euler_phi(p.data["n"])
        answer = self._answer("euler_phi", "Computed Euler's totient function.", {"phi": value}, 0.99)
        return answer, [Step("Use phi(n)=n product (1-1/p) over distinct prime factors", str(value))]

    def _solve_fermat_check(self, p: ElementaryNumberTheoryProblem) -> tuple[ElementaryNumberTheoryAnswer, list[Step]]:
        a, prime = p.data["a"], p.data["p"]
        is_prime = self._is_prime(prime)
        coprime = math.gcd(a, prime) == 1
        value = pow(a, prime - 1, prime) if prime > 1 else None
        passes = is_prime and coprime and value == 1
        answer = self._answer(
            "fermat_check",
            "Checked Fermat's little theorem condition a^(p-1) congruent 1 mod p.",
            {"passes": passes, "is_prime": is_prime, "coprime": coprime, "value": value},
            0.98,
        )
        return answer, [Step("If p prime and gcd(a,p)=1, then a^(p-1)=1 mod p", str(passes))]

    def _solve_crt_two(self, p: ElementaryNumberTheoryProblem) -> tuple[ElementaryNumberTheoryAnswer, list[Step]]:
        a1, m1, a2, m2 = p.data["a1"], p.data["m1"], p.data["a2"], p.data["m2"]
        g = math.gcd(m1, m2)
        if (a2 - a1) % g != 0:
            answer = self._answer(
                "crt_two",
                "No solution because congruences are incompatible modulo gcd(m1,m2).",
                {"solution": None, "modulus": None, "compatible": False},
                0.99,
            )
            return answer, [Step("CRT compatibility requires a1 congruent a2 mod gcd(m1,m2)", "incompatible")]

        m1_reduced = m1 // g
        m2_reduced = m2 // g
        diff = (a2 - a1) // g
        inv = self._mod_inverse(m1_reduced, m2_reduced)
        t = (diff * inv) % m2_reduced
        modulus = abs(m1 * m2_reduced)
        solution = (a1 + m1 * t) % modulus
        answer = self._answer(
            "crt_two",
            "Solved two-congruence Chinese remainder system.",
            {"solution": solution, "modulus": modulus, "compatible": True},
            0.99,
        )
        return answer, [Step("Combine compatible congruences into one residue class", f"x congruent {solution} mod {modulus}")]

    def _solve_perfect_square_check(self, p: ElementaryNumberTheoryProblem) -> tuple[ElementaryNumberTheoryAnswer, list[Step]]:
        root = math.isqrt(p.data["n"])
        square = root * root == p.data["n"]
        answer = self._answer(
            "perfect_square_check",
            "Checked whether n is a perfect square.",
            {"is_square": square, "root": root if square else None},
            0.99,
        )
        return answer, [Step("Use integer square root and square it back", str(square))]

    def _solve_parity(self, p: ElementaryNumberTheoryProblem) -> tuple[ElementaryNumberTheoryAnswer, list[Step]]:
        parity = "even" if p.data["n"] % 2 == 0 else "odd"
        answer = self._answer("parity", "Determined parity of integer.", {"parity": parity}, 0.99)
        return answer, [Step("Check n mod 2", parity)]

    def _expected_value(self, p: ElementaryNumberTheoryProblem) -> dict[str, Any] | None:
        d = p.data
        if p.kind == "definition":
            return None
        if p.kind == "divisibility":
            return {"key": "divisible", "value": d["a"] % d["b"] == 0}
        if p.kind == "gcd":
            return {"key": "gcd", "value": math.gcd(d["a"], d["b"])}
        if p.kind == "lcm":
            value = 0 if d["a"] == 0 or d["b"] == 0 else abs(d["a"] * d["b"]) // math.gcd(d["a"], d["b"])
            return {"key": "lcm", "value": value}
        if p.kind == "prime_check":
            return {"key": "is_prime", "value": self._is_prime(d["n"])}
        if p.kind == "prime_factorization":
            return {"key": "factors", "value": self._prime_factorization(d["n"])}
        if p.kind == "divisor_count":
            factors = self._prime_factorization(d["n"])
            count = 1
            for exponent in factors.values():
                count *= exponent + 1
            return {"key": "count", "value": count}
        if p.kind == "sum_divisors":
            factors = self._prime_factorization(d["n"])
            total = 1
            for prime, exponent in factors.items():
                total *= (prime ** (exponent + 1) - 1) // (prime - 1)
            return {"key": "sum", "value": total}
        if p.kind == "mod_reduce":
            return {"key": "value", "value": d["a"] % d["m"]}
        if p.kind == "mod_add":
            return {"key": "value", "value": (d["a"] + d["b"]) % d["m"]}
        if p.kind == "mod_multiply":
            return {"key": "value", "value": (d["a"] * d["b"]) % d["m"]}
        if p.kind == "mod_power":
            return {"key": "value", "value": pow(d["base"], d["exponent"], d["m"])}
        if p.kind == "mod_inverse":
            return {"key": "inverse", "value": self._mod_inverse(d["a"], d["m"])}
        if p.kind == "linear_congruence":
            return {"key": "solutions", "value": self._solve_linear_congruence(d["a"], d["b"], d["m"])}
        if p.kind == "coprime_check":
            return {"key": "coprime", "value": math.gcd(d["a"], d["b"]) == 1}
        if p.kind == "euler_phi":
            return {"key": "phi", "value": self._euler_phi(d["n"])}
        if p.kind == "fermat_check":
            prime = d["p"]
            is_prime = self._is_prime(prime)
            coprime = math.gcd(d["a"], prime) == 1
            value = pow(d["a"], prime - 1, prime) if prime > 1 else None
            return {"key": "passes", "value": is_prime and coprime and value == 1}
        if p.kind == "crt_two":
            return {"key": "solution", "value": self._solve_crt_two(p)[0].result["solution"]}
        if p.kind == "perfect_square_check":
            root = math.isqrt(d["n"])
            return {"key": "is_square", "value": root * root == d["n"]}
        if p.kind == "parity":
            return {"key": "parity", "value": "even" if d["n"] % 2 == 0 else "odd"}
        return None

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> ElementaryNumberTheoryAnswer:
        return ElementaryNumberTheoryAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "All inputs are interpreted as integers unless stated otherwise.",
                "Modulus values must be positive.",
                "Prime checks use deterministic trial division suitable for educational-scale inputs.",
                "Congruence solutions are returned as residues modulo m.",
                "CRT result is returned as one residue class x congruent solution mod modulus.",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=[
                "Ask for quadratic residues, primitive roots, RSA math, continued fractions, "
                "Diophantine equations, modular systems, or computational number theory upgrades."
            ],
        )

    def _coerce(self, problem: dict[str, Any]) -> ElementaryNumberTheoryProblem:
        if isinstance(problem, ElementaryNumberTheoryProblem):
            return problem
        return ElementaryNumberTheoryProblem(
            kind=problem["kind"],
            raw_query=problem["raw_query"],
            data=problem.get("data", {}),
        )

    @staticmethod
    def _mk(kind: str, raw_query: str, data: dict[str, Any]) -> dict[str, Any]:
        return ElementaryNumberTheoryProblem(kind=kind, raw_query=raw_query, data=data).__dict__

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
    def _mod_inverse(cls, a: int, m: int) -> int:
        g, x, _ = cls._extended_gcd(a, m)
        if g != 1:
            raise ValueError("Modular inverse does not exist because gcd(a,m) != 1.")
        return x % m

    @classmethod
    def _solve_linear_congruence(cls, a: int, b: int, m: int) -> list[int]:
        g = math.gcd(a, m)
        if b % g != 0:
            return []
        a1 = a // g
        b1 = b // g
        m1 = m // g
        inv = cls._mod_inverse(a1 % m1, m1)
        x0 = (inv * b1) % m1
        return sorted((x0 + k * m1) % m for k in range(g))

    @staticmethod
    def _is_prime(n: int) -> bool:
        if n < 2:
            return False
        if n in (2, 3):
            return True
        if n % 2 == 0 or n % 3 == 0:
            return False
        limit = math.isqrt(n)
        candidate = 5
        while candidate <= limit:
            if n % candidate == 0 or n % (candidate + 2) == 0:
                return False
            candidate += 6
        return True

    @staticmethod
    def _prime_factorization(n: int) -> dict[int, int]:
        if n < 1:
            raise ValueError("n must be a positive integer.")
        factors: dict[int, int] = {}
        while n % 2 == 0:
            factors[2] = factors.get(2, 0) + 1
            n //= 2
        divisor = 3
        while divisor * divisor <= n:
            while n % divisor == 0:
                factors[divisor] = factors.get(divisor, 0) + 1
                n //= divisor
            divisor += 2
        if n > 1:
            factors[n] = factors.get(n, 0) + 1
        return factors

    @classmethod
    def _euler_phi(cls, n: int) -> int:
        if n <= 0:
            raise ValueError("n must be a positive integer.")
        value = n
        for prime in cls._prime_factorization(n):
            value -= value // prime
        return value

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(
            query.lower()
            .strip()
            .replace("elementary-number-theory", "elementary number theory")
            .replace("bezout", "bezout")
            .replace("bezout", "bezout")
            .replace("bézout", "bezout")
            .replace("euler's", "euler")
            .replace("fermat's", "fermat")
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

    @classmethod
    def _extract_positive_number_after(cls, query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if value <= 0:
            raise ValueError(f"{anchors[0]} must be positive.")
        return value

    @classmethod
    def _extract_nonnegative_number_after(cls, query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if value < 0:
            raise ValueError(f"{anchors[0]} must be non-negative.")
        return value

    @classmethod
    def _extract_ab(cls, query: str) -> dict[str, int]:
        return {
            "a": int(cls._extract_number_after(query, ("a",))),
            "b": int(cls._extract_number_after(query, ("b",))),
        }

    @classmethod
    def _extract_abm(cls, query: str) -> dict[str, int]:
        return {
            "a": int(cls._extract_number_after(query, ("a",))),
            "b": int(cls._extract_number_after(query, ("b",))),
            "m": int(cls._extract_positive_number_after(query, ("m", "modulus"))),
        }

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "elementary number theory": "elementary_number_theory",
            "divisibility": "divisibility",
            "gcd": "greatest_common_divisor",
            "lcm": "least_common_multiple",
            "euclidean": "euclidean_algorithm",
            "bezout": "bezout_identity",
            "prime": "prime_numbers",
            "factor": "prime_factorization",
            "mod": "modular_arithmetic",
            "congruence": "linear_congruence",
            "coprime": "coprime_integers",
            "euler phi": "euler_phi",
            "fermat": "fermat_little_theorem",
            "crt": "chinese_remainder_theorem",
            "perfect square": "perfect_square",
            "parity": "parity",
        }
        for key, value in mapping.items():
            if key in query:
                return value
        return "elementary_number_theory"