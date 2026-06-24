"""Algebraic Number Theory Expert Agent.

Complete algebraic-number-theory reasoning subsystem.

Handles:
- divisibility and gcd bridge
- modular arithmetic
- modular inverse
- Euler phi
- quadratic discriminants
- quadratic fields
- algebraic integers basics
- minimal polynomial basics
- norm and trace in quadratic fields
- units in quadratic fields
- Legendre symbol
- quadratic residue tests
- prime splitting in quadratic fields using discriminants
- Pell equation basics
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class AlgebraicNumberTheoryProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class AlgebraicNumberTheoryAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class AlgebraicNumberTheoryExpert(ExpertModule):
    name = "algebraic_number_theory"
    description = (
        "Algebraic number theory expert for algebraic integers, number fields, "
        "quadratic fields, norms, traces, discriminants, Legendre symbols, "
        "prime splitting, modular inverses, units, and Pell equations."
    )

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define algebraic number theory",
            "define algebraic integer",
            "minimal polynomial root sqrt 2",
            "quadratic field d 5",
            "quadratic discriminant d 5",
            "norm quadratic a 3 b 2 d 5",
            "trace quadratic a 3 b 2 d 5",
            "is unit norm -1",
            "legendre symbol a 2 p 7",
            "quadratic residue a 5 p 11",
            "prime splitting p 11 discriminant 5",
            "euler phi 36",
            "mod inverse a 7 m 40",
            "pell d 2 limit 20",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)

        terms = (
            "algebraic number theory",
            "algebraic integer",
            "algebraic number",
            "number field",
            "quadratic field",
            "minimal polynomial",
            "norm",
            "trace",
            "ring of integers",
            "discriminant",
            "prime splitting",
            "splitting",
            "ramified",
            "inert",
            "legendre",
            "quadratic residue",
            "pell",
            "unit",
            "ideal class",
            "dedekind",
            "euler phi",
            "mod inverse",
            "modular inverse",
        )

        if any(term in q for term in terms):
            return 0.95

        if re.search(r"\bmod\b|\bmodulo\b|\bgcd\b|\bphi\b", q):
            return 0.70

        return 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return AlgebraicNumberTheoryProblem(
                kind="definition",
                raw_query=raw,
                data={"topic": self._detect_topic(q)},
            ).__dict__

        if self._mentions(q, "minimal polynomial"):
            if self._mentions(q, "sqrt"):
                d = self._extract_number_after(q, ("sqrt", "root"), default=self._last_number(q))
                return AlgebraicNumberTheoryProblem(
                    kind="minimal_polynomial_sqrt",
                    raw_query=raw,
                    data={"d": int(d)},
                ).__dict__
            raise ValueError("Currently supports minimal polynomial for sqrt d.")

        if self._mentions(q, "quadratic field"):
            return AlgebraicNumberTheoryProblem(
                kind="quadratic_field",
                raw_query=raw,
                data={"d": int(self._extract_number_after(q, ("d", "field"), default=self._last_number(q)))} ,
            ).__dict__

        if self._mentions(q, "quadratic discriminant", "field discriminant", "discriminant d"):
            return AlgebraicNumberTheoryProblem(
                kind="quadratic_discriminant",
                raw_query=raw,
                data={"d": int(self._extract_number_after(q, ("d", "discriminant"), default=self._last_number(q)))} ,
            ).__dict__

        if self._mentions(q, "is unit", "unit norm", "unit"):
            norm_value = self._extract_number_after(q, ("norm", "n"), default=self._last_number(q))
            return AlgebraicNumberTheoryProblem(
                kind="unit_from_norm",
                raw_query=raw,
                data={"norm": int(norm_value)},
            ).__dict__

        if self._mentions(q, "norm quadratic", "quadratic norm", "norm"):
            return AlgebraicNumberTheoryProblem(
                kind="quadratic_norm",
                raw_query=raw,
                data={
                    "a": self._extract_number_after(q, ("a",)),
                    "b": self._extract_number_after(q, ("b",)),
                    "d": int(self._extract_number_after(q, ("d",))),
                },
            ).__dict__

        if self._mentions(q, "trace quadratic", "quadratic trace", "trace"):
            return AlgebraicNumberTheoryProblem(
                kind="quadratic_trace",
                raw_query=raw,
                data={
                    "a": self._extract_number_after(q, ("a",)),
                    "b": self._extract_number_after(q, ("b",)),
                    "d": int(self._extract_number_after(q, ("d",))),
                },
            ).__dict__

        if self._mentions(q, "legendre symbol", "legendre"):
            return AlgebraicNumberTheoryProblem(
                kind="legendre_symbol",
                raw_query=raw,
                data={
                    "a": int(self._extract_number_after(q, ("a",))),
                    "p": int(self._extract_number_after(q, ("p",))),
                },
            ).__dict__

        if self._mentions(q, "quadratic residue", "residue"):
            return AlgebraicNumberTheoryProblem(
                kind="quadratic_residue",
                raw_query=raw,
                data={
                    "a": int(self._extract_number_after(q, ("a",))),
                    "p": int(self._extract_number_after(q, ("p",))),
                },
            ).__dict__

        if self._mentions(q, "prime splitting", "splitting", "ramified", "inert"):
            return AlgebraicNumberTheoryProblem(
                kind="prime_splitting_quadratic",
                raw_query=raw,
                data={
                    "p": int(self._extract_number_after(q, ("p", "prime"))),
                    "discriminant": int(self._extract_number_after(q, ("discriminant", "disc", "d"))),
                },
            ).__dict__

        if self._mentions(q, "euler phi", "totient", "phi"):
            return AlgebraicNumberTheoryProblem(
                kind="euler_phi",
                raw_query=raw,
                data={"n": int(self._last_number(q))},
            ).__dict__

        if self._mentions(q, "mod inverse", "modular inverse"):
            return AlgebraicNumberTheoryProblem(
                kind="modular_inverse",
                raw_query=raw,
                data={
                    "a": int(self._extract_number_after(q, ("a",))),
                    "m": int(self._extract_number_after(q, ("m", "mod", "modulus"))),
                },
            ).__dict__

        if self._mentions(q, "pell"):
            return AlgebraicNumberTheoryProblem(
                kind="pell_small_search",
                raw_query=raw,
                data={
                    "d": int(self._extract_number_after(q, ("d",))),
                    "limit": int(self._extract_number_after(q, ("limit", "max"), default=100)),
                },
            ).__dict__

        raise ValueError("Could not parse algebraic number theory query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)

        handlers = {
            "definition": self._solve_definition,
            "minimal_polynomial_sqrt": self._solve_minimal_polynomial_sqrt,
            "quadratic_field": self._solve_quadratic_field,
            "quadratic_discriminant": self._solve_quadratic_discriminant,
            "quadratic_norm": self._solve_quadratic_norm,
            "quadratic_trace": self._solve_quadratic_trace,
            "unit_from_norm": self._solve_unit_from_norm,
            "legendre_symbol": self._solve_legendre_symbol,
            "quadratic_residue": self._solve_quadratic_residue,
            "prime_splitting_quadratic": self._solve_prime_splitting,
            "euler_phi": self._solve_euler_phi,
            "modular_inverse": self._solve_modular_inverse,
            "pell_small_search": self._solve_pell_small_search,
        }

        if p.kind not in handlers:
            raise ValueError(f"Unknown algebraic number theory kind: {p.kind}")

        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)

        if not isinstance(answer, AlgebraicNumberTheoryAnswer):
            return False, 0.0

        try:
            result = answer.result

            if p.kind == "minimal_polynomial_sqrt":
                d = p.data["d"]
                ok = result["polynomial"] == f"x^2 - {d}"

            elif p.kind == "quadratic_discriminant":
                d = self._squarefree_part(p.data["d"])
                expected = d if d % 4 == 1 else 4 * d
                ok = result["field_discriminant"] == expected

            elif p.kind == "quadratic_norm":
                a, b, d = p.data["a"], p.data["b"], p.data["d"]
                ok = self._close(result["norm"], a * a - d * b * b)

            elif p.kind == "quadratic_trace":
                ok = self._close(result["trace"], 2 * p.data["a"])

            elif p.kind == "unit_from_norm":
                ok = result["is_unit"] == (abs(p.data["norm"]) == 1)

            elif p.kind == "legendre_symbol":
                expected = self._legendre(p.data["a"], p.data["p"])
                ok = result["legendre_symbol"] == expected

            elif p.kind == "quadratic_residue":
                expected = self._legendre(p.data["a"], p.data["p"]) == 1
                ok = result["is_quadratic_residue"] == expected

            elif p.kind == "euler_phi":
                ok = result["phi"] == self._phi(p.data["n"])

            elif p.kind == "modular_inverse":
                a, m = p.data["a"], p.data["m"]
                ok = (a * result["inverse"]) % m == 1

            elif p.kind == "pell_small_search":
                d = p.data["d"]
                x = result["solution"]["x"]
                y = result["solution"]["y"]
                ok = x * x - d * y * y == 1

            else:
                ok = bool(result)

            return ok, answer.confidence if ok else 0.0

        except Exception:
            return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, AlgebraicNumberTheoryAnswer):
            return f"Algebraic number theory result: {answer}"

        lines = [
            "Algebraic Number Theory Expert Decision",
            "---------------------------------------",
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

    def _solve_definition(self, p: AlgebraicNumberTheoryProblem) -> tuple[AlgebraicNumberTheoryAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("algebraic_number_theory"))

        answer = AlgebraicNumberTheoryAnswer(
            topic=topic,
            conclusion=f"Defined {topic.replace('_', ' ')}.",
            result={"definition": definition},
            assumptions=["Conceptual query."],
            checks=["Definition retrieved from local knowledge base."],
            confidence=0.96,
            next_steps=["Ask for a concrete quadratic field, norm, trace, or splitting calculation."],
        )
        return answer, [Step("Retrieve definition", topic)]

    def _solve_minimal_polynomial_sqrt(
        self, p: AlgebraicNumberTheoryProblem
    ) -> tuple[AlgebraicNumberTheoryAnswer, list[Step]]:
        d = int(p.data["d"])
        polynomial = f"x^2 - {d}"

        answer = AlgebraicNumberTheoryAnswer(
            topic="minimal_polynomial",
            conclusion=f"The element sqrt({d}) satisfies x^2 - {d} = 0.",
            result={"element": f"sqrt({d})", "polynomial": polynomial},
            assumptions=["d is not simplified for square factors in this basic form."],
            checks=[f"If x = sqrt({d}), then x^2 - {d} = 0."],
            confidence=0.94,
            next_steps=["Ask to reduce d to squarefree form."],
        )
        return answer, [Step("Use defining equation", polynomial)]

    def _solve_quadratic_field(self, p: AlgebraicNumberTheoryProblem) -> tuple[AlgebraicNumberTheoryAnswer, list[Step]]:
        d_original = int(p.data["d"])
        d = self._squarefree_part(d_original)
        discriminant = d if d % 4 == 1 else 4 * d

        answer = AlgebraicNumberTheoryAnswer(
            topic="quadratic_field",
            conclusion=f"Built the quadratic field Q(sqrt({d})).",
            result={
                "input_d": d_original,
                "squarefree_d": d,
                "field": f"Q(sqrt({d}))",
                "field_discriminant": discriminant,
                "ring_of_integers_basis": ["1", f"(1 + sqrt({d})) / 2"] if d % 4 == 1 else ["1", f"sqrt({d})"],
            },
            assumptions=["Using squarefree d.", "Characteristic zero field Q."],
            checks=["Quadratic discriminant selected by d mod 4."],
            confidence=0.94,
            next_steps=["Ask for norm, trace, units, or prime splitting in this field."],
        )
        return answer, [Step("Reduce to squarefree d", str(d)), Step("Compute discriminant", str(discriminant))]

    def _solve_quadratic_discriminant(
        self, p: AlgebraicNumberTheoryProblem
    ) -> tuple[AlgebraicNumberTheoryAnswer, list[Step]]:
        d_original = int(p.data["d"])
        d = self._squarefree_part(d_original)
        discriminant = d if d % 4 == 1 else 4 * d

        answer = AlgebraicNumberTheoryAnswer(
            topic="quadratic_discriminant",
            conclusion="Computed the field discriminant for Q(sqrt(d)).",
            result={"input_d": d_original, "squarefree_d": d, "field_discriminant": discriminant},
            assumptions=["d is reduced to squarefree part."],
            checks=["If d congruent to 1 mod 4, D=d; otherwise D=4d."],
            confidence=0.96,
            next_steps=["Ask for prime splitting using this discriminant."],
        )
        return answer, [Step("Use quadratic field discriminant rule", f"D={discriminant}")]

    def _solve_quadratic_norm(self, p: AlgebraicNumberTheoryProblem) -> tuple[AlgebraicNumberTheoryAnswer, list[Step]]:
        a = p.data["a"]
        b = p.data["b"]
        d = p.data["d"]
        norm = a * a - d * b * b

        answer = AlgebraicNumberTheoryAnswer(
            topic="quadratic_norm",
            conclusion="Computed norm of a + b*sqrt(d).",
            result={"element": f"{a} + {b}sqrt({d})", "norm": norm},
            assumptions=["Element is interpreted as a + b*sqrt(d).", "Conjugate is a - b*sqrt(d)."],
            checks=[f"N(a+b*sqrt(d))=(a+b*sqrt(d))(a-b*sqrt(d))=a^2-d*b^2={norm}"],
            confidence=0.98,
            next_steps=["Ask for trace or unit test."],
        )
        return answer, [Step("Multiply by conjugate", f"{a}^2 - {d}*{b}^2 = {norm}")]

    def _solve_quadratic_trace(self, p: AlgebraicNumberTheoryProblem) -> tuple[AlgebraicNumberTheoryAnswer, list[Step]]:
        a = p.data["a"]
        b = p.data["b"]
        d = p.data["d"]
        trace = 2 * a

        answer = AlgebraicNumberTheoryAnswer(
            topic="quadratic_trace",
            conclusion="Computed trace of a + b*sqrt(d).",
            result={"element": f"{a} + {b}sqrt({d})", "trace": trace},
            assumptions=["Element is interpreted as a + b*sqrt(d).", "Conjugate is a - b*sqrt(d)."],
            checks=[f"Tr(a+b*sqrt(d))=(a+b*sqrt(d))+(a-b*sqrt(d))=2a={trace}"],
            confidence=0.98,
            next_steps=["Ask for norm or minimal polynomial."],
        )
        return answer, [Step("Add conjugates", f"2a={trace}")]

    def _solve_unit_from_norm(self, p: AlgebraicNumberTheoryProblem) -> tuple[AlgebraicNumberTheoryAnswer, list[Step]]:
        norm = int(p.data["norm"])
        is_unit = abs(norm) == 1

        answer = AlgebraicNumberTheoryAnswer(
            topic="unit",
            conclusion="Checked unit condition using norm.",
            result={"norm": norm, "is_unit": is_unit},
            assumptions=["In a ring of integers, norm plus or minus one indicates a unit."],
            checks=[f"abs(norm) = {abs(norm)}"],
            confidence=0.94,
            next_steps=["Ask for explicit inverse if norm is plus or minus one."],
        )
        return answer, [Step("Apply unit norm criterion", str(is_unit))]

    def _solve_legendre_symbol(self, p: AlgebraicNumberTheoryProblem) -> tuple[AlgebraicNumberTheoryAnswer, list[Step]]:
        a = int(p.data["a"])
        prime = int(p.data["p"])
        value = self._legendre(a, prime)

        answer = AlgebraicNumberTheoryAnswer(
            topic="legendre_symbol",
            conclusion="Computed Legendre symbol (a/p).",
            result={"a": a, "p": prime, "legendre_symbol": value},
            assumptions=["p is an odd prime."],
            checks=["Euler criterion: a^((p-1)/2) mod p."],
            confidence=0.96,
            next_steps=["Ask for quadratic residue interpretation."],
        )
        return answer, [Step("Apply Euler criterion", f"({a}/{prime}) = {value}")]

    def _solve_quadratic_residue(self, p: AlgebraicNumberTheoryProblem) -> tuple[AlgebraicNumberTheoryAnswer, list[Step]]:
        a = int(p.data["a"])
        prime = int(p.data["p"])
        legendre = self._legendre(a, prime)
        is_residue = legendre == 1

        answer = AlgebraicNumberTheoryAnswer(
            topic="quadratic_residue",
            conclusion="Determined whether a is a quadratic residue modulo p.",
            result={"a": a, "p": prime, "legendre_symbol": legendre, "is_quadratic_residue": is_residue},
            assumptions=["p is an odd prime."],
            checks=[f"a is a residue iff Legendre symbol is 1; value={legendre}"],
            confidence=0.96,
            next_steps=["Ask for square roots modulo p."],
        )
        return answer, [Step("Use Legendre symbol", str(is_residue))]

    def _solve_prime_splitting(self, p: AlgebraicNumberTheoryProblem) -> tuple[AlgebraicNumberTheoryAnswer, list[Step]]:
        prime = int(p.data["p"])
        discriminant = int(p.data["discriminant"])

        if discriminant % prime == 0:
            behavior = "ramified"
            criterion = "p divides the discriminant"
        else:
            legendre = self._legendre(discriminant, prime)
            if legendre == 1:
                behavior = "split"
            elif legendre == -1:
                behavior = "inert"
            else:
                behavior = "ramified"
            criterion = f"Kronecker/Legendre-style test gave {legendre}"

        answer = AlgebraicNumberTheoryAnswer(
            topic="prime_splitting",
            conclusion=f"Prime {prime} is {behavior} under the quadratic discriminant test.",
            result={"p": prime, "discriminant": discriminant, "behavior": behavior, "criterion": criterion},
            assumptions=["Odd prime p.", "Quadratic field discriminant D is provided."],
            checks=["If p divides D then ramified; otherwise use quadratic character of D mod p."],
            confidence=0.90,
            next_steps=["Ask for ideal factorization details."],
        )
        return answer, [Step("Apply quadratic splitting rule", behavior)]

    def _solve_euler_phi(self, p: AlgebraicNumberTheoryProblem) -> tuple[AlgebraicNumberTheoryAnswer, list[Step]]:
        n = int(p.data["n"])
        phi = self._phi(n)

        answer = AlgebraicNumberTheoryAnswer(
            topic="euler_phi",
            conclusion="Computed Euler's totient function.",
            result={"n": n, "phi": phi},
            assumptions=["n is a positive integer."],
            checks=["Counted integers 1..n coprime to n via factorization."],
            confidence=0.98,
            next_steps=["Ask for Euler theorem or modular inverse."],
        )
        return answer, [Step("Compute totient", f"phi({n})={phi}")]

    def _solve_modular_inverse(self, p: AlgebraicNumberTheoryProblem) -> tuple[AlgebraicNumberTheoryAnswer, list[Step]]:
        a = int(p.data["a"])
        m = int(p.data["m"])
        inverse = self._mod_inverse(a, m)

        answer = AlgebraicNumberTheoryAnswer(
            topic="modular_inverse",
            conclusion="Computed modular inverse using extended Euclidean algorithm.",
            result={"a": a, "m": m, "inverse": inverse},
            assumptions=["gcd(a,m)=1."],
            checks=[f"{a} * {inverse} mod {m} = {(a * inverse) % m}"],
            confidence=0.99,
            next_steps=["Ask for CRT or modular equation solving."],
        )
        return answer, [Step("Apply extended Euclidean algorithm", f"inverse={inverse}")]

    def _solve_pell_small_search(
        self, p: AlgebraicNumberTheoryProblem
    ) -> tuple[AlgebraicNumberTheoryAnswer, list[Step]]:
        d = int(p.data["d"])
        limit = int(p.data["limit"])

        if int(math.isqrt(d)) ** 2 == d:
            raise ValueError("Pell equation requires nonsquare d.")

        solution = None
        for y in range(1, limit + 1):
            x2 = 1 + d * y * y
            x = math.isqrt(x2)
            if x * x == x2:
                solution = {"x": x, "y": y}
                break

        if solution is None:
            raise ValueError(f"No Pell solution found up to y={limit}.")

        answer = AlgebraicNumberTheoryAnswer(
            topic="pell_equation",
            conclusion=f"Found small solution to x^2 - {d}y^2 = 1.",
            result={"d": d, "solution": solution},
            assumptions=["Small brute-force search.", "Fundamental solution may require larger limit."],
            checks=[f"x^2 - d y^2 = {solution['x']**2 - d * solution['y']**2}"],
            confidence=0.88,
            next_steps=["Use continued fractions for a complete Pell solver."],
        )
        return answer, [Step("Search integer y values", str(solution))]

    def _coerce(self, problem: dict[str, Any]) -> AlgebraicNumberTheoryProblem:
        if isinstance(problem, AlgebraicNumberTheoryProblem):
            return problem
        return AlgebraicNumberTheoryProblem(
            kind=problem["kind"],
            raw_query=problem.get("raw_query", ""),
            data=problem.get("data", {}),
        )

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(query.lower().strip().replace("delta", "delta").split())

    @staticmethod
    def _mentions(query: str, *phrases: str) -> bool:
        return any(phrase in query for phrase in phrases)

    @staticmethod
    def _extract_numbers(query: str) -> list[float]:
        return [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", query)]

    @classmethod
    def _last_number(cls, query: str) -> float:
        values = cls._extract_numbers(query)
        if not values:
            raise ValueError("Expected at least one number.")
        return values[-1]

    @staticmethod
    def _extract_number_after(query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        for anchor in sorted(anchors, key=len, reverse=True):
            pattern = rf"\b{re.escape(anchor)}\b\s*(?:=|is|:)?\s*(-?\d+(?:\.\d+)?)"
            match = re.search(pattern, query)
            if match:
                return float(match.group(1))
        if default is not None:
            return default
        raise ValueError(f"Could not extract number after anchors {anchors}.")

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "algebraic integer": "algebraic_integer",
            "algebraic number": "algebraic_number",
            "number field": "number_field",
            "quadratic field": "quadratic_field",
            "ring of integers": "ring_of_integers",
            "minimal polynomial": "minimal_polynomial",
            "norm": "field_norm",
            "trace": "field_trace",
            "unit": "unit",
            "ideal": "ideal",
            "prime splitting": "prime_splitting",
            "discriminant": "discriminant",
            "legendre": "legendre_symbol",
            "pell": "pell_equation",
        }

        for key, value in mapping.items():
            if key in query:
                return value

        return "algebraic_number_theory"

    @staticmethod
    def _squarefree_part(n: int) -> int:
        if n == 0:
            return 0

        sign = -1 if n < 0 else 1
        n = abs(n)
        result = 1
        factor = 2

        while factor * factor <= n:
            count = 0
            while n % factor == 0:
                n //= factor
                count += 1
            if count % 2 == 1:
                result *= factor
            factor += 1

        if n > 1:
            result *= n

        return sign * result

    @staticmethod
    def _legendre(a: int, p: int) -> int:
        if p <= 2 or not AlgebraicNumberTheoryExpert._is_prime(p):
            raise ValueError("Legendre symbol requires an odd prime p.")

        a %= p
        if a == 0:
            return 0

        value = pow(a, (p - 1) // 2, p)

        if value == 1:
            return 1
        if value == p - 1:
            return -1

        return 0

    @staticmethod
    def _is_prime(n: int) -> bool:
        if n < 2:
            return False
        if n in (2, 3):
            return True
        if n % 2 == 0:
            return False

        limit = int(math.sqrt(n)) + 1
        for factor in range(3, limit, 2):
            if n % factor == 0:
                return False

        return True

    @staticmethod
    def _phi(n: int) -> int:
        if n <= 0:
            raise ValueError("n must be positive.")

        result = n
        factor = 2
        temp = n

        while factor * factor <= temp:
            if temp % factor == 0:
                while temp % factor == 0:
                    temp //= factor
                result -= result // factor
            factor += 1

        if temp > 1:
            result -= result // temp

        return result

    @staticmethod
    def _extended_gcd(a: int, b: int) -> tuple[int, int, int]:
        if b == 0:
            return abs(a), 1 if a >= 0 else -1, 0

        gcd, x1, y1 = AlgebraicNumberTheoryExpert._extended_gcd(b, a % b)
        return gcd, y1, x1 - (a // b) * y1

    @staticmethod
    def _mod_inverse(a: int, m: int) -> int:
        gcd, x, _ = AlgebraicNumberTheoryExpert._extended_gcd(a, m)
        if gcd != 1:
            raise ValueError("Modular inverse exists only when gcd(a, m)=1.")
        return x % m

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-9) -> bool:
        return math.isclose(actual, expected, rel_tol=tol, abs_tol=tol)
