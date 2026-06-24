"""Commutative Algebra Expert Agent.

Complete commutative-algebra reasoning subsystem.

Handles:
- commutative rings
- ideals
- principal ideals
- ideal membership basics
- quotient rings concept
- prime ideal tests in Z
- maximal ideal tests in Z
- units in Z/nZ
- zero divisors in Z/nZ
- nilpotents in Z/nZ
- integral domain checks for Z/nZ
- field checks for Z/nZ
- gcd / lcm bridge
- polynomial ideal basics
- Groebner basis bridge
- localization concept
- Noetherian ring concept
- module concept
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

import sympy as sp

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class CommutativeAlgebraProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class CommutativeAlgebraAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class CommutativeAlgebraExpert(ExpertModule):
    name = "commutative_algebra"
    description = (
        "Commutative algebra expert for rings, ideals, prime/maximal ideals, "
        "quotient rings, units, zero divisors, nilpotents, integral domains, "
        "fields, localization, Noetherian rings, modules, polynomial ideals, "
        "and Groebner-basis bridge calculations."
    )

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define commutative algebra",
            "define ideal",
            "define prime ideal",
            "define maximal ideal",
            "define quotient ring",
            "define localization",
            "define noetherian ring",
            "define module",
            "is prime ideal in Z p 5",
            "is prime ideal in Z p 6",
            "is maximal ideal in Z p 7",
            "is field Zn n 11",
            "is integral domain Zn n 12",
            "units mod n 12",
            "zero divisors mod n 12",
            "nilpotents mod n 12",
            "ideal membership Z generator 4 element 20",
            "principal ideal sum generators 6 10",
            "principal ideal intersection generators 6 10",
            "quotient ring Z mod n 5",
            "gcd 84 30",
            "lcm 84 30",
            "groebner basis polynomials x^2-y, x*y-1 variables x y",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)

        terms = (
            "commutative algebra",
            "commutative ring",
            "ring",
            "ideal",
            "prime ideal",
            "maximal ideal",
            "quotient ring",
            "localization",
            "noetherian",
            "module",
            "polynomial ideal",
            "groebner",
            "unit",
            "units mod",
            "zero divisor",
            "zero divisors",
            "nilpotent",
            "nilpotents",
            "integral domain",
            "field zn",
            "zn",
            "ideal membership",
            "principal ideal",
        )

        if any(term in q for term in terms):
            return 0.95

        return 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return CommutativeAlgebraProblem(
                kind="definition",
                raw_query=raw,
                data={"topic": self._detect_topic(q)},
            ).__dict__

        if self._mentions(q, "is prime ideal in z", "prime ideal in z"):
            return CommutativeAlgebraProblem(
                kind="prime_ideal_Z",
                raw_query=raw,
                data={"p": int(self._extract_number_after(q, ("p", "ideal"), default=self._last_number(q)))},
            ).__dict__

        if self._mentions(q, "is maximal ideal in z", "maximal ideal in z"):
            return CommutativeAlgebraProblem(
                kind="maximal_ideal_Z",
                raw_query=raw,
                data={"p": int(self._extract_number_after(q, ("p", "ideal"), default=self._last_number(q)))},
            ).__dict__

        if self._mentions(q, "is field zn", "field zn"):
            return CommutativeAlgebraProblem(
                kind="field_Zn",
                raw_query=raw,
                data={"n": int(self._extract_number_after(q, ("n",), default=self._last_number(q)))},
            ).__dict__

        if self._mentions(q, "is integral domain zn", "integral domain zn"):
            return CommutativeAlgebraProblem(
                kind="integral_domain_Zn",
                raw_query=raw,
                data={"n": int(self._extract_number_after(q, ("n",), default=self._last_number(q)))},
            ).__dict__

        if self._mentions(q, "units mod"):
            return CommutativeAlgebraProblem(
                kind="units_mod_n",
                raw_query=raw,
                data={"n": int(self._extract_number_after(q, ("n", "mod"), default=self._last_number(q)))},
            ).__dict__

        if self._mentions(q, "zero divisors mod"):
            return CommutativeAlgebraProblem(
                kind="zero_divisors_mod_n",
                raw_query=raw,
                data={"n": int(self._extract_number_after(q, ("n", "mod"), default=self._last_number(q)))},
            ).__dict__

        if self._mentions(q, "nilpotents mod"):
            return CommutativeAlgebraProblem(
                kind="nilpotents_mod_n",
                raw_query=raw,
                data={"n": int(self._extract_number_after(q, ("n", "mod"), default=self._last_number(q)))},
            ).__dict__

        if self._mentions(q, "ideal membership z"):
            return CommutativeAlgebraProblem(
                kind="ideal_membership_Z",
                raw_query=raw,
                data={
                    "generator": int(self._extract_number_after(q, ("generator", "generated by"))),
                    "element": int(self._extract_number_after(q, ("element", "member"))),
                },
            ).__dict__

        if self._mentions(q, "principal ideal sum"):
            a, b = self._extract_two_numbers(q)
            return CommutativeAlgebraProblem(
                kind="principal_ideal_sum_Z",
                raw_query=raw,
                data={"a": int(a), "b": int(b)},
            ).__dict__

        if self._mentions(q, "principal ideal intersection"):
            a, b = self._extract_two_numbers(q)
            return CommutativeAlgebraProblem(
                kind="principal_ideal_intersection_Z",
                raw_query=raw,
                data={"a": int(a), "b": int(b)},
            ).__dict__

        if self._mentions(q, "quotient ring z mod", "quotient ring zn"):
            return CommutativeAlgebraProblem(
                kind="quotient_ring_Zn",
                raw_query=raw,
                data={"n": int(self._extract_number_after(q, ("n", "mod"), default=self._last_number(q)))},
            ).__dict__

        if self._mentions(q, "gcd"):
            a, b = self._extract_two_numbers(q)
            return CommutativeAlgebraProblem(
                kind="gcd",
                raw_query=raw,
                data={"a": int(a), "b": int(b)},
            ).__dict__

        if self._mentions(q, "lcm"):
            a, b = self._extract_two_numbers(q)
            return CommutativeAlgebraProblem(
                kind="lcm",
                raw_query=raw,
                data={"a": int(a), "b": int(b)},
            ).__dict__

        if self._mentions(q, "groebner basis"):
            polynomials = self._extract_polynomials_after(raw, ("polynomials",))
            variables = self._extract_symbols_after(q, ("variables",), default=["x", "y"])
            return CommutativeAlgebraProblem(
                kind="groebner_basis",
                raw_query=raw,
                data={"polynomials": polynomials, "variables": variables},
            ).__dict__

        raise ValueError("Could not parse commutative algebra query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)

        handlers = {
            "definition": self._solve_definition,
            "prime_ideal_Z": self._solve_prime_ideal_Z,
            "maximal_ideal_Z": self._solve_maximal_ideal_Z,
            "field_Zn": self._solve_field_Zn,
            "integral_domain_Zn": self._solve_integral_domain_Zn,
            "units_mod_n": self._solve_units_mod_n,
            "zero_divisors_mod_n": self._solve_zero_divisors_mod_n,
            "nilpotents_mod_n": self._solve_nilpotents_mod_n,
            "ideal_membership_Z": self._solve_ideal_membership_Z,
            "principal_ideal_sum_Z": self._solve_principal_ideal_sum_Z,
            "principal_ideal_intersection_Z": self._solve_principal_ideal_intersection_Z,
            "quotient_ring_Zn": self._solve_quotient_ring_Zn,
            "gcd": self._solve_gcd,
            "lcm": self._solve_lcm,
            "groebner_basis": self._solve_groebner_basis,
        }

        if p.kind not in handlers:
            raise ValueError(f"Unknown commutative algebra kind: {p.kind}")

        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)

        if not isinstance(answer, CommutativeAlgebraAnswer):
            return False, 0.0

        try:
            r = answer.result

            if p.kind == "prime_ideal_Z":
                ok = r["is_prime_ideal"] == self._is_prime_integer(abs(p.data["p"]))

            elif p.kind == "maximal_ideal_Z":
                ok = r["is_maximal_ideal"] == self._is_prime_integer(abs(p.data["p"]))

            elif p.kind == "field_Zn":
                ok = r["is_field"] == self._is_prime_integer(p.data["n"])

            elif p.kind == "integral_domain_Zn":
                ok = r["is_integral_domain"] == self._is_prime_integer(p.data["n"])

            elif p.kind == "units_mod_n":
                ok = r["units"] == [a for a in range(p.data["n"]) if math.gcd(a, p.data["n"]) == 1]

            elif p.kind == "ideal_membership_Z":
                g = p.data["generator"]
                e = p.data["element"]
                ok = r["is_member"] == (e == 0 if g == 0 else e % g == 0)

            elif p.kind == "principal_ideal_sum_Z":
                ok = r["generator"] == math.gcd(abs(p.data["a"]), abs(p.data["b"]))

            elif p.kind == "principal_ideal_intersection_Z":
                ok = r["generator"] == abs(math.lcm(p.data["a"], p.data["b"]))

            elif p.kind == "gcd":
                ok = r["gcd"] == math.gcd(p.data["a"], p.data["b"])

            elif p.kind == "lcm":
                ok = r["lcm"] == abs(math.lcm(p.data["a"], p.data["b"]))

            else:
                ok = bool(r)

            return ok, answer.confidence if ok else 0.0

        except Exception:
            return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, CommutativeAlgebraAnswer):
            return f"Commutative algebra result: {answer}"

        lines = [
            "Commutative Algebra Expert Decision",
            "-----------------------------------",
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

    def _solve_definition(self, p: CommutativeAlgebraProblem) -> tuple[CommutativeAlgebraAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("commutative_algebra"))

        answer = self._answer(
            topic=topic,
            conclusion=f"Defined {topic.replace('_', ' ')}.",
            result={"definition": definition},
            confidence=0.96,
        )
        return answer, [Step("Retrieve definition", topic)]

    def _solve_prime_ideal_Z(self, p: CommutativeAlgebraProblem) -> tuple[CommutativeAlgebraAnswer, list[Step]]:
        value = abs(p.data["p"])
        is_prime = self._is_prime_integer(value)

        answer = self._answer(
            topic="prime_ideal_Z",
            conclusion="Checked whether (p) is a prime ideal in Z.",
            result={
                "ideal": f"({value})",
                "is_prime_ideal": is_prime,
                "reason": "In Z, (p) is prime iff p is prime.",
            },
            confidence=0.99,
        )
        return answer, [Step("Use Z prime ideal criterion", f"p={value}, prime={is_prime}")]

    def _solve_maximal_ideal_Z(self, p: CommutativeAlgebraProblem) -> tuple[CommutativeAlgebraAnswer, list[Step]]:
        value = abs(p.data["p"])
        is_maximal = self._is_prime_integer(value)

        answer = self._answer(
            topic="maximal_ideal_Z",
            conclusion="Checked whether (p) is a maximal ideal in Z.",
            result={
                "ideal": f"({value})",
                "is_maximal_ideal": is_maximal,
                "reason": "In Z, nonzero prime ideals are maximal; (p) is maximal iff p is prime.",
            },
            confidence=0.99,
        )
        return answer, [Step("Use Z maximal ideal criterion", f"p={value}, maximal={is_maximal}")]

    def _solve_field_Zn(self, p: CommutativeAlgebraProblem) -> tuple[CommutativeAlgebraAnswer, list[Step]]:
        n = p.data["n"]
        self._require_modulus(n)
        is_field = self._is_prime_integer(n)

        answer = self._answer(
            topic="field_Zn",
            conclusion="Checked whether Z/nZ is a field.",
            result={
                "n": n,
                "is_field": is_field,
                "reason": "Z/nZ is a field iff n is prime.",
            },
            confidence=0.99,
        )
        return answer, [Step("Check primality of modulus", f"n={n}, field={is_field}")]

    def _solve_integral_domain_Zn(self, p: CommutativeAlgebraProblem) -> tuple[CommutativeAlgebraAnswer, list[Step]]:
        n = p.data["n"]
        self._require_modulus(n)
        is_domain = self._is_prime_integer(n)

        answer = self._answer(
            topic="integral_domain_Zn",
            conclusion="Checked whether Z/nZ is an integral domain.",
            result={
                "n": n,
                "is_integral_domain": is_domain,
                "reason": "Z/nZ is an integral domain iff n is prime.",
            },
            confidence=0.99,
        )
        return answer, [Step("Check primality of modulus", f"n={n}, domain={is_domain}")]

    def _solve_units_mod_n(self, p: CommutativeAlgebraProblem) -> tuple[CommutativeAlgebraAnswer, list[Step]]:
        n = p.data["n"]
        self._require_modulus(n)
        units = [a for a in range(n) if math.gcd(a, n) == 1]

        answer = self._answer(
            topic="units_mod_n",
            conclusion="Computed units of Z/nZ.",
            result={
                "n": n,
                "units": units,
                "count": len(units),
            },
            confidence=0.99,
        )
        return answer, [Step("Find residue classes coprime to n", str(units))]

    def _solve_zero_divisors_mod_n(self, p: CommutativeAlgebraProblem) -> tuple[CommutativeAlgebraAnswer, list[Step]]:
        n = p.data["n"]
        self._require_modulus(n)
        zero_divisors = [a for a in range(1, n) if math.gcd(a, n) != 1]

        answer = self._answer(
            topic="zero_divisors_mod_n",
            conclusion="Computed nonzero zero divisors of Z/nZ.",
            result={
                "n": n,
                "zero_divisors": zero_divisors,
                "count": len(zero_divisors),
            },
            confidence=0.98,
        )
        return answer, [Step("Find nonzero non-units modulo n", str(zero_divisors))]

    def _solve_nilpotents_mod_n(self, p: CommutativeAlgebraProblem) -> tuple[CommutativeAlgebraAnswer, list[Step]]:
        n = p.data["n"]
        self._require_modulus(n)

        nilpotents = []
        for a in range(n):
            if self._is_nilpotent_mod_n(a, n):
                nilpotents.append(a)

        answer = self._answer(
            topic="nilpotents_mod_n",
            conclusion="Computed nilpotent elements of Z/nZ.",
            result={
                "n": n,
                "nilpotents": nilpotents,
                "count": len(nilpotents),
            },
            confidence=0.96,
        )
        return answer, [Step("Check powers a^k congruent 0 mod n", str(nilpotents))]

    def _solve_ideal_membership_Z(self, p: CommutativeAlgebraProblem) -> tuple[CommutativeAlgebraAnswer, list[Step]]:
        generator = p.data["generator"]
        element = p.data["element"]

        if generator == 0:
            is_member = element == 0
        else:
            is_member = element % generator == 0

        answer = self._answer(
            topic="ideal_membership_Z",
            conclusion="Checked membership in principal ideal (g) inside Z.",
            result={
                "ideal": f"({generator})",
                "element": element,
                "is_member": is_member,
                "reason": "In Z, a belongs to (g) iff g divides a.",
            },
            confidence=0.99,
        )
        return answer, [Step("Check divisibility", f"{generator} divides {element}: {is_member}")]

    def _solve_principal_ideal_sum_Z(self, p: CommutativeAlgebraProblem) -> tuple[CommutativeAlgebraAnswer, list[Step]]:
        a = p.data["a"]
        b = p.data["b"]
        generator = math.gcd(abs(a), abs(b))

        answer = self._answer(
            topic="principal_ideal_sum_Z",
            conclusion="Computed sum of principal ideals in Z.",
            result={
                "ideals": [f"({a})", f"({b})"],
                "sum": f"({generator})",
                "generator": generator,
                "reason": "(a)+(b)=(gcd(a,b)) in Z.",
            },
            confidence=0.99,
        )
        return answer, [Step("Use ideal sum in Z", f"gcd({a},{b})={generator}")]

    def _solve_principal_ideal_intersection_Z(self, p: CommutativeAlgebraProblem) -> tuple[CommutativeAlgebraAnswer, list[Step]]:
        a = p.data["a"]
        b = p.data["b"]
        generator = abs(math.lcm(a, b))

        answer = self._answer(
            topic="principal_ideal_intersection_Z",
            conclusion="Computed intersection of principal ideals in Z.",
            result={
                "ideals": [f"({a})", f"({b})"],
                "intersection": f"({generator})",
                "generator": generator,
                "reason": "(a) intersection (b)=(lcm(a,b)) in Z.",
            },
            confidence=0.99,
        )
        return answer, [Step("Use ideal intersection in Z", f"lcm({a},{b})={generator}")]

    def _solve_quotient_ring_Zn(self, p: CommutativeAlgebraProblem) -> tuple[CommutativeAlgebraAnswer, list[Step]]:
        n = p.data["n"]
        self._require_modulus(n)

        answer = self._answer(
            topic="quotient_ring_Zn",
            conclusion="Built quotient ring description for Z/nZ.",
            result={
                "quotient_ring": f"Z/{n}Z",
                "elements": list(range(n)),
                "is_field": self._is_prime_integer(n),
                "unit_count": len([a for a in range(n) if math.gcd(a, n) == 1]),
            },
            confidence=0.98,
        )
        return answer, [Step("Represent residue classes modulo n", f"Z/{n}Z")]

    def _solve_gcd(self, p: CommutativeAlgebraProblem) -> tuple[CommutativeAlgebraAnswer, list[Step]]:
        a = p.data["a"]
        b = p.data["b"]
        value = math.gcd(a, b)

        answer = self._answer(
            topic="gcd",
            conclusion="Computed greatest common divisor.",
            result={"a": a, "b": b, "gcd": value},
            confidence=0.99,
        )
        return answer, [Step("Use Euclidean gcd", str(value))]

    def _solve_lcm(self, p: CommutativeAlgebraProblem) -> tuple[CommutativeAlgebraAnswer, list[Step]]:
        a = p.data["a"]
        b = p.data["b"]
        value = abs(math.lcm(a, b))

        answer = self._answer(
            topic="lcm",
            conclusion="Computed least common multiple.",
            result={"a": a, "b": b, "lcm": value},
            confidence=0.99,
        )
        return answer, [Step("Use lcm", str(value))]

    def _solve_groebner_basis(self, p: CommutativeAlgebraProblem) -> tuple[CommutativeAlgebraAnswer, list[Step]]:
        variables = [sp.Symbol(name) for name in p.data["variables"]]
        polynomials = [self._to_sympy_expr(poly, variables) for poly in p.data["polynomials"]]
        basis = sp.groebner(polynomials, *variables)

        answer = self._answer(
            topic="groebner_basis",
            conclusion="Computed Groebner basis for a polynomial ideal.",
            result={
                "polynomials": [str(poly) for poly in polynomials],
                "variables": [str(v) for v in variables],
                "basis": [str(poly) for poly in basis.polys],
            },
            confidence=0.94,
        )
        return answer, [Step("Run symbolic Groebner basis computation", str([str(poly) for poly in basis.polys]))]

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> CommutativeAlgebraAnswer:
        return CommutativeAlgebraAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Rings are assumed commutative with identity unless stated otherwise.",
                "Z means the integer ring.",
                "Z/nZ means integers modulo n.",
                "Polynomial calculations use SymPy over the default rational coefficient domain unless specified.",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=["Ask for localization, quotient-ring structure, polynomial ideals, Groebner reduction, or module examples."],
        )

    def _coerce(self, problem: dict[str, Any]) -> CommutativeAlgebraProblem:
        if isinstance(problem, CommutativeAlgebraProblem):
            return problem
        return CommutativeAlgebraProblem(
            kind=problem["kind"],
            raw_query=problem["raw_query"],
            data=problem.get("data", {}),
        )

    @staticmethod
    def _is_prime_integer(n: int) -> bool:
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
    def _require_modulus(n: int) -> None:
        if n <= 1:
            raise ValueError("Modulus n must be greater than 1.")

    @staticmethod
    def _is_nilpotent_mod_n(a: int, n: int) -> bool:
        if a == 0:
            return True

        value = a % n
        for _ in range(1, n + 1):
            if value == 0:
                return True
            value = (value * a) % n
        return False

    @staticmethod
    def _to_sympy_expr(expression: str, variables: list[sp.Symbol]) -> sp.Expr:
        local_dict = {str(var): var for var in variables}
        return sp.sympify(expression.replace("^", "**"), locals=local_dict)

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(
            query.lower()
            .strip()
            .replace("z/nz", "zn")
            .replace("z/n z", "zn")
            .replace("groebner-basis", "groebner basis")
            .replace("commutative-algebra", "commutative algebra")
            .split()
        )

    @staticmethod
    def _mentions(query: str, *phrases: str) -> bool:
        return any(phrase in query for phrase in phrases)

    @staticmethod
    def _extract_numbers(query: str) -> list[float]:
        return [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", query)]

    @classmethod
    def _last_number(cls, query: str) -> float:
        values = cls._extract_numbers(query)
        if not values:
            raise ValueError("Expected at least one number.")
        return values[-1]

    @classmethod
    def _extract_two_numbers(cls, query: str) -> tuple[int, int]:
        values = cls._extract_numbers(query)
        if len(values) < 2:
            raise ValueError("Expected at least two numbers.")
        return int(values[0]), int(values[1])

    @staticmethod
    def _extract_number_after(query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        for anchor in sorted(anchors, key=len, reverse=True):
            pattern = rf"\b{re.escape(anchor.lower())}\b\s*(?:=|is|:)?\s*(-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?)"
            match = re.search(pattern, query)
            if match:
                value = float(match.group(1))
                return int(value) if value.is_integer() else value

        if default is not None:
            return default

        raise ValueError(f"Could not extract number after anchors {anchors}.")

    @staticmethod
    def _extract_symbols_after(query: str, anchors: tuple[str, ...], default: list[str] | None = None) -> list[str]:
        for anchor in sorted(anchors, key=len, reverse=True):
            match = re.search(rf"\b{re.escape(anchor)}\b\s+((?:[a-zA-Z]\w*\s*)+)", query)
            if match:
                return re.findall(r"[a-zA-Z]\w*", match.group(1))

        return default or ["x"]

    @staticmethod
    def _extract_polynomials_after(raw: str, anchors: tuple[str, ...]) -> list[str]:
        low = raw.lower()
        start = -1
        for anchor in anchors:
            idx = low.find(anchor)
            if idx != -1:
                start = idx + len(anchor)
                break

        if start == -1:
            raise ValueError("Could not find polynomial list.")

        body = raw[start:]
        body = re.split(r"\s+variables\s+", body, maxsplit=1, flags=re.IGNORECASE)[0]
        polynomials = [item.strip() for item in body.split(",") if item.strip()]

        if not polynomials:
            raise ValueError("Expected at least one polynomial.")

        return polynomials

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "commutative algebra": "commutative_algebra",
            "commutative ring": "commutative_ring",
            "prime ideal": "prime_ideal",
            "maximal ideal": "maximal_ideal",
            "quotient ring": "quotient_ring",
            "localization": "localization",
            "noetherian": "noetherian_ring",
            "polynomial ideal": "polynomial_ideal",
            "groebner": "groebner_basis",
            "zero divisor": "zero_divisor",
            "integral domain": "integral_domain",
            "nilpotent": "nilpotent",
            "field": "field",
            "module": "module",
            "ideal": "ideal",
            "unit": "unit",
            "ring": "ring",
        }

        for key, value in mapping.items():
            if key in query:
                return value

        return "commutative_algebra"
