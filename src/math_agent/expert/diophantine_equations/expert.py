"""Diophantine Equations Expert Agent.

Complete Diophantine-equations reasoning subsystem.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class DiophantineEquationsProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class DiophantineEquationsAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class DiophantineEquationsExpert(ExpertModule):
    name = "diophantine_equations"
    description = (
        "Diophantine equations expert for integer solutions, linear Diophantine equations, "
        "Bezout identities, modular congruences, integer feasibility, Pythagorean triples, "
        "Pell equation checks, brute-force integer searches, and Frobenius coin problems."
    )

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define diophantine equations",
            "bezout a 30 b 18",
            "linear solvable a 6 b 9 c 30",
            "linear solve a 6 b 9 c 30",
            "linear general a 6 b 9 c 30",
            "particular solution a 15 b 25 c 5",
            "modular solve a 14 b 30 modulus 100",
            "congruence solvable a 14 b 30 modulus 100",
            "pythagorean check a 3 b 4 c 5",
            "pythagorean generate m 2 n 1",
            "pell check x 3 y 2 d 2 n 1",
            "pell fundamental d 2 limit 20",
            "bruteforce equation a 2 b 3 c 12 bound 10",
            "nonnegative solutions a 2 b 3 c 12 bound 20",
            "frobenius two a 4 b 7",
            "divisibility check a 6 b 9 c 30",
            "integer point on line a 2 b 3 c 7 x 2 y 1",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "diophantine",
            "integer solution",
            "bezout",
            "linear solvable",
            "linear solve",
            "linear general",
            "particular solution",
            "modular solve",
            "congruence solvable",
            "pythagorean",
            "pell",
            "bruteforce equation",
            "nonnegative solutions",
            "frobenius",
            "divisibility check",
            "integer point on line",
        )
        if any(term in q for term in terms):
            return 0.95
        return 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return DiophantineEquationsProblem(
                kind="definition",
                raw_query=raw,
                data={"topic": self._detect_topic(q)},
            ).__dict__

        if self._mentions(q, "bezout"):
            return DiophantineEquationsProblem(
                kind="bezout_identity",
                raw_query=raw,
                data={"a": int(self._extract_number_after(q, ("a",))), "b": int(self._extract_number_after(q, ("b",)))},
            ).__dict__

        if self._mentions(q, "linear solvable"):
            return DiophantineEquationsProblem(kind="linear_solvability", raw_query=raw, data=self._extract_abc(q)).__dict__

        if self._mentions(q, "linear solve", "particular solution"):
            return DiophantineEquationsProblem(kind="linear_particular_solution", raw_query=raw, data=self._extract_abc(q)).__dict__

        if self._mentions(q, "linear general"):
            return DiophantineEquationsProblem(kind="linear_general_solution", raw_query=raw, data=self._extract_abc(q)).__dict__

        if self._mentions(q, "modular solve"):
            return DiophantineEquationsProblem(
                kind="modular_linear_solve",
                raw_query=raw,
                data={
                    "a": int(self._extract_number_after(q, ("a",))),
                    "b": int(self._extract_number_after(q, ("b",))),
                    "modulus": int(self._extract_number_after(q, ("modulus", "m"))),
                },
            ).__dict__

        if self._mentions(q, "congruence solvable"):
            return DiophantineEquationsProblem(
                kind="congruence_solvability",
                raw_query=raw,
                data={
                    "a": int(self._extract_number_after(q, ("a",))),
                    "b": int(self._extract_number_after(q, ("b",))),
                    "modulus": int(self._extract_number_after(q, ("modulus", "m"))),
                },
            ).__dict__

        if self._mentions(q, "pythagorean check"):
            return DiophantineEquationsProblem(
                kind="pythagorean_check",
                raw_query=raw,
                data={
                    "a": int(self._extract_number_after(q, ("a",))),
                    "b": int(self._extract_number_after(q, ("b",))),
                    "c": int(self._extract_number_after(q, ("c",))),
                },
            ).__dict__

        if self._mentions(q, "pythagorean generate"):
            return DiophantineEquationsProblem(
                kind="pythagorean_generate",
                raw_query=raw,
                data={"m": int(self._extract_number_after(q, ("m",))), "n": int(self._extract_number_after(q, ("n",)))},
            ).__dict__

        if self._mentions(q, "pell check"):
            return DiophantineEquationsProblem(
                kind="pell_check",
                raw_query=raw,
                data={
                    "x": int(self._extract_number_after(q, ("x",))),
                    "y": int(self._extract_number_after(q, ("y",))),
                    "d": int(self._extract_number_after(q, ("d",))),
                    "n": int(self._extract_number_after(q, ("n",))),
                },
            ).__dict__

        if self._mentions(q, "pell fundamental"):
            return DiophantineEquationsProblem(
                kind="pell_fundamental_search",
                raw_query=raw,
                data={
                    "d": int(self._extract_number_after(q, ("d",))),
                    "limit": int(self._extract_positive_number_after(q, ("limit",), default=100)),
                },
            ).__dict__

        if self._mentions(q, "bruteforce equation"):
            return DiophantineEquationsProblem(
                kind="bruteforce_linear_search",
                raw_query=raw,
                data={**self._extract_abc(q), "bound": int(self._extract_positive_number_after(q, ("bound",), default=20))},
            ).__dict__

        if self._mentions(q, "nonnegative solutions"):
            return DiophantineEquationsProblem(
                kind="nonnegative_linear_solutions",
                raw_query=raw,
                data={**self._extract_abc(q), "bound": int(self._extract_positive_number_after(q, ("bound",), default=100))},
            ).__dict__

        if self._mentions(q, "frobenius two"):
            return DiophantineEquationsProblem(
                kind="frobenius_two",
                raw_query=raw,
                data={
                    "a": int(self._extract_positive_number_after(q, ("a",))),
                    "b": int(self._extract_positive_number_after(q, ("b",))),
                },
            ).__dict__

        if self._mentions(q, "divisibility check"):
            return DiophantineEquationsProblem(kind="linear_divisibility_check", raw_query=raw, data=self._extract_abc(q)).__dict__

        if self._mentions(q, "integer point on line"):
            return DiophantineEquationsProblem(
                kind="integer_point_on_line",
                raw_query=raw,
                data={
                    **self._extract_abc(q),
                    "x": int(self._extract_number_after(q, ("x",))),
                    "y": int(self._extract_number_after(q, ("y",))),
                },
            ).__dict__

        raise ValueError("Could not parse Diophantine equations query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)
        handlers = {
            "definition": self._solve_definition,
            "bezout_identity": self._solve_bezout_identity,
            "linear_solvability": self._solve_linear_solvability,
            "linear_particular_solution": self._solve_linear_particular_solution,
            "linear_general_solution": self._solve_linear_general_solution,
            "modular_linear_solve": self._solve_modular_linear_solve,
            "congruence_solvability": self._solve_congruence_solvability,
            "pythagorean_check": self._solve_pythagorean_check,
            "pythagorean_generate": self._solve_pythagorean_generate,
            "pell_check": self._solve_pell_check,
            "pell_fundamental_search": self._solve_pell_fundamental_search,
            "bruteforce_linear_search": self._solve_bruteforce_linear_search,
            "nonnegative_linear_solutions": self._solve_nonnegative_linear_solutions,
            "frobenius_two": self._solve_frobenius_two,
            "linear_divisibility_check": self._solve_linear_divisibility_check,
            "integer_point_on_line": self._solve_integer_point_on_line,
        }
        if p.kind not in handlers:
            raise ValueError(f"Unknown Diophantine equations kind: {p.kind}")
        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)
        if not isinstance(answer, DiophantineEquationsAnswer):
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
        if not isinstance(answer, DiophantineEquationsAnswer):
            return f"Diophantine equations result: {answer}"
        lines = [
            "Diophantine Equations Expert Decision",
            "-------------------------------------",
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

    def _solve_definition(self, p: DiophantineEquationsProblem) -> tuple[DiophantineEquationsAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("diophantine_equations"))
        answer = self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96)
        return answer, [Step("Retrieve definition", topic)]

    def _solve_bezout_identity(self, p: DiophantineEquationsProblem) -> tuple[DiophantineEquationsAnswer, list[Step]]:
        a, b = p.data["a"], p.data["b"]
        g, x, y = self._extended_gcd(a, b)
        answer = self._answer(
            "bezout_identity",
            "Computed gcd and Bezout coefficients.",
            {"gcd": g, "x": x, "y": y, "identity": f"{a}*{x} + {b}*{y} = {g}"},
            0.99,
        )
        return answer, [Step("Use extended Euclidean algorithm", answer.result["identity"])]

    def _solve_linear_solvability(self, p: DiophantineEquationsProblem) -> tuple[DiophantineEquationsAnswer, list[Step]]:
        a, b, c = p.data["a"], p.data["b"], p.data["c"]
        g = math.gcd(a, b)
        solvable = c % g == 0
        answer = self._answer("linear_solvability", "Checked integer solvability of ax+by=c.", {"gcd": g, "solvable": solvable}, 0.99)
        return answer, [Step("Linear Diophantine equation is solvable iff gcd(a,b) divides c", str(solvable))]

    def _solve_linear_particular_solution(self, p: DiophantineEquationsProblem) -> tuple[DiophantineEquationsAnswer, list[Step]]:
        a, b, c = p.data["a"], p.data["b"], p.data["c"]
        x0, y0, g = self._linear_particular(a, b, c)
        answer = self._answer(
            "linear_particular_solution",
            "Found one integer solution to ax+by=c.",
            {"x": x0, "y": y0, "gcd": g, "check": a * x0 + b * y0},
            0.99,
        )
        return answer, [Step("Scale Bezout coefficients by c/gcd(a,b)", f"x={x0}, y={y0}")]

    def _solve_linear_general_solution(self, p: DiophantineEquationsProblem) -> tuple[DiophantineEquationsAnswer, list[Step]]:
        a, b, c = p.data["a"], p.data["b"], p.data["c"]
        x0, y0, g = self._linear_particular(a, b, c)
        answer = self._answer(
            "linear_general_solution",
            "Computed general integer solution for ax+by=c.",
            {
                "particular": {"x0": x0, "y0": y0},
                "gcd": g,
                "general": {"x": f"{x0} + ({b // g})*t", "y": f"{y0} - ({a // g})*t", "parameter": "t in Z"},
            },
            0.99,
        )
        return answer, [Step("Use x=x0+(b/g)t, y=y0-(a/g)t", str(answer.result["general"]))]

    def _solve_modular_linear_solve(self, p: DiophantineEquationsProblem) -> tuple[DiophantineEquationsAnswer, list[Step]]:
        a, b, modulus = p.data["a"], p.data["b"], p.data["modulus"]
        solutions = self._solve_linear_congruence(a, b, modulus)
        answer = self._answer("modular_linear_solve", "Solved linear congruence ax congruent to b mod m.", {"solutions": solutions, "count": len(solutions)}, 0.99)
        return answer, [Step("Reduce by gcd and solve modular inverse where possible", str(solutions))]

    def _solve_congruence_solvability(self, p: DiophantineEquationsProblem) -> tuple[DiophantineEquationsAnswer, list[Step]]:
        a, b, modulus = p.data["a"], p.data["b"], p.data["modulus"]
        g = math.gcd(a, modulus)
        solvable = b % g == 0
        answer = self._answer("congruence_solvability", "Checked solvability of ax congruent to b mod m.", {"gcd": g, "solvable": solvable}, 0.99)
        return answer, [Step("Congruence solvable iff gcd(a,m) divides b", str(solvable))]

    def _solve_pythagorean_check(self, p: DiophantineEquationsProblem) -> tuple[DiophantineEquationsAnswer, list[Step]]:
        a, b, c = abs(p.data["a"]), abs(p.data["b"]), abs(p.data["c"])
        is_triple = a * a + b * b == c * c
        primitive = is_triple and math.gcd(math.gcd(a, b), c) == 1
        answer = self._answer("pythagorean_check", "Checked whether integers form a Pythagorean triple.", {"is_triple": is_triple, "primitive": primitive}, 0.99)
        return answer, [Step("Check a^2+b^2=c^2 and gcd(a,b,c)=1 for primitive", str(answer.result))]

    def _solve_pythagorean_generate(self, p: DiophantineEquationsProblem) -> tuple[DiophantineEquationsAnswer, list[Step]]:
        m, n = p.data["m"], p.data["n"]
        if m <= n or n <= 0:
            raise ValueError("Require m > n > 0.")
        a = m * m - n * n
        b = 2 * m * n
        c = m * m + n * n
        primitive = math.gcd(math.gcd(a, b), c) == 1
        answer = self._answer("pythagorean_generate", "Generated Pythagorean triple using Euclid's formula.", {"a": a, "b": b, "c": c, "primitive": primitive}, 0.99)
        return answer, [Step("Use a=m^2-n^2, b=2mn, c=m^2+n^2", f"{a}, {b}, {c}")]

    def _solve_pell_check(self, p: DiophantineEquationsProblem) -> tuple[DiophantineEquationsAnswer, list[Step]]:
        x, y, d, n = p.data["x"], p.data["y"], p.data["d"], p.data["n"]
        value = x * x - d * y * y
        answer = self._answer("pell_check", "Checked Pell-type equation x^2 - D y^2 = N.", {"value": value, "satisfies": value == n}, 0.99)
        return answer, [Step("Substitute x,y into x^2-Dy^2", str(value))]

    def _solve_pell_fundamental_search(self, p: DiophantineEquationsProblem) -> tuple[DiophantineEquationsAnswer, list[Step]]:
        d, limit = p.data["d"], p.data["limit"]
        if int(math.isqrt(d)) ** 2 == d:
            raise ValueError("Pell equation requires nonsquare D.")
        solution = None
        for y in range(1, limit + 1):
            x2 = 1 + d * y * y
            x = math.isqrt(x2)
            if x * x == x2:
                solution = {"x": x, "y": y}
                break
        answer = self._answer(
            "pell_fundamental_search",
            "Searched for small fundamental solution of x^2 - D y^2 = 1.",
            {"solution": solution, "searched_y_limit": limit},
            0.90,
        )
        return answer, [Step("Brute-force y and test whether 1+D*y^2 is square", str(solution))]

    def _solve_bruteforce_linear_search(self, p: DiophantineEquationsProblem) -> tuple[DiophantineEquationsAnswer, list[Step]]:
        a, b, c, bound = p.data["a"], p.data["b"], p.data["c"], p.data["bound"]
        solutions = []
        for x in range(-bound, bound + 1):
            for y in range(-bound, bound + 1):
                if a * x + b * y == c:
                    solutions.append({"x": x, "y": y})
        answer = self._answer("bruteforce_linear_search", "Brute-force searched bounded integer solutions to ax+by=c.", {"solutions": solutions, "count": len(solutions), "bound": bound}, 0.95)
        return answer, [Step("Check every integer pair in [-bound,bound]^2", f"{len(solutions)} solutions")]

    def _solve_nonnegative_linear_solutions(self, p: DiophantineEquationsProblem) -> tuple[DiophantineEquationsAnswer, list[Step]]:
        a, b, c, bound = p.data["a"], p.data["b"], p.data["c"], p.data["bound"]
        solutions = []
        for x in range(0, bound + 1):
            for y in range(0, bound + 1):
                if a * x + b * y == c:
                    solutions.append({"x": x, "y": y})
        answer = self._answer("nonnegative_linear_solutions", "Searched nonnegative integer solutions to ax+by=c.", {"solutions": solutions, "count": len(solutions), "bound": bound}, 0.96)
        return answer, [Step("Check every pair x,y >= 0 up to bound", f"{len(solutions)} solutions")]

    def _solve_frobenius_two(self, p: DiophantineEquationsProblem) -> tuple[DiophantineEquationsAnswer, list[Step]]:
        a, b = p.data["a"], p.data["b"]
        if math.gcd(a, b) != 1:
            raise ValueError("Two-number Frobenius formula requires gcd(a,b)=1.")
        number = a * b - a - b
        answer = self._answer("frobenius_two", "Computed Frobenius number for two coprime positive integers.", {"frobenius_number": number}, 0.99)
        return answer, [Step("Use ab-a-b for coprime a,b", str(number))]

    def _solve_linear_divisibility_check(self, p: DiophantineEquationsProblem) -> tuple[DiophantineEquationsAnswer, list[Step]]:
        a, b, c = p.data["a"], p.data["b"], p.data["c"]
        g = math.gcd(a, b)
        divides = c % g == 0
        answer = self._answer("linear_divisibility_check", "Checked gcd divisibility condition for ax+by=c.", {"gcd": g, "gcd_divides_c": divides}, 0.99)
        return answer, [Step("Check gcd(a,b) divides c", str(divides))]

    def _solve_integer_point_on_line(self, p: DiophantineEquationsProblem) -> tuple[DiophantineEquationsAnswer, list[Step]]:
        a, b, c, x, y = p.data["a"], p.data["b"], p.data["c"], p.data["x"], p.data["y"]
        value = a * x + b * y
        answer = self._answer("integer_point_on_line", "Checked whether integer point satisfies ax+by=c.", {"satisfies": value == c, "left_value": value}, 0.99)
        return answer, [Step("Substitute x,y into ax+by", str(value))]

    def _expected_value(self, p: DiophantineEquationsProblem) -> dict[str, Any]:
        d = p.data
        if p.kind == "linear_solvability":
            return {"key": "solvable", "value": d["c"] % math.gcd(d["a"], d["b"]) == 0}
        if p.kind == "congruence_solvability":
            return {"key": "solvable", "value": d["b"] % math.gcd(d["a"], d["modulus"]) == 0}
        if p.kind == "pythagorean_check":
            return {"key": "is_triple", "value": d["a"] * d["a"] + d["b"] * d["b"] == d["c"] * d["c"]}
        if p.kind == "pell_check":
            return {"key": "satisfies", "value": d["x"] * d["x"] - d["d"] * d["y"] * d["y"] == d["n"]}
        if p.kind == "frobenius_two":
            return {"key": "frobenius_number", "value": d["a"] * d["b"] - d["a"] - d["b"]}
        if p.kind == "integer_point_on_line":
            return {"key": "satisfies", "value": d["a"] * d["x"] + d["b"] * d["y"] == d["c"]}
        raise ValueError(f"No verification expected value for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> DiophantineEquationsAnswer:
        return DiophantineEquationsAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Solutions are required to be integers unless nonnegative solutions are explicitly requested.",
                "Linear Diophantine equation form is ax + by = c.",
                "Congruence form is ax congruent to b mod m.",
                "Pell-type form is x^2 - D*y^2 = N.",
                "Brute-force searches are bounded and educational, not complete infinite-solution solvers.",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=[
                "Ask for multi-variable Diophantine systems, quadratic forms, elliptic-curve Diophantine equations, continued-fraction Pell solver, modular obstruction analysis, or SMT/SAT integer solver integration."
            ],
        )

    def _coerce(self, problem: dict[str, Any]) -> DiophantineEquationsProblem:
        if isinstance(problem, DiophantineEquationsProblem):
            return problem
        return DiophantineEquationsProblem(kind=problem["kind"], raw_query=problem["raw_query"], data=problem.get("data", {}))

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
    def _linear_particular(cls, a: int, b: int, c: int) -> tuple[int, int, int]:
        g, x, y = cls._extended_gcd(a, b)
        if c % g != 0:
            raise ValueError("No integer solution because gcd(a,b) does not divide c.")
        scale = c // g
        return x * scale, y * scale, g

    @classmethod
    def _mod_inverse(cls, a: int, modulus: int) -> int:
        g, x, _ = cls._extended_gcd(a, modulus)
        if g != 1:
            raise ValueError("Modular inverse does not exist.")
        return x % modulus

    @classmethod
    def _solve_linear_congruence(cls, a: int, b: int, modulus: int) -> list[int]:
        if modulus <= 0:
            raise ValueError("Modulus must be positive.")
        g = math.gcd(a, modulus)
        if b % g != 0:
            return []
        reduced_a = a // g
        reduced_b = b // g
        reduced_m = modulus // g
        inverse = cls._mod_inverse(reduced_a % reduced_m, reduced_m)
        x0 = (inverse * reduced_b) % reduced_m
        return sorted([x0 + k * reduced_m for k in range(g)])

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(
            query.lower().strip().replace("diophantine-equations", "diophantine equations").replace("diophantine-equation", "diophantine equation").replace("bézout", "bezout").split()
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
            raise ValueError(f"Expected positive value after {anchors}, got {value}.")
        return value

    @classmethod
    def _extract_abc(cls, query: str) -> dict[str, int]:
        return {
            "a": int(cls._extract_number_after(query, ("a",))),
            "b": int(cls._extract_number_after(query, ("b",))),
            "c": int(cls._extract_number_after(query, ("c",))),
        }

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "diophantine equations": "diophantine_equations",
            "diophantine equation": "diophantine_equations",
            "linear": "linear_diophantine_equation",
            "bezout": "bezout_identity",
            "congruence": "linear_congruence",
            "modular": "linear_congruence",
            "pythagorean": "pythagorean_triples",
            "pell": "pell_equation",
            "frobenius": "frobenius_coin_problem",
            "integer solution": "integer_solutions",
        }
        for key, value in mapping.items():
            if key in query:
                return value
        return "diophantine_equations"
