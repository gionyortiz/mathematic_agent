"""Geometric Number Theory Expert Agent."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class GeometricNumberTheoryProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class GeometricNumberTheoryAnswer:
    topic: str
    conclusion: str
    result: dict[str, Any]
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class GeometricNumberTheoryExpert(ExpertModule):
    name = "geometric_number_theory"
    description = (
        "Geometric number theory expert for lattice arithmetic, Pick's theorem, "
        "primitive vectors, Pythagorean triples, and sum-of-two-squares checks."
    )

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define geometric number theory",
            "pythagorean triple m 2 n 1",
            "lattice distance squared x1 0 y1 0 x2 3 y2 4",
            "pick theorem interior area 12 boundary 10",
            "primitive direction a 5 b 12",
            "sum two squares n 65",
            "visible lattice probability",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "geometric number theory",
            "lattice",
            "pick theorem",
            "pythagorean triple",
            "primitive direction",
            "sum two squares",
            "visible lattice",
        )
        return 0.95 if any(t in q for t in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "pythagorean triple"):
            m = int(self._extract_number_after(q, ("m",)))
            n = int(self._extract_number_after(q, ("n",)))
            return self._mk("pythagorean_triple_from_mn", raw, {"m": m, "n": n})

        if self._mentions(q, "lattice distance squared"):
            x1 = self._extract_number_after(q, ("x1",), default=0.0)
            y1 = self._extract_number_after(q, ("y1",), default=0.0)
            x2 = self._extract_number_after(q, ("x2",), default=0.0)
            y2 = self._extract_number_after(q, ("y2",), default=0.0)
            return self._mk("lattice_distance_squared", raw, {"x1": x1, "y1": y1, "x2": x2, "y2": y2})

        if self._mentions(q, "pick theorem", "pick's theorem"):
            area = self._extract_number_after(q, ("area",))
            boundary = int(self._extract_number_after(q, ("boundary", "b")))
            return self._mk("pick_interior_points", raw, {"area": area, "boundary": boundary})

        if self._mentions(q, "primitive direction", "primitive vector"):
            a = int(self._extract_number_after(q, ("a",)))
            b = int(self._extract_number_after(q, ("b",)))
            return self._mk("primitive_direction_check", raw, {"a": a, "b": b})

        if self._mentions(q, "sum two squares", "sum of two squares"):
            n = int(self._extract_number_after(q, ("n",)))
            return self._mk("sum_two_squares_check", raw, {"n": n})

        if self._mentions(q, "visible lattice probability", "visible lattice"):
            return self._mk("visible_probability_constant", raw, {})

        if self._mentions(q, "define", "what is", "explain"):
            return self._mk("definition", raw, {"topic": "geometric_number_theory"})

        raise ValueError("Could not parse geometric number theory query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)
        handlers = {
            "definition": self._solve_definition,
            "pythagorean_triple_from_mn": self._solve_pythagorean_triple_from_mn,
            "lattice_distance_squared": self._solve_lattice_distance_squared,
            "pick_interior_points": self._solve_pick_interior_points,
            "primitive_direction_check": self._solve_primitive_direction_check,
            "sum_two_squares_check": self._solve_sum_two_squares_check,
            "visible_probability_constant": self._solve_visible_probability_constant,
        }
        if p.kind not in handlers:
            raise ValueError(f"Unknown geometric number theory kind: {p.kind}")
        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)
        if not isinstance(answer, GeometricNumberTheoryAnswer):
            return False, 0.0
        try:
            expected = self._expected_value(p)
            key = expected["key"]
            value = expected["value"]
            actual = answer.result[key]

            if isinstance(value, float):
                ok = math.isclose(float(actual), float(value), rel_tol=1e-8, abs_tol=1e-8)
            elif isinstance(value, list):
                ok = actual == value
            else:
                ok = actual == value
            return ok, answer.confidence if ok else 0.0
        except Exception:
            return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, GeometricNumberTheoryAnswer):
            return f"Geometric number theory result: {answer}"

        lines = [
            "Geometric Number Theory Expert Decision",
            "---------------------------------------",
            f"Topic: {answer.topic}",
            f"Conclusion: {answer.conclusion}",
            "",
            "Reasoning steps:",
        ]
        for idx, step in enumerate(steps, 1):
            lines.append(f"  {idx}. {step}")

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
        return "\n".join(lines)

    def relevant_knowledge(self, problem: dict[str, Any]) -> list[str]:
        return notes_for(self._coerce(problem).kind)

    def _solve_definition(self, p: GeometricNumberTheoryProblem) -> tuple[GeometricNumberTheoryAnswer, list[Step]]:
        definition = self.knowledge["geometric_number_theory"]
        answer = self._answer("geometric_number_theory", "Provided geometric number theory definition.", {"definition": definition}, 0.96)
        return answer, [Step("Retrieve domain definition", "geometric_number_theory")]

    def _solve_pythagorean_triple_from_mn(self, p: GeometricNumberTheoryProblem) -> tuple[GeometricNumberTheoryAnswer, list[Step]]:
        m, n = p.data["m"], p.data["n"]
        if m <= n or n <= 0:
            raise ValueError("Require integers m > n > 0.")
        a = m * m - n * n
        b = 2 * m * n
        c = m * m + n * n
        triple = sorted([a, b, c])
        answer = self._answer("pythagorean_triple", "Generated Euclid-form Pythagorean triple.", {"triple": triple}, 0.99)
        return answer, [Step("Apply Euclid formulas", str(triple))]

    def _solve_lattice_distance_squared(self, p: GeometricNumberTheoryProblem) -> tuple[GeometricNumberTheoryAnswer, list[Step]]:
        dx = p.data["x2"] - p.data["x1"]
        dy = p.data["y2"] - p.data["y1"]
        dist2 = dx * dx + dy * dy
        answer = self._answer("lattice_distance_squared", "Computed squared lattice distance.", {"distance_squared": dist2}, 0.99)
        return answer, [Step("Compute delta vector", str([dx, dy])), Step("Square and sum", str(dist2))]

    def _solve_pick_interior_points(self, p: GeometricNumberTheoryProblem) -> tuple[GeometricNumberTheoryAnswer, list[Step]]:
        area = p.data["area"]
        boundary = p.data["boundary"]
        interior = area - boundary / 2.0 + 1
        if abs(interior - round(interior)) < 1e-9:
            interior = int(round(interior))
        answer = self._answer("pick_theorem", "Computed interior lattice points via Pick's theorem.", {"interior_points": interior}, 0.98)
        return answer, [Step("I = A - B/2 + 1", str(interior))]

    def _solve_primitive_direction_check(self, p: GeometricNumberTheoryProblem) -> tuple[GeometricNumberTheoryAnswer, list[Step]]:
        a, b = abs(p.data["a"]), abs(p.data["b"])
        g = math.gcd(a, b)
        primitive = g == 1 and not (a == 0 and b == 0)
        answer = self._answer("primitive_vector", "Checked whether direction is primitive.", {"primitive": primitive, "gcd": g}, 0.99)
        return answer, [Step("Compute gcd(|a|,|b|)", str(g))]

    def _solve_sum_two_squares_check(self, p: GeometricNumberTheoryProblem) -> tuple[GeometricNumberTheoryAnswer, list[Step]]:
        n = p.data["n"]
        if n < 0:
            possible = False
        else:
            possible = self._sum_two_squares_possible(n)
        answer = self._answer("sum_of_two_squares", "Checked representability as x^2 + y^2.", {"possible": possible}, 0.97)
        return answer, [Step("Apply prime-factor criterion", str(possible))]

    def _solve_visible_probability_constant(self, p: GeometricNumberTheoryProblem) -> tuple[GeometricNumberTheoryAnswer, list[Step]]:
        value = 6.0 / (math.pi * math.pi)
        answer = self._answer("visible_lattice_points", "Returned coprime visibility probability constant.", {"probability": value}, 0.99)
        return answer, [Step("Use formula 6/pi^2", str(value))]

    def _expected_value(self, p: GeometricNumberTheoryProblem) -> dict[str, Any]:
        d = p.data
        if p.kind == "definition":
            return {"key": "definition", "value": self.knowledge["geometric_number_theory"]}
        if p.kind == "pythagorean_triple_from_mn":
            m, n = d["m"], d["n"]
            triple = sorted([m * m - n * n, 2 * m * n, m * m + n * n])
            return {"key": "triple", "value": triple}
        if p.kind == "lattice_distance_squared":
            dx = d["x2"] - d["x1"]
            dy = d["y2"] - d["y1"]
            return {"key": "distance_squared", "value": dx * dx + dy * dy}
        if p.kind == "pick_interior_points":
            interior = d["area"] - d["boundary"] / 2.0 + 1
            if abs(interior - round(interior)) < 1e-9:
                interior = int(round(interior))
            return {"key": "interior_points", "value": interior}
        if p.kind == "primitive_direction_check":
            g = math.gcd(abs(d["a"]), abs(d["b"]))
            return {"key": "primitive", "value": g == 1 and not (d["a"] == 0 and d["b"] == 0)}
        if p.kind == "sum_two_squares_check":
            return {"key": "possible", "value": self._sum_two_squares_possible(d["n"]) if d["n"] >= 0 else False}
        if p.kind == "visible_probability_constant":
            return {"key": "probability", "value": 6.0 / (math.pi * math.pi)}
        raise ValueError(f"No expected value for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> GeometricNumberTheoryAnswer:
        return GeometricNumberTheoryAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Arithmetic operations use integer number-theoretic conventions unless stated otherwise.",
                "Lattice computations are interpreted in Z^2 for numeric tasks.",
            ],
            checks=["Primary outputs are independently recomputed during verify()."],
            confidence=confidence,
            next_steps=["Ask for Minkowski bounds, convex-body arguments, or lattice-point asymptotics."],
        )

    def _coerce(self, problem: dict[str, Any]) -> GeometricNumberTheoryProblem:
        if isinstance(problem, GeometricNumberTheoryProblem):
            return problem
        return GeometricNumberTheoryProblem(problem["kind"], problem.get("raw_query", ""), problem.get("data", {}))

    @staticmethod
    def _mk(kind: str, raw_query: str, data: dict[str, Any]) -> dict[str, Any]:
        return GeometricNumberTheoryProblem(kind=kind, raw_query=raw_query, data=data).__dict__

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(query.lower().replace("pick's", "pick").replace("geometric-number-theory", "geometric number theory").split())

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
    def _sum_two_squares_possible(n: int) -> bool:
        if n < 0:
            return False
        if n == 0:
            return True

        x = n
        p = 2
        while p * p <= x:
            exp = 0
            while x % p == 0:
                x //= p
                exp += 1
            if p % 4 == 3 and exp % 2 == 1:
                return False
            p += 1 if p == 2 else 2
        if x % 4 == 3:
            return False
        return True
