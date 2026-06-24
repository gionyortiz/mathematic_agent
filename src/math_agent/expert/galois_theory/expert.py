"""Galois Theory Expert Agent.

Complete galois-theory reasoning subsystem.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class GaloisTheoryProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class GaloisTheoryAnswer:
    topic: str
    conclusion: str
    result: dict[str, Any]
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class GaloisTheoryExpert(ExpertModule):
    name = "galois_theory"
    description = (
        "Galois theory expert for discriminants, quadratic irreducibility/group identification, "
        "finite-field extension orders, fixed-field degree relations, and cyclotomic extension degree."
    )

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define galois theory",
            "quadratic discriminant a 1 b -3 c 2",
            "cubic discriminant a 1 b 0 c -1 d 1",
            "quadratic irreducible over q a 1 b 0 c 1",
            "quadratic galois group a 1 b 0 c -1",
            "finite field size p 3 n 4",
            "frobenius group order p 5 n 2",
            "fixed field degree extension_degree 12 subgroup_order 3",
            "subgroup order extension_degree 12 fixed_degree 4",
            "cyclotomic degree n 10",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "galois theory",
            "quadratic discriminant",
            "cubic discriminant",
            "quadratic irreducible",
            "quadratic galois group",
            "finite field size",
            "frobenius group order",
            "fixed field degree",
            "subgroup order",
            "cyclotomic degree",
        )
        return 0.95 if any(term in q for term in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "quadratic discriminant"):
            return self._mk(
                "quadratic_discriminant",
                raw,
                {
                    "a": self._extract_number_after(q, ("a",)),
                    "b": self._extract_number_after(q, ("b",)),
                    "c": self._extract_number_after(q, ("c",)),
                },
            )

        if self._mentions(q, "cubic discriminant"):
            return self._mk(
                "cubic_discriminant",
                raw,
                {
                    "a": self._extract_number_after(q, ("a",)),
                    "b": self._extract_number_after(q, ("b",)),
                    "c": self._extract_number_after(q, ("c",)),
                    "d": self._extract_number_after(q, ("d",)),
                },
            )

        if self._mentions(q, "quadratic irreducible"):
            return self._mk(
                "quadratic_irreducibility",
                raw,
                {
                    "a": self._extract_number_after(q, ("a",)),
                    "b": self._extract_number_after(q, ("b",)),
                    "c": self._extract_number_after(q, ("c",)),
                },
            )

        if self._mentions(q, "quadratic galois group"):
            return self._mk(
                "quadratic_galois_group",
                raw,
                {
                    "a": self._extract_number_after(q, ("a",)),
                    "b": self._extract_number_after(q, ("b",)),
                    "c": self._extract_number_after(q, ("c",)),
                },
            )

        if self._mentions(q, "frobenius group order"):
            return self._mk(
                "frobenius_group_order",
                raw,
                {
                    "p": int(self._extract_positive_number_after(q, ("p",))),
                    "n": int(self._extract_positive_number_after(q, ("n",))),
                },
            )

        if self._mentions(q, "finite field size"):
            return self._mk(
                "finite_field_size",
                raw,
                {
                    "p": int(self._extract_positive_number_after(q, ("p",))),
                    "n": int(self._extract_positive_number_after(q, ("n",))),
                },
            )

        if self._mentions(q, "fixed field degree"):
            return self._mk(
                "fixed_field_degree",
                raw,
                {
                    "extension_degree": int(self._extract_positive_number_after(q, ("extension_degree", "group_order"))),
                    "subgroup_order": int(self._extract_positive_number_after(q, ("subgroup_order",))),
                },
            )

        if self._mentions(q, "subgroup order"):
            return self._mk(
                "subgroup_order",
                raw,
                {
                    "extension_degree": int(self._extract_positive_number_after(q, ("extension_degree", "group_order"))),
                    "fixed_degree": int(self._extract_positive_number_after(q, ("fixed_degree",))),
                },
            )

        if self._mentions(q, "cyclotomic degree"):
            return self._mk(
                "cyclotomic_degree",
                raw,
                {"n": int(self._extract_positive_number_after(q, ("n",)))},
            )

        if self._mentions(q, "define", "what is", "explain"):
            return self._mk("definition", raw, {"topic": self._detect_topic(q)})

        raise ValueError("Could not parse galois theory query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)
        handlers = {
            "definition": self._solve_definition,
            "quadratic_discriminant": self._solve_quadratic_discriminant,
            "cubic_discriminant": self._solve_cubic_discriminant,
            "quadratic_irreducibility": self._solve_quadratic_irreducibility,
            "quadratic_galois_group": self._solve_quadratic_galois_group,
            "finite_field_size": self._solve_finite_field_size,
            "frobenius_group_order": self._solve_frobenius_group_order,
            "fixed_field_degree": self._solve_fixed_field_degree,
            "subgroup_order": self._solve_subgroup_order,
            "cyclotomic_degree": self._solve_cyclotomic_degree,
        }
        if p.kind not in handlers:
            raise ValueError(f"Unknown galois theory kind: {p.kind}")
        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)
        if not isinstance(answer, GaloisTheoryAnswer):
            return False, 0.0

        try:
            expected = self._expected_value(p)
            key = expected["key"]
            value = expected["value"]
            actual = answer.result[key]
            ok = self._close(actual, value) if isinstance(value, float) else actual == value
            return ok, answer.confidence if ok else 0.0
        except Exception:
            return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, GaloisTheoryAnswer):
            return f"Galois theory result: {answer}"

        lines = [
            "Galois Theory Expert Decision",
            "-----------------------------",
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

    def _solve_definition(self, p: GaloisTheoryProblem) -> tuple[GaloisTheoryAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("galois_theory"))
        answer = self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96)
        return answer, [Step("Retrieve definition", topic)]

    def _solve_quadratic_discriminant(self, p: GaloisTheoryProblem) -> tuple[GaloisTheoryAnswer, list[Step]]:
        a, b, c = p.data["a"], p.data["b"], p.data["c"]
        disc = b * b - 4 * a * c
        answer = self._answer("quadratic_discriminant", "Computed quadratic discriminant.", {"discriminant": disc}, 0.99)
        return answer, [Step("Delta = b^2 - 4ac", str(disc))]

    def _solve_cubic_discriminant(self, p: GaloisTheoryProblem) -> tuple[GaloisTheoryAnswer, list[Step]]:
        a, b, c, d = p.data["a"], p.data["b"], p.data["c"], p.data["d"]
        disc = b * b * c * c - 4 * a * c * c * c - 4 * b * b * b * d - 27 * a * a * d * d + 18 * a * b * c * d
        answer = self._answer("cubic_discriminant", "Computed cubic discriminant.", {"discriminant": disc}, 0.99)
        return answer, [Step("Use cubic discriminant polynomial formula", str(disc))]

    def _solve_quadratic_irreducibility(self, p: GaloisTheoryProblem) -> tuple[GaloisTheoryAnswer, list[Step]]:
        disc = self._quadratic_discriminant(p.data["a"], p.data["b"], p.data["c"])
        irreducible = not self._is_integer_square(disc)
        answer = self._answer(
            "quadratic_irreducibility",
            "Classified quadratic over Q via discriminant-square test.",
            {"irreducible": irreducible, "discriminant": disc},
            0.98,
        )
        return answer, [Step("Quadratic reducible iff discriminant is square in Q", str(irreducible))]

    def _solve_quadratic_galois_group(self, p: GaloisTheoryProblem) -> tuple[GaloisTheoryAnswer, list[Step]]:
        disc = self._quadratic_discriminant(p.data["a"], p.data["b"], p.data["c"])
        irreducible = not self._is_integer_square(disc)
        group = "C2" if irreducible else "trivial"
        answer = self._answer(
            "quadratic_galois_group",
            "Determined quadratic Galois group over Q from discriminant square test.",
            {"group": group, "discriminant": disc},
            0.98,
        )
        return answer, [Step("Irreducible quadratic over Q gives group C2", group)]

    def _solve_finite_field_size(self, p: GaloisTheoryProblem) -> tuple[GaloisTheoryAnswer, list[Step]]:
        p_char = p.data["p"]
        n = p.data["n"]
        size = p_char**n
        answer = self._answer("finite_field_size", "Computed finite field size p^n.", {"size": size}, 0.99)
        return answer, [Step("|F_(p^n)| = p^n", str(size))]

    def _solve_frobenius_group_order(self, p: GaloisTheoryProblem) -> tuple[GaloisTheoryAnswer, list[Step]]:
        n = p.data["n"]
        answer = self._answer(
            "frobenius_group_order",
            "Computed order of Gal(F_(p^n)/F_p).",
            {"order": n},
            0.99,
        )
        return answer, [Step("Frobenius-generated Galois group is cyclic of order n", str(n))]

    def _solve_fixed_field_degree(self, p: GaloisTheoryProblem) -> tuple[GaloisTheoryAnswer, list[Step]]:
        ext = p.data["extension_degree"]
        subgroup = p.data["subgroup_order"]
        if ext % subgroup != 0:
            raise ValueError("subgroup_order must divide extension_degree.")
        degree = ext // subgroup
        answer = self._answer(
            "fixed_field_degree",
            "Computed fixed-field degree via fundamental theorem ratio.",
            {"fixed_degree": degree},
            0.99,
        )
        return answer, [Step("[L^H:K] = |G|/|H|", str(degree))]

    def _solve_subgroup_order(self, p: GaloisTheoryProblem) -> tuple[GaloisTheoryAnswer, list[Step]]:
        ext = p.data["extension_degree"]
        fixed = p.data["fixed_degree"]
        if ext % fixed != 0:
            raise ValueError("fixed_degree must divide extension_degree.")
        order = ext // fixed
        answer = self._answer("subgroup_order", "Computed subgroup order from fixed-field degree.", {"subgroup_order": order}, 0.99)
        return answer, [Step("|H| = |G|/[L^H:K]", str(order))]

    def _solve_cyclotomic_degree(self, p: GaloisTheoryProblem) -> tuple[GaloisTheoryAnswer, list[Step]]:
        n = p.data["n"]
        degree = self._euler_phi(n)
        answer = self._answer("cyclotomic_degree", "Computed cyclotomic extension degree phi(n).", {"degree": degree}, 0.99)
        return answer, [Step("[Q(zeta_n):Q] = phi(n)", str(degree))]

    def _expected_value(self, p: GaloisTheoryProblem) -> dict[str, Any]:
        d = p.data
        if p.kind == "definition":
            topic = d["topic"]
            return {"key": "definition", "value": self.knowledge.get(topic, self.knowledge.get("galois_theory"))}
        if p.kind == "quadratic_discriminant":
            return {"key": "discriminant", "value": self._quadratic_discriminant(d["a"], d["b"], d["c"]) }
        if p.kind == "cubic_discriminant":
            a, b, c, dd = d["a"], d["b"], d["c"], d["d"]
            disc = b * b * c * c - 4 * a * c * c * c - 4 * b * b * b * dd - 27 * a * a * dd * dd + 18 * a * b * c * dd
            return {"key": "discriminant", "value": disc}
        if p.kind == "quadratic_irreducibility":
            disc = self._quadratic_discriminant(d["a"], d["b"], d["c"])
            return {"key": "irreducible", "value": not self._is_integer_square(disc)}
        if p.kind == "quadratic_galois_group":
            disc = self._quadratic_discriminant(d["a"], d["b"], d["c"])
            return {"key": "group", "value": "C2" if not self._is_integer_square(disc) else "trivial"}
        if p.kind == "finite_field_size":
            return {"key": "size", "value": d["p"] ** d["n"]}
        if p.kind == "frobenius_group_order":
            return {"key": "order", "value": d["n"]}
        if p.kind == "fixed_field_degree":
            return {"key": "fixed_degree", "value": d["extension_degree"] // d["subgroup_order"]}
        if p.kind == "subgroup_order":
            return {"key": "subgroup_order", "value": d["extension_degree"] // d["fixed_degree"]}
        if p.kind == "cyclotomic_degree":
            return {"key": "degree", "value": self._euler_phi(d["n"])}
        raise ValueError(f"No expected value definition for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> GaloisTheoryAnswer:
        return GaloisTheoryAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Base-field statements are interpreted over Q unless query says otherwise.",
                "Discriminant-square tests use integer-square checks for parsed integer-like coefficients.",
                "Finite Galois correspondence formulas are applied algebraically to provided degrees/orders.",
            ],
            checks=["Primary numeric and categorical outputs are recomputed in verify()."],
            confidence=confidence,
            next_steps=["Ask for splitting fields, solvability by radicals, transitivity, decomposition groups, or resolvent-based group diagnostics."],
        )

    def _coerce(self, problem: dict[str, Any]) -> GaloisTheoryProblem:
        if isinstance(problem, GaloisTheoryProblem):
            return problem
        return GaloisTheoryProblem(kind=problem["kind"], raw_query=problem.get("raw_query", ""), data=problem.get("data", {}))

    @staticmethod
    def _mk(kind: str, raw_query: str, data: dict[str, Any]) -> dict[str, Any]:
        return GaloisTheoryProblem(kind=kind, raw_query=raw_query, data=data).__dict__

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(query.lower().strip().replace("galois-theory", "galois theory").split())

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

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "galois theory": "galois_theory",
            "quadratic discriminant": "quadratic_discriminant",
            "cubic discriminant": "cubic_discriminant",
            "irreducible": "quadratic_irreducibility",
            "galois group": "quadratic_galois_group",
            "finite field": "finite_field_size",
            "frobenius": "frobenius_group_order",
            "fixed field": "fixed_field_degree",
            "cyclotomic": "cyclotomic_degree",
        }
        for key, value in mapping.items():
            if key in query:
                return value
        return "galois_theory"

    @staticmethod
    def _quadratic_discriminant(a: float, b: float, c: float) -> float:
        return b * b - 4 * a * c

    @staticmethod
    def _is_integer_square(x: float) -> bool:
        if not math.isclose(x, round(x), rel_tol=0.0, abs_tol=1e-9):
            return False
        n = int(round(x))
        if n < 0:
            return False
        r = int(math.isqrt(n))
        return r * r == n

    @staticmethod
    def _euler_phi(n: int) -> int:
        if n <= 0:
            raise ValueError("n must be positive.")
        result = n
        x = n
        p = 2
        while p * p <= x:
            if x % p == 0:
                while x % p == 0:
                    x //= p
                result -= result // p
            p += 1
        if x > 1:
            result -= result // x
        return result

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-8) -> bool:
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)
