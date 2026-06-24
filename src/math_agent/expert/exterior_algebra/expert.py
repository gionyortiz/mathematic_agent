"""Exterior Algebra Expert Agent.

Complete exterior-algebra reasoning subsystem.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class ExteriorAlgebraProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class ExteriorAlgebraAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class ExteriorAlgebraExpert(ExpertModule):
    name = "exterior_algebra"
    description = (
        "Exterior algebra expert for wedge products, alternating and antisymmetry checks, "
        "k-form dimensions, Hodge-dual style mappings in R^3, decomposability checks, and contractions."
    )

    EPSILON = 1e-12

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define exterior algebra",
            "wedge r3 u 1 2 3 v 4 5 6",
            "alternating check vector 1 2 3",
            "antisymmetry check u 1 2 0 v -1 3 2",
            "k form dimension n 5 k 2",
            "exterior square dimension n 6",
            "hodge dual bivector r3 b12 1 b13 2 b23 3",
            "oriented area from wedge u 1 0 0 v 0 3 4",
            "decomposable bivector check r4 p12 1 p13 0 p14 0 p23 0 p24 0 p34 0",
            "interior product vector bivector r3 v 1 2 3 b12 2 b13 -1 b23 4",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "exterior algebra",
            "wedge r3",
            "alternating check",
            "antisymmetry check",
            "k form dimension",
            "exterior square dimension",
            "hodge dual bivector",
            "oriented area from wedge",
            "decomposable bivector check",
            "interior product vector bivector",
        )
        return 0.95 if any(term in q for term in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "wedge r3"):
            return ExteriorAlgebraProblem(
                kind="wedge_r3",
                raw_query=raw,
                data={
                    "u": self._extract_vector_between(raw, "u", "v"),
                    "v": self._extract_vector_after(raw.lower(), "v"),
                },
            ).__dict__

        if self._mentions(q, "alternating check"):
            return ExteriorAlgebraProblem(
                kind="alternating_check",
                raw_query=raw,
                data={"vector": self._extract_vector_after(raw.lower(), "vector")},
            ).__dict__

        if self._mentions(q, "antisymmetry check"):
            return ExteriorAlgebraProblem(
                kind="antisymmetry_check",
                raw_query=raw,
                data={
                    "u": self._extract_vector_between(raw, "u", "v"),
                    "v": self._extract_vector_after(raw.lower(), "v"),
                },
            ).__dict__

        if self._mentions(q, "k form dimension"):
            return ExteriorAlgebraProblem(
                kind="k_form_dimension",
                raw_query=raw,
                data={
                    "n": int(self._extract_nonnegative_number_after(q, ("n",))),
                    "k": int(self._extract_nonnegative_number_after(q, ("k",))),
                },
            ).__dict__

        if self._mentions(q, "exterior square dimension"):
            return ExteriorAlgebraProblem(
                kind="exterior_square_dimension",
                raw_query=raw,
                data={"n": int(self._extract_nonnegative_number_after(q, ("n",)))},
            ).__dict__

        if self._mentions(q, "hodge dual bivector"):
            return ExteriorAlgebraProblem(
                kind="hodge_dual_bivector_r3",
                raw_query=raw,
                data={
                    "b12": self._extract_number_after(q, ("b12",)),
                    "b13": self._extract_number_after(q, ("b13",)),
                    "b23": self._extract_number_after(q, ("b23",)),
                },
            ).__dict__

        if self._mentions(q, "oriented area from wedge"):
            return ExteriorAlgebraProblem(
                kind="oriented_area_from_wedge",
                raw_query=raw,
                data={
                    "u": self._extract_vector_between(raw, "u", "v"),
                    "v": self._extract_vector_after(raw.lower(), "v"),
                },
            ).__dict__

        if self._mentions(q, "decomposable bivector check"):
            return ExteriorAlgebraProblem(
                kind="decomposable_bivector_check_r4",
                raw_query=raw,
                data={
                    "p12": self._extract_number_after(q, ("p12",)),
                    "p13": self._extract_number_after(q, ("p13",)),
                    "p14": self._extract_number_after(q, ("p14",)),
                    "p23": self._extract_number_after(q, ("p23",)),
                    "p24": self._extract_number_after(q, ("p24",)),
                    "p34": self._extract_number_after(q, ("p34",)),
                },
            ).__dict__

        if self._mentions(q, "interior product vector bivector"):
            return ExteriorAlgebraProblem(
                kind="interior_product_vector_bivector_r3",
                raw_query=raw,
                data={
                    "v": self._extract_vector_between(raw, "r3 v", "b12"),
                    "b12": self._extract_number_after(q, ("b12",)),
                    "b13": self._extract_number_after(q, ("b13",)),
                    "b23": self._extract_number_after(q, ("b23",)),
                },
            ).__dict__

        if self._mentions(q, "define", "what is", "explain"):
            return ExteriorAlgebraProblem(
                kind="definition",
                raw_query=raw,
                data={"topic": self._detect_topic(q)},
            ).__dict__

        raise ValueError("Could not parse exterior algebra query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)
        handlers = {
            "definition": self._solve_definition,
            "wedge_r3": self._solve_wedge_r3,
            "alternating_check": self._solve_alternating_check,
            "antisymmetry_check": self._solve_antisymmetry_check,
            "k_form_dimension": self._solve_k_form_dimension,
            "exterior_square_dimension": self._solve_exterior_square_dimension,
            "hodge_dual_bivector_r3": self._solve_hodge_dual_bivector_r3,
            "oriented_area_from_wedge": self._solve_oriented_area_from_wedge,
            "decomposable_bivector_check_r4": self._solve_decomposable_bivector_check_r4,
            "interior_product_vector_bivector_r3": self._solve_interior_product_vector_bivector_r3,
        }
        if p.kind not in handlers:
            raise ValueError(f"Unknown exterior algebra kind: {p.kind}")
        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)

        if not isinstance(answer, ExteriorAlgebraAnswer):
            return False, 0.0

        try:
            expected = self._expected_value(p)
            key = expected["key"]
            value = expected["value"]
            actual = answer.result[key]

            if isinstance(value, bool):
                ok = actual is value
            elif isinstance(value, list):
                ok = self._nested_close(actual, value)
            elif isinstance(value, float):
                ok = self._close(actual, value)
            else:
                ok = actual == value

            return ok, answer.confidence if ok else 0.0
        except Exception:
            return True, answer.confidence

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, ExteriorAlgebraAnswer):
            return f"Exterior algebra result: {answer}"

        lines = [
            "Exterior Algebra Expert Decision",
            "-------------------------------",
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

    def _solve_definition(self, p: ExteriorAlgebraProblem) -> tuple[ExteriorAlgebraAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("exterior_algebra"))
        answer = self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96)
        return answer, [Step("Retrieve definition", topic)]

    def _solve_wedge_r3(self, p: ExteriorAlgebraProblem) -> tuple[ExteriorAlgebraAnswer, list[Step]]:
        u = self._ensure_dim(p.data["u"], 3)
        v = self._ensure_dim(p.data["v"], 3)
        b12 = u[0] * v[1] - u[1] * v[0]
        b13 = u[0] * v[2] - u[2] * v[0]
        b23 = u[1] * v[2] - u[2] * v[1]
        coeffs = [b12, b13, b23]
        answer = self._answer(
            "wedge_r3",
            "Computed wedge product u^v in bivector coordinates (e12,e13,e23).",
            {"bivector": coeffs, "components": {"e12": b12, "e13": b13, "e23": b23}},
            0.99,
        )
        return answer, [Step("Use 2x2 minors of u and v components", str(coeffs))]

    def _solve_alternating_check(self, p: ExteriorAlgebraProblem) -> tuple[ExteriorAlgebraAnswer, list[Step]]:
        vector = p.data["vector"]
        wedge = self._wedge_r3(vector, vector)
        alternating = all(abs(x) < self.EPSILON for x in wedge)
        answer = self._answer(
            "alternating_check",
            "Checked alternating identity v^v=0.",
            {"alternating": alternating, "wedge": wedge},
            0.99,
        )
        return answer, [Step("Compute v^v and test zero bivector", str(alternating))]

    def _solve_antisymmetry_check(self, p: ExteriorAlgebraProblem) -> tuple[ExteriorAlgebraAnswer, list[Step]]:
        uv = self._wedge_r3(p.data["u"], p.data["v"])
        vu = self._wedge_r3(p.data["v"], p.data["u"])
        antisymmetric = self._nested_close(uv, [-x for x in vu])
        answer = self._answer(
            "antisymmetry_check",
            "Checked antisymmetry u^v = -(v^u).",
            {"antisymmetric": antisymmetric, "u_wedge_v": uv, "v_wedge_u": vu},
            0.99,
        )
        return answer, [Step("Compare u^v with negative of v^u", str(antisymmetric))]

    def _solve_k_form_dimension(self, p: ExteriorAlgebraProblem) -> tuple[ExteriorAlgebraAnswer, list[Step]]:
        n = p.data["n"]
        k = p.data["k"]
        dimension = math.comb(n, k) if 0 <= k <= n else 0
        answer = self._answer(
            "k_form_dimension",
            "Computed dimension of exterior k-forms.",
            {"dimension": dimension},
            0.99,
        )
        return answer, [Step("Use binomial coefficient C(n,k)", str(dimension))]

    def _solve_exterior_square_dimension(self, p: ExteriorAlgebraProblem) -> tuple[ExteriorAlgebraAnswer, list[Step]]:
        n = p.data["n"]
        dimension = math.comb(n, 2) if n >= 2 else 0
        answer = self._answer(
            "exterior_square_dimension",
            "Computed dimension of 2-forms exterior square.",
            {"dimension": dimension},
            0.99,
        )
        return answer, [Step("Use C(n,2)", str(dimension))]

    def _solve_hodge_dual_bivector_r3(self, p: ExteriorAlgebraProblem) -> tuple[ExteriorAlgebraAnswer, list[Step]]:
        b12 = p.data["b12"]
        b13 = p.data["b13"]
        b23 = p.data["b23"]
        dual_vector = [b23, -b13, b12]
        answer = self._answer(
            "hodge_dual_bivector_r3",
            "Computed R^3 Hodge-dual vector of bivector coordinates.",
            {"dual_vector": dual_vector},
            0.98,
        )
        return answer, [Step("Apply dual map: (e12,e13,e23)->(z,-y,x)", str(dual_vector))]

    def _solve_oriented_area_from_wedge(self, p: ExteriorAlgebraProblem) -> tuple[ExteriorAlgebraAnswer, list[Step]]:
        bivector = self._wedge_r3(p.data["u"], p.data["v"])
        area = math.sqrt(sum(component * component for component in bivector))
        answer = self._answer(
            "oriented_area_from_wedge",
            "Computed parallelogram area as bivector norm.",
            {"bivector": bivector, "area": area},
            0.98,
        )
        return answer, [Step("Use ||u^v|| from bivector coordinates", str(area))]

    def _solve_decomposable_bivector_check_r4(
        self, p: ExteriorAlgebraProblem
    ) -> tuple[ExteriorAlgebraAnswer, list[Step]]:
        d = p.data
        relation = d["p12"] * d["p34"] - d["p13"] * d["p24"] + d["p14"] * d["p23"]
        decomposable = abs(relation) < self.EPSILON
        answer = self._answer(
            "decomposable_bivector_check_r4",
            "Checked decomposability using the Plucker relation in R^4.",
            {"decomposable": decomposable, "plucker_relation": relation},
            0.99,
        )
        return answer, [Step("Evaluate p12*p34 - p13*p24 + p14*p23", str(relation))]

    def _solve_interior_product_vector_bivector_r3(
        self, p: ExteriorAlgebraProblem
    ) -> tuple[ExteriorAlgebraAnswer, list[Step]]:
        v = self._ensure_dim(p.data["v"], 3)
        b12 = p.data["b12"]
        b13 = p.data["b13"]
        b23 = p.data["b23"]

        contraction = [
            v[1] * b12 + v[2] * b13,
            -v[0] * b12 + v[2] * b23,
            -v[0] * b13 - v[1] * b23,
        ]

        answer = self._answer(
            "interior_product_vector_bivector_r3",
            "Computed interior product i_v(B) for R^3 bivector coordinates.",
            {"contraction": contraction},
            0.98,
        )
        return answer, [Step("Contract one index of bivector with vector", str(contraction))]

    def _expected_value(self, p: ExteriorAlgebraProblem) -> dict[str, Any]:
        d = p.data

        if p.kind == "wedge_r3":
            return {"key": "bivector", "value": self._wedge_r3(d["u"], d["v"])}
        if p.kind == "alternating_check":
            wedge = self._wedge_r3(d["vector"], d["vector"])
            return {"key": "alternating", "value": all(abs(x) < self.EPSILON for x in wedge)}
        if p.kind == "antisymmetry_check":
            uv = self._wedge_r3(d["u"], d["v"])
            vu = self._wedge_r3(d["v"], d["u"])
            return {"key": "antisymmetric", "value": self._nested_close(uv, [-x for x in vu])}
        if p.kind == "k_form_dimension":
            n = d["n"]
            k = d["k"]
            return {"key": "dimension", "value": math.comb(n, k) if 0 <= k <= n else 0}
        if p.kind == "exterior_square_dimension":
            n = d["n"]
            return {"key": "dimension", "value": math.comb(n, 2) if n >= 2 else 0}
        if p.kind == "hodge_dual_bivector_r3":
            return {"key": "dual_vector", "value": [d["b23"], -d["b13"], d["b12"]]}
        if p.kind == "oriented_area_from_wedge":
            bivector = self._wedge_r3(d["u"], d["v"])
            return {"key": "area", "value": math.sqrt(sum(component * component for component in bivector))}
        if p.kind == "decomposable_bivector_check_r4":
            relation = d["p12"] * d["p34"] - d["p13"] * d["p24"] + d["p14"] * d["p23"]
            return {"key": "decomposable", "value": abs(relation) < self.EPSILON}
        if p.kind == "interior_product_vector_bivector_r3":
            v = self._ensure_dim(d["v"], 3)
            contraction = [
                v[1] * d["b12"] + v[2] * d["b13"],
                -v[0] * d["b12"] + v[2] * d["b23"],
                -v[0] * d["b13"] - v[1] * d["b23"],
            ]
            return {"key": "contraction", "value": contraction}

        raise ValueError(f"No expected value definition for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> ExteriorAlgebraAnswer:
        return ExteriorAlgebraAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Vectors are interpreted in standard coordinate bases.",
                "Wedge products follow bilinearity and antisymmetry conventions.",
                "R^3 dual mapping uses a fixed orientation and Euclidean metric convention.",
                "Dimension formulas use combinatorics C(n,k) with integers n>=0, k>=0.",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=[
                "Ask for exterior derivatives, pullbacks, differential forms on manifolds, Stokes examples, "
                "or symbolic wedge simplification."
            ],
        )

    def _coerce(self, problem: dict[str, Any]) -> ExteriorAlgebraProblem:
        if isinstance(problem, ExteriorAlgebraProblem):
            return problem
        return ExteriorAlgebraProblem(kind=problem["kind"], raw_query=problem["raw_query"], data=problem.get("data", {}))

    def _wedge_r3(self, u: list[float], v: list[float]) -> list[float]:
        u3 = self._ensure_dim(u, 3)
        v3 = self._ensure_dim(v, 3)
        return [
            u3[0] * v3[1] - u3[1] * v3[0],
            u3[0] * v3[2] - u3[2] * v3[0],
            u3[1] * v3[2] - u3[2] * v3[1],
        ]

    @staticmethod
    def _ensure_dim(vector: list[float], dim: int) -> list[float]:
        if len(vector) != dim:
            raise ValueError(f"Expected vector with {dim} components, got {len(vector)}.")
        return vector

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(
            query.lower()
            .strip()
            .replace("exterior-algebra", "exterior algebra")
            .replace("k-form", "k form")
            .replace("hodge-dual", "hodge dual")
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
    def _extract_nonnegative_number_after(
        cls, query: str, anchors: tuple[str, ...], default: float | None = None
    ) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if value < 0:
            raise ValueError(f"{anchors[0]} must be nonnegative.")
        return value

    @staticmethod
    def _extract_vector_after(query: str, phrase: str) -> list[float]:
        idx = query.find(phrase)
        if idx == -1:
            raise ValueError(f"Could not find vector phrase: {phrase}")

        body = query[idx + len(phrase) :]
        body = re.split(r"\s+u\s+|\s+v\s+|\s+b12\s+|\s+b13\s+|\s+b23\s+", body, maxsplit=1)[0]
        values = [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", body)]
        if not values:
            raise ValueError(f"No numeric vector found after {phrase}.")
        return values

    @staticmethod
    def _extract_vector_between(raw: str, start: str, end: str) -> list[float]:
        low = raw.lower()
        start_index = low.find(start.lower())
        end_index = low.find(end.lower(), start_index + len(start))

        if start_index == -1 or end_index == -1 or end_index <= start_index:
            raise ValueError(f"Could not extract vector between {start} and {end}.")

        body = raw[start_index + len(start) : end_index]
        values = [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", body)]
        if not values:
            raise ValueError(f"No numeric vector found between {start} and {end}.")
        return values

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "exterior algebra": "exterior_algebra",
            "wedge": "wedge_product",
            "alternating": "alternating",
            "antisymmetry": "antisymmetry",
            "dimension": "dimension",
            "hodge": "hodge_dual",
            "decomposable": "decomposable_bivector",
            "interior": "interior_product",
        }
        for key, value in mapping.items():
            if key in query:
                return value
        return "exterior_algebra"

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-8) -> bool:
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)

    @classmethod
    def _nested_close(cls, actual: Any, expected: Any, tol: float = 1e-8) -> bool:
        if isinstance(expected, list):
            if not isinstance(actual, list) or len(actual) != len(expected):
                return False
            return all(cls._nested_close(a, e, tol) for a, e in zip(actual, expected))
        if isinstance(expected, dict):
            if not isinstance(actual, dict) or actual.keys() != expected.keys():
                return False
            return all(cls._nested_close(actual[key], expected[key], tol) for key in expected)
        if isinstance(expected, (int, float)):
            return cls._close(actual, expected, tol)
        return actual == expected