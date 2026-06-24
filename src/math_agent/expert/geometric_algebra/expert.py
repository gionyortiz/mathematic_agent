"""Geometric Algebra Expert Agent."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class GeometricAlgebraProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class GeometricAlgebraAnswer:
    topic: str
    conclusion: str
    result: dict[str, Any]
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class GeometricAlgebraExpert(ExpertModule):
    name = "geometric_algebra"
    description = (
        "Geometric algebra expert for geometric/inner/outer products, vector norms and inverses, "
        "2D rotors, and reflections."
    )

    EPS = 1e-12

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define geometric algebra",
            "geometric product a1 1 a2 2 b1 3 b2 4",
            "inner product a1 1 a2 2 b1 3 b2 4",
            "outer product a1 1 a2 2 b1 3 b2 4",
            "norm vector x 3 y 4",
            "inverse vector x 3 y 4",
            "rotor from angle theta 90",
            "reflection x 1 y 2 nx 0 ny 1",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "geometric algebra",
            "geometric product",
            "inner product",
            "outer product",
            "bivector",
            "rotor",
            "reflection",
            "multivector",
            "inverse vector",
        )
        return 0.95 if any(t in q for t in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "geometric product"):
            return self._mk("geometric_product_2d", raw, self._parse_two_vectors(q))

        if self._mentions(q, "inner product"):
            return self._mk("inner_product_2d", raw, self._parse_two_vectors(q))

        if self._mentions(q, "outer product"):
            return self._mk("outer_product_2d", raw, self._parse_two_vectors(q))

        if self._mentions(q, "inverse vector"):
            return self._mk("inverse_vector_2d", raw, self._parse_single_vector(q))

        if self._mentions(q, "norm", "magnitude"):
            return self._mk("norm_2d", raw, self._parse_single_vector(q))

        if self._mentions(q, "rotor"):
            theta = self._extract_number_after(q, ("theta", "angle"), default=0.0)
            return self._mk("rotor_from_angle", raw, {"theta_degrees": float(theta)})

        if self._mentions(q, "reflection", "reflect"):
            x = self._extract_number_after(q, ("x",), default=0.0)
            y = self._extract_number_after(q, ("y",), default=0.0)
            nx = self._extract_number_after(q, ("nx",), default=1.0)
            ny = self._extract_number_after(q, ("ny",), default=0.0)
            return self._mk("reflection_2d", raw, {"x": x, "y": y, "nx": nx, "ny": ny})

        if self._mentions(q, "define", "what is", "explain"):
            return self._mk("definition", raw, {"topic": self._detect_topic(q)})

        raise ValueError("Could not parse geometric algebra query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)
        handlers = {
            "definition": self._solve_definition,
            "geometric_product_2d": self._solve_geometric_product_2d,
            "inner_product_2d": self._solve_inner_product_2d,
            "outer_product_2d": self._solve_outer_product_2d,
            "norm_2d": self._solve_norm_2d,
            "inverse_vector_2d": self._solve_inverse_vector_2d,
            "rotor_from_angle": self._solve_rotor_from_angle,
            "reflection_2d": self._solve_reflection_2d,
        }
        if p.kind not in handlers:
            raise ValueError(f"Unknown geometric algebra kind: {p.kind}")
        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)
        if not isinstance(answer, GeometricAlgebraAnswer):
            return False, 0.0
        try:
            expected = self._expected_value(p)
            key = expected["key"]
            value = expected["value"]
            actual = answer.result[key]

            if isinstance(value, list):
                ok = self._vector_close(actual, value)
            elif isinstance(value, float):
                ok = math.isclose(float(actual), float(value), rel_tol=1e-8, abs_tol=1e-8)
            else:
                ok = actual == value
            return ok, answer.confidence if ok else 0.0
        except Exception:
            return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, GeometricAlgebraAnswer):
            return f"Geometric algebra result: {answer}"

        lines = [
            "Geometric Algebra Expert Decision",
            "---------------------------------",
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

    def _solve_definition(self, p: GeometricAlgebraProblem) -> tuple[GeometricAlgebraAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge["geometric_algebra"])
        answer = self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96)
        return answer, [Step("Retrieve concept definition", topic)]

    def _solve_geometric_product_2d(self, p: GeometricAlgebraProblem) -> tuple[GeometricAlgebraAnswer, list[Step]]:
        a1, a2 = p.data["a1"], p.data["a2"]
        b1, b2 = p.data["b1"], p.data["b2"]
        scalar = a1 * b1 + a2 * b2
        bivector_e12 = a1 * b2 - a2 * b1

        answer = self._answer(
            "geometric_product",
            "Computed 2D geometric product ab = a·b + (a∧b)e12.",
            {"scalar_part": scalar, "bivector_e12_part": bivector_e12},
            0.99,
        )
        steps = [
            Step("Compute inner product a·b", str(scalar)),
            Step("Compute outer product coefficient a1*b2 - a2*b1", str(bivector_e12)),
        ]
        return answer, steps

    def _solve_inner_product_2d(self, p: GeometricAlgebraProblem) -> tuple[GeometricAlgebraAnswer, list[Step]]:
        a1, a2 = p.data["a1"], p.data["a2"]
        b1, b2 = p.data["b1"], p.data["b2"]
        value = a1 * b1 + a2 * b2
        answer = self._answer("inner_product", "Computed inner product.", {"inner": value}, 0.99)
        return answer, [Step("a·b = a1*b1 + a2*b2", str(value))]

    def _solve_outer_product_2d(self, p: GeometricAlgebraProblem) -> tuple[GeometricAlgebraAnswer, list[Step]]:
        a1, a2 = p.data["a1"], p.data["a2"]
        b1, b2 = p.data["b1"], p.data["b2"]
        value = a1 * b2 - a2 * b1
        answer = self._answer("outer_product", "Computed bivector coefficient in e12.", {"outer_e12": value}, 0.99)
        return answer, [Step("a∧b coefficient = a1*b2 - a2*b1", str(value))]

    def _solve_norm_2d(self, p: GeometricAlgebraProblem) -> tuple[GeometricAlgebraAnswer, list[Step]]:
        x, y = p.data["x"], p.data["y"]
        value = math.sqrt(x * x + y * y)
        answer = self._answer("norm", "Computed vector norm.", {"norm": value}, 0.99)
        return answer, [Step("||v|| = sqrt(x^2 + y^2)", str(value))]

    def _solve_inverse_vector_2d(self, p: GeometricAlgebraProblem) -> tuple[GeometricAlgebraAnswer, list[Step]]:
        x, y = p.data["x"], p.data["y"]
        denom = x * x + y * y
        if denom <= self.EPS:
            raise ValueError("Vector inverse is undefined for zero vector.")

        inv = [x / denom, y / denom]
        answer = self._answer("inverse", "Computed inverse vector v^{-1} = v/(v·v).", {"inverse": inv}, 0.99)
        return answer, [Step("Compute denominator v·v", str(denom)), Step("Divide components by denominator", str(inv))]

    def _solve_rotor_from_angle(self, p: GeometricAlgebraProblem) -> tuple[GeometricAlgebraAnswer, list[Step]]:
        theta_deg = p.data["theta_degrees"]
        half = math.radians(theta_deg) / 2.0
        scalar = math.cos(half)
        bivector_e12 = -math.sin(half)
        answer = self._answer(
            "rotor",
            "Computed planar rotor R = cos(theta/2) - sin(theta/2)e12.",
            {"scalar": scalar, "bivector_e12": bivector_e12},
            0.99,
        )
        return answer, [Step("Convert degrees to radians and halve angle", str(half)), Step("Apply rotor formula", str(answer.result))]

    def _solve_reflection_2d(self, p: GeometricAlgebraProblem) -> tuple[GeometricAlgebraAnswer, list[Step]]:
        x, y, nx, ny = p.data["x"], p.data["y"], p.data["nx"], p.data["ny"]
        n_norm = math.sqrt(nx * nx + ny * ny)
        if n_norm <= self.EPS:
            raise ValueError("Normal vector for reflection must be nonzero.")

        ux, uy = nx / n_norm, ny / n_norm
        dot = x * ux + y * uy
        rx = x - 2.0 * dot * ux
        ry = y - 2.0 * dot * uy

        answer = self._answer(
            "reflection",
            "Reflected vector across line with unit normal n using v' = v - 2(v·n)n.",
            {"reflected": [rx, ry], "unit_normal": [ux, uy]},
            0.98,
        )
        steps = [
            Step("Normalize normal vector", str([ux, uy])),
            Step("Compute projection scalar v·n", str(dot)),
            Step("Apply reflection formula", str([rx, ry])),
        ]
        return answer, steps

    def _expected_value(self, p: GeometricAlgebraProblem) -> dict[str, Any]:
        d = p.data
        if p.kind == "definition":
            topic = d["topic"]
            return {"key": "definition", "value": self.knowledge.get(topic, self.knowledge["geometric_algebra"])}
        if p.kind == "geometric_product_2d":
            scalar = d["a1"] * d["b1"] + d["a2"] * d["b2"]
            return {"key": "scalar_part", "value": scalar}
        if p.kind == "inner_product_2d":
            return {"key": "inner", "value": d["a1"] * d["b1"] + d["a2"] * d["b2"]}
        if p.kind == "outer_product_2d":
            return {"key": "outer_e12", "value": d["a1"] * d["b2"] - d["a2"] * d["b1"]}
        if p.kind == "norm_2d":
            return {"key": "norm", "value": math.sqrt(d["x"] * d["x"] + d["y"] * d["y"])}
        if p.kind == "inverse_vector_2d":
            denom = d["x"] * d["x"] + d["y"] * d["y"]
            return {"key": "inverse", "value": [d["x"] / denom, d["y"] / denom]}
        if p.kind == "rotor_from_angle":
            half = math.radians(d["theta_degrees"]) / 2.0
            return {"key": "scalar", "value": math.cos(half)}
        if p.kind == "reflection_2d":
            nx, ny = d["nx"], d["ny"]
            n_norm = math.sqrt(nx * nx + ny * ny)
            ux, uy = nx / n_norm, ny / n_norm
            dot = d["x"] * ux + d["y"] * uy
            return {"key": "reflected", "value": [d["x"] - 2.0 * dot * ux, d["y"] - 2.0 * dot * uy]}
        raise ValueError(f"No expected value for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> GeometricAlgebraAnswer:
        return GeometricAlgebraAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Calculations are in Euclidean 2D signature for numeric tasks.",
                "Normals for reflection are normalized internally when needed.",
            ],
            checks=["Core outputs are independently recomputed during verify()."],
            confidence=confidence,
            next_steps=["Ask for higher-grade multivectors, rotor composition, or 3D geometric product rules."],
        )

    def _coerce(self, problem: dict[str, Any]) -> GeometricAlgebraProblem:
        if isinstance(problem, GeometricAlgebraProblem):
            return problem
        return GeometricAlgebraProblem(problem["kind"], problem.get("raw_query", ""), problem.get("data", {}))

    @staticmethod
    def _mk(kind: str, raw_query: str, data: dict[str, Any]) -> dict[str, Any]:
        return GeometricAlgebraProblem(kind=kind, raw_query=raw_query, data=data).__dict__

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(query.lower().replace("geometric-algebra", "geometric algebra").split())

    @staticmethod
    def _mentions(query: str, *phrases: str) -> bool:
        return any(p in query for p in phrases)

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
    def _parse_two_vectors(cls, query: str) -> dict[str, float]:
        return {
            "a1": cls._extract_number_after(query, ("a1",), default=0.0),
            "a2": cls._extract_number_after(query, ("a2",), default=0.0),
            "b1": cls._extract_number_after(query, ("b1",), default=0.0),
            "b2": cls._extract_number_after(query, ("b2",), default=0.0),
        }

    @classmethod
    def _parse_single_vector(cls, query: str) -> dict[str, float]:
        return {
            "x": cls._extract_number_after(query, ("x",), default=0.0),
            "y": cls._extract_number_after(query, ("y",), default=0.0),
        }

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "geometric product": "geometric_product",
            "inner": "inner_product",
            "outer": "outer_product",
            "bivector": "bivector",
            "rotor": "rotor",
            "reflection": "reflection",
            "inverse": "inverse",
            "geometric algebra": "geometric_algebra",
        }
        for key, value in mapping.items():
            if key in query:
                return value
        return "geometric_algebra"

    @classmethod
    def _vector_close(cls, actual: list[Any], expected: list[Any], tol: float = 1e-8) -> bool:
        if len(actual) != len(expected):
            return False
        for a, b in zip(actual, expected):
            if not math.isclose(float(a), float(b), rel_tol=tol, abs_tol=tol):
                return False
        return True
