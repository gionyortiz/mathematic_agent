"""Differential Geometry Expert Agent.

Standalone differential-geometry reasoning subsystem.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class DifferentialGeometryProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class DifferentialGeometryAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class DifferentialGeometryExpert(ExpertModule):
    name = "differential_geometry"
    description = (
        "Differential geometry expert for tangent vectors, speed, curvature, first fundamental form, "
        "principal/Gaussian/mean curvature relations, and simple geodesic/isometry checks."
    )

    EPSILON = 1e-12

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define differential geometry",
            "define manifold",
            "tangent vector x t^2 y t^3 at 2",
            "curve speed x t^2 y t^3 at 2",
            "unit tangent x t y t^2 at 1",
            "curvature x t y t^2 at 1",
            "first fundamental form E 1 F 0 G 4 du 3 dv 2",
            "gaussian curvature k1 2 k2 3",
            "mean curvature k1 2 k2 3",
            "normal curvature k1 2 k2 1 theta 0",
            "principal curvatures K 6 H 2.5",
            "geodesic flat step x0 0 y0 0 vx 1 vy 2 h 0.5",
            "isometric check E 1 F 0 G 1 e 1 f 0 g 1",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "differential geometry",
            "define manifold",
            "tangent vector",
            "curve speed",
            "unit tangent",
            "curvature",
            "first fundamental form",
            "gaussian curvature",
            "mean curvature",
            "normal curvature",
            "principal curvatures",
            "geodesic flat step",
            "isometric check",
        )
        if any(term in q for term in terms):
            return 0.95
        return 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return DifferentialGeometryProblem(
                kind="definition",
                raw_query=raw,
                data={"topic": self._detect_topic(q)},
            ).__dict__

        if self._mentions(q, "first fundamental form"):
            return DifferentialGeometryProblem(
                kind="first_fundamental_form",
                raw_query=raw,
                data={
                    "E": self._extract_number_after(q, ("e",)),
                    "F": self._extract_number_after(q, ("f",)),
                    "G": self._extract_number_after(q, ("g",)),
                    "du": self._extract_number_after(q, ("du",)),
                    "dv": self._extract_number_after(q, ("dv",)),
                },
            ).__dict__

        if self._mentions(q, "gaussian curvature"):
            return DifferentialGeometryProblem(
                kind="gaussian_curvature",
                raw_query=raw,
                data={
                    "k1": self._extract_number_after(q, ("k1",)),
                    "k2": self._extract_number_after(q, ("k2",)),
                },
            ).__dict__

        if self._mentions(q, "mean curvature"):
            return DifferentialGeometryProblem(
                kind="mean_curvature",
                raw_query=raw,
                data={
                    "k1": self._extract_number_after(q, ("k1",)),
                    "k2": self._extract_number_after(q, ("k2",)),
                },
            ).__dict__

        if self._mentions(q, "normal curvature"):
            return DifferentialGeometryProblem(
                kind="normal_curvature",
                raw_query=raw,
                data={
                    "k1": self._extract_number_after(q, ("k1",)),
                    "k2": self._extract_number_after(q, ("k2",)),
                    "theta": self._extract_number_after(q, ("theta",)),
                },
            ).__dict__

        if self._mentions(q, "principal curvatures"):
            return DifferentialGeometryProblem(
                kind="principal_curvatures_from_KH",
                raw_query=raw,
                data={
                    "K": self._extract_number_after(q, ("k",)),
                    "H": self._extract_number_after(q, ("h",)),
                },
            ).__dict__

        if self._mentions(q, "geodesic flat step"):
            return DifferentialGeometryProblem(
                kind="flat_geodesic_step",
                raw_query=raw,
                data={
                    "x0": self._extract_number_after(q, ("x0",)),
                    "y0": self._extract_number_after(q, ("y0",)),
                    "vx": self._extract_number_after(q, ("vx",)),
                    "vy": self._extract_number_after(q, ("vy",)),
                    "h": self._extract_number_after(q, ("h",)),
                },
            ).__dict__

        if self._mentions(q, "isometric check"):
            return DifferentialGeometryProblem(
                kind="isometric_check",
                raw_query=raw,
                data={
                    "E": self._extract_number_after(q, ("e",)),
                    "F": self._extract_number_after(q, ("f",)),
                    "G": self._extract_number_after(q, ("g",)),
                    "e": self._extract_number_after(q, ("e2", "e_2", "eprime", "e'", "e"), default=None),
                    "f": self._extract_number_after(q, ("f2", "f_2", "fprime", "f'", "f"), default=None),
                    "g": self._extract_number_after(q, ("g2", "g_2", "gprime", "g'", "g"), default=None),
                },
            ).__dict__

        if self._mentions(q, "tangent vector"):
            return DifferentialGeometryProblem(
                kind="tangent_vector",
                raw_query=raw,
                data={
                    "x": self._extract_expression_between(raw, "x", "y"),
                    "y": self._extract_expression_between(raw, "y", "at"),
                    "t0": self._extract_number_after(q, ("at",)),
                },
            ).__dict__

        if self._mentions(q, "curve speed"):
            return DifferentialGeometryProblem(
                kind="curve_speed",
                raw_query=raw,
                data={
                    "x": self._extract_expression_between(raw, "x", "y"),
                    "y": self._extract_expression_between(raw, "y", "at"),
                    "t0": self._extract_number_after(q, ("at",)),
                },
            ).__dict__

        if self._mentions(q, "unit tangent"):
            return DifferentialGeometryProblem(
                kind="unit_tangent",
                raw_query=raw,
                data={
                    "x": self._extract_expression_between(raw, "x", "y"),
                    "y": self._extract_expression_between(raw, "y", "at"),
                    "t0": self._extract_number_after(q, ("at",)),
                },
            ).__dict__

        if self._mentions(q, "curvature"):
            return DifferentialGeometryProblem(
                kind="curvature",
                raw_query=raw,
                data={
                    "x": self._extract_expression_between(raw, "x", "y"),
                    "y": self._extract_expression_between(raw, "y", "at"),
                    "t0": self._extract_number_after(q, ("at",)),
                },
            ).__dict__

        raise ValueError("Could not parse differential geometry query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)
        handlers = {
            "definition": self._solve_definition,
            "tangent_vector": self._solve_tangent_vector,
            "curve_speed": self._solve_curve_speed,
            "unit_tangent": self._solve_unit_tangent,
            "curvature": self._solve_curvature,
            "first_fundamental_form": self._solve_first_fundamental_form,
            "gaussian_curvature": self._solve_gaussian_curvature,
            "mean_curvature": self._solve_mean_curvature,
            "normal_curvature": self._solve_normal_curvature,
            "principal_curvatures_from_KH": self._solve_principal_curvatures_from_kh,
            "flat_geodesic_step": self._solve_flat_geodesic_step,
            "isometric_check": self._solve_isometric_check,
        }
        if p.kind not in handlers:
            raise ValueError(f"Unknown differential geometry kind: {p.kind}")
        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)
        if not isinstance(answer, DifferentialGeometryAnswer):
            return False, 0.0
        try:
            expected = self._expected_value(p)
            key = expected["key"]
            value = expected["value"]
            actual = answer.result[key]
            if isinstance(value, float):
                ok = self._close(actual, value)
            elif isinstance(value, tuple):
                ok = self._tuple_close(actual, value)
            else:
                ok = actual == value
            return ok, answer.confidence if ok else 0.0
        except Exception:
            return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, DifferentialGeometryAnswer):
            return f"Differential geometry result: {answer}"

        lines = [
            "Differential Geometry Expert Decision",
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

    def _solve_definition(self, p: DifferentialGeometryProblem) -> tuple[DifferentialGeometryAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge["differential_geometry"])
        answer = self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96)
        return answer, [Step("Retrieve definition", topic)]

    def _solve_tangent_vector(self, p: DifferentialGeometryProblem) -> tuple[DifferentialGeometryAnswer, list[Step]]:
        x_t, y_t = self._curve_derivatives(p)
        result = (x_t, y_t)
        answer = self._answer("tangent_vector", "Computed tangent vector r'(t0).", {"tangent": result}, 0.99)
        return answer, [Step("Differentiate x(t), y(t) and evaluate", str(result))]

    def _solve_curve_speed(self, p: DifferentialGeometryProblem) -> tuple[DifferentialGeometryAnswer, list[Step]]:
        x_t, y_t = self._curve_derivatives(p)
        speed = math.sqrt(x_t * x_t + y_t * y_t)
        answer = self._answer("curve_speed", "Computed speed ||r'(t0)||.", {"speed": speed}, 0.99)
        return answer, [Step("Compute norm of tangent vector", str(speed))]

    def _solve_unit_tangent(self, p: DifferentialGeometryProblem) -> tuple[DifferentialGeometryAnswer, list[Step]]:
        x_t, y_t = self._curve_derivatives(p)
        speed = math.sqrt(x_t * x_t + y_t * y_t)
        if speed <= self.EPSILON:
            raise ValueError("Unit tangent undefined when speed is zero.")
        unit = (x_t / speed, y_t / speed)
        answer = self._answer("unit_tangent", "Computed unit tangent T(t0).", {"unit_tangent": unit}, 0.99)
        return answer, [Step("Normalize tangent vector", str(unit))]

    def _solve_curvature(self, p: DifferentialGeometryProblem) -> tuple[DifferentialGeometryAnswer, list[Step]]:
        t = sp.Symbol("t")
        t0 = p.data["t0"]
        x_expr = self._to_expr(p.data["x"])
        y_expr = self._to_expr(p.data["y"])
        x1 = float(sp.N(sp.diff(x_expr, t).subs(t, t0)))
        y1 = float(sp.N(sp.diff(y_expr, t).subs(t, t0)))
        x2 = float(sp.N(sp.diff(x_expr, t, 2).subs(t, t0)))
        y2 = float(sp.N(sp.diff(y_expr, t, 2).subs(t, t0)))
        denom = (x1 * x1 + y1 * y1) ** 1.5
        if denom <= self.EPSILON:
            raise ValueError("Curvature undefined when speed is zero.")
        kappa = abs(x1 * y2 - y1 * x2) / denom
        answer = self._answer("curvature", "Computed planar curvature at parameter value.", {"curvature": kappa}, 0.98)
        return answer, [Step("Use |x'y''-y'x''|/(x'^2+y'^2)^(3/2)", str(kappa))]

    def _solve_first_fundamental_form(self, p: DifferentialGeometryProblem) -> tuple[DifferentialGeometryAnswer, list[Step]]:
        E = p.data["E"]
        F = p.data["F"]
        G = p.data["G"]
        du = p.data["du"]
        dv = p.data["dv"]
        ds2 = E * du * du + 2 * F * du * dv + G * dv * dv
        answer = self._answer("first_fundamental_form", "Computed ds^2 from first fundamental form coefficients.", {"ds2": ds2}, 0.99)
        return answer, [Step("Evaluate E du^2 + 2F du dv + G dv^2", str(ds2))]

    def _solve_gaussian_curvature(self, p: DifferentialGeometryProblem) -> tuple[DifferentialGeometryAnswer, list[Step]]:
        K = p.data["k1"] * p.data["k2"]
        answer = self._answer("gaussian_curvature", "Computed Gaussian curvature K=k1*k2.", {"K": K}, 0.99)
        return answer, [Step("Multiply principal curvatures", str(K))]

    def _solve_mean_curvature(self, p: DifferentialGeometryProblem) -> tuple[DifferentialGeometryAnswer, list[Step]]:
        H = 0.5 * (p.data["k1"] + p.data["k2"])
        answer = self._answer("mean_curvature", "Computed mean curvature H=(k1+k2)/2.", {"H": H}, 0.99)
        return answer, [Step("Average principal curvatures", str(H))]

    def _solve_normal_curvature(self, p: DifferentialGeometryProblem) -> tuple[DifferentialGeometryAnswer, list[Step]]:
        theta = p.data["theta"]
        c2 = math.cos(theta) ** 2
        s2 = math.sin(theta) ** 2
        kn = p.data["k1"] * c2 + p.data["k2"] * s2
        answer = self._answer("normal_curvature", "Computed normal curvature in principal-frame angle.", {"k_n": kn}, 0.98)
        return answer, [Step("Use Euler normal-curvature formula", str(kn))]

    def _solve_principal_curvatures_from_kh(self, p: DifferentialGeometryProblem) -> tuple[DifferentialGeometryAnswer, list[Step]]:
        K = p.data["K"]
        H = p.data["H"]
        disc = H * H - K
        if disc < -self.EPSILON:
            raise ValueError("No real principal curvatures for given K and H.")
        disc = max(0.0, disc)
        root = math.sqrt(disc)
        k1 = H + root
        k2 = H - root
        pair = tuple(sorted((k1, k2), reverse=True))
        answer = self._answer("principal_curvatures_from_KH", "Recovered principal curvatures from K and H.", {"principal_curvatures": pair}, 0.98)
        return answer, [Step("Solve lambda^2 - 2H lambda + K = 0", str(pair))]

    def _solve_flat_geodesic_step(self, p: DifferentialGeometryProblem) -> tuple[DifferentialGeometryAnswer, list[Step]]:
        x1 = p.data["x0"] + p.data["h"] * p.data["vx"]
        y1 = p.data["y0"] + p.data["h"] * p.data["vy"]
        answer = self._answer("flat_geodesic_step", "Computed one explicit step along a flat geodesic.", {"x1": x1, "y1": y1}, 0.99)
        return answer, [Step("Use straight-line update with constant velocity", f"({x1}, {y1})")]

    def _solve_isometric_check(self, p: DifferentialGeometryProblem) -> tuple[DifferentialGeometryAnswer, list[Step]]:
        isometric = (
            self._close(p.data["E"], p.data["e"])
            and self._close(p.data["F"], p.data["f"])
            and self._close(p.data["G"], p.data["g"])
        )
        answer = self._answer("isometric_check", "Checked equality of first fundamental form coefficients.", {"isometric": isometric}, 0.97)
        return answer, [Step("Compare (E,F,G) with (e,f,g)", str(isometric))]

    def _expected_value(self, p: DifferentialGeometryProblem) -> dict[str, Any]:
        d = p.data
        if p.kind == "curve_speed":
            x_t, y_t = self._curve_derivatives(p)
            return {"key": "speed", "value": math.sqrt(x_t * x_t + y_t * y_t)}
        if p.kind == "gaussian_curvature":
            return {"key": "K", "value": d["k1"] * d["k2"]}
        if p.kind == "mean_curvature":
            return {"key": "H", "value": 0.5 * (d["k1"] + d["k2"])}
        if p.kind == "normal_curvature":
            return {
                "key": "k_n",
                "value": d["k1"] * (math.cos(d["theta"]) ** 2) + d["k2"] * (math.sin(d["theta"]) ** 2),
            }
        if p.kind == "flat_geodesic_step":
            return {"key": "x1", "value": d["x0"] + d["h"] * d["vx"]}
        raise ValueError(f"No verification expected value for kind: {p.kind}")

    def _curve_derivatives(self, p: DifferentialGeometryProblem) -> tuple[float, float]:
        t = sp.Symbol("t")
        t0 = p.data["t0"]
        x_expr = self._to_expr(p.data["x"])
        y_expr = self._to_expr(p.data["y"])
        x_t = float(sp.N(sp.diff(x_expr, t).subs(t, t0)))
        y_t = float(sp.N(sp.diff(y_expr, t).subs(t, t0)))
        return x_t, y_t

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> DifferentialGeometryAnswer:
        return DifferentialGeometryAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Curves are smooth where evaluated.",
                "Angles are interpreted in radians.",
                "Flat geodesic step assumes Euclidean plane with zero Christoffel symbols.",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=["Ask for Christoffel symbols, geodesic ODE systems, surface parametrization metrics, or curvature tensors."],
        )

    def _coerce(self, problem: dict[str, Any]) -> DifferentialGeometryProblem:
        if isinstance(problem, DifferentialGeometryProblem):
            return problem
        return DifferentialGeometryProblem(kind=problem["kind"], raw_query=problem["raw_query"], data=problem.get("data", {}))

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(query.lower().strip().replace("differential-geometry", "differential geometry").split())

    @staticmethod
    def _mentions(query: str, *phrases: str) -> bool:
        return any(phrase in query for phrase in phrases)

    def _to_expr(self, expression: str) -> sp.Expr:
        t = sp.Symbol("t")
        return parse_expr(
            expression.replace("^", "**"),
            local_dict={"t": t, "sin": sp.sin, "cos": sp.cos, "exp": sp.exp, "sqrt": sp.sqrt},
            transformations=standard_transformations + (implicit_multiplication_application, convert_xor),
            evaluate=True,
        )

    @staticmethod
    def _extract_expression_between(raw: str, start: str, end: str) -> str:
        low = raw.lower()
        start_idx = low.find(start.lower())
        end_idx = low.find(end.lower(), start_idx + len(start))
        if start_idx == -1 or end_idx == -1 or end_idx <= start_idx:
            raise ValueError(f"Could not extract expression between {start} and {end}.")
        expr = raw[start_idx + len(start) : end_idx].strip(" :")
        if not expr:
            raise ValueError("Expression segment is empty.")
        return expr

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
    def _detect_topic(query: str) -> str:
        mapping = {
            "differential geometry": "differential_geometry",
            "manifold": "manifold",
            "tangent": "tangent_vector",
            "unit tangent": "unit_tangent",
            "speed": "curve_speed",
            "curvature": "curvature",
            "first fundamental form": "first_fundamental_form",
            "gaussian curvature": "gaussian_curvature",
            "mean curvature": "mean_curvature",
            "geodesic": "geodesic",
            "isometric": "isometry",
        }
        for key, value in mapping.items():
            if key in query:
                return value
        return "differential_geometry"

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-9) -> bool:
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)

    @classmethod
    def _tuple_close(cls, actual: Any, expected: tuple[float, ...], tol: float = 1e-9) -> bool:
        if not isinstance(actual, (tuple, list)) or len(actual) != len(expected):
            return False
        return all(cls._close(a, e, tol) for a, e in zip(actual, expected))
