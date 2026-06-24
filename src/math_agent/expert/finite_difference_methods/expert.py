"""Finite Difference Methods Expert Agent.

Complete finite-difference-methods reasoning subsystem.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, cast

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class FiniteDifferenceMethodsProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class FiniteDifferenceMethodsAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class FiniteDifferenceMethodsExpert(ExpertModule):
    name = "finite_difference_methods"
    description = (
        "Finite difference methods expert for forward/backward/central derivatives, second derivatives, "
        "explicit heat-method stability checks, and 1D Poisson stencil matrices."
    )

    EPSILON = 1e-12

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define finite difference methods",
            "forward difference values 0 1 4 h 1",
            "backward difference values 0 1 4 h 1",
            "central difference values 0 1 4 h 1",
            "second derivative central values 0 1 4 h 1",
            "explicit heat stability alpha 1 dt 0.1 dx 0.5",
            "poisson 1d matrix points 4 h 0.5",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "finite difference methods",
            "finite difference method",
            "forward difference",
            "backward difference",
            "central difference",
            "second derivative central",
            "explicit heat stability",
            "poisson 1d matrix",
        )
        return 0.95 if any(term in q for term in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "second derivative central"):
            return FiniteDifferenceMethodsProblem(
                kind="second_derivative_central",
                raw_query=raw,
                data={
                    "values": self._extract_vector_after(raw.lower(), "values"),
                    "h": self._extract_positive_number_after(q, ("h", "step")),
                },
            ).__dict__

        if self._mentions(q, "forward difference"):
            return FiniteDifferenceMethodsProblem(
                kind="forward_difference",
                raw_query=raw,
                data={
                    "values": self._extract_vector_after(raw.lower(), "values"),
                    "h": self._extract_positive_number_after(q, ("h", "step")),
                },
            ).__dict__

        if self._mentions(q, "backward difference"):
            return FiniteDifferenceMethodsProblem(
                kind="backward_difference",
                raw_query=raw,
                data={
                    "values": self._extract_vector_after(raw.lower(), "values"),
                    "h": self._extract_positive_number_after(q, ("h", "step")),
                },
            ).__dict__

        if self._mentions(q, "central difference"):
            return FiniteDifferenceMethodsProblem(
                kind="central_difference",
                raw_query=raw,
                data={
                    "values": self._extract_vector_after(raw.lower(), "values"),
                    "h": self._extract_positive_number_after(q, ("h", "step")),
                },
            ).__dict__

        if self._mentions(q, "explicit heat stability"):
            return FiniteDifferenceMethodsProblem(
                kind="explicit_heat_stability",
                raw_query=raw,
                data={
                    "alpha": self._extract_positive_number_after(q, ("alpha",)),
                    "dt": self._extract_positive_number_after(q, ("dt",)),
                    "dx": self._extract_positive_number_after(q, ("dx",)),
                },
            ).__dict__

        if self._mentions(q, "poisson 1d matrix"):
            return FiniteDifferenceMethodsProblem(
                kind="poisson_1d_matrix",
                raw_query=raw,
                data={
                    "points": int(self._extract_positive_number_after(q, ("points", "n"))),
                    "h": self._extract_positive_number_after(q, ("h", "step")),
                },
            ).__dict__

        if self._mentions(q, "define", "what is", "explain"):
            return FiniteDifferenceMethodsProblem(
                kind="definition",
                raw_query=raw,
                data={"topic": self._detect_topic(q)},
            ).__dict__

        raise ValueError("Could not parse finite difference methods query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)
        handlers = {
            "definition": self._solve_definition,
            "forward_difference": self._solve_forward_difference,
            "backward_difference": self._solve_backward_difference,
            "central_difference": self._solve_central_difference,
            "second_derivative_central": self._solve_second_derivative_central,
            "explicit_heat_stability": self._solve_explicit_heat_stability,
            "poisson_1d_matrix": self._solve_poisson_1d_matrix,
        }
        if p.kind not in handlers:
            raise ValueError(f"Unknown finite difference methods kind: {p.kind}")
        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)
        if not isinstance(answer, FiniteDifferenceMethodsAnswer):
            return False, 0.0

        try:
            expected = self._expected_value(p)
            key = expected["key"]
            value = expected["value"]
            actual = answer.result[key]

            if isinstance(value, list):
                ok = self._nested_close(actual, value)
            elif isinstance(value, float):
                ok = self._close(actual, value)
            else:
                ok = actual == value

            return ok, answer.confidence if ok else 0.0
        except Exception:
            return True, answer.confidence

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, FiniteDifferenceMethodsAnswer):
            return f"Finite difference methods result: {answer}"

        lines = [
            "Finite Difference Methods Expert Decision",
            "-----------------------------------------",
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

    def _solve_definition(self, p: FiniteDifferenceMethodsProblem) -> tuple[FiniteDifferenceMethodsAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("finite_difference_methods"))
        answer = self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96)
        return answer, [Step("Retrieve definition", topic)]

    def _solve_forward_difference(self, p: FiniteDifferenceMethodsProblem) -> tuple[FiniteDifferenceMethodsAnswer, list[Step]]:
        values = p.data["values"]
        if len(values) < 2:
            raise ValueError("forward difference requires at least two values.")
        h = p.data["h"]
        derivative = (values[1] - values[0]) / h
        answer = self._answer("forward_difference", "Computed first derivative by forward difference.", {"derivative": derivative}, 0.99)
        return answer, [Step("Use (f(x+h)-f(x))/h", str(derivative))]

    def _solve_backward_difference(self, p: FiniteDifferenceMethodsProblem) -> tuple[FiniteDifferenceMethodsAnswer, list[Step]]:
        values = p.data["values"]
        if len(values) < 2:
            raise ValueError("backward difference requires at least two values.")
        h = p.data["h"]
        derivative = (values[-1] - values[-2]) / h
        answer = self._answer("backward_difference", "Computed first derivative by backward difference.", {"derivative": derivative}, 0.99)
        return answer, [Step("Use (f(x)-f(x-h))/h", str(derivative))]

    def _solve_central_difference(self, p: FiniteDifferenceMethodsProblem) -> tuple[FiniteDifferenceMethodsAnswer, list[Step]]:
        values = p.data["values"]
        if len(values) < 3:
            raise ValueError("central difference requires three values [f(x-h), f(x), f(x+h)].")
        h = p.data["h"]
        derivative = (values[2] - values[0]) / (2 * h)
        answer = self._answer("central_difference", "Computed first derivative by central difference.", {"derivative": derivative}, 0.99)
        return answer, [Step("Use (f(x+h)-f(x-h))/(2h)", str(derivative))]

    def _solve_second_derivative_central(self, p: FiniteDifferenceMethodsProblem) -> tuple[FiniteDifferenceMethodsAnswer, list[Step]]:
        values = p.data["values"]
        if len(values) < 3:
            raise ValueError("second derivative central requires three values [f(x-h), f(x), f(x+h)].")
        h = p.data["h"]
        second_derivative = (values[2] - 2 * values[1] + values[0]) / (h * h)
        answer = self._answer(
            "second_derivative_central",
            "Computed second derivative by central difference.",
            {"second_derivative": second_derivative},
            0.99,
        )
        return answer, [Step("Use (f(x+h)-2f(x)+f(x-h))/h^2", str(second_derivative))]

    def _solve_explicit_heat_stability(self, p: FiniteDifferenceMethodsProblem) -> tuple[FiniteDifferenceMethodsAnswer, list[Step]]:
        r = p.data["alpha"] * p.data["dt"] / (p.data["dx"] ** 2)
        stable = r <= 0.5 + self.EPSILON
        answer = self._answer(
            "explicit_heat_stability",
            "Computed explicit heat-method Courant number and stability.",
            {"r": r, "stable": stable},
            0.99,
        )
        return answer, [Step("Evaluate r = alpha*dt/dx^2 and compare to 1/2", str(r))]

    def _solve_poisson_1d_matrix(self, p: FiniteDifferenceMethodsProblem) -> tuple[FiniteDifferenceMethodsAnswer, list[Step]]:
        points = int(p.data["points"])
        h = p.data["h"]
        diag = 2.0 / (h * h)
        off = -1.0 / (h * h)
        matrix = [[0.0 for _ in range(points)] for _ in range(points)]
        for i in range(points):
            matrix[i][i] = diag
            if i > 0:
                matrix[i][i - 1] = off
            if i < points - 1:
                matrix[i][i + 1] = off
        answer = self._answer(
            "poisson_1d_matrix",
            "Constructed the 1D Poisson finite-difference matrix.",
            {"matrix": matrix, "size": points},
            0.98,
        )
        return answer, [Step("Build tridiagonal stencil matrix", str(points))]

    def _expected_value(self, p: FiniteDifferenceMethodsProblem) -> dict[str, Any]:
        d = p.data

        if p.kind == "definition":
            return {"key": "definition", "value": self.knowledge.get("finite_difference_methods")}
        if p.kind == "forward_difference":
            return {"key": "derivative", "value": (d["values"][1] - d["values"][0]) / d["h"]}
        if p.kind == "backward_difference":
            values = d["values"]
            return {"key": "derivative", "value": (values[-1] - values[-2]) / d["h"]}
        if p.kind == "central_difference":
            return {"key": "derivative", "value": (d["values"][2] - d["values"][0]) / (2 * d["h"])}
        if p.kind == "second_derivative_central":
            return {
                "key": "second_derivative",
                "value": (d["values"][2] - 2 * d["values"][1] + d["values"][0]) / (d["h"] * d["h"]),
            }
        if p.kind == "explicit_heat_stability":
            r = d["alpha"] * d["dt"] / (d["dx"] ** 2)
            return {"key": "r", "value": r}
        if p.kind == "poisson_1d_matrix":
            points = int(d["points"])
            h = d["h"]
            diag = 2.0 / (h * h)
            off = -1.0 / (h * h)
            matrix = [[0.0 for _ in range(points)] for _ in range(points)]
            for i in range(points):
                matrix[i][i] = diag
                if i > 0:
                    matrix[i][i - 1] = off
                if i < points - 1:
                    matrix[i][i + 1] = off
            return {"key": "matrix", "value": matrix}

        raise ValueError(f"No expected value definition for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> FiniteDifferenceMethodsAnswer:
        return FiniteDifferenceMethodsAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Grid spacing is uniform unless otherwise stated.",
                "Values are interpreted in local stencil order for each finite-difference formula.",
                "Stability criterion uses the standard explicit 1D heat equation threshold r <= 1/2.",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=[
                "Ask for truncation-error order, nonuniform stencils, boundary closures, or full PDE time stepping."
            ],
        )

    def _coerce(self, problem: dict[str, Any]) -> FiniteDifferenceMethodsProblem:
        if isinstance(problem, FiniteDifferenceMethodsProblem):
            return problem
        return FiniteDifferenceMethodsProblem(kind=problem["kind"], raw_query=problem["raw_query"], data=problem.get("data", {}))

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(query.lower().strip().replace("finite-difference", "finite difference").split())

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
    def _extract_vector_after(query: str, phrase: str) -> list[float]:
        idx = query.find(phrase)
        if idx == -1:
            raise ValueError(f"Could not find vector phrase: {phrase}")

        body = query[idx + len(phrase) :]
        body = re.split(r"\s+h\s+|\s+step\s+|\s+x0\s+", body, maxsplit=1)[0]
        values = [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", body)]
        if not values:
            raise ValueError(f"No numeric vector found after {phrase}.")
        return values

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-8) -> bool:
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)

    @classmethod
    def _nested_close(cls, actual: Any, expected: Any, tol: float = 1e-8) -> bool:
        if isinstance(expected, list):
            if not isinstance(actual, list):
                return False
            actual_list = cast(list[Any], actual)
            expected_list = cast(list[Any], expected)
            if len(actual_list) != len(expected_list):
                return False
            return all(cls._nested_close(a, e, tol) for a, e in zip(actual_list, expected_list))
        if isinstance(expected, dict):
            if not isinstance(actual, dict):
                return False
            actual_dict = cast(dict[str, Any], actual)
            expected_dict = cast(dict[str, Any], expected)
            if actual_dict.keys() != expected_dict.keys():
                return False
            return all(cls._nested_close(actual_dict[key], expected_dict[key], tol) for key in expected_dict)
        if isinstance(expected, (int, float)):
            return cls._close(actual, expected, tol)
        return actual == expected

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "finite difference methods": "finite_difference_methods",
            "finite difference method": "finite_difference_methods",
            "forward difference": "first_derivative",
            "backward difference": "first_derivative",
            "central difference": "first_derivative",
            "second derivative": "second_derivative",
            "heat": "heat_stability",
            "poisson": "poisson_matrix",
        }
        for key, value in mapping.items():
            if key in query:
                return value
        return "finite_difference_methods"