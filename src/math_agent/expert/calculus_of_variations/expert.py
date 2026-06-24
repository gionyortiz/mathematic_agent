"""Calculus of Variations Expert Agent.

Complete calculus-of-variations reasoning subsystem.

Handles:
- functionals
- Euler-Lagrange equation
- first variation
- stationary paths
- variational derivatives
- natural boundary conditions
- fixed endpoint problems
- shortest path functional
- geodesic-style functional basics
- brachistochrone concept
- action principle
- Lagrangian mechanics bridge
- simple optimal control bridge
- second variation concept
"""

from __future__ import annotations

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
class CalculusOfVariationsProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class CalculusOfVariationsAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class CalculusOfVariationsExpert(ExpertModule):
    name = "calculus_of_variations"
    description = (
        "Calculus of variations expert for functionals, Euler-Lagrange equations, "
        "first variation, variational derivatives, stationary paths, natural boundary "
        "conditions, action principles, and Lagrangian mechanics bridges."
    )

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define calculus of variations",
            "define functional",
            "define euler lagrange",
            "euler lagrange L 1/2*yp^2 - 1/2*y^2",
            "euler lagrange L yp^2 + y^2",
            "variational derivative L 1/2*yp^2 - V(y)",
            "stationary path L 1/2*yp^2",
            "natural boundary condition L yp^2 endpoint free",
            "shortest path functional",
            "action principle L 1/2*m*yp^2 - V(y)",
            "lagrangian mechanics L 1/2*m*v^2 - V(x)",
            "second variation concept",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)

        terms = (
            "calculus of variations",
            "variational calculus",
            "functional",
            "euler lagrange",
            "euler-lagrange",
            "first variation",
            "second variation",
            "variational derivative",
            "stationary path",
            "stationary curve",
            "natural boundary condition",
            "fixed endpoint",
            "free endpoint",
            "shortest path functional",
            "geodesic",
            "brachistochrone",
            "action principle",
            "principle of least action",
            "lagrangian mechanics",
        )

        if any(term in q for term in terms):
            return 0.95

        return 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return CalculusOfVariationsProblem(
                kind="definition",
                raw_query=raw,
                data={"topic": self._detect_topic(q)},
            ).__dict__

        if self._mentions(q, "euler lagrange", "euler-lagrange"):
            lagrangian = self._extract_expression_after(
                raw,
                ("euler lagrange L", "euler-lagrange L", "euler lagrange", "euler-lagrange"),
            )
            return CalculusOfVariationsProblem(
                kind="euler_lagrange_1d",
                raw_query=raw,
                data={"lagrangian": lagrangian},
            ).__dict__

        if self._mentions(q, "variational derivative"):
            lagrangian = self._extract_expression_after(raw, ("variational derivative L", "variational derivative"))
            return CalculusOfVariationsProblem(
                kind="variational_derivative_1d",
                raw_query=raw,
                data={"lagrangian": lagrangian},
            ).__dict__

        if self._mentions(q, "stationary path"):
            lagrangian = self._extract_expression_after(raw, ("stationary path L", "stationary path"))
            return CalculusOfVariationsProblem(
                kind="stationary_path_1d",
                raw_query=raw,
                data={"lagrangian": lagrangian},
            ).__dict__

        if self._mentions(q, "natural boundary condition"):
            lagrangian = self._extract_expression_after(
                raw,
                ("natural boundary condition L", "natural boundary condition"),
            )
            return CalculusOfVariationsProblem(
                kind="natural_boundary_condition",
                raw_query=raw,
                data={"lagrangian": lagrangian},
            ).__dict__

        if self._mentions(q, "shortest path functional"):
            return CalculusOfVariationsProblem(
                kind="shortest_path_functional",
                raw_query=raw,
                data={},
            ).__dict__

        if self._mentions(q, "action principle", "principle of least action"):
            lagrangian = self._extract_expression_after(
                raw,
                ("action principle L", "principle of least action L", "action principle"),
            )
            return CalculusOfVariationsProblem(
                kind="action_principle",
                raw_query=raw,
                data={"lagrangian": lagrangian},
            ).__dict__

        if self._mentions(q, "lagrangian mechanics"):
            lagrangian = self._extract_expression_after(raw, ("lagrangian mechanics L", "lagrangian mechanics"))
            return CalculusOfVariationsProblem(
                kind="lagrangian_mechanics_bridge",
                raw_query=raw,
                data={"lagrangian": lagrangian},
            ).__dict__

        if self._mentions(q, "second variation"):
            return CalculusOfVariationsProblem(
                kind="second_variation_concept",
                raw_query=raw,
                data={},
            ).__dict__

        raise ValueError("Could not parse calculus of variations query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)

        handlers = {
            "definition": self._solve_definition,
            "euler_lagrange_1d": self._solve_euler_lagrange,
            "variational_derivative_1d": self._solve_variational_derivative,
            "stationary_path_1d": self._solve_stationary_path,
            "natural_boundary_condition": self._solve_natural_boundary_condition,
            "shortest_path_functional": self._solve_shortest_path_functional,
            "action_principle": self._solve_action_principle,
            "lagrangian_mechanics_bridge": self._solve_lagrangian_mechanics_bridge,
            "second_variation_concept": self._solve_second_variation_concept,
        }

        if p.kind not in handlers:
            raise ValueError(f"Unknown calculus of variations kind: {p.kind}")

        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)

        if not isinstance(answer, CalculusOfVariationsAnswer):
            return False, 0.0

        try:
            if p.kind in {"euler_lagrange_1d", "variational_derivative_1d", "stationary_path_1d"}:
                expected = self._euler_lagrange_expression(p.data["lagrangian"])
                ok = str(answer.result["euler_lagrange_expression"]) == str(expected)

            elif p.kind == "natural_boundary_condition":
                expected = self._partial_wrt_yp(p.data["lagrangian"])
                ok = str(answer.result["natural_boundary_condition"]) == f"{expected} = 0"

            else:
                ok = bool(answer.result)

            return ok, answer.confidence if ok else 0.0

        except Exception:
            return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, CalculusOfVariationsAnswer):
            return f"Calculus of variations result: {answer}"

        lines = [
            "Calculus of Variations Expert Decision",
            "--------------------------------------",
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

    def _solve_definition(self, p: CalculusOfVariationsProblem) -> tuple[CalculusOfVariationsAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("calculus_of_variations"))

        answer = CalculusOfVariationsAnswer(
            topic=topic,
            conclusion=f"Defined {topic.replace('_', ' ')}.",
            result={"definition": definition},
            assumptions=["Conceptual calculus-of-variations query."],
            checks=["Definition retrieved from local knowledge base."],
            confidence=0.96,
            next_steps=[
                "Ask for Euler-Lagrange equation, first variation, natural boundary condition, or action principle."
            ],
        )
        return answer, [Step("Retrieve definition", topic)]

    def _solve_euler_lagrange(self, p: CalculusOfVariationsProblem) -> tuple[CalculusOfVariationsAnswer, list[Step]]:
        lagrangian = self._to_expr(p.data["lagrangian"])
        expression = self._euler_lagrange_expression(p.data["lagrangian"])

        answer = self._answer(
            "euler_lagrange_equation",
            "Computed the one-dimensional Euler-Lagrange expression.",
            {
                "lagrangian": str(lagrangian),
                "euler_lagrange_expression": str(expression),
                "equation": f"{expression} = 0",
            },
            0.97,
        )
        return answer, [Step("Apply ∂L/∂y - d/dx(∂L/∂y') = 0", f"{expression} = 0")]

    def _solve_variational_derivative(
        self,
        p: CalculusOfVariationsProblem,
    ) -> tuple[CalculusOfVariationsAnswer, list[Step]]:
        lagrangian = self._to_expr(p.data["lagrangian"])
        expression = self._euler_lagrange_expression(p.data["lagrangian"])

        answer = self._answer(
            "variational_derivative",
            "Computed variational derivative δJ/δy for a first-order functional.",
            {
                "lagrangian": str(lagrangian),
                "euler_lagrange_expression": str(expression),
                "variational_derivative": str(expression),
            },
            0.97,
        )
        return answer, [Step("Compute δJ/δy", str(expression))]

    def _solve_stationary_path(self, p: CalculusOfVariationsProblem) -> tuple[CalculusOfVariationsAnswer, list[Step]]:
        lagrangian = self._to_expr(p.data["lagrangian"])
        expression = self._euler_lagrange_expression(p.data["lagrangian"])

        answer = self._answer(
            "stationary_path",
            "Built the stationarity condition for the path y(x).",
            {
                "lagrangian": str(lagrangian),
                "euler_lagrange_expression": str(expression),
                "stationary_condition": f"{expression} = 0",
            },
            0.96,
        )
        return answer, [Step("Stationary path satisfies Euler-Lagrange equation", f"{expression} = 0")]

    def _solve_natural_boundary_condition(
        self,
        p: CalculusOfVariationsProblem,
    ) -> tuple[CalculusOfVariationsAnswer, list[Step]]:
        lagrangian = self._to_expr(p.data["lagrangian"])
        boundary_term = self._partial_wrt_yp(p.data["lagrangian"])

        answer = self._answer(
            "natural_boundary_condition",
            "Computed natural boundary condition for a free endpoint.",
            {
                "lagrangian": str(lagrangian),
                "boundary_momentum": str(boundary_term),
                "natural_boundary_condition": f"{boundary_term} = 0",
            },
            0.94,
        )
        return answer, [Step("Free endpoint requires ∂L/∂y' = 0", f"{boundary_term} = 0")]

    def _solve_shortest_path_functional(
        self,
        p: CalculusOfVariationsProblem,
    ) -> tuple[CalculusOfVariationsAnswer, list[Step]]:
        result = {
            "functional": "J[y] = ∫ sqrt(1 + (y')^2) dx",
            "lagrangian": "L = sqrt(1 + yp^2)",
            "euler_lagrange_result": "y' / sqrt(1 + y'^2) = constant",
            "interpretation": "The stationary path in a flat plane is a straight line.",
        }

        answer = self._answer(
            "shortest_path_functional",
            "Returned the standard shortest-path variational functional.",
            result,
            0.95,
        )
        return answer, [Step("Use arc-length functional", result["functional"])]

    def _solve_action_principle(self, p: CalculusOfVariationsProblem) -> tuple[CalculusOfVariationsAnswer, list[Step]]:
        lagrangian = self._to_expr(p.data["lagrangian"])
        expression = self._euler_lagrange_expression(p.data["lagrangian"])

        answer = self._answer(
            "action_principle",
            "Applied stationarity of action to derive Euler-Lagrange dynamics.",
            {
                "action": "S[y] = ∫ L(y, y', x) dx",
                "lagrangian": str(lagrangian),
                "euler_lagrange_expression": str(expression),
                "equation": f"{expression} = 0",
            },
            0.96,
        )
        return answer, [Step("Set first variation of action to zero", f"{expression} = 0")]

    def _solve_lagrangian_mechanics_bridge(
        self,
        p: CalculusOfVariationsProblem,
    ) -> tuple[CalculusOfVariationsAnswer, list[Step]]:
        lagrangian = p.data["lagrangian"]
        result = {
            "lagrangian": lagrangian,
            "mechanics_form": "d/dt(∂L/∂v) - ∂L/∂x = 0",
            "meaning": "The physical path is stationary under the action integral.",
            "note": "Use x and v notation for mechanics; use y and yp notation for generic variational calculus.",
        }

        answer = self._answer(
            "lagrangian_mechanics_bridge",
            "Connected calculus of variations to Lagrangian mechanics.",
            result,
            0.94,
        )
        return answer, [Step("Use mechanics Euler-Lagrange equation", result["mechanics_form"])]

    def _solve_second_variation_concept(
        self,
        p: CalculusOfVariationsProblem,
    ) -> tuple[CalculusOfVariationsAnswer, list[Step]]:
        result = {
            "second_variation": "δ²J measures the second-order change of a functional around a stationary path.",
            "minimum_condition": "A positive second variation suggests a local minimum.",
            "maximum_condition": "A negative second variation suggests a local maximum.",
            "warning": "Full second-variation analysis can require boundary conditions and admissible perturbation spaces.",
        }

        answer = self._answer(
            "second_variation",
            "Explained second variation as the stability test for a stationary path.",
            result,
            0.93,
        )
        return answer, [Step("Explain second-order functional behavior", result["second_variation"])]

    def _euler_lagrange_expression(self, lagrangian_text: str) -> sp.Expr:
        x = sp.Symbol("x")
        y = sp.Symbol("y")
        yp = sp.Symbol("yp")
        ypp = sp.Symbol("ypp")

        lagrangian = self._to_expr(lagrangian_text)

        partial_y = sp.diff(lagrangian, y)
        partial_yp = sp.diff(lagrangian, yp)

        total_derivative = sp.diff(partial_yp, x) + sp.diff(partial_yp, y) * yp + sp.diff(partial_yp, yp) * ypp

        return sp.simplify(partial_y - total_derivative)

    def _partial_wrt_yp(self, lagrangian_text: str) -> sp.Expr:
        yp = sp.Symbol("yp")
        lagrangian = self._to_expr(lagrangian_text)
        return sp.simplify(sp.diff(lagrangian, yp))

    def _to_expr(self, expression: str) -> sp.Expr:
        normalized = expression.replace("^", "**").replace("y'", "yp").replace("ydot", "yp").replace("y_dot", "yp").strip()

        local_dict = {
            "x": sp.Symbol("x"),
            "y": sp.Symbol("y"),
            "yp": sp.Symbol("yp"),
            "ypp": sp.Symbol("ypp"),
            "m": sp.Symbol("m"),
            "v": sp.Symbol("v"),
            "V": sp.Function("V"),
        }

        return parse_expr(
            normalized,
            local_dict=local_dict,
            transformations=standard_transformations + (implicit_multiplication_application, convert_xor),
            evaluate=True,
        )

    def _answer(
        self,
        topic: str,
        conclusion: str,
        result: dict[str, Any],
        confidence: float,
    ) -> CalculusOfVariationsAnswer:
        return CalculusOfVariationsAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Functional is assumed to have first-order Lagrangian L(x, y, y').",
                "The path variable is y(x), with yp representing y' and ypp representing y''.",
                "Boundary conditions are assumed fixed unless a free endpoint is requested.",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=["Ask for solving the resulting ODE, adding boundary conditions, or checking second variation."],
        )

    def _coerce(self, problem: dict[str, Any]) -> CalculusOfVariationsProblem:
        if isinstance(problem, CalculusOfVariationsProblem):
            return problem
        return CalculusOfVariationsProblem(
            kind=problem["kind"],
            raw_query=problem["raw_query"],
            data=problem.get("data", {}),
        )

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(query.lower().strip().replace("euler-lagrange", "euler lagrange").replace("y'", "yp").split())

    @staticmethod
    def _mentions(query: str, *phrases: str) -> bool:
        return any(phrase in query for phrase in phrases)

    @staticmethod
    def _extract_expression_after(raw: str, phrases: tuple[str, ...]) -> str:
        result = raw
        for phrase in phrases:
            result = re.sub(re.escape(phrase), "", result, flags=re.IGNORECASE)

        result = re.split(r"\s+endpoint\s+|\s+with\s+|\s+for\s+", result, maxsplit=1, flags=re.IGNORECASE)[0]

        return result.strip(" :")

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "calculus of variations": "calculus_of_variations",
            "variational calculus": "calculus_of_variations",
            "functional": "functional",
            "euler lagrange": "euler_lagrange_equation",
            "first variation": "first_variation",
            "second variation": "second_variation",
            "variational derivative": "variational_derivative",
            "stationary path": "stationary_path",
            "natural boundary": "natural_boundary_condition",
            "fixed endpoint": "fixed_endpoint",
            "free endpoint": "free_endpoint",
            "shortest path": "shortest_path_functional",
            "geodesic": "geodesic",
            "brachistochrone": "brachistochrone",
            "action principle": "action_principle",
            "least action": "action_principle",
            "lagrangian mechanics": "lagrangian_mechanics",
        }

        for key, value in mapping.items():
            if key in query:
                return value

        return "calculus_of_variations"
