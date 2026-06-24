"""Bifurcation Theory Expert Agent.

Complete bifurcation-theory reasoning subsystem.

Handles:
- equilibrium points
- stability of 1D systems
- parameter-dependent systems
- saddle-node bifurcation
- transcritical bifurcation
- pitchfork bifurcation
- Hopf bifurcation concept
- logistic map fixed points
- logistic map stability
- critical parameter detection
- Jacobian eigenvalue stability
- phase-line interpretation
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
class BifurcationTheoryProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class BifurcationTheoryAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class BifurcationTheoryExpert(ExpertModule):
    name = "bifurcation_theory"
    description = (
        "Bifurcation theory expert for equilibrium points, stability, saddle-node, "
        "transcritical, pitchfork, Hopf concepts, logistic map thresholds, "
        "phase-line analysis, and parameter-dependent dynamical systems."
    )

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define bifurcation theory",
            "define saddle node bifurcation",
            "define transcritical bifurcation",
            "define pitchfork bifurcation",
            "define hopf bifurcation",
            "equilibria expression r + x^2 parameter r",
            "equilibria expression r*x - x^2 parameter r",
            "stability expression r*x - x^2 parameter r value 2",
            "classify normal form dxdt r + x^2",
            "classify normal form dxdt r*x - x^2",
            "classify normal form dxdt r*x - x^3",
            "saddle node critical parameter",
            "transcritical critical parameter",
            "pitchfork critical parameter",
            "logistic map fixed points r 2.5",
            "logistic map stability r 2.5",
            "jacobian stability eigenvalues -1 -2",
            "jacobian stability eigenvalues 0.5 -1",
            "phase line expression x*(1-x)",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)

        terms = (
            "bifurcation",
            "bifurcation theory",
            "saddle node",
            "saddle-node",
            "transcritical",
            "pitchfork",
            "hopf",
            "equilibria",
            "equilibrium",
            "fixed point",
            "stability",
            "phase line",
            "logistic map",
            "critical parameter",
            "normal form",
            "jacobian stability",
            "parameter-dependent",
        )

        if any(term in q for term in terms):
            return 0.95

        return 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return BifurcationTheoryProblem(
                kind="definition",
                raw_query=raw,
                data={"topic": self._detect_topic(q)},
            ).__dict__

        if self._mentions(q, "equilibria", "equilibrium"):
            expr = self._extract_expression_after(
                raw, ("equilibria expression", "equilibrium expression", "equilibria", "equilibrium")
            )
            parameter = self._extract_symbol_after(q, ("parameter",), default="r")
            return BifurcationTheoryProblem(
                kind="equilibria_1d",
                raw_query=raw,
                data={"expr": expr, "parameter": parameter},
            ).__dict__

        if self._mentions(q, "stability expression"):
            expr = self._extract_expression_after(raw, ("stability expression",))
            parameter = self._extract_symbol_after(q, ("parameter",), default="r")
            parameter_value = self._extract_number_after(q, ("value", "parameter value"), default=0.0)
            return BifurcationTheoryProblem(
                kind="stability_1d_at_parameter",
                raw_query=raw,
                data={"expr": expr, "parameter": parameter, "parameter_value": parameter_value},
            ).__dict__

        if self._mentions(q, "classify normal form", "normal form"):
            expr = self._extract_expression_after(
                raw,
                ("classify normal form dxdt", "classify normal form", "normal form dxdt", "normal form"),
            )
            return BifurcationTheoryProblem(
                kind="classify_normal_form",
                raw_query=raw,
                data={"expr": expr},
            ).__dict__

        if self._mentions(q, "saddle node critical parameter", "saddle-node critical parameter"):
            return BifurcationTheoryProblem(
                kind="critical_parameter_known",
                raw_query=raw,
                data={"bifurcation": "saddle_node", "critical_parameter": 0.0},
            ).__dict__

        if self._mentions(q, "transcritical critical parameter"):
            return BifurcationTheoryProblem(
                kind="critical_parameter_known",
                raw_query=raw,
                data={"bifurcation": "transcritical", "critical_parameter": 0.0},
            ).__dict__

        if self._mentions(q, "pitchfork critical parameter"):
            return BifurcationTheoryProblem(
                kind="critical_parameter_known",
                raw_query=raw,
                data={"bifurcation": "pitchfork", "critical_parameter": 0.0},
            ).__dict__

        if self._mentions(q, "logistic map fixed points"):
            return BifurcationTheoryProblem(
                kind="logistic_map_fixed_points",
                raw_query=raw,
                data={"r": self._extract_number_after(q, ("r",))},
            ).__dict__

        if self._mentions(q, "logistic map stability"):
            return BifurcationTheoryProblem(
                kind="logistic_map_stability",
                raw_query=raw,
                data={"r": self._extract_number_after(q, ("r",))},
            ).__dict__

        if self._mentions(q, "jacobian stability"):
            eigenvalues = self._extract_numbers(q)
            return BifurcationTheoryProblem(
                kind="jacobian_eigenvalue_stability",
                raw_query=raw,
                data={"eigenvalues": eigenvalues},
            ).__dict__

        if self._mentions(q, "phase line"):
            expr = self._extract_expression_after(raw, ("phase line expression", "phase line"))
            return BifurcationTheoryProblem(
                kind="phase_line_1d",
                raw_query=raw,
                data={"expr": expr},
            ).__dict__

        raise ValueError("Could not parse bifurcation theory query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)

        handlers = {
            "definition": self._solve_definition,
            "equilibria_1d": self._solve_equilibria_1d,
            "stability_1d_at_parameter": self._solve_stability_1d_at_parameter,
            "classify_normal_form": self._solve_classify_normal_form,
            "critical_parameter_known": self._solve_critical_parameter_known,
            "logistic_map_fixed_points": self._solve_logistic_fixed_points,
            "logistic_map_stability": self._solve_logistic_stability,
            "jacobian_eigenvalue_stability": self._solve_jacobian_stability,
            "phase_line_1d": self._solve_phase_line,
        }

        if p.kind not in handlers:
            raise ValueError(f"Unknown bifurcation theory kind: {p.kind}")

        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)

        if not isinstance(answer, BifurcationTheoryAnswer):
            return False, 0.0

        try:
            result = answer.result

            if p.kind == "logistic_map_fixed_points":
                r_value = p.data["r"]
                expected = [0.0]
                if r_value != 0:
                    expected.append((r_value - 1) / r_value)
                ok = self._list_close(result["fixed_points"], expected)

            elif p.kind == "jacobian_eigenvalue_stability":
                expected = self._classify_eigenvalues(p.data["eigenvalues"])
                ok = result["classification"] == expected

            elif p.kind == "critical_parameter_known":
                ok = result["critical_parameter"] == p.data["critical_parameter"]

            else:
                ok = bool(result)

            return ok, answer.confidence if ok else 0.0

        except Exception:
            return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, BifurcationTheoryAnswer):
            return f"Bifurcation theory result: {answer}"

        lines = [
            "Bifurcation Theory Expert Decision",
            "----------------------------------",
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

    def _solve_definition(self, p: BifurcationTheoryProblem) -> tuple[BifurcationTheoryAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("bifurcation_theory"))

        answer = BifurcationTheoryAnswer(
            topic=topic,
            conclusion=f"Defined {topic.replace('_', ' ')}.",
            result={"definition": definition},
            assumptions=["Conceptual bifurcation-theory query."],
            checks=["Definition retrieved from local knowledge base."],
            confidence=0.96,
            next_steps=["Ask for equilibria, stability, normal-form classification, or logistic-map behavior."],
        )
        return answer, [Step("Retrieve definition", topic)]

    def _solve_equilibria_1d(self, p: BifurcationTheoryProblem) -> tuple[BifurcationTheoryAnswer, list[Step]]:
        x = sp.Symbol("x")
        parameter = sp.Symbol(p.data["parameter"])
        expr = self._to_expr(p.data["expr"])
        equilibria = sp.solve(sp.Eq(expr, 0), x)

        answer = BifurcationTheoryAnswer(
            topic="equilibria",
            conclusion="Solved f(x, parameter)=0 for equilibrium points.",
            result={
                "expression": str(expr),
                "parameter": str(parameter),
                "equilibria": [str(item) for item in equilibria],
            },
            assumptions=["1D autonomous ODE dx/dt=f(x,r).", "Equilibria satisfy f(x,r)=0."],
            checks=["Equilibrium equation solved symbolically."],
            confidence=0.96,
            next_steps=["Ask for stability at a specific parameter value."],
        )
        return answer, [Step("Set dx/dt=0", str(equilibria))]

    def _solve_stability_1d_at_parameter(
        self, p: BifurcationTheoryProblem
    ) -> tuple[BifurcationTheoryAnswer, list[Step]]:
        x = sp.Symbol("x")
        parameter = sp.Symbol(p.data["parameter"])
        parameter_value = p.data["parameter_value"]
        expr = self._to_expr(p.data["expr"])

        substituted = sp.simplify(expr.subs(parameter, parameter_value))
        derivative = sp.diff(substituted, x)
        equilibria = sp.solve(sp.Eq(substituted, 0), x)

        stability = []
        for eq in equilibria:
            slope = sp.N(derivative.subs(x, eq))
            if slope < 0:
                label = "stable"
            elif slope > 0:
                label = "unstable"
            else:
                label = "nonhyperbolic / inconclusive"
            stability.append({"equilibrium": str(eq), "slope": str(slope), "stability": label})

        answer = BifurcationTheoryAnswer(
            topic="stability_1d",
            conclusion="Classified 1D equilibria using derivative sign.",
            result={
                "expression_at_parameter": str(substituted),
                "parameter_value": parameter_value,
                "stability": stability,
            },
            assumptions=["1D autonomous ODE.", "Stable if f'(x*)<0; unstable if f'(x*)>0."],
            checks=["Derivative evaluated at each equilibrium."],
            confidence=0.95,
            next_steps=["Ask for bifurcation diagram or phase-line sketch."],
        )
        return answer, [Step("Find equilibria and derivative", str(stability))]

    def _solve_classify_normal_form(self, p: BifurcationTheoryProblem) -> tuple[BifurcationTheoryAnswer, list[Step]]:
        q = self._normalize(p.data["expr"])

        if self._matches_saddle_node(q):
            classification = "saddle_node"
            normal_form = "dx/dt = r ± x²"
            critical_parameter = 0.0
        elif self._matches_transcritical(q):
            classification = "transcritical"
            normal_form = "dx/dt = r x - x²"
            critical_parameter = 0.0
        elif self._matches_pitchfork(q):
            classification = "pitchfork"
            normal_form = "dx/dt = r x - x³ or r x + x³"
            critical_parameter = 0.0
        else:
            classification = "unknown_or_custom"
            normal_form = "not matched"
            critical_parameter = None

        answer = BifurcationTheoryAnswer(
            topic="normal_form_classification",
            conclusion=f"Classified normal form as {classification}.",
            result={
                "input_expression": p.data["expr"],
                "classification": classification,
                "normal_form": normal_form,
                "critical_parameter": critical_parameter,
            },
            assumptions=["Pattern-based normal-form recognition.", "Variables are x and r."],
            checks=["Matched against known local bifurcation normal forms."],
            confidence=0.90 if classification != "unknown_or_custom" else 0.55,
            next_steps=["Ask for equilibria and stability to verify the classification."],
        )
        return answer, [Step("Match expression to normal forms", classification)]

    def _solve_critical_parameter_known(
        self, p: BifurcationTheoryProblem
    ) -> tuple[BifurcationTheoryAnswer, list[Step]]:
        bifurcation = p.data["bifurcation"]
        critical = p.data["critical_parameter"]

        answer = BifurcationTheoryAnswer(
            topic="critical_parameter",
            conclusion=f"Returned standard critical parameter for {bifurcation}.",
            result={"bifurcation": bifurcation, "critical_parameter": critical},
            assumptions=["Using canonical normal form with bifurcation parameter r."],
            checks=["Canonical saddle-node/transcritical/pitchfork critical value is r=0."],
            confidence=0.97,
            next_steps=["Ask for stability before and after the critical value."],
        )
        return answer, [Step("Use canonical critical value", str(critical))]

    def _solve_logistic_fixed_points(self, p: BifurcationTheoryProblem) -> tuple[BifurcationTheoryAnswer, list[Step]]:
        r = p.data["r"]
        fixed_points = [0.0]
        if r != 0:
            fixed_points.append((r - 1) / r)

        answer = BifurcationTheoryAnswer(
            topic="logistic_map_fixed_points",
            conclusion="Computed logistic map fixed points.",
            result={"r": r, "fixed_points": fixed_points},
            assumptions=["Logistic map is x_{n+1}=r x_n(1-x_n)."],
            checks=["Fixed points solve x = r x(1-x)."],
            confidence=0.99,
            next_steps=["Ask for fixed-point stability."],
        )
        return answer, [Step("Solve x = r*x*(1-x)", str(fixed_points))]

    def _solve_logistic_stability(self, p: BifurcationTheoryProblem) -> tuple[BifurcationTheoryAnswer, list[Step]]:
        r = p.data["r"]
        fixed_points = [0.0]
        if r != 0:
            fixed_points.append((r - 1) / r)

        stability = []
        for point in fixed_points:
            derivative = r * (1 - 2 * point)
            stable = abs(derivative) < 1
            stability.append(
                {
                    "fixed_point": point,
                    "derivative": derivative,
                    "stable": stable,
                    "classification": "stable" if stable else "unstable",
                }
            )

        answer = BifurcationTheoryAnswer(
            topic="logistic_map_stability",
            conclusion="Classified logistic map fixed-point stability.",
            result={"r": r, "stability": stability},
            assumptions=["Discrete map stability: fixed point stable iff |f'(x*)| < 1."],
            checks=["Derivative f'(x)=r(1-2x) evaluated at each fixed point."],
            confidence=0.98,
            next_steps=["Ask for period-doubling threshold or bifurcation diagram."],
        )
        return answer, [Step("Check |f'(x*)|<1", str(stability))]

    def _solve_jacobian_stability(self, p: BifurcationTheoryProblem) -> tuple[BifurcationTheoryAnswer, list[Step]]:
        eigenvalues = p.data["eigenvalues"]
        classification = self._classify_eigenvalues(eigenvalues)

        answer = BifurcationTheoryAnswer(
            topic="jacobian_stability",
            conclusion="Classified local stability using Jacobian eigenvalue real parts.",
            result={"eigenvalues": eigenvalues, "classification": classification},
            assumptions=["Continuous-time local linear stability.", "Provided values are real eigenvalues or real parts."],
            checks=["Stable if all eigenvalue real parts are negative; unstable if any positive."],
            confidence=0.97,
            next_steps=["Ask for Hopf condition if a complex pair crosses the imaginary axis."],
        )
        return answer, [Step("Inspect eigenvalue signs", classification)]

    def _solve_phase_line(self, p: BifurcationTheoryProblem) -> tuple[BifurcationTheoryAnswer, list[Step]]:
        x = sp.Symbol("x")
        expr = self._to_expr(p.data["expr"])
        equilibria = sorted(sp.solve(sp.Eq(expr, 0), x), key=lambda item: float(item) if item.is_real else 0.0)
        derivative = sp.diff(expr, x)

        stability = []
        for eq in equilibria:
            slope = sp.N(derivative.subs(x, eq))
            if slope < 0:
                label = "stable"
            elif slope > 0:
                label = "unstable"
            else:
                label = "nonhyperbolic / inconclusive"
            stability.append({"equilibrium": str(eq), "slope": str(slope), "stability": label})

        answer = BifurcationTheoryAnswer(
            topic="phase_line",
            conclusion="Constructed 1D phase-line stability summary.",
            result={"expression": str(expr), "equilibria": [str(eq) for eq in equilibria], "stability": stability},
            assumptions=["1D autonomous ODE dx/dt=f(x)."],
            checks=["Equilibria found and derivative sign checked."],
            confidence=0.94,
            next_steps=["Ask for direction arrows between equilibrium points."],
        )
        return answer, [Step("Find equilibria and classify slopes", str(stability))]

    def _coerce(self, problem: dict[str, Any]) -> BifurcationTheoryProblem:
        if isinstance(problem, BifurcationTheoryProblem):
            return problem
        return BifurcationTheoryProblem(
            kind=problem["kind"],
            raw_query=problem["raw_query"],
            data=problem.get("data", {}),
        )

    def _to_expr(self, expression: str) -> sp.Expr:
        normalized = expression.replace("^", "**")
        return parse_expr(
            normalized,
            transformations=standard_transformations + (implicit_multiplication_application, convert_xor),
            evaluate=True,
        )

    @staticmethod
    def _classify_eigenvalues(eigenvalues: list[float]) -> str:
        if not eigenvalues:
            raise ValueError("At least one eigenvalue is required.")

        if all(value < 0 for value in eigenvalues):
            return "locally asymptotically stable"
        if any(value > 0 for value in eigenvalues):
            return "unstable"
        return "nonhyperbolic / bifurcation possible"

    @staticmethod
    def _matches_saddle_node(expr: str) -> bool:
        q = expr.replace(" ", "").replace("**", "^")
        return ("r+x^2" in q) or ("r-x^2" in q) or ("x^2+r" in q)

    @staticmethod
    def _matches_transcritical(expr: str) -> bool:
        q = expr.replace(" ", "").replace("**", "^")
        return ("r*x-x^2" in q) or ("rx-x^2" in q) or ("x*(r-x)" in q)

    @staticmethod
    def _matches_pitchfork(expr: str) -> bool:
        q = expr.replace(" ", "").replace("**", "^")
        return ("r*x-x^3" in q) or ("rx-x^3" in q) or ("x*(r-x^2)" in q) or ("r*x+x^3" in q)

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(
            query.lower()
            .strip()
            .replace("saddle-node", "saddle node")
            .replace("dx/dt", "dxdt")
            .replace("**", "^")
            .split()
        )

    @staticmethod
    def _mentions(query: str, *phrases: str) -> bool:
        return any(phrase in query for phrase in phrases)

    @staticmethod
    def _extract_numbers(query: str) -> list[float]:
        return [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e-?\d+)?", query)]

    @staticmethod
    def _extract_number_after(
        query: str, anchors: tuple[str, ...], default: float | None = None
    ) -> float:
        for anchor in sorted(anchors, key=len, reverse=True):
            pattern = rf"\b{re.escape(anchor)}\b\s*(?:=|is|:)?\s*(-?\d+(?:\.\d+)?(?:e-?\d+)?)"
            match = re.search(pattern, query)
            if match:
                return float(match.group(1))

        if default is not None:
            return default

        raise ValueError(f"Could not extract number after anchors {anchors}.")

    @staticmethod
    def _extract_expression_after(raw: str, phrases: tuple[str, ...]) -> str:
        result = raw
        for phrase in phrases:
            result = re.sub(phrase, "", result, flags=re.IGNORECASE)
        result = re.split(r"\s+parameter\s+|\s+value\s+", result, maxsplit=1, flags=re.IGNORECASE)[0]
        return result.strip(" :")

    @staticmethod
    def _extract_symbol_after(query: str, anchors: tuple[str, ...], default: str = "r") -> str:
        for anchor in sorted(anchors, key=len, reverse=True):
            match = re.search(rf"\b{re.escape(anchor)}\b\s+([a-zA-Z]\w*)", query)
            if match:
                return match.group(1)
        return default

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "bifurcation theory": "bifurcation_theory",
            "saddle node": "saddle_node_bifurcation",
            "transcritical": "transcritical_bifurcation",
            "pitchfork": "pitchfork_bifurcation",
            "hopf": "hopf_bifurcation",
            "equilibrium": "equilibrium_point",
            "stability": "stability",
            "phase line": "phase_line",
            "logistic map": "logistic_map",
            "critical parameter": "critical_parameter",
        }

        for key, value in mapping.items():
            if key in query:
                return value

        return "bifurcation_theory"

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-9) -> bool:
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)

    @classmethod
    def _list_close(cls, actual: list[float], expected: list[float]) -> bool:
        if len(actual) != len(expected):
            return False
        return all(cls._close(a, b) for a, b in zip(actual, expected))
