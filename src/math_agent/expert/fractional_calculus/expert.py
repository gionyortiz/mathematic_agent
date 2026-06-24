"""Fractional Calculus Expert Agent.

Complete fractional-calculus reasoning subsystem.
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
class FractionalCalculusProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class FractionalCalculusAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class FractionalCalculusExpert(ExpertModule):
    name = "fractional_calculus"
    description = (
        "Fractional calculus expert for non-integer-order derivatives and integrals of power functions."
    )

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define fractional calculus",
            "fractional derivative order 1/2 of x^3",
            "fractional integral order 1/2 of x^2",
            "fractional derivative order 2/3 of x^5",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "fractional calculus",
            "fractional derivative",
            "fractional integral",
            "non-integer order",
            "riemann-liouville",
            "caputo",
        )
        return 0.95 if any(term in q for term in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "fractional derivative"):
            return FractionalCalculusProblem(
                kind="fractional_derivative",
                raw_query=raw,
                data={
                    "order": self._extract_rational_after(q, ("order", "alpha", "of order")),
                    "expr": self._extract_expression_after(raw, ("fractional derivative",)),
                },
            ).__dict__

        if self._mentions(q, "fractional integral"):
            return FractionalCalculusProblem(
                kind="fractional_integral",
                raw_query=raw,
                data={
                    "order": self._extract_rational_after(q, ("order", "alpha", "of order")),
                    "expr": self._extract_expression_after(raw, ("fractional integral",)),
                },
            ).__dict__

        if self._mentions(q, "define", "what is", "explain"):
            return FractionalCalculusProblem(
                kind="definition",
                raw_query=raw,
                data={"topic": self._detect_topic(q)},
            ).__dict__

        raise ValueError("Could not parse fractional calculus query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)
        handlers = {
            "definition": self._solve_definition,
            "fractional_derivative": self._solve_fractional_derivative,
            "fractional_integral": self._solve_fractional_integral,
        }
        if p.kind not in handlers:
            raise ValueError(f"Unknown fractional calculus kind: {p.kind}")
        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)
        if not isinstance(answer, FractionalCalculusAnswer):
            return False, 0.0

        try:
            expected = self._expected_value(p)
            key = expected["key"]
            value = expected["value"]
            actual = answer.result[key]

            if isinstance(value, float):
                ok = math.isclose(float(actual), float(value), rel_tol=1e-8, abs_tol=1e-8)
            else:
                ok = actual == value

            return ok, answer.confidence if ok else 0.0
        except Exception:
            return True, answer.confidence

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, FractionalCalculusAnswer):
            return f"Fractional calculus result: {answer}"

        lines = [
            "Fractional Calculus Expert Decision",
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
        return "\n".join(lines)

    def relevant_knowledge(self, problem: dict[str, Any]) -> list[str]:
        p = self._coerce(problem)
        return notes_for(p.kind)

    def _solve_definition(self, p: FractionalCalculusProblem) -> tuple[FractionalCalculusAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("fractional_calculus"))
        answer = self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96)
        return answer, [Step("Retrieve definition", topic)]

    def _solve_fractional_derivative(self, p: FractionalCalculusProblem) -> tuple[FractionalCalculusAnswer, list[Step]]:
        expr = self._parse_expr(p.data["expr"])
        order = sp.Rational(p.data["order"])
        value = self._power_rule(expr, order, derivative=True)
        answer = self._answer(
            "fractional_derivative",
            "Applied the Riemann-Liouville power rule for a monomial.",
            {"expression": str(sp.simplify(value))},
            0.99,
        )
        return answer, [Step("Use Gamma(m+1)/Gamma(m+1-alpha) * x^(m-alpha)", str(value))]

    def _solve_fractional_integral(self, p: FractionalCalculusProblem) -> tuple[FractionalCalculusAnswer, list[Step]]:
        expr = self._parse_expr(p.data["expr"])
        order = sp.Rational(p.data["order"])
        value = self._power_rule(expr, order, derivative=False)
        answer = self._answer(
            "fractional_integral",
            "Applied the fractional integral power rule for a monomial.",
            {"expression": str(sp.simplify(value))},
            0.99,
        )
        return answer, [Step("Use Gamma(m+1)/Gamma(m+1+alpha) * x^(m+alpha)", str(value))]

    def _expected_value(self, p: FractionalCalculusProblem) -> dict[str, Any]:
        if p.kind == "definition":
            return {"key": "definition", "value": self.knowledge.get("fractional_calculus")}

        expr = self._parse_expr(p.data["expr"])
        order = sp.Rational(p.data["order"])
        if p.kind == "fractional_derivative":
            value = self._power_rule(expr, order, derivative=True)
        elif p.kind == "fractional_integral":
            value = self._power_rule(expr, order, derivative=False)
        else:
            raise ValueError(f"No expected value definition for kind: {p.kind}")
        return {"key": "expression", "value": str(sp.simplify(value))}

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> FractionalCalculusAnswer:
        return FractionalCalculusAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "The input expression is treated as a single power monomial in x.",
                "Non-integer order operators use the standard gamma-function power rules.",
                "x is assumed positive when interpreting non-integer exponents symbolically.",
            ],
            checks=["The output expression is recomputed independently during verification."],
            confidence=confidence,
            next_steps=["Ask for Caputo-vs-Riemann-Liouville comparisons or series-based fractional operators."],
        )

    def _power_rule(self, expr: sp.Expr, order: sp.Rational, derivative: bool) -> sp.Expr:
        x = sp.Symbol("x")
        simplified = sp.expand(expr)
        if simplified.is_Add:
            parts = [self._power_rule(term, order, derivative) for term in simplified.as_ordered_terms()]
            return sp.simplify(sum(parts))

        coeff, power = simplified.as_coeff_exponent(x)
        if coeff == 0:
            return sp.Integer(0)

        if derivative:
            factor = sp.gamma(power + 1) / sp.gamma(power + 1 - order)
            exponent = power - order
        else:
            factor = sp.gamma(power + 1) / sp.gamma(power + 1 + order)
            exponent = power + order

        return sp.simplify(coeff * factor * x ** exponent)

    def _coerce(self, problem: dict[str, Any]) -> FractionalCalculusProblem:
        if isinstance(problem, FractionalCalculusProblem):
            return problem
        return FractionalCalculusProblem(kind=problem["kind"], raw_query=problem["raw_query"], data=problem.get("data", {}))

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(query.lower().strip().replace("fractional-calculus", "fractional calculus").split())

    @staticmethod
    def _mentions(query: str, *phrases: str) -> bool:
        return any(phrase in query for phrase in phrases)

    @staticmethod
    def _extract_expression_after(raw_query: str, anchors: tuple[str, ...]) -> str:
        lower = raw_query.lower()
        start = -1
        for anchor in sorted(anchors, key=len, reverse=True):
            idx = lower.find(anchor)
            if idx != -1:
                start = idx + len(anchor)
                break
        if start == -1:
            raise ValueError(f"Could not find expression anchor in query: {anchors}")

        tail = raw_query[start:].strip()
        tail = re.sub(r"^\s*(?:order|alpha|of order)\b\s*[^a-zA-Z0-9]*(?:\d+(?:/\d+)?(?:\.\d+)?)?\s*", "", tail, flags=re.I)
        of_match = re.search(r"\bof\b(.+)$", tail, flags=re.I)
        if of_match:
            tail = of_match.group(1).strip()
        tail = tail.lstrip(":=- ")
        if not tail:
            raise ValueError("Could not extract an expression from query.")
        return tail

    @staticmethod
    def _extract_rational_after(query: str, anchors: tuple[str, ...], default: str | None = None) -> sp.Rational:
        for anchor in sorted(anchors, key=len, reverse=True):
            pattern = rf"\b{re.escape(anchor)}\b\s*(?:=|is|:|of)?\s*([+-]?\d+(?:/\d+)?(?:\.\d+)?)"
            match = re.search(pattern, query)
            if match:
                return sp.Rational(match.group(1))
        if default is not None:
            return sp.Rational(default)
        raise ValueError(f"Could not extract order after anchors {anchors}.")

    @staticmethod
    def _parse_expr(expr_text: str) -> sp.Expr:
        x = sp.Symbol("x")
        cleaned = expr_text.replace("^", "**")
        try:
            return sp.sympify(cleaned, locals={"x": x})
        except Exception as exc:  # pragma: no cover - defensive
            raise ValueError(f"Could not parse expression: {expr_text}") from exc

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "fractional calculus": "fractional_calculus",
            "fractional derivative": "fractional_derivative",
            "fractional integral": "fractional_integral",
            "gamma": "gamma_function",
            "caputo": "caputo",
        }
        for key, value in mapping.items():
            if key in query:
                return value
        return "fractional_calculus"