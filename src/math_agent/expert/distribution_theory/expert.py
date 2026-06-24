"""Distribution Theory Expert Agent."""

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
class DistributionTheoryProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class DistributionTheoryAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class DistributionTheoryExpert(ExpertModule):
    name = "distribution_theory"
    description = (
        "Distribution theory expert for generalized functions, test functions, "
        "Dirac delta, Heaviside distributions, regular distributions, weak derivatives, "
        "distributional derivatives, singular support, convolution with delta, and "
        "Fourier-transform rules for distributions."
    )

    EPSILON = 1e-12

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define distribution theory",
            "define test function",
            "define dirac delta",
            "define weak derivative",
            "dirac action test x^2 + 1 at 3",
            "shifted delta action shift 2 test x^3",
            "scaled delta action coefficient 4 shift 2 test x^2",
            "delta derivative action order 1 shift 2 test x^3",
            "delta derivative action order 2 shift 1 test x^3",
            "heaviside derivative",
            "regular distribution action function x test x^2 lower 0 upper 1",
            "weak derivative function x^3",
            "distribution derivative regular function x^3",
            "convolution delta shifts a 2 b 3",
            "convolution function with delta function x^2 shift 3",
            "singular support delta shift 5",
            "singular support smooth function x^2",
            "fourier delta shift 3",
            "fourier derivative order 2 transform F",
            "principal value definition",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "distribution theory", "test function", "generalized function",
            "dirac", "delta action", "shifted delta", "scaled delta",
            "delta derivative", "heaviside derivative", "regular distribution",
            "weak derivative", "distribution derivative", "convolution delta",
            "convolution function", "singular support", "fourier delta",
            "fourier derivative", "principal value",
        )
        return 0.95 if any(term in q for term in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        # Most-specific phrases first; "define" / "explain" intentionally
        # later so that "principal value definition" goes to its own branch
        # if it ever needs custom handling.
        if "dirac action" in q:
            return self._mk("dirac_action", raw, {
                "test": self._between(raw, "test", "at"),
                "point": self._num(q, ("at", "point")),
            })
        if "shifted delta action" in q:
            return self._mk("shifted_delta_action", raw, {
                "shift": self._num(q, ("shift", "a")),
                "test": self._after(raw, "test"),
            })
        if "scaled delta action" in q:
            return self._mk("scaled_delta_action", raw, {
                "coefficient": self._num(q, ("coefficient", "c")),
                "shift": self._num(q, ("shift", "a")),
                "test": self._after(raw, "test"),
            })
        if "delta derivative action" in q:
            return self._mk("delta_derivative_action", raw, {
                "order": int(self._num(q, ("order", "n"))),
                "shift": self._num(q, ("shift", "a")),
                "test": self._after(raw, "test"),
            })
        if "heaviside derivative" in q:
            return self._mk("heaviside_derivative", raw, {})
        if "regular distribution action" in q:
            return self._mk("regular_distribution_action", raw, {
                "function": self._between(raw, "function", "test"),
                "test": self._between(raw, "test", "lower"),
                "lower": self._num(q, ("lower",)),
                "upper": self._num(q, ("upper",)),
            })
        if "weak derivative function" in q or "weak derivative" in q and " function " in (" " + q + " "):
            return self._mk("weak_derivative_smooth_function", raw, {
                "function": self._after(raw, "function"),
            })
        if "distribution derivative regular" in q:
            return self._mk("distribution_derivative_regular", raw, {
                "function": self._after(raw, "function"),
            })
        if "convolution delta shifts" in q:
            return self._mk("convolution_delta_shifts", raw, {
                "a": self._num(q, ("a",)),
                "b": self._num(q, ("b",)),
            })
        if "convolution function with delta" in q:
            return self._mk("convolution_function_delta", raw, {
                "function": self._between(raw, "function", "shift", use_last_start=True),
                "shift": self._num(q, ("shift", "a")),
            })
        if "singular support delta" in q:
            return self._mk("singular_support_delta", raw, {
                "shift": self._num(q, ("shift", "a")),
            })
        if "singular support smooth" in q:
            return self._mk("singular_support_smooth", raw, {
                "function": self._after(raw, "function"),
            })
        if "fourier delta" in q:
            return self._mk("fourier_delta_shift", raw, {
                "shift": self._num(q, ("shift", "a")),
            })
        if "fourier derivative" in q:
            return self._mk("fourier_derivative_rule", raw, {
                "order": int(self._num(q, ("order", "n"))),
                "transform": self._word_after(raw, "transform", default="F"),
            })
        if "principal value" in q:
            return self._mk("principal_value_definition", raw, {})
        if any(t in q for t in ("define", "what is", "explain")) or "distribution theory" in q:
            return self._mk("definition", raw, {"topic": self._topic(q)})

        raise ValueError("Could not parse distribution theory query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)
        handlers = {
            "definition": self._solve_definition,
            "dirac_action": self._solve_dirac_action,
            "shifted_delta_action": self._solve_shifted_delta_action,
            "scaled_delta_action": self._solve_scaled_delta_action,
            "delta_derivative_action": self._solve_delta_derivative_action,
            "heaviside_derivative": self._solve_heaviside_derivative,
            "regular_distribution_action": self._solve_regular_distribution_action,
            "weak_derivative_smooth_function": self._solve_weak_derivative_smooth,
            "distribution_derivative_regular": self._solve_distribution_derivative_regular,
            "convolution_delta_shifts": self._solve_convolution_delta_shifts,
            "convolution_function_delta": self._solve_convolution_function_delta,
            "singular_support_delta": self._solve_singular_support_delta,
            "singular_support_smooth": self._solve_singular_support_smooth,
            "fourier_delta_shift": self._solve_fourier_delta_shift,
            "fourier_derivative_rule": self._solve_fourier_derivative_rule,
            "principal_value_definition": self._solve_principal_value_definition,
        }
        if p.kind not in handlers:
            raise ValueError(f"Unknown distribution theory kind: {p.kind}")
        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)
        if not isinstance(answer, DistributionTheoryAnswer):
            return False, 0.0
        try:
            expected = self._expected_value(p)
            if expected is None:
                return True, answer.confidence
            actual = answer.result[expected["key"]]
            value = expected["value"]
            if isinstance(value, float):
                ok = self._close(actual, value)
            elif isinstance(value, list):
                ok = list(actual) == list(value)
            else:
                ok = actual == value
            return ok, answer.confidence if ok else 0.0
        except Exception:
            return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, DistributionTheoryAnswer):
            return f"Distribution theory result: {answer}"
        lines = [
            "Distribution Theory Expert Decision",
            "-----------------------------------",
            f"Topic: {answer.topic}",
            f"Conclusion: {answer.conclusion}",
            "",
            "Reasoning steps:",
        ]
        for index, step in enumerate(steps, 1):
            lines.append(f"  {index}. {step}")
        lines.extend([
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
        ])
        if answer.next_steps:
            lines.append("")
            lines.append("Next recommended steps:")
            lines.extend(f"  - {item}" for item in answer.next_steps)
        return "\n".join(lines)

    def relevant_knowledge(self, problem: dict[str, Any]) -> list[str]:
        p = self._coerce(problem)
        return notes_for(p.kind)

    # ----- solvers -----------------------------------------------------

    def _solve_definition(self, p):
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("distribution_theory", ""))
        return self._answer(topic, f"Defined {topic.replace('_',' ')}.", {"definition": definition}, 0.96), [Step("Retrieve definition", topic)]

    def _solve_dirac_action(self, p):
        value = self._eval_expr_at(p.data["test"], p.data["point"])
        return self._answer("dirac_action", "Applied delta_a(phi)=phi(a).", {"value": value}, 0.99), [Step("Evaluate test at delta support", str(value))]

    def _solve_shifted_delta_action(self, p):
        value = self._eval_expr_at(p.data["test"], p.data["shift"])
        return self._answer("shifted_delta_action", "Applied delta_a(phi)=phi(a).", {"value": value}, 0.99), [Step("Evaluate test at shift", str(value))]

    def _solve_scaled_delta_action(self, p):
        value = p.data["coefficient"] * self._eval_expr_at(p.data["test"], p.data["shift"])
        return self._answer("scaled_delta_action", "Applied c*delta_a(phi)=c*phi(a).", {"value": value}, 0.99), [Step("Eval test at shift and multiply", str(value))]

    def _solve_delta_derivative_action(self, p):
        x = sp.Symbol("x")
        expr = self._to_expr(p.data["test"])
        derivative = sp.diff(expr, x, p.data["order"])
        raw_value = derivative.subs(x, p.data["shift"])
        value = ((-1) ** p.data["order"]) * float(sp.N(raw_value))
        return self._answer(
            "delta_derivative_action",
            "Applied delta_a^(n)(phi)=(-1)^n phi^(n)(a).",
            {"value": value, "test_derivative": str(derivative)},
            0.99,
        ), [Step("Differentiate test, apply (-1)^n at shift", str(value))]

    def _solve_heaviside_derivative(self, p):
        return self._answer("heaviside_derivative", "D(H)=delta.", {"derivative": "DiracDelta(x)"}, 0.99), [Step("Distributional derivative of H is delta", "DiracDelta(x)")]

    def _solve_regular_distribution_action(self, p):
        x = sp.Symbol("x")
        function = self._to_expr(p.data["function"])
        test = self._to_expr(p.data["test"])
        integral = sp.integrate(function * test, (x, p.data["lower"], p.data["upper"]))
        value = float(sp.N(integral))
        return self._answer(
            "regular_distribution_action",
            "Computed T_f(phi)=integral f*phi.",
            {"value": value, "integral": str(integral)},
            0.98,
        ), [Step("Integrate function*test over interval", str(value))]

    def _solve_weak_derivative_smooth(self, p):
        x = sp.Symbol("x")
        function = self._to_expr(p.data["function"])
        derivative = sp.diff(function, x)
        return self._answer(
            "weak_derivative_smooth_function",
            "Weak derivative of smooth function equals classical derivative.",
            {"weak_derivative": str(derivative)},
            0.99,
        ), [Step("Differentiate smooth representative", str(derivative))]

    def _solve_distribution_derivative_regular(self, p):
        x = sp.Symbol("x")
        function = self._to_expr(p.data["function"])
        derivative = sp.diff(function, x)
        return self._answer(
            "distribution_derivative_regular",
            "Derivative of regular distribution generated by smooth function.",
            {"distribution_derivative": f"T_({derivative})"},
            0.98,
        ), [Step("Smooth case reduces to classical derivative", str(derivative))]

    def _solve_convolution_delta_shifts(self, p):
        shift = p.data["a"] + p.data["b"]
        return self._answer(
            "convolution_delta_shifts",
            "delta_a * delta_b = delta_(a+b).",
            {"shift": shift, "distribution": f"DiracDelta(x - ({shift}))"},
            0.99,
        ), [Step("Add delta shifts under convolution", str(shift))]

    def _solve_convolution_function_delta(self, p):
        x = sp.Symbol("x")
        a = p.data["shift"]
        function = self._to_expr(p.data["function"])
        shifted = function.subs(x, x - a)
        return self._answer(
            "convolution_function_delta",
            "f * delta_a = f(x-a).",
            {"shifted_function": str(shifted)},
            0.98,
        ), [Step("Convolution with shifted delta translates function", str(shifted))]

    def _solve_singular_support_delta(self, p):
        shift = p.data["shift"]
        return self._answer(
            "singular_support_delta",
            "Singular support of shifted Dirac delta.",
            {"singular_support": [shift]},
            0.99,
        ), [Step("Delta is singular at its support point", str(shift))]

    def _solve_singular_support_smooth(self, p):
        return self._answer(
            "singular_support_smooth",
            "Smooth regular distributions have empty singular support.",
            {"singular_support": []},
            0.97,
        ), [Step("No singular support for smooth representatives", "[]")]

    def _solve_fourier_delta_shift(self, p):
        a = p.data["shift"]
        ft = f"exp(-i*omega*{a})"
        return self._answer(
            "fourier_delta_shift",
            "F[delta_a]=exp(-i*omega*a).",
            {"fourier_transform": ft},
            0.95,
        ), [Step("Fourier of shifted delta", ft)]

    def _solve_fourier_derivative_rule(self, p):
        n = p.data["order"]
        transform = p.data["transform"]
        ft = f"(i*omega)^{n} * {transform}"
        return self._answer(
            "fourier_derivative_rule",
            "F[D^n T]=(i*omega)^n F[T].",
            {"fourier_transform": ft},
            0.95,
        ), [Step("Distributional Fourier derivative rule", ft)]

    def _solve_principal_value_definition(self, p):
        return self._answer(
            "principal_value_definition",
            "Cauchy principal value distribution.",
            {"definition": self.knowledge["principal_value"]},
            0.96,
        ), [Step("Principal value distribution concept", "PV(1/x)")]

    # ----- verification -----------------------------------------------

    def _expected_value(self, p: DistributionTheoryProblem):
        d = p.data
        if p.kind == "dirac_action":
            return {"key": "value", "value": float(self._eval_expr_at(d["test"], d["point"]))}
        if p.kind == "shifted_delta_action":
            return {"key": "value", "value": float(self._eval_expr_at(d["test"], d["shift"]))}
        if p.kind == "scaled_delta_action":
            return {"key": "value", "value": float(d["coefficient"] * self._eval_expr_at(d["test"], d["shift"]))}
        if p.kind == "heaviside_derivative":
            return {"key": "derivative", "value": "DiracDelta(x)"}
        if p.kind == "convolution_delta_shifts":
            return {"key": "shift", "value": d["a"] + d["b"]}
        if p.kind == "singular_support_delta":
            return {"key": "singular_support", "value": [d["shift"]]}
        if p.kind == "singular_support_smooth":
            return {"key": "singular_support", "value": []}
        return None

    # ----- helpers ----------------------------------------------------

    def _answer(self, topic, conclusion, result, confidence):
        return DistributionTheoryAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Default variable is x.",
                "Test functions are smooth and compactly supported.",
                "Dirac delta action uses delta_a(phi)=phi(a).",
                "Distributional derivative uses <T', phi> = -<T, phi'>.",
                "Fourier rules use F[f](omega)=integral f(x)e^{-i*omega*x}dx.",
                "Symbolic operations use SymPy.",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=[
                "Ask for Schwartz distributions, tempered distributions, Sobolev spaces, "
                "weak PDE forms, Green's functions, distributional Fourier transforms, or "
                "rigorous singular-support analysis."
            ],
        )

    def _coerce(self, problem: dict[str, Any]) -> DistributionTheoryProblem:
        if isinstance(problem, DistributionTheoryProblem):
            return problem
        return DistributionTheoryProblem(
            kind=problem["kind"],
            raw_query=problem["raw_query"],
            data=problem.get("data", {}),
        )

    @staticmethod
    def _mk(kind, raw, data):
        return DistributionTheoryProblem(kind=kind, raw_query=raw, data=data).__dict__

    def _to_expr(self, expression: str) -> sp.Expr:
        x = sp.Symbol("x")
        omega = sp.Symbol("omega")
        local_dict: dict[str, Any] = {
            "x": x,
            "omega": omega,
            "pi": sp.pi,
            "e": sp.E,
            "sin": sp.sin,
            "cos": sp.cos,
            "tan": sp.tan,
            "exp": sp.exp,
            "log": sp.log,
            "sqrt": sp.sqrt,
            "DiracDelta": sp.DiracDelta,
            "Heaviside": sp.Heaviside,
        }
        return parse_expr(
            expression.replace("^", "**"),
            local_dict=local_dict,
            transformations=standard_transformations + (implicit_multiplication_application, convert_xor),
            evaluate=True,
        )

    def _eval_expr_at(self, expression: str, point: float) -> float:
        x = sp.Symbol("x")
        expr = self._to_expr(expression)
        return float(sp.N(expr.subs(x, point)))

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(
            query.lower()
            .strip()
            .replace("distribution-theory", "distribution theory")
            .replace("generalized-function", "generalized function")
            .replace("weak-derivative", "weak derivative")
            .replace("singular-support", "singular support")
            .split()
        )

    @staticmethod
    def _after(raw: str, phrase: str) -> str:
        # Use LAST occurrence so e.g. "convolution function with delta function x^2"
        # picks the second 'function'.
        low = raw.lower()
        idx = low.rfind(phrase.lower())
        if idx == -1:
            raise ValueError(f"Could not find expression phrase: {phrase}")
        expr = raw[idx + len(phrase):].strip(" :")
        if not expr:
            raise ValueError("Expression cannot be empty.")
        return expr

    @staticmethod
    def _between(raw: str, start: str, end: str, use_last_start: bool = False) -> str:
        low = raw.lower()
        start_index = low.rfind(start.lower()) if use_last_start else low.find(start.lower())
        if start_index == -1:
            raise ValueError(f"Could not find start phrase: {start}")
        end_index = low.find(end.lower(), start_index + len(start))
        if end_index == -1 or end_index < start_index:
            raise ValueError(f"Could not find end phrase: {end}")
        expr = raw[start_index + len(start):end_index].strip(" :")
        if not expr:
            raise ValueError("Expression cannot be empty.")
        return expr

    @staticmethod
    def _num(query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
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
    def _word_after(query: str, phrase: str, default: str = "") -> str:
        match = re.search(rf"\b{re.escape(phrase)}\b\s+([a-zA-Z_][a-zA-Z0-9_]*)", query, re.IGNORECASE)
        return match.group(1) if match else default

    @staticmethod
    def _topic(query: str) -> str:
        mapping = {
            "distribution theory": "distribution_theory",
            "generalized function": "generalized_function",
            "test function": "test_function",
            "dirac": "dirac_delta",
            "delta": "dirac_delta",
            "heaviside": "heaviside_distribution",
            "regular distribution": "regular_distribution",
            "weak derivative": "weak_derivative",
            "distribution derivative": "distributional_derivative",
            "singular support": "singular_support",
            "fourier": "fourier_transform_distributions",
            "principal value": "principal_value",
            "tempered": "tempered_distribution",
            "schwartz": "schwartz_distribution",
        }
        for key, value in mapping.items():
            if key in query:
                return value
        return "distribution_theory"

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-9) -> bool:
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)
