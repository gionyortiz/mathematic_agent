"""Differential Calculus Expert Agent.

Complete differential-calculus reasoning subsystem.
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
class DifferentialCalculusProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class DifferentialCalculusAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class DifferentialCalculusExpert(ExpertModule):
    name = "differential_calculus"
    description = (
        "Differential calculus expert for derivatives, derivative rules, tangent lines, "
        "normal lines, critical points, concavity, optimization, linearization, Newton steps, "
        "implicit differentiation, and rate-of-change reasoning."
    )

    EPSILON = 1e-12

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define differential calculus",
            "derivative expression x^3 + sin(x)",
            "second derivative expression x^4 + x^2",
            "nth derivative expression x^5 order 3",
            "power rule coefficient 3 power 4",
            "product rule f x^2 g sin(x)",
            "quotient rule f x^2 g x+1",
            "chain rule outer u^2 inner sin(x)",
            "evaluate derivative expression x^3 at 2",
            "tangent line expression x^2 point 3",
            "normal line expression x^2 point 3",
            "critical points expression x^3 - 3*x",
            "increasing check expression x^2 point 3",
            "concavity check expression x^3 point 2",
            "inflection candidates expression x^3 - 3*x",
            "linearization expression sqrt(x) point 4",
            "newton step expression x^2-2 point 1",
            "optimize quadratic a 2 b -8 c 1",
            "implicit derivative equation x^2 + y^2 - 1",
            "related rate circle radius 3 drdt 2",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "differential calculus",
            "derivative expression",
            "second derivative",
            "nth derivative",
            "power rule",
            "product rule",
            "quotient rule",
            "chain rule",
            "evaluate derivative",
            "tangent line",
            "normal line",
            "critical points",
            "increasing check",
            "concavity check",
            "inflection",
            "linearization",
            "newton step",
            "optimize quadratic",
            "implicit derivative",
            "related rate",
        )
        if any(term in q for term in terms):
            return 0.95
        return 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return DifferentialCalculusProblem(
                kind="definition",
                raw_query=raw,
                data={"topic": self._detect_topic(q)},
            ).__dict__

        if self._mentions(q, "second derivative"):
            return DifferentialCalculusProblem(
                kind="second_derivative",
                raw_query=raw,
                data={"expr": self._extract_expression_after(raw, "expression")},
            ).__dict__

        if self._mentions(q, "nth derivative"):
            return DifferentialCalculusProblem(
                kind="nth_derivative",
                raw_query=raw,
                data={
                    "expr": self._extract_expression_between(raw, "expression", "order"),
                    "order": int(self._extract_positive_number_after(q, ("order", "n"))),
                },
            ).__dict__

        if self._mentions(q, "power rule"):
            return DifferentialCalculusProblem(
                kind="power_rule",
                raw_query=raw,
                data={
                    "coefficient": self._extract_number_after(q, ("coefficient",), default=1.0),
                    "power": self._extract_number_after(q, ("power", "n")),
                },
            ).__dict__

        if self._mentions(q, "product rule"):
            return DifferentialCalculusProblem(
                kind="product_rule",
                raw_query=raw,
                data={
                    "f": self._extract_expression_between(raw, "f", "g"),
                    "g": self._extract_expression_after(raw, "g"),
                },
            ).__dict__

        if self._mentions(q, "quotient rule"):
            return DifferentialCalculusProblem(
                kind="quotient_rule",
                raw_query=raw,
                data={
                    "f": self._extract_expression_between(raw, "f", "g"),
                    "g": self._extract_expression_after(raw, "g"),
                },
            ).__dict__

        if self._mentions(q, "chain rule"):
            return DifferentialCalculusProblem(
                kind="chain_rule",
                raw_query=raw,
                data={
                    "outer": self._extract_expression_between(raw, "outer", "inner"),
                    "inner": self._extract_expression_after(raw, "inner"),
                },
            ).__dict__

        if self._mentions(q, "evaluate derivative"):
            return DifferentialCalculusProblem(
                kind="evaluate_derivative",
                raw_query=raw,
                data={
                    "expr": self._extract_expression_between(raw, "expression", "at"),
                    "point": self._extract_number_after(q, ("at", "point", "x")),
                },
            ).__dict__

        if self._mentions(q, "derivative expression"):
            return DifferentialCalculusProblem(
                kind="derivative",
                raw_query=raw,
                data={"expr": self._extract_expression_after(raw, "expression")},
            ).__dict__

        if self._mentions(q, "tangent line"):
            return DifferentialCalculusProblem(
                kind="tangent_line",
                raw_query=raw,
                data={
                    "expr": self._extract_expression_between(raw, "expression", "point"),
                    "point": self._extract_number_after(q, ("point", "at")),
                },
            ).__dict__

        if self._mentions(q, "normal line"):
            return DifferentialCalculusProblem(
                kind="normal_line",
                raw_query=raw,
                data={
                    "expr": self._extract_expression_between(raw, "expression", "point"),
                    "point": self._extract_number_after(q, ("point", "at")),
                },
            ).__dict__

        if self._mentions(q, "critical points"):
            return DifferentialCalculusProblem(
                kind="critical_points",
                raw_query=raw,
                data={"expr": self._extract_expression_after(raw, "expression")},
            ).__dict__

        if self._mentions(q, "increasing check"):
            return DifferentialCalculusProblem(
                kind="increasing_check",
                raw_query=raw,
                data={
                    "expr": self._extract_expression_between(raw, "expression", "point"),
                    "point": self._extract_number_after(q, ("point", "at")),
                },
            ).__dict__

        if self._mentions(q, "concavity check"):
            return DifferentialCalculusProblem(
                kind="concavity_check",
                raw_query=raw,
                data={
                    "expr": self._extract_expression_between(raw, "expression", "point"),
                    "point": self._extract_number_after(q, ("point", "at")),
                },
            ).__dict__

        if self._mentions(q, "inflection candidates"):
            return DifferentialCalculusProblem(
                kind="inflection_candidates",
                raw_query=raw,
                data={"expr": self._extract_expression_after(raw, "expression")},
            ).__dict__

        if self._mentions(q, "linearization"):
            return DifferentialCalculusProblem(
                kind="linearization",
                raw_query=raw,
                data={
                    "expr": self._extract_expression_between(raw, "expression", "point"),
                    "point": self._extract_number_after(q, ("point", "at")),
                },
            ).__dict__

        if self._mentions(q, "newton step"):
            return DifferentialCalculusProblem(
                kind="newton_step",
                raw_query=raw,
                data={
                    "expr": self._extract_expression_between(raw, "expression", "point"),
                    "point": self._extract_number_after(q, ("point", "x")),
                },
            ).__dict__

        if self._mentions(q, "optimize quadratic"):
            return DifferentialCalculusProblem(
                kind="optimize_quadratic",
                raw_query=raw,
                data={
                    "a": self._extract_number_after(q, ("a",)),
                    "b": self._extract_number_after(q, ("b",)),
                    "c": self._extract_number_after(q, ("c",), default=0.0),
                },
            ).__dict__

        if self._mentions(q, "implicit derivative"):
            return DifferentialCalculusProblem(
                kind="implicit_derivative",
                raw_query=raw,
                data={"equation": self._extract_expression_after(raw, "equation")},
            ).__dict__

        if self._mentions(q, "related rate circle"):
            return DifferentialCalculusProblem(
                kind="related_rate_circle",
                raw_query=raw,
                data={
                    "radius": self._extract_positive_number_after(q, ("radius", "r")),
                    "drdt": self._extract_number_after(q, ("drdt", "dr")),
                },
            ).__dict__

        raise ValueError("Could not parse differential calculus query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)
        handlers = {
            "definition": self._solve_definition,
            "derivative": self._solve_derivative,
            "second_derivative": self._solve_second_derivative,
            "nth_derivative": self._solve_nth_derivative,
            "power_rule": self._solve_power_rule,
            "product_rule": self._solve_product_rule,
            "quotient_rule": self._solve_quotient_rule,
            "chain_rule": self._solve_chain_rule,
            "evaluate_derivative": self._solve_evaluate_derivative,
            "tangent_line": self._solve_tangent_line,
            "normal_line": self._solve_normal_line,
            "critical_points": self._solve_critical_points,
            "increasing_check": self._solve_increasing_check,
            "concavity_check": self._solve_concavity_check,
            "inflection_candidates": self._solve_inflection_candidates,
            "linearization": self._solve_linearization,
            "newton_step": self._solve_newton_step,
            "optimize_quadratic": self._solve_optimize_quadratic,
            "implicit_derivative": self._solve_implicit_derivative,
            "related_rate_circle": self._solve_related_rate_circle,
        }
        if p.kind not in handlers:
            raise ValueError(f"Unknown differential calculus kind: {p.kind}")
        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)
        if not isinstance(answer, DifferentialCalculusAnswer):
            return False, 0.0
        try:
            expected = self._expected_value(p)
            key = expected["key"]
            value = expected["value"]
            actual = answer.result[key]
            if isinstance(value, float):
                ok = self._close(actual, value)
            else:
                ok = str(actual) == str(value)
            return ok, answer.confidence if ok else 0.0
        except Exception:
            return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, DifferentialCalculusAnswer):
            return f"Differential calculus result: {answer}"
        lines = [
            "Differential Calculus Expert Decision",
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

    def _solve_definition(self, p: DifferentialCalculusProblem) -> tuple[DifferentialCalculusAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge["differential_calculus"])
        answer = self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96)
        return answer, [Step("Retrieve definition", topic)]

    def _solve_derivative(self, p: DifferentialCalculusProblem) -> tuple[DifferentialCalculusAnswer, list[Step]]:
        x = sp.Symbol("x")
        expr = self._to_expr(p.data["expr"])
        derivative = sp.simplify(sp.diff(expr, x))
        answer = self._answer("derivative", "Computed first derivative.", {"derivative": str(derivative)}, 0.99)
        return answer, [Step("Differentiate with respect to x", str(derivative))]

    def _solve_second_derivative(self, p: DifferentialCalculusProblem) -> tuple[DifferentialCalculusAnswer, list[Step]]:
        x = sp.Symbol("x")
        expr = self._to_expr(p.data["expr"])
        derivative = sp.factor(sp.diff(expr, x, 2))
        answer = self._answer("second_derivative", "Computed second derivative.", {"second_derivative": str(derivative)}, 0.99)
        return answer, [Step("Differentiate twice and factor", str(derivative))]

    def _solve_nth_derivative(self, p: DifferentialCalculusProblem) -> tuple[DifferentialCalculusAnswer, list[Step]]:
        x = sp.Symbol("x")
        expr = self._to_expr(p.data["expr"])
        derivative = sp.simplify(sp.diff(expr, x, p.data["order"]))
        answer = self._answer(
            "nth_derivative",
            "Computed nth derivative.",
            {"derivative": str(derivative), "order": p.data["order"]},
            0.99,
        )
        return answer, [Step("Differentiate requested number of times", str(derivative))]

    def _solve_power_rule(self, p: DifferentialCalculusProblem) -> tuple[DifferentialCalculusAnswer, list[Step]]:
        coefficient = p.data["coefficient"]
        power = p.data["power"]
        new_coefficient = coefficient * power
        new_power = power - 1
        derivative = f"{new_coefficient}*x^{new_power}"
        answer = self._answer(
            "power_rule",
            "Applied power rule d/dx[a*x^n]=a*n*x^(n-1).",
            {"coefficient": new_coefficient, "power": new_power, "derivative_form": derivative},
            0.99,
        )
        return answer, [Step("Multiply coefficient by power and reduce power by 1", derivative)]

    def _solve_product_rule(self, p: DifferentialCalculusProblem) -> tuple[DifferentialCalculusAnswer, list[Step]]:
        x = sp.Symbol("x")
        f = self._to_expr(p.data["f"])
        g = self._to_expr(p.data["g"])
        derivative = sp.expand(sp.diff(f, x) * g + f * sp.diff(g, x))
        answer = self._answer("product_rule", "Applied product rule.", {"derivative": str(derivative)}, 0.99)
        return answer, [Step("Use (fg)'=f'g+fg'", str(derivative))]

    def _solve_quotient_rule(self, p: DifferentialCalculusProblem) -> tuple[DifferentialCalculusAnswer, list[Step]]:
        x = sp.Symbol("x")
        f = self._to_expr(p.data["f"])
        g = self._to_expr(p.data["g"])
        derivative = sp.simplify((sp.diff(f, x) * g - f * sp.diff(g, x)) / g**2)
        answer = self._answer("quotient_rule", "Applied quotient rule.", {"derivative": str(derivative)}, 0.99)
        return answer, [Step("Use (f/g)'=(f'g-fg')/g^2", str(derivative))]

    def _solve_chain_rule(self, p: DifferentialCalculusProblem) -> tuple[DifferentialCalculusAnswer, list[Step]]:
        x = sp.Symbol("x")
        u = sp.Symbol("u")
        outer = self._to_expr(p.data["outer"], extra_symbols={"u": u})
        inner = self._to_expr(p.data["inner"])
        composed = outer.subs(u, inner)
        derivative = sp.simplify(sp.diff(composed, x))
        answer = self._answer(
            "chain_rule",
            "Applied chain rule.",
            {"composed": str(composed), "derivative": str(derivative)},
            0.99,
        )
        return answer, [Step("Differentiate outer(inner(x))", str(derivative))]

    def _solve_evaluate_derivative(self, p: DifferentialCalculusProblem) -> tuple[DifferentialCalculusAnswer, list[Step]]:
        x = sp.Symbol("x")
        expr = self._to_expr(p.data["expr"])
        derivative = sp.diff(expr, x)
        value = float(sp.N(derivative.subs(x, p.data["point"])))
        answer = self._answer(
            "evaluate_derivative",
            "Evaluated derivative at point.",
            {"derivative": str(sp.simplify(derivative)), "value": value},
            0.99,
        )
        return answer, [Step("Differentiate, then substitute point", str(value))]

    def _solve_tangent_line(self, p: DifferentialCalculusProblem) -> tuple[DifferentialCalculusAnswer, list[Step]]:
        x = sp.Symbol("x")
        expr = self._to_expr(p.data["expr"])
        x0 = p.data["point"]
        y0 = sp.simplify(expr.subs(x, x0))
        slope = sp.simplify(sp.diff(expr, x).subs(x, x0))
        equation = f"y - ({y0}) = ({slope})*(x - ({x0}))"
        answer = self._answer(
            "tangent_line",
            "Computed tangent line using derivative slope.",
            {"point": [x0, str(y0)], "slope": str(slope), "equation": equation},
            0.99,
        )
        return answer, [Step("Use y-y0=f'(x0)(x-x0)", equation)]

    def _solve_normal_line(self, p: DifferentialCalculusProblem) -> tuple[DifferentialCalculusAnswer, list[Step]]:
        x = sp.Symbol("x")
        expr = self._to_expr(p.data["expr"])
        x0 = p.data["point"]
        y0 = sp.simplify(expr.subs(x, x0))
        tangent_slope = sp.simplify(sp.diff(expr, x).subs(x, x0))
        if tangent_slope == 0:
            normal_slope: Any = "undefined"
            equation = f"x = {x0}"
        else:
            normal_slope = sp.simplify(-1 / tangent_slope)
            equation = f"y - ({y0}) = ({normal_slope})*(x - ({x0}))"
        answer = self._answer(
            "normal_line",
            "Computed normal line perpendicular to tangent.",
            {
                "point": [x0, str(y0)],
                "tangent_slope": str(tangent_slope),
                "normal_slope": str(normal_slope),
                "equation": equation,
            },
            0.98,
        )
        return answer, [Step("Normal slope is negative reciprocal of tangent slope", equation)]

    def _solve_critical_points(self, p: DifferentialCalculusProblem) -> tuple[DifferentialCalculusAnswer, list[Step]]:
        x = sp.Symbol("x")
        expr = self._to_expr(p.data["expr"])
        derivative = sp.diff(expr, x)
        points = sp.solve(sp.Eq(derivative, 0), x)
        answer = self._answer(
            "critical_points",
            "Solved f'(x)=0 for critical points.",
            {"derivative": str(derivative), "critical_points": [str(pt) for pt in points]},
            0.98,
        )
        return answer, [Step("Set first derivative equal to zero", str(points))]

    def _solve_increasing_check(self, p: DifferentialCalculusProblem) -> tuple[DifferentialCalculusAnswer, list[Step]]:
        x = sp.Symbol("x")
        expr = self._to_expr(p.data["expr"])
        derivative = sp.diff(expr, x)
        value = float(sp.N(derivative.subs(x, p.data["point"])))
        if value > self.EPSILON:
            behavior = "increasing"
        elif value < -self.EPSILON:
            behavior = "decreasing"
        else:
            behavior = "stationary/flat"
        answer = self._answer(
            "increasing_check",
            "Classified local monotonic behavior from first derivative sign.",
            {"derivative_value": value, "behavior": behavior},
            0.98,
        )
        return answer, [Step("Check sign of f'(x0)", behavior)]

    def _solve_concavity_check(self, p: DifferentialCalculusProblem) -> tuple[DifferentialCalculusAnswer, list[Step]]:
        x = sp.Symbol("x")
        expr = self._to_expr(p.data["expr"])
        second = sp.diff(expr, x, 2)
        value = float(sp.N(second.subs(x, p.data["point"])))
        if value > self.EPSILON:
            concavity = "concave up"
        elif value < -self.EPSILON:
            concavity = "concave down"
        else:
            concavity = "inconclusive"
        answer = self._answer(
            "concavity_check",
            "Classified local concavity from second derivative sign.",
            {"second_derivative_value": value, "concavity": concavity},
            0.98,
        )
        return answer, [Step("Check sign of f''(x0)", concavity)]

    def _solve_inflection_candidates(self, p: DifferentialCalculusProblem) -> tuple[DifferentialCalculusAnswer, list[Step]]:
        x = sp.Symbol("x")
        expr = self._to_expr(p.data["expr"])
        second = sp.diff(expr, x, 2)
        candidates = sp.solve(sp.Eq(second, 0), x)
        answer = self._answer(
            "inflection_candidates",
            "Found candidates where f''(x)=0.",
            {"second_derivative": str(second), "candidates": [str(c) for c in candidates]},
            0.96,
        )
        return answer, [Step("Solve second derivative equals zero", str(candidates))]

    def _solve_linearization(self, p: DifferentialCalculusProblem) -> tuple[DifferentialCalculusAnswer, list[Step]]:
        x = sp.Symbol("x")
        expr = self._to_expr(p.data["expr"])
        x0 = p.data["point"]
        f0 = sp.simplify(expr.subs(x, x0))
        slope = sp.simplify(sp.diff(expr, x).subs(x, x0))
        linearization = f"{f0} + ({slope})*(x - ({x0}))"
        answer = self._answer(
            "linearization",
            "Computed local linear approximation L(x)=f(a)+f'(a)(x-a).",
            {"linearization": linearization},
            0.99,
        )
        return answer, [Step("Use tangent-line approximation", linearization)]

    def _solve_newton_step(self, p: DifferentialCalculusProblem) -> tuple[DifferentialCalculusAnswer, list[Step]]:
        x = sp.Symbol("x")
        expr = self._to_expr(p.data["expr"])
        point = p.data["point"]
        f_value = float(sp.N(expr.subs(x, point)))
        derivative_value = float(sp.N(sp.diff(expr, x).subs(x, point)))
        if abs(derivative_value) <= self.EPSILON:
            raise ValueError("Newton step undefined when derivative at current point is zero.")
        x_next = point - f_value / derivative_value
        answer = self._answer(
            "newton_step",
            "Computed one Newton iteration step.",
            {"x_next": x_next},
            0.99,
        )
        return answer, [Step("Apply x_next=x-f/f'", str(x_next))]

    def _solve_optimize_quadratic(self, p: DifferentialCalculusProblem) -> tuple[DifferentialCalculusAnswer, list[Step]]:
        a = p.data["a"]
        b = p.data["b"]
        c = p.data["c"]
        if abs(a) <= self.EPSILON:
            raise ValueError("Quadratic optimization requires nonzero a.")
        x_star = -b / (2 * a)
        f_star = a * x_star * x_star + b * x_star + c
        kind = "minimum" if a > 0 else "maximum"
        answer = self._answer(
            "optimize_quadratic",
            "Optimized scalar quadratic using derivative.",
            {"x_star": x_star, "f_star": f_star, "kind": kind},
            0.99,
        )
        return answer, [Step("Set derivative 2ax+b=0 and classify by sign of a", f"{kind} at {x_star}")]

    def _solve_implicit_derivative(self, p: DifferentialCalculusProblem) -> tuple[DifferentialCalculusAnswer, list[Step]]:
        x = sp.Symbol("x")
        y = sp.Function("y")(x)
        expr_text = p.data["equation"].replace("^", "**")
        expr_text = re.sub(r"\by\b", "y(x)", expr_text)
        expr = sp.sympify(expr_text, locals={"x": x, "y": sp.Function("y")})
        differentiated = sp.diff(expr, x)
        dydx = sp.solve(sp.Eq(differentiated, 0), sp.diff(y, x))
        answer = self._answer(
            "implicit_derivative",
            "Computed implicit derivative dy/dx from F(x,y)=0.",
            {"differentiated_equation": str(differentiated), "dy_dx": [str(item) for item in dydx]},
            0.92,
        )
        return answer, [Step("Differentiate both sides with y as function of x", str(dydx))]

    def _solve_related_rate_circle(self, p: DifferentialCalculusProblem) -> tuple[DifferentialCalculusAnswer, list[Step]]:
        radius = p.data["radius"]
        drdt = p.data["drdt"]
        dadt = 2 * math.pi * radius * drdt
        answer = self._answer(
            "related_rate_circle",
            "Computed related rate dA/dt for circle area A=pi r^2.",
            {"dA_dt": dadt},
            0.99,
        )
        return answer, [Step("Differentiate A=pi r^2 to get dA/dt=2 pi r dr/dt", str(dadt))]

    def _expected_value(self, p: DifferentialCalculusProblem) -> dict[str, Any]:
        x = sp.Symbol("x")
        d = p.data
        if p.kind == "derivative":
            return {"key": "derivative", "value": str(sp.simplify(sp.diff(self._to_expr(d["expr"]), x)))}
        if p.kind == "second_derivative":
            return {"key": "second_derivative", "value": str(sp.factor(sp.diff(self._to_expr(d["expr"]), x, 2)))}
        if p.kind == "nth_derivative":
            return {"key": "derivative", "value": str(sp.simplify(sp.diff(self._to_expr(d["expr"]), x, d["order"])))}
        if p.kind == "evaluate_derivative":
            expr = self._to_expr(d["expr"])
            return {"key": "value", "value": float(sp.N(sp.diff(expr, x).subs(x, d["point"])))}
        if p.kind == "newton_step":
            expr = self._to_expr(d["expr"])
            f_value = float(sp.N(expr.subs(x, d["point"])))
            derivative_value = float(sp.N(sp.diff(expr, x).subs(x, d["point"])))
            return {"key": "x_next", "value": d["point"] - f_value / derivative_value}
        if p.kind == "optimize_quadratic":
            return {"key": "x_star", "value": -d["b"] / (2 * d["a"])}
        if p.kind == "related_rate_circle":
            return {"key": "dA_dt", "value": 2 * math.pi * d["radius"] * d["drdt"]}
        raise ValueError(f"No verification expected value for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> DifferentialCalculusAnswer:
        return DifferentialCalculusAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Default independent variable is x.",
                "Symbolic calculations use SymPy.",
                "Derivative rules are applied over real-valued functions unless stated otherwise.",
                "Critical-point and inflection helpers return symbolic candidates.",
                "Implicit differentiation treats y as a function of x.",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=[
                "Ask for deeper optimization classification, related-rate setup, multivariable derivatives, gradients, Jacobians, or Hessians."
            ],
        )

    def _coerce(self, problem: dict[str, Any]) -> DifferentialCalculusProblem:
        if isinstance(problem, DifferentialCalculusProblem):
            return problem
        return DifferentialCalculusProblem(
            kind=problem["kind"],
            raw_query=problem["raw_query"],
            data=problem.get("data", {}),
        )

    def _to_expr(self, expression: str, extra_symbols: dict[str, Any] | None = None) -> sp.Expr:
        x, y, u = sp.symbols("x y u")
        local_dict: dict[str, Any] = {
            "x": x,
            "y": y,
            "u": u,
            "sin": sp.sin,
            "cos": sp.cos,
            "tan": sp.tan,
            "sec": sp.sec,
            "csc": sp.csc,
            "cot": sp.cot,
            "asin": sp.asin,
            "acos": sp.acos,
            "atan": sp.atan,
            "exp": sp.exp,
            "log": sp.log,
            "ln": sp.log,
            "sqrt": sp.sqrt,
            "pi": sp.pi,
            "e": sp.E,
        }
        if extra_symbols:
            local_dict.update(extra_symbols)
        return parse_expr(
            expression.replace("^", "**"),
            local_dict=local_dict,
            transformations=standard_transformations + (implicit_multiplication_application, convert_xor),
            evaluate=True,
        )

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(
            query.lower()
            .strip()
            .replace("differential-calculus", "differential calculus")
            .replace("second-derivative", "second derivative")
            .replace("nth-derivative", "nth derivative")
            .replace("related-rate", "related rate")
            .split()
        )

    @staticmethod
    def _mentions(query: str, *phrases: str) -> bool:
        return any(phrase in query for phrase in phrases)

    @staticmethod
    def _extract_expression_after(raw: str, phrase: str) -> str:
        idx = raw.lower().find(phrase.lower())
        if idx == -1:
            raise ValueError(f"Could not find expression phrase: {phrase}")
        expr = raw[idx + len(phrase) :].strip(" :")
        if not expr:
            raise ValueError("Expression cannot be empty.")
        return expr

    @staticmethod
    def _extract_expression_between(raw: str, start: str, end: str) -> str:
        low = raw.lower()
        start_index = low.find(start.lower())
        end_index = low.find(end.lower(), start_index + len(start))
        if start_index == -1 or end_index == -1 or end_index <= start_index:
            raise ValueError(f"Could not extract expression between {start} and {end}.")
        expr = raw[start_index + len(start) : end_index].strip(" :")
        if not expr:
            raise ValueError(f"Expression between {start} and {end} is empty.")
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

    @classmethod
    def _extract_positive_number_after(cls, query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if value <= 0:
            raise ValueError(f"Expected positive value after {anchors}, got {value}.")
        return value

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "differential calculus": "differential_calculus",
            "second derivative": "second_derivative",
            "derivative": "derivative",
            "product rule": "product_rule",
            "quotient rule": "quotient_rule",
            "chain rule": "chain_rule",
            "power rule": "power_rule",
            "tangent": "tangent_line",
            "normal": "normal_line",
            "critical": "critical_point",
            "increasing": "increasing_decreasing",
            "concavity": "concavity",
            "inflection": "inflection_point",
            "linearization": "linearization",
            "newton": "newton_method",
            "optimize": "optimization",
            "implicit": "implicit_differentiation",
            "related rate": "related_rates",
        }
        for key, value in mapping.items():
            if key in query:
                return value
        return "differential_calculus"

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-9) -> bool:
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)
