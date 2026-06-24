"""Differential Algebra Expert Agent.

Complete differential-algebra reasoning subsystem.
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
class DifferentialAlgebraProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class DifferentialAlgebraAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class DifferentialAlgebraExpert(ExpertModule):
    name = "differential_algebra"
    description = (
        "Differential algebra expert for differential rings, differential fields, "
        "derivations, constants, differential polynomials, differential ideals, "
        "orders/degrees of differential expressions, and symbolic derivation rules."
    )

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define differential algebra",
            "define differential ring",
            "define differential field",
            "define derivation",
            "define differential ideal",
            "derivative expression x^3 + sin(x)",
            "product rule f x^2 g sin(x)",
            "quotient rule f x^2 g x+1",
            "chain rule outer u^2 inner sin(x)",
            "leibniz check f x^2 g x^3",
            "linearity check f x^2 g sin(x) a 3 b 4",
            "constant check expression 5",
            "constant check expression x^2",
            "differential order expression y2 + y1^2 + y0",
            "differential degree expression y2^3 + y1^2",
            "differential monomials expression y2^3 + y1^2*y0",
            "is differential polynomial expression y2^3 + y1^2",
            "is differential polynomial expression sin(y1)",
            "separant expression y2^3 + y1^2 leader y2",
            "initial expression 5*y2^3 + y1 leader y2",
            "rank expression y2^3 + y1^2",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)

        terms = (
            "differential algebra",
            "differential ring",
            "differential field",
            "derivation",
            "differential ideal",
            "differential polynomial",
            "differential monomial",
            "differential order",
            "differential degree",
            "leibniz",
            "separant",
            "leader",
            "initial",
            "rank",
            "constant check",
            "linearity check",
            "product rule",
            "quotient rule",
            "chain rule",
        )

        if any(term in q for term in terms):
            return 0.95
        return 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return DifferentialAlgebraProblem(
                kind="definition",
                raw_query=raw,
                data={"topic": self._detect_topic(q)},
            ).__dict__

        if self._mentions(q, "derivative expression"):
            return DifferentialAlgebraProblem(
                kind="symbolic_derivative",
                raw_query=raw,
                data={"expr": self._extract_expression_after(raw, "expression")},
            ).__dict__

        if self._mentions(q, "product rule"):
            return DifferentialAlgebraProblem(
                kind="product_rule",
                raw_query=raw,
                data={
                    "f": self._extract_expression_between(raw, "f", "g"),
                    "g": self._extract_expression_after(raw, "g"),
                },
            ).__dict__

        if self._mentions(q, "quotient rule"):
            return DifferentialAlgebraProblem(
                kind="quotient_rule",
                raw_query=raw,
                data={
                    "f": self._extract_expression_between(raw, "f", "g"),
                    "g": self._extract_expression_after(raw, "g"),
                },
            ).__dict__

        if self._mentions(q, "chain rule"):
            return DifferentialAlgebraProblem(
                kind="chain_rule",
                raw_query=raw,
                data={
                    "outer": self._extract_expression_between(raw, "outer", "inner"),
                    "inner": self._extract_expression_after(raw, "inner"),
                },
            ).__dict__

        if self._mentions(q, "leibniz check"):
            return DifferentialAlgebraProblem(
                kind="leibniz_check",
                raw_query=raw,
                data={
                    "f": self._extract_expression_between(raw, "f", "g"),
                    "g": self._extract_expression_after(raw, "g"),
                },
            ).__dict__

        if self._mentions(q, "linearity check"):
            return DifferentialAlgebraProblem(
                kind="linearity_check",
                raw_query=raw,
                data={
                    "f": self._extract_expression_between(raw, "f", "g"),
                    "g": self._extract_expression_between(raw, "g", "a"),
                    "a": self._extract_number_after(q, ("a",)),
                    "b": self._extract_number_after(q, ("b",)),
                },
            ).__dict__

        if self._mentions(q, "constant check"):
            return DifferentialAlgebraProblem(
                kind="constant_check",
                raw_query=raw,
                data={"expr": self._extract_expression_after(raw, "expression")},
            ).__dict__

        if self._mentions(q, "differential order"):
            return DifferentialAlgebraProblem(
                kind="differential_order",
                raw_query=raw,
                data={"expr": self._extract_expression_after(raw, "expression")},
            ).__dict__

        if self._mentions(q, "differential degree"):
            return DifferentialAlgebraProblem(
                kind="differential_degree",
                raw_query=raw,
                data={"expr": self._extract_expression_after(raw, "expression")},
            ).__dict__

        if self._mentions(q, "differential monomials"):
            return DifferentialAlgebraProblem(
                kind="differential_monomials",
                raw_query=raw,
                data={"expr": self._extract_expression_after(raw, "expression")},
            ).__dict__

        if self._mentions(q, "is differential polynomial"):
            return DifferentialAlgebraProblem(
                kind="is_differential_polynomial",
                raw_query=raw,
                data={"expr": self._extract_expression_after(raw, "expression")},
            ).__dict__

        if self._mentions(q, "separant"):
            return DifferentialAlgebraProblem(
                kind="separant",
                raw_query=raw,
                data={
                    "expr": self._extract_expression_between(raw, "expression", "leader"),
                    "leader": self._extract_symbol_after(q, "leader", default="y1"),
                },
            ).__dict__

        if self._mentions(q, "initial"):
            return DifferentialAlgebraProblem(
                kind="initial",
                raw_query=raw,
                data={
                    "expr": self._extract_expression_between(raw, "expression", "leader"),
                    "leader": self._extract_symbol_after(q, "leader", default="y1"),
                },
            ).__dict__

        if self._mentions(q, "rank expression"):
            return DifferentialAlgebraProblem(
                kind="rank",
                raw_query=raw,
                data={"expr": self._extract_expression_after(raw, "expression")},
            ).__dict__

        raise ValueError("Could not parse differential algebra query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)

        handlers = {
            "definition": self._solve_definition,
            "symbolic_derivative": self._solve_symbolic_derivative,
            "product_rule": self._solve_product_rule,
            "quotient_rule": self._solve_quotient_rule,
            "chain_rule": self._solve_chain_rule,
            "leibniz_check": self._solve_leibniz_check,
            "linearity_check": self._solve_linearity_check,
            "constant_check": self._solve_constant_check,
            "differential_order": self._solve_differential_order,
            "differential_degree": self._solve_differential_degree,
            "differential_monomials": self._solve_differential_monomials,
            "is_differential_polynomial": self._solve_is_differential_polynomial,
            "separant": self._solve_separant,
            "initial": self._solve_initial,
            "rank": self._solve_rank,
        }

        if p.kind not in handlers:
            raise ValueError(f"Unknown differential algebra kind: {p.kind}")

        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)

        if not isinstance(answer, DifferentialAlgebraAnswer):
            return False, 0.0

        try:
            expected = self._expected_value(p)
            key = expected["key"]
            value = expected["value"]
            actual = answer.result[key]
            ok = actual == value
            return ok, answer.confidence if ok else 0.0
        except Exception:
            return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, DifferentialAlgebraAnswer):
            return f"Differential algebra result: {answer}"

        lines = [
            "Differential Algebra Expert Decision",
            "------------------------------------",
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

    def _solve_definition(self, p: DifferentialAlgebraProblem) -> tuple[DifferentialAlgebraAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("differential_algebra"))
        answer = self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96)
        return answer, [Step("Retrieve definition", topic)]

    def _solve_symbolic_derivative(self, p: DifferentialAlgebraProblem) -> tuple[DifferentialAlgebraAnswer, list[Step]]:
        x = sp.Symbol("x")
        expr = self._to_expr(p.data["expr"])
        derivative = sp.diff(expr, x)
        answer = self._answer(
            "symbolic_derivative",
            "Computed derivation D(expr) with respect to x.",
            {"derivative": str(sp.simplify(derivative))},
            0.99,
        )
        return answer, [Step("Apply symbolic derivation D=d/dx", str(derivative))]

    def _solve_product_rule(self, p: DifferentialAlgebraProblem) -> tuple[DifferentialAlgebraAnswer, list[Step]]:
        x = sp.Symbol("x")
        f = self._to_expr(p.data["f"])
        g = self._to_expr(p.data["g"])
        value = sp.expand(sp.diff(f * g, x))
        rule_value = sp.expand(sp.diff(f, x) * g + f * sp.diff(g, x))
        answer = self._answer(
            "product_rule",
            "Applied differential-algebra product rule D(fg)=D(f)g+fD(g).",
            {"derivative": str(rule_value), "verified": sp.simplify(value - rule_value) == 0},
            0.99,
        )
        return answer, [Step("Use Leibniz/product rule", str(rule_value))]

    def _solve_quotient_rule(self, p: DifferentialAlgebraProblem) -> tuple[DifferentialAlgebraAnswer, list[Step]]:
        x = sp.Symbol("x")
        f = self._to_expr(p.data["f"])
        g = self._to_expr(p.data["g"])
        value = sp.simplify((sp.diff(f, x) * g - f * sp.diff(g, x)) / (g**2))
        answer = self._answer(
            "quotient_rule",
            "Applied quotient rule D(f/g)=(D(f)g-fD(g))/g^2.",
            {"derivative": str(value)},
            0.99,
        )
        return answer, [Step("Use quotient rule", str(value))]

    def _solve_chain_rule(self, p: DifferentialAlgebraProblem) -> tuple[DifferentialAlgebraAnswer, list[Step]]:
        x = sp.Symbol("x")
        u = sp.Symbol("u")
        outer = self._to_expr(p.data["outer"], extra_symbols={"u": u})
        inner = self._to_expr(p.data["inner"])
        composed = outer.subs(u, inner)
        derivative = sp.diff(composed, x)
        answer = self._answer(
            "chain_rule",
            "Applied chain rule D(F(g(x)))=F'(g(x))g'(x).",
            {"composed": str(composed), "derivative": str(sp.simplify(derivative))},
            0.99,
        )
        return answer, [Step("Compose outer with inner and differentiate", str(derivative))]

    def _solve_leibniz_check(self, p: DifferentialAlgebraProblem) -> tuple[DifferentialAlgebraAnswer, list[Step]]:
        x = sp.Symbol("x")
        f = self._to_expr(p.data["f"])
        g = self._to_expr(p.data["g"])
        left = sp.diff(f * g, x)
        right = sp.diff(f, x) * g + f * sp.diff(g, x)
        holds = sp.simplify(left - right) == 0
        answer = self._answer(
            "leibniz_check",
            "Checked whether D(fg)=D(f)g+fD(g).",
            {"holds": bool(holds), "left": str(sp.expand(left)), "right": str(sp.expand(right))},
            0.99,
        )
        return answer, [Step("Compare direct derivative with Leibniz rule", str(holds))]

    def _solve_linearity_check(self, p: DifferentialAlgebraProblem) -> tuple[DifferentialAlgebraAnswer, list[Step]]:
        x = sp.Symbol("x")
        f = self._to_expr(p.data["f"])
        g = self._to_expr(p.data["g"])
        a = p.data["a"]
        b = p.data["b"]
        left = sp.diff(a * f + b * g, x)
        right = a * sp.diff(f, x) + b * sp.diff(g, x)
        holds = sp.simplify(left - right) == 0
        answer = self._answer(
            "linearity_check",
            "Checked derivation linearity D(af+bg)=aD(f)+bD(g).",
            {"holds": bool(holds), "left": str(sp.expand(left)), "right": str(sp.expand(right))},
            0.99,
        )
        return answer, [Step("Compare direct derivative with linearity rule", str(holds))]

    def _solve_constant_check(self, p: DifferentialAlgebraProblem) -> tuple[DifferentialAlgebraAnswer, list[Step]]:
        x = sp.Symbol("x")
        expr = self._to_expr(p.data["expr"])
        derivative = sp.diff(expr, x)
        is_constant = sp.simplify(derivative) == 0
        answer = self._answer(
            "constant_check",
            "Checked whether expression lies in the constants of the derivation.",
            {"is_constant": bool(is_constant), "derivative": str(derivative)},
            0.99,
        )
        return answer, [Step("Expression is constant iff D(expr)=0", str(is_constant))]

    def _solve_differential_order(self, p: DifferentialAlgebraProblem) -> tuple[DifferentialAlgebraAnswer, list[Step]]:
        expr = self._to_expr(p.data["expr"], differential_symbols=True)
        order = self._differential_order(expr)
        answer = self._answer(
            "differential_order",
            "Computed highest derivative index appearing in differential polynomial notation y0,y1,y2,...",
            {"order": order},
            0.98,
        )
        return answer, [Step("Find largest yk symbol appearing", str(order))]

    def _solve_differential_degree(self, p: DifferentialAlgebraProblem) -> tuple[DifferentialAlgebraAnswer, list[Step]]:
        expr = self._to_expr(p.data["expr"], differential_symbols=True)
        leader = self._leader(expr)
        degree = 0 if leader is None else sp.Poly(expr, leader).degree()
        answer = self._answer(
            "differential_degree",
            "Computed degree in the leader/highest derivative symbol.",
            {"leader": str(leader) if leader else None, "degree": degree},
            0.97,
        )
        return answer, [Step("Find leader and polynomial degree in leader", f"{leader}: {degree}")]

    def _solve_differential_monomials(self, p: DifferentialAlgebraProblem) -> tuple[DifferentialAlgebraAnswer, list[Step]]:
        expr = self._to_expr(p.data["expr"], differential_symbols=True)
        terms = sp.Add.make_args(sp.expand(expr))
        monomials = [str(term) for term in terms]
        answer = self._answer(
            "differential_monomials",
            "Extracted expanded differential monomials.",
            {"monomials": monomials},
            0.96,
        )
        return answer, [Step("Expand and split additive terms", str(monomials))]

    def _solve_is_differential_polynomial(self, p: DifferentialAlgebraProblem) -> tuple[DifferentialAlgebraAnswer, list[Step]]:
        try:
            expr = self._to_expr(p.data["expr"], differential_symbols=True)
            y_symbols = sorted([s for s in expr.free_symbols if re.fullmatch(r"y\d+", str(s))], key=lambda s: str(s))
            is_poly = bool(sp.Poly(expr, *y_symbols)) if y_symbols else bool(expr.is_polynomial())
        except Exception:
            is_poly = False

        answer = self._answer(
            "is_differential_polynomial",
            "Checked whether expression is polynomial in differential indeterminates y0,y1,y2,...",
            {"is_differential_polynomial": bool(is_poly)},
            0.94,
        )
        return answer, [Step("Try polynomial interpretation in y0,y1,y2,...", str(is_poly))]

    def _solve_separant(self, p: DifferentialAlgebraProblem) -> tuple[DifferentialAlgebraAnswer, list[Step]]:
        leader = sp.Symbol(p.data["leader"])
        expr = self._to_expr(p.data["expr"], differential_symbols=True)
        separant = sp.diff(expr, leader)
        answer = self._answer(
            "separant",
            "Computed separant as partial derivative of differential polynomial with respect to leader.",
            {"separant": str(separant)},
            0.98,
        )
        return answer, [Step("Differentiate polynomial with respect to leader", str(separant))]

    def _solve_initial(self, p: DifferentialAlgebraProblem) -> tuple[DifferentialAlgebraAnswer, list[Step]]:
        leader = sp.Symbol(p.data["leader"])
        expr = self._to_expr(p.data["expr"], differential_symbols=True)
        poly = sp.Poly(expr, leader)
        degree = poly.degree()
        initial = poly.coeff_monomial(leader**degree)
        answer = self._answer(
            "initial",
            "Computed initial as leading coefficient with respect to leader.",
            {"leader": str(leader), "degree": degree, "initial": str(initial)},
            0.98,
        )
        return answer, [Step("Take leading coefficient in leader", str(initial))]

    def _solve_rank(self, p: DifferentialAlgebraProblem) -> tuple[DifferentialAlgebraAnswer, list[Step]]:
        expr = self._to_expr(p.data["expr"], differential_symbols=True)
        leader = self._leader(expr)
        if leader is None:
            rank = {"leader": None, "degree": 0}
        else:
            degree = sp.Poly(expr, leader).degree()
            rank = {"leader": str(leader), "degree": degree}
        answer = self._answer(
            "rank",
            "Computed simple differential rank as leader plus degree in leader.",
            {"rank": rank},
            0.95,
        )
        return answer, [Step("Use ranking y0<y1<y2<... and degree in leader", str(rank))]

    def _expected_value(self, p: DifferentialAlgebraProblem) -> dict[str, Any]:
        x = sp.Symbol("x")
        d = p.data

        if p.kind == "symbolic_derivative":
            return {"key": "derivative", "value": str(sp.simplify(sp.diff(self._to_expr(d["expr"]), x)))}

        if p.kind == "constant_check":
            expr = self._to_expr(d["expr"])
            return {"key": "is_constant", "value": bool(sp.simplify(sp.diff(expr, x)) == 0)}

        if p.kind == "differential_order":
            return {
                "key": "order",
                "value": self._differential_order(self._to_expr(d["expr"], differential_symbols=True)),
            }

        if p.kind == "separant":
            expr = self._to_expr(d["expr"], differential_symbols=True)
            return {"key": "separant", "value": str(sp.diff(expr, sp.Symbol(d["leader"])))}

        raise ValueError(f"No verification expected value for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> DifferentialAlgebraAnswer:
        return DifferentialAlgebraAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Default derivation is D=d/dx unless differential indeterminates y0,y1,y2,... are used.",
                "Differential-polynomial notation uses y0=y, y1=Dy, y2=D^2y, etc.",
                "Ranking convention is y0<y1<y2<... by derivative order.",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=[
                "Ask for differential ideals, autoreduced sets, Rosenfeld-Groebner style elimination, "
                "or differential field extension examples."
            ],
        )

    def _coerce(self, problem: dict[str, Any]) -> DifferentialAlgebraProblem:
        if isinstance(problem, DifferentialAlgebraProblem):
            return problem
        return DifferentialAlgebraProblem(
            kind=problem["kind"],
            raw_query=problem["raw_query"],
            data=problem.get("data", {}),
        )

    def _to_expr(
        self,
        expression: str,
        extra_symbols: dict[str, sp.Symbol] | None = None,
        differential_symbols: bool = False,
    ) -> sp.Expr:
        x, y, z = sp.symbols("x y z")
        local_dict: dict[str, Any] = {
            "x": x,
            "y": y,
            "z": z,
            "sin": sp.sin,
            "cos": sp.cos,
            "tan": sp.tan,
            "exp": sp.exp,
            "log": sp.log,
            "sqrt": sp.sqrt,
        }

        if differential_symbols:
            for i in range(20):
                local_dict[f"y{i}"] = sp.Symbol(f"y{i}")

        if extra_symbols:
            local_dict.update(extra_symbols)

        return parse_expr(
            expression.replace("^", "**"),
            local_dict=local_dict,
            transformations=standard_transformations + (implicit_multiplication_application, convert_xor),
            evaluate=True,
        )

    @staticmethod
    def _leader(expr: sp.Expr) -> sp.Symbol | None:
        y_symbols = [symbol for symbol in expr.free_symbols if re.fullmatch(r"y\d+", str(symbol))]
        if not y_symbols:
            return None
        return max(y_symbols, key=lambda symbol: int(str(symbol)[1:]))

    @classmethod
    def _differential_order(cls, expr: sp.Expr) -> int:
        leader = cls._leader(expr)
        if leader is None:
            return -1
        return int(str(leader)[1:])

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(
            query.lower()
            .strip()
            .replace("differential-algebra", "differential algebra")
            .replace("leibniz-rule", "leibniz rule")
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

    @staticmethod
    def _extract_symbol_after(query: str, phrase: str, default: str = "y1") -> str:
        match = re.search(rf"\b{re.escape(phrase)}\b\s+([a-zA-Z]\w*)", query)
        if match:
            return match.group(1)
        return default

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "differential algebra": "differential_algebra",
            "differential ring": "differential_ring",
            "differential field": "differential_field",
            "derivation": "derivation",
            "differential ideal": "differential_ideal",
            "differential polynomial": "differential_polynomial",
            "constant": "constants_of_derivation",
            "leibniz": "leibniz_rule",
            "separant": "separant",
            "leader": "leader",
            "initial": "initial",
            "rank": "rank",
        }

        for key, value in mapping.items():
            if key in query:
                return value

        return "differential_algebra"
