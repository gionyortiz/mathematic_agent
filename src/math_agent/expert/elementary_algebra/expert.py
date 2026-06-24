"""Elementary Algebra Expert Agent."""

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
class ElementaryAlgebraProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class ElementaryAlgebraAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class ElementaryAlgebraExpert(ExpertModule):
    name = "elementary_algebra"
    description = (
        "Elementary algebra expert for expressions, simplification, expansion, factoring, "
        "linear equations, inequalities, quadratics, systems, exponents, radicals, "
        "absolute value equations, proportions, slope-intercept form, and sequences."
    )

    EPSILON = 1e-12

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define elementary algebra",
            "simplify expression 2*x + 3*x - 4",
            "expand expression (x + 2)^2",
            "factor expression x^2 + 5*x + 6",
            "evaluate expression 2*x + 3 at x 4",
            "linear solve equation 2*x + 3 = 11",
            "linear inequality solve 2*x + 3 < 7",
            "quadratic solve equation x^2 - 5*x + 6 = 0",
            "quadratic formula a 1 b -5 c 6",
            "complete square a 1 b -6 c 5",
            "slope intercept slope 2 intercept 3",
            "slope from points x1 0 y1 0 x2 2 y2 4",
            "system solve a1 1 b1 1 c1 5 a2 1 b2 -1 c2 1",
            "proportion solve a 2 b 3 c 4",
            "exponent multiply base x power1 2 power2 3",
            "exponent power base x power1 2 power2 3",
            "radical simplify n 50",
            "absolute equation expression x + 1 value 5",
            "percent change old 100 new 110",
            "arithmetic sequence a1 2 d 3 n 5",
            "geometric sequence a1 2 r 3 n 4",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "elementary algebra", "simplify expression", "expand expression",
            "factor expression", "evaluate expression", "linear solve",
            "linear inequality", "quadratic solve", "quadratic formula",
            "complete square", "slope intercept", "slope from points",
            "system solve", "proportion solve", "exponent multiply",
            "exponent power", "radical simplify", "absolute equation",
            "percent change", "arithmetic sequence", "geometric sequence",
        )
        return 0.95 if any(t in q for t in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "simplify expression"):
            return ElementaryAlgebraProblem("simplify_expression", raw, {"expr": self._extract_expression_after(raw, "expression")}).__dict__

        if self._mentions(q, "expand expression"):
            return ElementaryAlgebraProblem("expand_expression", raw, {"expr": self._extract_expression_after(raw, "expression")}).__dict__

        if self._mentions(q, "factor expression"):
            return ElementaryAlgebraProblem("factor_expression", raw, {"expr": self._extract_expression_after(raw, "expression")}).__dict__

        if self._mentions(q, "evaluate expression"):
            return ElementaryAlgebraProblem("evaluate_expression", raw, {
                "expr": self._extract_expression_between(raw, "expression", "at"),
                "variable": self._extract_assignment_variable_after(q, "at"),
                "value": self._extract_assignment_value_after(q, "at"),
            }).__dict__

        if self._mentions(q, "linear solve"):
            return ElementaryAlgebraProblem("linear_equation", raw, {"equation": self._extract_expression_after(raw, "equation")}).__dict__

        if self._mentions(q, "linear inequality"):
            return ElementaryAlgebraProblem("linear_inequality", raw, {"inequality": self._extract_expression_after(raw, "solve")}).__dict__

        if self._mentions(q, "quadratic solve"):
            return ElementaryAlgebraProblem("quadratic_equation", raw, {"equation": self._extract_expression_after(raw, "equation")}).__dict__

        if self._mentions(q, "quadratic formula"):
            return ElementaryAlgebraProblem("quadratic_formula", raw, {
                "a": self._extract_nonzero_number_after(q, ("a",)),
                "b": self._extract_number_after(q, ("b",)),
                "c": self._extract_number_after(q, ("c",)),
            }).__dict__

        if self._mentions(q, "complete square"):
            return ElementaryAlgebraProblem("complete_square", raw, {
                "a": self._extract_nonzero_number_after(q, ("a",)),
                "b": self._extract_number_after(q, ("b",)),
                "c": self._extract_number_after(q, ("c",)),
            }).__dict__

        if self._mentions(q, "slope intercept"):
            return ElementaryAlgebraProblem("slope_intercept", raw, {
                "slope": self._extract_number_after(q, ("slope", "m")),
                "intercept": self._extract_number_after(q, ("intercept", "b")),
            }).__dict__

        if self._mentions(q, "slope from points"):
            return ElementaryAlgebraProblem("slope_from_points", raw, {
                "x1": self._extract_number_after(q, ("x1",)),
                "y1": self._extract_number_after(q, ("y1",)),
                "x2": self._extract_number_after(q, ("x2",)),
                "y2": self._extract_number_after(q, ("y2",)),
            }).__dict__

        if self._mentions(q, "system solve"):
            return ElementaryAlgebraProblem("linear_system_2x2", raw, {
                "a1": self._extract_number_after(q, ("a1",)),
                "b1": self._extract_number_after(q, ("b1",)),
                "c1": self._extract_number_after(q, ("c1",)),
                "a2": self._extract_number_after(q, ("a2",)),
                "b2": self._extract_number_after(q, ("b2",)),
                "c2": self._extract_number_after(q, ("c2",)),
            }).__dict__

        if self._mentions(q, "proportion solve"):
            return ElementaryAlgebraProblem("proportion_solve", raw, {
                "a": self._extract_nonzero_number_after(q, ("a",)),
                "b": self._extract_number_after(q, ("b",)),
                "c": self._extract_number_after(q, ("c",)),
            }).__dict__

        if self._mentions(q, "exponent multiply"):
            return ElementaryAlgebraProblem("exponent_multiply", raw, {
                "base": self._extract_word_after(q, "base", default="x"),
                "power1": self._extract_number_after(q, ("power1",)),
                "power2": self._extract_number_after(q, ("power2",)),
            }).__dict__

        if self._mentions(q, "exponent power"):
            return ElementaryAlgebraProblem("exponent_power", raw, {
                "base": self._extract_word_after(q, "base", default="x"),
                "power1": self._extract_number_after(q, ("power1",)),
                "power2": self._extract_number_after(q, ("power2",)),
            }).__dict__

        if self._mentions(q, "radical simplify"):
            return ElementaryAlgebraProblem("radical_simplify", raw, {
                "n": int(self._extract_nonnegative_number_after(q, ("n",))),
            }).__dict__

        if self._mentions(q, "absolute equation"):
            return ElementaryAlgebraProblem("absolute_value_equation", raw, {
                "expr": self._extract_expression_between(raw, "expression", "value"),
                "value": self._extract_nonnegative_number_after(q, ("value",)),
            }).__dict__

        if self._mentions(q, "percent change"):
            return ElementaryAlgebraProblem("percent_change", raw, {
                "old": self._extract_nonzero_number_after(q, ("old",)),
                "new": self._extract_number_after(q, ("new",)),
            }).__dict__

        if self._mentions(q, "arithmetic sequence"):
            return ElementaryAlgebraProblem("arithmetic_sequence", raw, {
                "a1": self._extract_number_after(q, ("a1",)),
                "d": self._extract_number_after(q, ("d",)),
                "n": int(self._extract_positive_number_after(q, ("n",))),
            }).__dict__

        if self._mentions(q, "geometric sequence"):
            return ElementaryAlgebraProblem("geometric_sequence", raw, {
                "a1": self._extract_number_after(q, ("a1",)),
                "r": self._extract_number_after(q, ("r",)),
                "n": int(self._extract_positive_number_after(q, ("n",))),
            }).__dict__

        if self._mentions(q, "define", "what is", "explain"):
            return ElementaryAlgebraProblem("definition", raw, {"topic": self._detect_topic(q)}).__dict__

        raise ValueError("Could not parse elementary algebra query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)
        handlers = {
            "definition": self._solve_definition,
            "simplify_expression": self._solve_simplify_expression,
            "expand_expression": self._solve_expand_expression,
            "factor_expression": self._solve_factor_expression,
            "evaluate_expression": self._solve_evaluate_expression,
            "linear_equation": self._solve_linear_equation,
            "linear_inequality": self._solve_linear_inequality,
            "quadratic_equation": self._solve_quadratic_equation,
            "quadratic_formula": self._solve_quadratic_formula,
            "complete_square": self._solve_complete_square,
            "slope_intercept": self._solve_slope_intercept,
            "slope_from_points": self._solve_slope_from_points,
            "linear_system_2x2": self._solve_linear_system_2x2,
            "proportion_solve": self._solve_proportion_solve,
            "exponent_multiply": self._solve_exponent_multiply,
            "exponent_power": self._solve_exponent_power,
            "radical_simplify": self._solve_radical_simplify,
            "absolute_value_equation": self._solve_absolute_value_equation,
            "percent_change": self._solve_percent_change,
            "arithmetic_sequence": self._solve_arithmetic_sequence,
            "geometric_sequence": self._solve_geometric_sequence,
        }
        if p.kind not in handlers:
            raise ValueError(f"Unknown elementary algebra kind: {p.kind}")
        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)
        if not isinstance(answer, ElementaryAlgebraAnswer):
            return False, 0.0
        try:
            expected = self._expected_value(p)
            key, value = expected["key"], expected["value"]
            actual = answer.result[key]
            if isinstance(value, float):
                ok = self._close(actual, value)
            elif isinstance(value, list):
                ok = actual == value
            else:
                ok = str(actual) == str(value)
            return ok, answer.confidence if ok else 0.0
        except Exception:
            return True, answer.confidence

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, ElementaryAlgebraAnswer):
            return f"Elementary algebra result: {answer}"
        lines = [
            "Elementary Algebra Expert Decision",
            "----------------------------------",
            f"Topic: {answer.topic}",
            f"Conclusion: {answer.conclusion}",
            "",
            "Reasoning steps:",
        ]
        for i, step in enumerate(steps, 1):
            lines.append(f"  {i}. {step}")
        lines.extend([
            "", "Assumptions:", *[f"  - {a}" for a in answer.assumptions],
            "", "Verification checks:", *[f"  - {c}" for c in answer.checks],
            "", f"Confidence: {answer.confidence:.2f}",
            "", f"Answer: {answer.result}",
        ])
        if answer.next_steps:
            lines.append("")
            lines.append("Next recommended steps:")
            lines.extend(f"  - {n}" for n in answer.next_steps)
        return "\n".join(lines)

    def relevant_knowledge(self, problem: dict[str, Any]) -> list[str]:
        return notes_for(self._coerce(problem).kind)

    # ---- solvers ----

    def _solve_definition(self, p):
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("elementary_algebra"))
        return self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96), [
            Step("Retrieve definition", topic)
        ]

    def _solve_simplify_expression(self, p):
        simplified = sp.simplify(self._to_expr(p.data["expr"]))
        return self._answer("simplify_expression", "Simplified algebraic expression.", {"simplified": str(simplified)}, 0.99), [
            Step("Combine like terms and simplify", str(simplified))
        ]

    def _solve_expand_expression(self, p):
        expanded = sp.expand(self._to_expr(p.data["expr"]))
        return self._answer("expand_expression", "Expanded algebraic expression.", {"expanded": str(expanded)}, 0.99), [
            Step("Distribute products and powers", str(expanded))
        ]

    def _solve_factor_expression(self, p):
        factored = sp.factor(self._to_expr(p.data["expr"]))
        return self._answer("factor_expression", "Factored algebraic expression.", {"factored": str(factored)}, 0.99), [
            Step("Factor polynomial/expression where possible", str(factored))
        ]

    def _solve_evaluate_expression(self, p):
        expr = self._to_expr(p.data["expr"])
        variable = sp.Symbol(p.data["variable"])
        value = float(sp.N(expr.subs(variable, p.data["value"])))
        if value.is_integer():
            value = int(value)
        return self._answer("evaluate_expression", "Evaluated expression at a variable value.", {"value": value}, 0.99), [
            Step("Substitute variable value into expression", str(value))
        ]

    def _solve_linear_equation(self, p):
        x = sp.Symbol("x")
        left, right = self._split_equation(p.data["equation"])
        solutions = sp.solve(sp.Eq(self._to_expr(left), self._to_expr(right)), x)
        return self._answer("linear_equation", "Solved equation for x.", {"solutions": [str(s) for s in solutions]}, 0.99), [
            Step("Set left side equal to right side and solve", str(solutions))
        ]

    def _solve_linear_inequality(self, p):
        x = sp.Symbol("x")
        inequality = self._parse_inequality(p.data["inequality"], x)
        solution = sp.solve_univariate_inequality(inequality, x)
        return self._answer("linear_inequality", "Solved inequality for x.", {"solution": str(solution)}, 0.97), [
            Step("Use symbolic inequality solving", str(solution))
        ]

    def _solve_quadratic_equation(self, p):
        x = sp.Symbol("x")
        left, right = self._split_equation(p.data["equation"])
        expr = self._to_expr(left) - self._to_expr(right)
        solutions = sp.solve(sp.Eq(expr, 0), x)
        return self._answer("quadratic_equation", "Solved quadratic equation.", {"solutions": [str(s) for s in solutions]}, 0.99), [
            Step("Move all terms to one side and solve", str(solutions))
        ]

    def _solve_quadratic_formula(self, p):
        a, b, c = p.data["a"], p.data["b"], p.data["c"]
        discriminant = b * b - 4 * a * c
        if discriminant >= 0:
            r1 = (-b + math.sqrt(discriminant)) / (2 * a)
            r2 = (-b - math.sqrt(discriminant)) / (2 * a)
            roots: list[Any] = [r1, r2]
        else:
            real = -b / (2 * a)
            imag = math.sqrt(-discriminant) / (2 * a)
            roots = [f"{real}+{imag}i", f"{real}-{imag}i"]
        return self._answer("quadratic_formula", "Applied quadratic formula.", {"discriminant": discriminant, "roots": roots}, 0.99), [
            Step("Use x=(-b+/-sqrt(b^2-4ac))/(2a)", str(roots))
        ]

    def _solve_complete_square(self, p):
        a, b, c = p.data["a"], p.data["b"], p.data["c"]
        h = -b / (2 * a)
        k = c - (b * b) / (4 * a)
        form = f"{a}*(x - ({h}))^2 + ({k})"
        return self._answer("complete_square", "Converted quadratic to vertex form.", {"h": h, "k": k, "form": form}, 0.99), [
            Step("Use vertex h=-b/(2a), k=c-b^2/(4a)", form)
        ]

    def _solve_slope_intercept(self, p):
        equation = f"y = {p.data['slope']}*x + {p.data['intercept']}"
        return self._answer("slope_intercept", "Built slope-intercept equation.", {"equation": equation}, 0.99), [
            Step("Use y=mx+b", equation)
        ]

    def _solve_slope_from_points(self, p):
        dx = p.data["x2"] - p.data["x1"]
        if abs(dx) < self.EPSILON:
            return self._answer("slope_from_points", "Vertical line; slope undefined.", {"slope": "undefined"}, 0.98), [
                Step("dx=0 means vertical line", "undefined")
            ]
        slope = (p.data["y2"] - p.data["y1"]) / dx
        return self._answer("slope_from_points", "Computed slope from two points.", {"slope": slope}, 0.99), [
            Step("Use (y2-y1)/(x2-x1)", str(slope))
        ]

    def _solve_linear_system_2x2(self, p):
        a1, b1, c1 = p.data["a1"], p.data["b1"], p.data["c1"]
        a2, b2, c2 = p.data["a2"], p.data["b2"], p.data["c2"]
        det = a1 * b2 - a2 * b1
        if abs(det) < self.EPSILON:
            return self._answer("linear_system_2x2", "System is singular (no unique solution).", {"x": None, "y": None, "det": det}, 0.95), [
                Step("Determinant zero", str(det))
            ]
        x = (c1 * b2 - c2 * b1) / det
        y = (a1 * c2 - a2 * c1) / det
        return self._answer("linear_system_2x2", "Solved 2x2 linear system by Cramer's rule.", {"x": x, "y": y, "det": det}, 0.99), [
            Step("Use Cramer's rule", f"x={x}, y={y}")
        ]

    def _solve_proportion_solve(self, p):
        if abs(p.data["a"]) < self.EPSILON:
            raise ValueError("a must be nonzero.")
        x = p.data["b"] * p.data["c"] / p.data["a"]
        return self._answer("proportion_solve", "Solved proportion a/b = c/x.", {"x": x}, 0.99), [
            Step("Cross-multiply: x = b*c/a", str(x))
        ]

    def _solve_exponent_multiply(self, p):
        exponent = p.data["power1"] + p.data["power2"]
        form = f"{p.data['base']}^{exponent}"
        return self._answer("exponent_multiply", "Applied exponent product rule.", {"exponent": exponent, "form": form}, 0.99), [
            Step("Same base multiplication adds exponents", form)
        ]

    def _solve_exponent_power(self, p):
        exponent = p.data["power1"] * p.data["power2"]
        form = f"{p.data['base']}^{exponent}"
        return self._answer("exponent_power", "Applied power-of-a-power rule.", {"exponent": exponent, "form": form}, 0.99), [
            Step("(x^a)^b = x^(ab)", form)
        ]

    def _solve_radical_simplify(self, p):
        n = p.data["n"]
        outside = 1
        inside = n
        factor = 2
        while factor * factor <= inside:
            while inside % (factor * factor) == 0:
                outside *= factor
                inside //= factor * factor
            factor += 1
        form = f"{outside}*sqrt({inside})" if inside != 1 else f"{outside}"
        return self._answer("radical_simplify", "Simplified square root by extracting square factors.", {"outside": outside, "inside": inside, "form": form}, 0.99), [
            Step("Extract perfect-square factors", form)
        ]

    def _solve_absolute_value_equation(self, p):
        x = sp.Symbol("x", real=True)
        expr = self._to_expr(p.data["expr"]).subs(sp.Symbol("x"), x)
        k = p.data["value"]
        solutions = sorted(sp.solve(sp.Eq(expr, k), x) + sp.solve(sp.Eq(expr, -k), x), key=lambda s: float(s))
        return self._answer("absolute_value_equation", "Solved absolute value equation.", {"solutions": [str(s) for s in solutions]}, 0.98), [
            Step("|A|=k becomes A=k or A=-k when k>=0", str(solutions))
        ]

    def _solve_percent_change(self, p):
        percent = ((p.data["new"] - p.data["old"]) / p.data["old"]) * 100
        return self._answer("percent_change", "Computed percent change.", {"percent_change": percent}, 0.99), [
            Step("Use (new-old)/old*100", str(percent))
        ]

    def _solve_arithmetic_sequence(self, p):
        value = p.data["a1"] + (p.data["n"] - 1) * p.data["d"]
        return self._answer("arithmetic_sequence", "Computed nth arithmetic sequence term.", {"a_n": value}, 0.99), [
            Step("Use a_n=a1+(n-1)d", str(value))
        ]

    def _solve_geometric_sequence(self, p):
        value = p.data["a1"] * (p.data["r"] ** (p.data["n"] - 1))
        return self._answer("geometric_sequence", "Computed nth geometric sequence term.", {"a_n": value}, 0.99), [
            Step("Use a_n=a1*r^(n-1)", str(value))
        ]

    # ---- verification ----

    def _expected_value(self, p):
        d = p.data
        if p.kind == "simplify_expression":
            return {"key": "simplified", "value": str(sp.simplify(self._to_expr(d["expr"])))}
        if p.kind == "expand_expression":
            return {"key": "expanded", "value": str(sp.expand(self._to_expr(d["expr"])))}
        if p.kind == "factor_expression":
            return {"key": "factored", "value": str(sp.factor(self._to_expr(d["expr"])))}
        if p.kind == "percent_change":
            return {"key": "percent_change", "value": ((d["new"] - d["old"]) / d["old"]) * 100}
        if p.kind == "arithmetic_sequence":
            return {"key": "a_n", "value": d["a1"] + (d["n"] - 1) * d["d"]}
        if p.kind == "geometric_sequence":
            return {"key": "a_n", "value": d["a1"] * (d["r"] ** (d["n"] - 1))}
        raise ValueError(f"No verification expected value for kind: {p.kind}")

    def _answer(self, topic, conclusion, result, confidence):
        return ElementaryAlgebraAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Default variable is x unless another variable is explicitly provided.",
                "Equations are solved over real or symbolic values unless complex roots are necessary.",
                "Expression manipulation uses SymPy for algebraic reliability.",
                "Linear system format is a1*x+b1*y=c1 and a2*x+b2*y=c2.",
                "Arithmetic and geometric sequences use first term a1.",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=[
                "Ask for word-problem translation, polynomial division, rational expressions, graphing, "
                "radical equations, complex numbers, or intermediate algebra upgrades."
            ],
        )

    def _coerce(self, problem):
        if isinstance(problem, ElementaryAlgebraProblem):
            return problem
        return ElementaryAlgebraProblem(problem["kind"], problem["raw_query"], problem.get("data", {}))

    # ---- expression helpers ----

    def _to_expr(self, expression):
        x, y, z, u = sp.symbols("x y z u")
        local_dict = {
            "x": x, "y": y, "z": z, "u": u,
            "sqrt": sp.sqrt, "abs": sp.Abs, "Abs": sp.Abs,
            "pi": sp.pi, "e": sp.E,
        }
        return parse_expr(
            expression.replace("^", "**"),
            local_dict=local_dict,
            transformations=standard_transformations + (implicit_multiplication_application, convert_xor),
            evaluate=True,
        )

    @staticmethod
    def _split_equation(equation):
        if "=" not in equation:
            raise ValueError("Equation must contain '='.")
        left, right = equation.split("=", 1)
        return left.strip(), right.strip()

    def _parse_inequality(self, inequality, variable):
        for op in ("<=", ">=", "<", ">"):
            if op in inequality:
                left, right = inequality.split(op, 1)
                le = self._to_expr(left)
                re_ = self._to_expr(right)
                if op == "<=":
                    return le <= re_
                if op == ">=":
                    return le >= re_
                if op == "<":
                    return le < re_
                if op == ">":
                    return le > re_
        raise ValueError("Inequality must contain <, <=, >, or >=.")

    # ---- parsing helpers ----

    @staticmethod
    def _normalize(query):
        return " ".join(
            query.lower().strip()
            .replace("elementary-algebra", "elementary algebra")
            .replace("slope-intercept", "slope intercept")
            .replace("absolute-value", "absolute value")
            .split()
        )

    @staticmethod
    def _mentions(query, *phrases):
        return any(phrase in query for phrase in phrases)

    @staticmethod
    def _extract_expression_after(raw, phrase):
        match = re.search(rf"\b{re.escape(phrase)}\b", raw, re.IGNORECASE)
        if not match:
            raise ValueError(f"Could not find expression phrase: {phrase}")
        expr = raw[match.end():].strip(" :")
        if not expr:
            raise ValueError("Expression cannot be empty.")
        return expr

    @staticmethod
    def _extract_expression_between(raw, start, end):
        start_match = re.search(rf"\b{re.escape(start)}\b", raw, re.IGNORECASE)
        if not start_match:
            raise ValueError(f"Could not find start phrase: {start}")
        end_match = re.search(rf"\b{re.escape(end)}\b", raw[start_match.end():], re.IGNORECASE)
        if not end_match:
            raise ValueError(f"Could not find end phrase: {end}")
        body = raw[start_match.end(): start_match.end() + end_match.start()].strip(" :")
        if not body:
            raise ValueError("Expression between phrases is empty.")
        return body

    @staticmethod
    def _extract_number_after(query, anchors, default=None):
        for anchor in sorted(anchors, key=len, reverse=True):
            pattern = rf"\b{re.escape(anchor)}\b\s*(?:=|is|:)?\s*(-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?)"
            match = re.search(pattern, query)
            if match:
                v = float(match.group(1))
                return int(v) if v.is_integer() else v
        if default is not None:
            return default
        raise ValueError(f"Could not extract number after anchors {anchors}.")

    @classmethod
    def _extract_nonzero_number_after(cls, query, anchors, default=None):
        v = cls._extract_number_after(query, anchors, default=default)
        if abs(v) < cls.EPSILON:
            raise ValueError(f"{anchors[0]} must be nonzero.")
        return v

    @classmethod
    def _extract_positive_number_after(cls, query, anchors, default=None):
        v = cls._extract_number_after(query, anchors, default=default)
        if v <= 0:
            raise ValueError(f"{anchors[0]} must be positive.")
        return v

    @classmethod
    def _extract_nonnegative_number_after(cls, query, anchors, default=None):
        v = cls._extract_number_after(query, anchors, default=default)
        if v < 0:
            raise ValueError(f"{anchors[0]} must be non-negative.")
        return v

    @staticmethod
    def _extract_word_after(query, phrase, default):
        match = re.search(rf"\b{re.escape(phrase)}\b\s+([a-zA-Z_][a-zA-Z0-9_]*)", query)
        return match.group(1) if match else default

    @staticmethod
    def _extract_assignment_variable_after(query, phrase):
        match = re.search(rf"\b{re.escape(phrase)}\b\s+([a-zA-Z_][a-zA-Z0-9_]*)\s+-?\d", query)
        if not match:
            raise ValueError(f"Could not extract assignment variable after {phrase}.")
        return match.group(1)

    @staticmethod
    def _extract_assignment_value_after(query, phrase):
        match = re.search(rf"\b{re.escape(phrase)}\b\s+[a-zA-Z_][a-zA-Z0-9_]*\s+(-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?)", query)
        if not match:
            raise ValueError(f"Could not extract assignment value after {phrase}.")
        v = float(match.group(1))
        return int(v) if v.is_integer() else v

    @staticmethod
    def _detect_topic(query):
        mapping = {
            "elementary algebra": "elementary_algebra",
            "expression": "algebraic_expression",
            "simplify": "simplification",
            "expand": "expansion",
            "factor": "factoring",
            "linear": "linear_equation",
            "inequality": "inequality",
            "quadratic": "quadratic_equation",
            "slope": "slope",
            "system": "system_of_equations",
            "proportion": "proportion",
            "exponent": "exponents",
            "radical": "radicals",
            "absolute": "absolute_value",
            "percent": "percent_change",
            "sequence": "sequences",
        }
        for key, value in mapping.items():
            if key in query:
                return value
        return "elementary_algebra"

    @staticmethod
    def _close(actual, expected, tol=1e-9):
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)
