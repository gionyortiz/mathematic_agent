"""Computer Algebra Expert Agent.

Complete computer-algebra reasoning subsystem.

Handles:
- symbolic simplification
- expansion
- factorization
- equation solving
- polynomial degree
- polynomial roots
- polynomial GCD
- polynomial division
- rational simplification
- symbolic derivatives
- symbolic integrals
- limits
- series expansion
- expression substitution
- symbolic matrices
- determinant
- inverse
- eigenvalues
- resultants
- Groebner basis bridge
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
class ComputerAlgebraProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class ComputerAlgebraAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class ComputerAlgebraExpert(ExpertModule):
    name = "computer_algebra"
    description = (
        "Computer algebra expert for exact symbolic manipulation, simplification, expansion, "
        "factorization, equation solving, polynomial algebra, symbolic calculus, matrix algebra, "
        "resultants, and Groebner-basis bridge operations."
    )

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define computer algebra",
            "simplify (x^2 - 1)/(x - 1)",
            "expand (x + 1)^3",
            "factor x^2 - 1",
            "solve equation x^2 - 4 = 0",
            "solve for x equation 2*x + 3 = 7",
            "polynomial degree x^5 + x^2 + 1",
            "polynomial roots x^2 - 5*x + 6",
            "polynomial gcd x^3 - x and x^2 - 1",
            "polynomial divide dividend x^3 - 1 divisor x - 1",
            "rational simplify (x^2 + 2*x + 1)/(x + 1)",
            "derivative x^3 + sin(x)",
            "integral x^2 + 2*x",
            "limit sin(x)/x as x to 0",
            "series exp(x) around 0 order 4",
            "substitute expression x^2 + y variable x value 3",
            "determinant matrix 1 2;3 4",
            "inverse matrix 1 2;3 4",
            "eigenvalues matrix 2 0;0 3",
            "resultant f x^2-y g x-y variable x",
            "groebner basis polynomials x^2-y, x*y-1 variables x y",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)

        terms = (
            "computer algebra",
            "symbolic",
            "simplify",
            "expand",
            "factor",
            "solve equation",
            "solve for",
            "polynomial degree",
            "polynomial roots",
            "polynomial gcd",
            "polynomial divide",
            "rational simplify",
            "derivative",
            "integral",
            "limit",
            "series",
            "substitute",
            "determinant",
            "inverse matrix",
            "eigenvalues",
            "resultant",
            "groebner",
            "gröbner",
        )

        if any(term in q for term in terms):
            return 0.95

        return 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return ComputerAlgebraProblem(
                kind="definition",
                raw_query=raw,
                data={"topic": self._detect_topic(q)},
            ).__dict__

        if self._mentions(q, "rational simplify"):
            return ComputerAlgebraProblem(
                kind="rational_simplify",
                raw_query=raw,
                data={"expr": self._extract_expression_after(raw, ("rational simplify",))},
            ).__dict__

        if self._mentions(q, "simplify"):
            return ComputerAlgebraProblem(
                kind="simplify",
                raw_query=raw,
                data={"expr": self._extract_expression_after(raw, ("simplify",))},
            ).__dict__

        if self._mentions(q, "expand"):
            return ComputerAlgebraProblem(
                kind="expand",
                raw_query=raw,
                data={"expr": self._extract_expression_after(raw, ("expand",))},
            ).__dict__

        if self._mentions(q, "factor"):
            return ComputerAlgebraProblem(
                kind="factor",
                raw_query=raw,
                data={"expr": self._extract_expression_after(raw, ("factor",))},
            ).__dict__

        if self._mentions(q, "solve for", "solve equation"):
            expr = self._extract_expression_after(raw, ("solve for x equation", "solve equation", "solve for"))
            variable = self._extract_symbol_after(q, ("solve for",), default="x")
            return ComputerAlgebraProblem(
                kind="solve_equation",
                raw_query=raw,
                data={"expr": expr, "variable": variable},
            ).__dict__

        if self._mentions(q, "polynomial degree"):
            return ComputerAlgebraProblem(
                kind="polynomial_degree",
                raw_query=raw,
                data={"expr": self._extract_expression_after(raw, ("polynomial degree",))},
            ).__dict__

        if self._mentions(q, "polynomial roots"):
            return ComputerAlgebraProblem(
                kind="polynomial_roots",
                raw_query=raw,
                data={"expr": self._extract_expression_after(raw, ("polynomial roots",))},
            ).__dict__

        if self._mentions(q, "polynomial gcd"):
            left, right = self._extract_two_expressions(raw, "polynomial gcd", "and")
            return ComputerAlgebraProblem(
                kind="polynomial_gcd",
                raw_query=raw,
                data={"left": left, "right": right},
            ).__dict__

        if self._mentions(q, "polynomial divide"):
            return ComputerAlgebraProblem(
                kind="polynomial_divide",
                raw_query=raw,
                data={
                    "dividend": self._extract_expression_between(raw, "dividend", "divisor"),
                    "divisor": self._extract_expression_tail(raw, "divisor"),
                },
            ).__dict__

        if self._mentions(q, "derivative"):
            return ComputerAlgebraProblem(
                kind="derivative",
                raw_query=raw,
                data={"expr": self._extract_expression_after(raw, ("derivative",)), "variable": "x"},
            ).__dict__

        if self._mentions(q, "integral"):
            return ComputerAlgebraProblem(
                kind="integral",
                raw_query=raw,
                data={"expr": self._extract_expression_after(raw, ("integral",)), "variable": "x"},
            ).__dict__

        if self._mentions(q, "limit"):
            expr = self._extract_expression_between(raw, "limit", "as")
            variable, target = self._parse_limit_target(q)
            return ComputerAlgebraProblem(
                kind="limit",
                raw_query=raw,
                data={"expr": expr, "variable": variable, "target": target},
            ).__dict__

        if self._mentions(q, "series"):
            return ComputerAlgebraProblem(
                kind="series",
                raw_query=raw,
                data={
                    "expr": self._extract_expression_between(raw, "series", "around"),
                    "variable": "x",
                    "center": self._extract_number_after(q, ("around", "center"), default=0.0),
                    "order": int(self._extract_number_after(q, ("order",), default=4)),
                },
            ).__dict__

        if self._mentions(q, "substitute"):
            return ComputerAlgebraProblem(
                kind="substitute",
                raw_query=raw,
                data={
                    "expr": self._extract_expression_between(raw, "expression", "variable"),
                    "variable": self._extract_symbol_after(q, ("variable",), default="x"),
                    "value": self._extract_number_after(q, ("value",)),
                },
            ).__dict__

        if self._mentions(q, "determinant"):
            return ComputerAlgebraProblem(
                kind="determinant",
                raw_query=raw,
                data={"matrix": self._extract_matrix_after(raw, "matrix")},
            ).__dict__

        if self._mentions(q, "inverse matrix"):
            return ComputerAlgebraProblem(
                kind="inverse_matrix",
                raw_query=raw,
                data={"matrix": self._extract_matrix_after(raw, "matrix")},
            ).__dict__

        if self._mentions(q, "eigenvalues"):
            return ComputerAlgebraProblem(
                kind="eigenvalues",
                raw_query=raw,
                data={"matrix": self._extract_matrix_after(raw, "matrix")},
            ).__dict__

        if self._mentions(q, "resultant"):
            return ComputerAlgebraProblem(
                kind="resultant",
                raw_query=raw,
                data={
                    "f": self._extract_expression_between(raw, "f", "g"),
                    "g": self._extract_expression_between(raw, "g", "variable"),
                    "variable": self._extract_symbol_after(q, ("variable",), default="x"),
                },
            ).__dict__

        if self._mentions(q, "groebner basis", "gröbner basis"):
            polynomials = self._extract_polynomials_after(raw, "polynomials")
            variables = self._extract_symbols_after(q, ("variables",), default=["x", "y"])
            return ComputerAlgebraProblem(
                kind="groebner_basis",
                raw_query=raw,
                data={"polynomials": polynomials, "variables": variables},
            ).__dict__

        raise ValueError("Could not parse computer algebra query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)

        handlers = {
            "definition": self._solve_definition,
            "simplify": self._solve_simplify,
            "expand": self._solve_expand,
            "factor": self._solve_factor,
            "solve_equation": self._solve_equation,
            "polynomial_degree": self._solve_polynomial_degree,
            "polynomial_roots": self._solve_polynomial_roots,
            "polynomial_gcd": self._solve_polynomial_gcd,
            "polynomial_divide": self._solve_polynomial_divide,
            "rational_simplify": self._solve_rational_simplify,
            "derivative": self._solve_derivative,
            "integral": self._solve_integral,
            "limit": self._solve_limit,
            "series": self._solve_series,
            "substitute": self._solve_substitute,
            "determinant": self._solve_determinant,
            "inverse_matrix": self._solve_inverse_matrix,
            "eigenvalues": self._solve_eigenvalues,
            "resultant": self._solve_resultant,
            "groebner_basis": self._solve_groebner_basis,
        }

        if p.kind not in handlers:
            raise ValueError(f"Unknown computer algebra kind: {p.kind}")

        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)

        if not isinstance(answer, ComputerAlgebraAnswer):
            return False, 0.0

        try:
            expected = self._expected_value(p)
            key = expected["key"]
            value = expected["value"]
            actual = answer.result[key]
            ok = str(actual) == str(value)
            return ok, answer.confidence if ok else 0.0
        except Exception:
            return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, ComputerAlgebraAnswer):
            return f"Computer algebra result: {answer}"

        lines = [
            "Computer Algebra Expert Decision",
            "--------------------------------",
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

    def _solve_definition(self, p: ComputerAlgebraProblem) -> tuple[ComputerAlgebraAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("computer_algebra"))
        answer = self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96)
        return answer, [Step("Retrieve definition", topic)]

    def _solve_simplify(self, p: ComputerAlgebraProblem) -> tuple[ComputerAlgebraAnswer, list[Step]]:
        expr = self._to_expr(p.data["expr"])
        simplified = sp.simplify(expr)
        answer = self._answer("simplify", "Simplified symbolic expression.", {"simplified": str(simplified)}, 0.99)
        return answer, [Step("Apply symbolic simplification", str(simplified))]

    def _solve_expand(self, p: ComputerAlgebraProblem) -> tuple[ComputerAlgebraAnswer, list[Step]]:
        expr = self._to_expr(p.data["expr"])
        expanded = sp.expand(expr)
        answer = self._answer("expand", "Expanded symbolic expression.", {"expanded": str(expanded)}, 0.99)
        return answer, [Step("Apply algebraic expansion", str(expanded))]

    def _solve_factor(self, p: ComputerAlgebraProblem) -> tuple[ComputerAlgebraAnswer, list[Step]]:
        expr = self._to_expr(p.data["expr"])
        factored = sp.factor(expr)
        answer = self._answer("factor", "Factored symbolic expression.", {"factored": str(factored)}, 0.99)
        return answer, [Step("Apply symbolic factorization", str(factored))]

    def _solve_equation(self, p: ComputerAlgebraProblem) -> tuple[ComputerAlgebraAnswer, list[Step]]:
        variable = sp.Symbol(p.data["variable"])
        expr_text = p.data["expr"]

        if "=" in expr_text:
            left, right = expr_text.split("=", 1)
            equation = sp.Eq(self._to_expr(left), self._to_expr(right))
        else:
            equation = sp.Eq(self._to_expr(expr_text), 0)

        solutions = sp.solve(equation, variable)
        answer = self._answer(
            "solve_equation",
            "Solved symbolic equation.",
            {"equation": str(equation), "solutions": [str(item) for item in solutions]},
            0.98,
        )
        return answer, [Step("Solve equation symbolically", str(solutions))]

    def _solve_polynomial_degree(self, p: ComputerAlgebraProblem) -> tuple[ComputerAlgebraAnswer, list[Step]]:
        x = sp.Symbol("x")
        expr = self._to_expr(p.data["expr"])
        degree = sp.Poly(expr, x).degree()
        answer = self._answer("polynomial_degree", "Computed polynomial degree.", {"degree": degree}, 0.99)
        return answer, [Step("Build polynomial and read degree", str(degree))]

    def _solve_polynomial_roots(self, p: ComputerAlgebraProblem) -> tuple[ComputerAlgebraAnswer, list[Step]]:
        x = sp.Symbol("x")
        expr = self._to_expr(p.data["expr"])
        roots = sp.solve(sp.Eq(expr, 0), x)
        answer = self._answer(
            "polynomial_roots",
            "Computed symbolic polynomial roots.",
            {"roots": [str(root) for root in roots]},
            0.98,
        )
        return answer, [Step("Solve polynomial equation", str(roots))]

    def _solve_polynomial_gcd(self, p: ComputerAlgebraProblem) -> tuple[ComputerAlgebraAnswer, list[Step]]:
        x = sp.Symbol("x")
        left = sp.Poly(self._to_expr(p.data["left"]), x)
        right = sp.Poly(self._to_expr(p.data["right"]), x)
        gcd = sp.gcd(left, right)
        answer = self._answer("polynomial_gcd", "Computed polynomial GCD.", {"gcd": str(gcd.as_expr())}, 0.98)
        return answer, [Step("Use polynomial Euclidean algorithm", str(gcd.as_expr()))]

    def _solve_polynomial_divide(self, p: ComputerAlgebraProblem) -> tuple[ComputerAlgebraAnswer, list[Step]]:
        x = sp.Symbol("x")
        dividend = sp.Poly(self._to_expr(p.data["dividend"]), x)
        divisor = sp.Poly(self._to_expr(p.data["divisor"]), x)
        quotient, remainder = sp.div(dividend, divisor)
        answer = self._answer(
            "polynomial_division",
            "Divided polynomials exactly over symbolic domain.",
            {"quotient": str(quotient.as_expr()), "remainder": str(remainder.as_expr())},
            0.98,
        )
        return answer, [Step("Use polynomial division", f"q={quotient.as_expr()}, r={remainder.as_expr()}")]

    def _solve_rational_simplify(self, p: ComputerAlgebraProblem) -> tuple[ComputerAlgebraAnswer, list[Step]]:
        expr = self._to_expr(p.data["expr"])
        simplified = sp.cancel(expr)
        answer = self._answer("rational_simplify", "Simplified rational expression.", {"simplified": str(simplified)}, 0.99)
        return answer, [Step("Cancel common factors", str(simplified))]

    def _solve_derivative(self, p: ComputerAlgebraProblem) -> tuple[ComputerAlgebraAnswer, list[Step]]:
        variable = sp.Symbol(p.data["variable"])
        expr = self._to_expr(p.data["expr"])
        derivative = sp.diff(expr, variable)
        answer = self._answer("derivative", "Computed symbolic derivative.", {"derivative": str(derivative)}, 0.99)
        return answer, [Step("Differentiate symbolically", str(derivative))]

    def _solve_integral(self, p: ComputerAlgebraProblem) -> tuple[ComputerAlgebraAnswer, list[Step]]:
        variable = sp.Symbol(p.data["variable"])
        expr = self._to_expr(p.data["expr"])
        integral = sp.integrate(expr, variable)
        answer = self._answer("integral", "Computed symbolic antiderivative.", {"integral": f"{integral} + C"}, 0.98)
        return answer, [Step("Integrate symbolically", f"{integral} + C")]

    def _solve_limit(self, p: ComputerAlgebraProblem) -> tuple[ComputerAlgebraAnswer, list[Step]]:
        variable = sp.Symbol(p.data["variable"])
        expr = self._to_expr(p.data["expr"])
        limit = sp.limit(expr, variable, p.data["target"])
        answer = self._answer("limit", "Computed symbolic limit.", {"limit": str(limit)}, 0.98)
        return answer, [Step("Apply symbolic limit", str(limit))]

    def _solve_series(self, p: ComputerAlgebraProblem) -> tuple[ComputerAlgebraAnswer, list[Step]]:
        variable = sp.Symbol(p.data["variable"])
        expr = self._to_expr(p.data["expr"])
        series = sp.series(expr, variable, p.data["center"], p.data["order"] + 1).removeO()
        answer = self._answer("series", "Computed symbolic series expansion.", {"series": str(series)}, 0.97)
        return answer, [Step("Expand as series", str(series))]

    def _solve_substitute(self, p: ComputerAlgebraProblem) -> tuple[ComputerAlgebraAnswer, list[Step]]:
        variable = sp.Symbol(p.data["variable"])
        expr = self._to_expr(p.data["expr"])
        value = sp.simplify(expr.subs(variable, p.data["value"]))
        answer = self._answer("substitute", "Substituted value into expression.", {"value": str(value)}, 0.99)
        return answer, [Step("Substitute symbol with value", str(value))]

    def _solve_determinant(self, p: ComputerAlgebraProblem) -> tuple[ComputerAlgebraAnswer, list[Step]]:
        matrix = sp.Matrix(p.data["matrix"])
        determinant = matrix.det()
        answer = self._answer("determinant", "Computed symbolic determinant.", {"determinant": str(determinant)}, 0.99)
        return answer, [Step("Compute matrix determinant", str(determinant))]

    def _solve_inverse_matrix(self, p: ComputerAlgebraProblem) -> tuple[ComputerAlgebraAnswer, list[Step]]:
        matrix = sp.Matrix(p.data["matrix"])
        inverse = matrix.inv()
        answer = self._answer(
            "inverse_matrix",
            "Computed symbolic matrix inverse.",
            {"inverse": [[str(item) for item in row] for row in inverse.tolist()]},
            0.98,
        )
        return answer, [Step("Compute matrix inverse", str(inverse))]

    def _solve_eigenvalues(self, p: ComputerAlgebraProblem) -> tuple[ComputerAlgebraAnswer, list[Step]]:
        matrix = sp.Matrix(p.data["matrix"])
        eigenvalues = matrix.eigenvals()
        answer = self._answer(
            "eigenvalues",
            "Computed symbolic eigenvalues with multiplicities.",
            {"eigenvalues": {str(key): value for key, value in eigenvalues.items()}},
            0.98,
        )
        return answer, [Step("Solve characteristic polynomial", str(eigenvalues))]

    def _solve_resultant(self, p: ComputerAlgebraProblem) -> tuple[ComputerAlgebraAnswer, list[Step]]:
        variable = sp.Symbol(p.data["variable"])
        f = self._to_expr(p.data["f"])
        g = self._to_expr(p.data["g"])
        resultant = sp.resultant(f, g, variable)
        answer = self._answer("resultant", "Computed symbolic resultant.", {"resultant": str(resultant)}, 0.96)
        return answer, [Step("Eliminate variable using resultant", str(resultant))]

    def _solve_groebner_basis(self, p: ComputerAlgebraProblem) -> tuple[ComputerAlgebraAnswer, list[Step]]:
        variables = [sp.Symbol(name) for name in p.data["variables"]]
        polynomials = [self._to_expr(poly) for poly in p.data["polynomials"]]
        basis = sp.groebner(polynomials, *variables)
        answer = self._answer(
            "groebner_basis",
            "Computed Groebner basis for polynomial ideal.",
            {"basis": [str(poly.as_expr()) for poly in basis.polys]},
            0.94,
        )
        return answer, [Step("Run Groebner basis algorithm", str([poly.as_expr() for poly in basis.polys]))]

    def _expected_value(self, p: ComputerAlgebraProblem) -> dict[str, Any]:
        x = sp.Symbol("x")

        if p.kind == "simplify":
            return {"key": "simplified", "value": str(sp.simplify(self._to_expr(p.data["expr"])))}
        if p.kind == "expand":
            return {"key": "expanded", "value": str(sp.expand(self._to_expr(p.data["expr"])))}
        if p.kind == "factor":
            return {"key": "factored", "value": str(sp.factor(self._to_expr(p.data["expr"])))}
        if p.kind == "rational_simplify":
            return {"key": "simplified", "value": str(sp.cancel(self._to_expr(p.data["expr"])))}
        if p.kind == "derivative":
            return {"key": "derivative", "value": str(sp.diff(self._to_expr(p.data["expr"]), x))}
        if p.kind == "integral":
            return {"key": "integral", "value": f"{sp.integrate(self._to_expr(p.data['expr']), x)} + C"}
        if p.kind == "determinant":
            return {"key": "determinant", "value": str(sp.Matrix(p.data["matrix"]).det())}

        raise ValueError(f"No verification expected value for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> ComputerAlgebraAnswer:
        return ComputerAlgebraAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Symbolic computations use SymPy.",
                "Default symbolic variable is x unless otherwise specified.",
                "Exact symbolic results are preferred over decimal approximations.",
                "Matrix operations assume square or non-singular matrices where required."
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=["Ask for canonical forms, assumptions or domains, expression trees, simplification strategy, or code generation."],
        )

    def _coerce(self, problem: dict[str, Any]) -> ComputerAlgebraProblem:
        if isinstance(problem, ComputerAlgebraProblem):
            return problem
        return ComputerAlgebraProblem(
            kind=problem["kind"],
            raw_query=problem["raw_query"],
            data=problem.get("data", {}),
        )

    def _to_expr(self, expression: str) -> sp.Expr:
        x, y, z = sp.symbols("x y z")
        local_dict = {"x": x, "y": y, "z": z, "i": sp.I, "I": sp.I, "sin": sp.sin, "cos": sp.cos, "exp": sp.exp, "log": sp.log}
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
            .replace("computer-algebra", "computer algebra")
            .replace("gröbner", "groebner")
            .replace("groebner-basis", "groebner basis")
            .split()
        )

    @staticmethod
    def _mentions(query: str, *phrases: str) -> bool:
        return any(phrase in query for phrase in phrases)

    @staticmethod
    def _extract_expression_after(raw: str, phrases: tuple[str, ...]) -> str:
        result = raw
        for phrase in phrases:
            result = re.sub(re.escape(phrase), "", result, flags=re.IGNORECASE)

        result = re.split(
            r"\s+variable\s+|\s+value\s+|\s+around\s+|\s+order\s+|\s+as\s+|\s+from\s+",
            result,
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0]
        return result.strip(" :")

    @staticmethod
    def _extract_expression_between(raw: str, start: str, end: str) -> str:
        low = raw.lower()
        start_index = low.find(start.lower())
        end_index = low.find(end.lower(), start_index + len(start))

        if start_index == -1 or end_index == -1 or end_index <= start_index:
            raise ValueError(f"Could not extract expression between {start!r} and {end!r}.")

        return raw[start_index + len(start):end_index].strip(" :")

    @staticmethod
    def _extract_expression_tail(raw: str, anchor: str) -> str:
        low = raw.lower()
        anchor_index = low.find(anchor.lower())
        if anchor_index == -1:
            raise ValueError(f"Could not find anchor {anchor!r}.")

        return raw[anchor_index + len(anchor) :].strip(" :")

    @staticmethod
    def _extract_two_expressions(raw: str, prefix: str, separator: str) -> tuple[str, str]:
        body = re.sub(re.escape(prefix), "", raw, flags=re.IGNORECASE).strip(" :")
        pieces = re.split(rf"\s+{re.escape(separator)}\s+", body, maxsplit=1, flags=re.IGNORECASE)
        if len(pieces) != 2:
            raise ValueError(f"Expected two expressions separated by '{separator}'.")
        return pieces[0].strip(), pieces[1].strip()

    @staticmethod
    def _extract_number_after(query: str, anchors: tuple[str, ...], default: float | int | None = None) -> float | int:
        for anchor in sorted(anchors, key=len, reverse=True):
            pattern = rf"\b{re.escape(anchor)}\b\s*(?:=|is|:|to)?\s*(-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?)"
            match = re.search(pattern, query)
            if match:
                value = float(match.group(1))
                return int(value) if value.is_integer() else value

        if default is not None:
            return default

        raise ValueError(f"Could not extract number after anchors {anchors}.")

    @staticmethod
    def _parse_limit_target(query: str) -> tuple[str, Any]:
        match = re.search(r"as\s+([a-zA-Z]+)\s+(?:to|->)\s+([a-zA-Z0-9\.\-\+]+)", query)
        if not match:
            raise ValueError("Limit query must specify target like 'as x to 0'.")

        variable = match.group(1)
        target_text = match.group(2)

        if target_text in {"infinity", "inf", "oo"}:
            target: Any = sp.oo
        elif target_text in {"-infinity", "-inf", "-oo"}:
            target = -sp.oo
        else:
            target = float(target_text)
            if target.is_integer():
                target = int(target)

        return variable, target

    @staticmethod
    def _extract_symbol_after(query: str, anchors: tuple[str, ...], default: str = "x") -> str:
        for anchor in sorted(anchors, key=len, reverse=True):
            match = re.search(rf"\b{re.escape(anchor)}\b\s+([a-zA-Z]\w*)", query)
            if match:
                return match.group(1)
        return default

    @staticmethod
    def _extract_symbols_after(query: str, anchors: tuple[str, ...], default: list[str] | None = None) -> list[str]:
        for anchor in sorted(anchors, key=len, reverse=True):
            match = re.search(rf"\b{re.escape(anchor)}\b\s+((?:[a-zA-Z]\w*\s*)+)", query)
            if match:
                return re.findall(r"[a-zA-Z]\w*", match.group(1))
        return default or ["x"]

    @staticmethod
    def _extract_matrix_after(raw: str, phrase: str) -> list[list[Any]]:
        low = raw.lower()
        idx = low.find(phrase)
        if idx == -1:
            raise ValueError(f"Could not find matrix phrase: {phrase}")

        body = raw[idx + len(phrase):]
        rows = [row.strip() for row in body.split(";") if row.strip()]
        matrix = []

        for row in rows:
            values = [sp.Rational(value) for value in re.findall(r"-?\d+(?:/\d+)?(?:\.\d+)?", row)]
            if values:
                matrix.append(values)

        if not matrix:
            raise ValueError("No matrix values found.")

        return matrix

    @staticmethod
    def _extract_polynomials_after(raw: str, phrase: str) -> list[str]:
        low = raw.lower()
        idx = low.find(phrase.lower())
        if idx == -1:
            raise ValueError(f"Could not find polynomial phrase: {phrase}")

        body = raw[idx + len(phrase):]
        body = re.split(r"\s+variables\s+", body, maxsplit=1, flags=re.IGNORECASE)[0]
        polynomials = [item.strip() for item in body.split(",") if item.strip()]

        if not polynomials:
            raise ValueError("No polynomials found.")

        return polynomials

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "computer algebra": "computer_algebra",
            "symbolic": "symbolic_computation",
            "simplify": "simplification",
            "expand": "expansion",
            "factor": "factorization",
            "solve": "symbolic_solving",
            "polynomial": "polynomial_algebra",
            "rational": "rational_expression",
            "derivative": "symbolic_calculus",
            "integral": "symbolic_calculus",
            "matrix": "symbolic_matrix_algebra",
            "determinant": "determinant",
            "eigenvalues": "eigenvalues",
            "resultant": "resultant",
            "groebner": "groebner_basis",
        }

        for key, value in mapping.items():
            if key in query:
                return value

        return "computer_algebra"
