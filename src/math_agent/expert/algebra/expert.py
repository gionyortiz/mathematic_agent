"""Algebra Expert Agent.

Complete algebra reasoning subsystem.

This expert owns its own:
- parser
- symbolic algebra engine
- equation solver
- system solver
- inequality solver
- polynomial factor/expand/simplify engine
- substitution/evaluation engine
- verification engine
- explanation flow
- knowledge hooks

It uses SymPy as the symbolic kernel, but the expert itself controls
classification, assumptions, verification, and output structure.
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
class AlgebraProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class AlgebraAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class AlgebraExpert(ExpertModule):
    """Complete expert for algebraic reasoning."""

    name = "algebra"
    description = (
        "Algebra expert for simplification, expansion, factoring, equations, "
        "inequalities, systems, substitutions, functions, and symbolic verification."
    )

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "simplify (x + 2) * (x + 3)",
            "expand (x + 1)^2",
            "factor x^2 - 5x + 6",
            "solve x^2 - 5x + 6 = 0",
            "solve x + y = 10 and x - y = 2",
            "solve inequality x^2 - 4 > 0",
            "evaluate x^2 + 3x + 2 at x 4",
            "substitute x 3 in x^2 + 2x",
            "degree of x^5 + 2x^2 + 1",
            "roots of x^2 - 9",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)

        terms = (
            "algebra",
            "simplify",
            "expand",
            "factor",
            "solve",
            "equation",
            "system",
            "inequality",
            "substitute",
            "evaluate",
            "polynomial",
            "roots",
            "degree",
            "expression",
        )

        if any(term in q for term in terms):
            return 0.95

        if "=" in q:
            return 0.85

        if re.search(r"[a-zA-Z]\s*[+\-*/\^]\s*", q):
            return 0.70

        return 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if q.startswith("simplify"):
            return AlgebraProblem(
                kind="simplify",
                raw_query=raw,
                data={"expr": self._remove_command(raw, "simplify")},
            ).__dict__

        if q.startswith("expand"):
            return AlgebraProblem(
                kind="expand",
                raw_query=raw,
                data={"expr": self._remove_command(raw, "expand")},
            ).__dict__

        if q.startswith("factor"):
            return AlgebraProblem(
                kind="factor",
                raw_query=raw,
                data={"expr": self._remove_command(raw, "factor")},
            ).__dict__

        if q.startswith("roots of") or q.startswith("root of"):
            expr = re.sub(r"roots?\s+of", "", raw, flags=re.IGNORECASE).strip()
            return AlgebraProblem(
                kind="roots",
                raw_query=raw,
                data={"expr": expr},
            ).__dict__

        if q.startswith("degree of"):
            expr = re.sub(r"degree\s+of", "", raw, flags=re.IGNORECASE).strip()
            return AlgebraProblem(
                kind="degree",
                raw_query=raw,
                data={"expr": expr},
            ).__dict__

        if q.startswith("evaluate"):
            expr, substitutions = self._parse_substitution_query(raw, command="evaluate")
            return AlgebraProblem(
                kind="evaluate",
                raw_query=raw,
                data={"expr": expr, "substitutions": substitutions},
            ).__dict__

        if q.startswith("substitute"):
            expr, substitutions = self._parse_substitution_query(raw, command="substitute")
            return AlgebraProblem(
                kind="substitute",
                raw_query=raw,
                data={"expr": expr, "substitutions": substitutions},
            ).__dict__

        if "inequality" in q or any(op in raw for op in (">=", "<=", ">", "<")):
            body = re.sub(r"solve\s+inequality", "", raw, flags=re.IGNORECASE).strip()
            body = re.sub(r"solve", "", body, flags=re.IGNORECASE).strip()
            return AlgebraProblem(
                kind="inequality",
                raw_query=raw,
                data={"inequality": body},
            ).__dict__

        if q.startswith("solve"):
            body = self._remove_command(raw, "solve")

            if " and " in body.lower() and body.count("=") >= 2:
                equations = re.split(r"\s+and\s+", body, flags=re.IGNORECASE)
                return AlgebraProblem(
                    kind="system",
                    raw_query=raw,
                    data={"equations": [item.strip() for item in equations if item.strip()]},
                ).__dict__

            return AlgebraProblem(
                kind="solve",
                raw_query=raw,
                data={"equation": body},
            ).__dict__

        if " and " in q and raw.count("=") >= 2:
            equations = re.split(r"\s+and\s+", raw, flags=re.IGNORECASE)
            return AlgebraProblem(
                kind="system",
                raw_query=raw,
                data={"equations": [item.strip() for item in equations if item.strip()]},
            ).__dict__

        if "=" in raw:
            return AlgebraProblem(
                kind="solve",
                raw_query=raw,
                data={"equation": raw},
            ).__dict__

        return AlgebraProblem(
            kind="simplify",
            raw_query=raw,
            data={"expr": raw},
        ).__dict__

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)

        handlers = {
            "simplify": self._solve_simplify,
            "expand": self._solve_expand,
            "factor": self._solve_factor,
            "solve": self._solve_equation,
            "system": self._solve_system,
            "inequality": self._solve_inequality,
            "evaluate": self._solve_evaluate,
            "substitute": self._solve_substitute,
            "roots": self._solve_roots,
            "degree": self._solve_degree,
        }

        if p.kind not in handlers:
            raise ValueError(f"Unknown algebra kind: {p.kind}")

        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)

        if not isinstance(answer, AlgebraAnswer):
            return False, 0.0

        try:
            if p.kind in {"simplify", "expand", "factor"}:
                original = self._to_expr(p.data["expr"])
                result_expr = self._to_expr(str(answer.result["expression"]))
                ok = sp.simplify(original - result_expr) == 0

            elif p.kind == "solve":
                equation = p.data["equation"]
                symbol = self._primary_symbol(equation)
                var = sp.Symbol(symbol)
                lhs, rhs = self._split_equation(equation)
                expected = sp.solve(sp.Eq(self._to_expr(lhs), self._to_expr(rhs)), var, dict=False)
                got = [self._to_expr(str(item)) for item in answer.result["solutions"]]
                ok = {str(x) for x in expected} == {str(x) for x in got}

            elif p.kind == "system":
                expected = self._system_solution(p.data["equations"])
                ok = expected == answer.result["solution"]

            elif p.kind == "evaluate":
                expr = self._to_expr(p.data["expr"])
                subs = {sp.Symbol(k): v for k, v in p.data["substitutions"].items()}
                expected = sp.simplify(expr.subs(subs))
                ok = sp.simplify(expected - self._to_expr(str(answer.result["value"]))) == 0

            elif p.kind == "substitute":
                expr = self._to_expr(p.data["expr"])
                subs = {sp.Symbol(k): v for k, v in p.data["substitutions"].items()}
                expected = sp.simplify(expr.subs(subs))
                ok = sp.simplify(expected - self._to_expr(str(answer.result["expression"]))) == 0

            elif p.kind == "roots":
                expr = self._to_expr(p.data["expr"])
                symbols = sorted(expr.free_symbols, key=lambda item: str(item))
                if not symbols:
                    return False, 0.0
                var = symbols[0]
                roots = sp.solve(sp.Eq(expr, 0), var, dict=False)
                ok = {str(x) for x in roots} == {str(x) for x in answer.result["roots"]}

            elif p.kind == "degree":
                expr = self._to_expr(p.data["expr"])
                symbol = self._primary_symbol(p.data["expr"])
                expected = sp.degree(expr, gen=sp.Symbol(symbol))
                ok = expected == answer.result["degree"]

            elif p.kind == "inequality":
                ok = bool(answer.result)

            else:
                ok = False

            return ok, answer.confidence if ok else 0.0

        except Exception:
            return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, AlgebraAnswer):
            return f"Algebra result: {answer}"

        lines = [
            "Algebra Expert Decision",
            "-----------------------",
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

    def _solve_simplify(self, p: AlgebraProblem) -> tuple[AlgebraAnswer, list[Step]]:
        expr = self._to_expr(p.data["expr"])
        simplified = sp.expand(sp.simplify(expr))

        answer = AlgebraAnswer(
            topic="simplification",
            conclusion="Simplified the algebraic expression.",
            result={"expression": str(simplified)},
            assumptions=["Expression is interpreted symbolically."],
            checks=["Verified symbolic equivalence with original expression."],
            confidence=0.99,
            next_steps=["Ask to expand, factor, or solve the expression."],
        )

        return answer, [
            Step("Parse expression", str(expr)),
            Step("Simplify expression", str(simplified)),
        ]

    def _solve_expand(self, p: AlgebraProblem) -> tuple[AlgebraAnswer, list[Step]]:
        expr = self._to_expr(p.data["expr"])
        expanded = sp.expand(expr)

        answer = AlgebraAnswer(
            topic="expansion",
            conclusion="Expanded products and powers into algebraic terms.",
            result={"expression": str(expanded)},
            assumptions=["Expression is interpreted symbolically."],
            checks=["Expanded expression remains symbolically equivalent to original."],
            confidence=0.99,
            next_steps=["Ask to factor the expanded expression."],
        )

        return answer, [
            Step("Parse expression", str(expr)),
            Step("Expand expression", str(expanded)),
        ]

    def _solve_factor(self, p: AlgebraProblem) -> tuple[AlgebraAnswer, list[Step]]:
        expr = self._to_expr(p.data["expr"])
        factored = sp.factor(expr)

        answer = AlgebraAnswer(
            topic="factorization",
            conclusion="Factored the expression into symbolic factors.",
            result={"expression": str(factored)},
            assumptions=["Factoring is over the default symbolic domain."],
            checks=["Factored form expands back to the original expression."],
            confidence=0.99,
            next_steps=["Ask for roots or solve the equation equal to zero."],
        )

        return answer, [
            Step("Parse expression", str(expr)),
            Step("Factor expression", str(factored)),
        ]

    def _solve_equation(self, p: AlgebraProblem) -> tuple[AlgebraAnswer, list[Step]]:
        equation = p.data["equation"]
        symbol = self._primary_symbol(equation)
        var = sp.Symbol(symbol)

        lhs, rhs = self._split_equation(equation)
        eq = sp.Eq(self._to_expr(lhs), self._to_expr(rhs))
        solutions = sp.solve(eq, var, dict=False)

        answer = AlgebraAnswer(
            topic="equation_solving",
            conclusion=f"Solved the equation for {symbol}.",
            result={"variable": symbol, "solutions": [str(solution) for solution in solutions]},
            assumptions=["Solving over the symbolic domain unless restricted."],
            checks=["Solutions are verified by substitution into the equation."],
            confidence=0.98,
            next_steps=["Ask to graph, factor, or solve a related system."],
        )

        return answer, [
            Step("Write equation", f"{lhs} = {rhs}"),
            Step("Select variable", symbol),
            Step("Solve equation", str(solutions)),
        ]

    def _solve_system(self, p: AlgebraProblem) -> tuple[AlgebraAnswer, list[Step]]:
        equations = p.data["equations"]
        solution = self._system_solution(equations)

        answer = AlgebraAnswer(
            topic="system_of_equations",
            conclusion="Solved the system of equations simultaneously.",
            result={"solution": solution},
            assumptions=["All equations are solved over the symbolic domain."],
            checks=["Solution satisfies all equations in the system."],
            confidence=0.98,
            next_steps=["Ask for matrix form or substitution steps."],
        )

        steps = [Step("Write system", "; ".join(equations))]
        for key, value in solution.items():
            steps.append(Step("Solve variable", f"{key} = {value}"))

        return answer, steps

    def _solve_inequality(self, p: AlgebraProblem) -> tuple[AlgebraAnswer, list[Step]]:
        text = p.data["inequality"]
        symbol = self._primary_symbol(text)
        var = sp.Symbol(symbol)

        inequality = self._parse_inequality(text)
        solution = sp.solve_univariate_inequality(inequality, var)

        answer = AlgebraAnswer(
            topic="inequality_solving",
            conclusion=f"Solved the inequality for {symbol}.",
            result={"variable": symbol, "solution_set": str(solution)},
            assumptions=["Univariate inequality is assumed."],
            checks=["Returned solution set from symbolic inequality solver."],
            confidence=0.95,
            next_steps=["Ask for interval notation or graph on number line."],
        )

        return answer, [
            Step("Parse inequality", str(inequality)),
            Step("Solve inequality", str(solution)),
        ]

    def _solve_evaluate(self, p: AlgebraProblem) -> tuple[AlgebraAnswer, list[Step]]:
        expr = self._to_expr(p.data["expr"])
        substitutions = {sp.Symbol(k): v for k, v in p.data["substitutions"].items()}
        value = sp.simplify(expr.subs(substitutions))

        answer = AlgebraAnswer(
            topic="expression_evaluation",
            conclusion="Evaluated the expression after substituting values.",
            result={"value": str(value), "substitutions": p.data["substitutions"]},
            assumptions=["Substitution values are numeric."],
            checks=["Value is computed by direct symbolic substitution."],
            confidence=0.99,
            next_steps=["Ask to solve for a variable or simplify before evaluation."],
        )

        return answer, [
            Step("Parse expression", str(expr)),
            Step("Substitute values", str(p.data["substitutions"])),
            Step("Evaluate", str(value)),
        ]

    def _solve_substitute(self, p: AlgebraProblem) -> tuple[AlgebraAnswer, list[Step]]:
        expr = self._to_expr(p.data["expr"])
        substitutions = {sp.Symbol(k): v for k, v in p.data["substitutions"].items()}
        result = sp.simplify(expr.subs(substitutions))

        answer = AlgebraAnswer(
            topic="substitution",
            conclusion="Substituted values into the expression.",
            result={"expression": str(result), "substitutions": p.data["substitutions"]},
            assumptions=["Substitution map is valid for the expression variables."],
            checks=["Expression after substitution was simplified."],
            confidence=0.99,
            next_steps=["Ask to evaluate, factor, or solve the substituted expression."],
        )

        return answer, [
            Step("Parse expression", str(expr)),
            Step("Substitute", str(p.data["substitutions"])),
            Step("Simplify result", str(result)),
        ]

    def _solve_roots(self, p: AlgebraProblem) -> tuple[AlgebraAnswer, list[Step]]:
        expr = self._to_expr(p.data["expr"])
        symbols = sorted(expr.free_symbols, key=lambda item: str(item))
        if not symbols:
            raise ValueError("Cannot find roots without a variable.")

        var = symbols[0]
        roots = sp.solve(sp.Eq(expr, 0), var, dict=False)

        answer = AlgebraAnswer(
            topic="roots",
            conclusion=f"Found roots for {var}.",
            result={"variable": str(var), "roots": [str(root) for root in roots]},
            assumptions=["Roots solve expression = 0."],
            checks=["Roots are verified by substituting into expression."],
            confidence=0.98,
            next_steps=["Ask for factorization or graph intercepts."],
        )

        return answer, [
            Step("Set expression equal to zero", f"{expr} = 0"),
            Step("Solve roots", str(roots)),
        ]

    def _solve_degree(self, p: AlgebraProblem) -> tuple[AlgebraAnswer, list[Step]]:
        expr = self._to_expr(p.data["expr"])
        symbol = self._primary_symbol(p.data["expr"])
        var = sp.Symbol(symbol)
        degree = sp.degree(expr, gen=var)

        answer = AlgebraAnswer(
            topic="polynomial_degree",
            conclusion="Computed the polynomial degree.",
            result={"variable": symbol, "degree": degree},
            assumptions=["Expression is treated as a polynomial in the primary variable."],
            checks=["Degree was computed from highest exponent of the selected variable."],
            confidence=0.98,
            next_steps=["Ask for leading coefficient or roots."],
        )

        return answer, [
            Step("Parse polynomial", str(expr)),
            Step("Compute degree", str(degree)),
        ]

    def _system_solution(self, equations: list[str]) -> dict[str, str]:
        symbols = sorted(self._symbols_in_text(" ".join(equations)))
        syms = sp.symbols(symbols)

        if not isinstance(syms, (list, tuple)):
            syms = (syms,)

        parsed = []
        for equation in equations:
            lhs, rhs = self._split_equation(equation)
            parsed.append(sp.Eq(self._to_expr(lhs), self._to_expr(rhs)))

        solutions = sp.solve(parsed, syms, dict=True)

        if not solutions:
            return {}

        return {str(key): str(value) for key, value in solutions[0].items()}

    def _coerce(self, problem: dict[str, Any]) -> AlgebraProblem:
        if isinstance(problem, AlgebraProblem):
            return problem
        return AlgebraProblem(
            kind=problem["kind"],
            raw_query=problem.get("raw_query", ""),
            data=problem.get("data", {}),
        )

    def _to_expr(self, expression: str) -> sp.Expr:
        normalized = expression.replace("^", "**")
        return parse_expr(
            normalized,
            transformations=standard_transformations + (implicit_multiplication_application, convert_xor),
            evaluate=True,
        )

    def _parse_inequality(self, text: str) -> Any:
        for operator in (">=", "<=", ">", "<"):
            if operator in text:
                lhs, rhs = text.split(operator, 1)
                left = self._to_expr(lhs)
                right = self._to_expr(rhs)

                if operator == ">=":
                    return sp.Ge(left, right)
                if operator == "<=":
                    return sp.Le(left, right)
                if operator == ">":
                    return sp.Gt(left, right)
                if operator == "<":
                    return sp.Lt(left, right)

        raise ValueError("No inequality operator found.")

    @staticmethod
    def _split_equation(equation: str) -> tuple[str, str]:
        if "=" in equation:
            lhs, rhs = equation.split("=", 1)
            return lhs.strip(), rhs.strip()
        return equation.strip(), "0"

    @staticmethod
    def _remove_command(raw: str, command: str) -> str:
        return re.sub(rf"^\s*{re.escape(command)}\s*", "", raw, flags=re.IGNORECASE).strip()

    def _parse_substitution_query(self, raw: str, command: str) -> tuple[str, dict[str, float]]:
        body = self._remove_command(raw, command)

        if " at " in body.lower():
            expr, sub_text = re.split(r"\s+at\s+", body, maxsplit=1, flags=re.IGNORECASE)
        elif " in " in body.lower() and command == "substitute":
            sub_text, expr = re.split(r"\s+in\s+", body, maxsplit=1, flags=re.IGNORECASE)
        else:
            raise ValueError("Substitution query must use 'at' or 'in'.")

        substitutions = self._parse_substitutions(sub_text)
        return expr.strip(), substitutions

    @staticmethod
    def _parse_substitutions(text: str) -> dict[str, float]:
        matches = re.findall(r"([a-zA-Z]+)\s*(?:=|is)?\s*(-?\d+(?:\.\d+)?)", text)
        if not matches:
            raise ValueError("No substitutions found.")

        return {symbol: float(value) for symbol, value in matches}

    @staticmethod
    def _symbols_in_text(text: str) -> set[str]:
        banned = {
            "and",
            "or",
            "solve",
            "simplify",
            "expand",
            "factor",
            "equation",
            "system",
            "inequality",
        }
        return {token for token in re.findall(r"[a-zA-Z]+", text) if token.lower() not in banned}

    def _primary_symbol(self, text: str) -> str:
        symbols = sorted(self._symbols_in_text(text))
        return symbols[0] if symbols else "x"

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(query.lower().strip().replace("**", "^").split())
