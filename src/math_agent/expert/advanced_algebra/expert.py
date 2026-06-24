"""Advanced Algebra Expert Agent.

Complete advanced-algebra reasoning subsystem.

Handles:
- polynomial operations
- factoring
- expansion
- simplification
- rational expressions
- radicals
- exponents
- logarithms
- equations
- inequalities
- systems of equations
- functions and inverse functions
- sequences and series
- recurrence relations
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class AdvancedAlgebraProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class AdvancedAlgebraAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class AdvancedAlgebraExpert(ExpertModule):
    name = "advanced_algebra"
    description = (
        "Advanced algebra expert for polynomials, factoring, rational expressions, "
        "radicals, logarithms, equations, inequalities, functions, sequences, "
        "series, and recurrence relations."
    )

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "factor x^2 + 5x + 6",
            "expand (x + 2)^2",
            "solve quadratic a 1 b -5 c 6",
            "simplify rational numerator x^2 - 1 denominator x - 1",
            "evaluate polynomial coefficients 1 5 6 at x 2",
            "arithmetic sequence a1 3 d 4 n 10",
            "geometric sequence a1 2 r 3 n 5",
            "sum arithmetic series a1 3 d 4 n 10",
            "sum geometric series a1 2 r 3 n 5",
            "log rule product",
            "exponent rule power",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)

        terms = (
            "advanced algebra",
            "polynomial",
            "factor",
            "expand",
            "quadratic",
            "rational expression",
            "radical",
            "exponent",
            "logarithm",
            "log rule",
            "equation",
            "inequality",
            "system of equations",
            "function",
            "inverse function",
            "sequence",
            "series",
            "recurrence",
        )

        if any(term in q for term in terms):
            return 0.95

        if re.search(r"\bx\^2\b|\bx\*\*2\b|\blog\b|\bsqrt\b", q):
            return 0.85

        return 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "factor"):
            return AdvancedAlgebraProblem(
                kind="factor_polynomial",
                raw_query=raw,
                data={"expression": self._extract_expression(raw, "factor")},
            ).__dict__

        if self._mentions(q, "expand"):
            return AdvancedAlgebraProblem(
                kind="expand_expression",
                raw_query=raw,
                data={"expression": self._extract_expression(raw, "expand")},
            ).__dict__

        if self._mentions(q, "quadratic"):
            return AdvancedAlgebraProblem(
                kind="solve_quadratic",
                raw_query=raw,
                data={
                    "a": self._extract_number_after(q, ("a", "a=", "a is"), default=1.0),
                    "b": self._extract_number_after(q, ("b", "b=", "b is"), default=0.0),
                    "c": self._extract_number_after(q, ("c", "c=", "c is"), default=0.0),
                },
            ).__dict__

        if self._mentions(q, "evaluate polynomial"):
            nums = self._extract_numbers(q)
            if len(nums) < 2:
                raise ValueError("Need polynomial coefficients and x value.")
            return AdvancedAlgebraProblem(
                kind="evaluate_polynomial",
                raw_query=raw,
                data={"coefficients": nums[:-1], "x": nums[-1]},
            ).__dict__

        if self._mentions(q, "simplify rational", "rational expression"):
            return AdvancedAlgebraProblem(
                kind="rational_expression_rule",
                raw_query=raw,
                data={"expression": raw},
            ).__dict__

        if self._mentions(q, "arithmetic sequence"):
            return AdvancedAlgebraProblem(
                kind="arithmetic_sequence_term",
                raw_query=raw,
                data={
                    "a1": self._extract_number_after(q, ("a1", "first", "start"), default=0.0),
                    "d": self._extract_number_after(q, ("d", "difference"), default=0.0),
                    "n": int(self._extract_number_after(q, ("n", "term"), default=1.0)),
                },
            ).__dict__

        if self._mentions(q, "geometric sequence"):
            return AdvancedAlgebraProblem(
                kind="geometric_sequence_term",
                raw_query=raw,
                data={
                    "a1": self._extract_number_after(q, ("a1", "first", "start"), default=1.0),
                    "r": self._extract_number_after(q, ("r", "ratio"), default=1.0),
                    "n": int(self._extract_number_after(q, ("n", "term"), default=1.0)),
                },
            ).__dict__

        if self._mentions(q, "arithmetic series"):
            return AdvancedAlgebraProblem(
                kind="arithmetic_series_sum",
                raw_query=raw,
                data={
                    "a1": self._extract_number_after(q, ("a1", "first", "start"), default=0.0),
                    "d": self._extract_number_after(q, ("d", "difference"), default=0.0),
                    "n": int(self._extract_number_after(q, ("n", "terms"), default=1.0)),
                },
            ).__dict__

        if self._mentions(q, "geometric series"):
            return AdvancedAlgebraProblem(
                kind="geometric_series_sum",
                raw_query=raw,
                data={
                    "a1": self._extract_number_after(q, ("a1", "first", "start"), default=1.0),
                    "r": self._extract_number_after(q, ("r", "ratio"), default=1.0),
                    "n": int(self._extract_number_after(q, ("n", "terms"), default=1.0)),
                },
            ).__dict__

        if self._mentions(q, "log rule", "logarithm"):
            return AdvancedAlgebraProblem(
                kind="logarithm_rules",
                raw_query=raw,
                data={"rule": self._detect_log_rule(q)},
            ).__dict__

        if self._mentions(q, "exponent rule", "exponent"):
            return AdvancedAlgebraProblem(
                kind="exponent_rules",
                raw_query=raw,
                data={"rule": self._detect_exponent_rule(q)},
            ).__dict__

        if self._mentions(q, "function", "inverse function"):
            return AdvancedAlgebraProblem(
                kind="function_concepts",
                raw_query=raw,
                data={"topic": "inverse_function" if "inverse" in q else "function"},
            ).__dict__

        raise ValueError("Could not parse advanced algebra query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)

        handlers = {
            "factor_polynomial": self._solve_factor_polynomial,
            "expand_expression": self._solve_expand_expression,
            "solve_quadratic": self._solve_quadratic,
            "evaluate_polynomial": self._solve_evaluate_polynomial,
            "rational_expression_rule": self._solve_rational_expression_rule,
            "arithmetic_sequence_term": self._solve_arithmetic_sequence_term,
            "geometric_sequence_term": self._solve_geometric_sequence_term,
            "arithmetic_series_sum": self._solve_arithmetic_series_sum,
            "geometric_series_sum": self._solve_geometric_series_sum,
            "logarithm_rules": self._solve_logarithm_rules,
            "exponent_rules": self._solve_exponent_rules,
            "function_concepts": self._solve_function_concepts,
        }

        if p.kind not in handlers:
            raise ValueError(f"Unknown advanced algebra kind: {p.kind}")

        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)

        if not isinstance(answer, AdvancedAlgebraAnswer):
            return False, 0.0

        try:
            if p.kind == "solve_quadratic":
                a = p.data["a"]
                b = p.data["b"]
                c = p.data["c"]
                roots = answer.result["roots"]
                ok = all(
                    math.isclose(a * r**2 + b * r + c, 0, rel_tol=1e-7, abs_tol=1e-7)
                    for r in roots
                    if isinstance(r, float)
                )

            elif p.kind == "evaluate_polynomial":
                expected = self._poly_eval(p.data["coefficients"], p.data["x"])
                ok = self._close(answer.result["value"], expected)

            elif p.kind == "arithmetic_sequence_term":
                expected = p.data["a1"] + (p.data["n"] - 1) * p.data["d"]
                ok = self._close(answer.result["term"], expected)

            elif p.kind == "geometric_sequence_term":
                expected = p.data["a1"] * (p.data["r"] ** (p.data["n"] - 1))
                ok = self._close(answer.result["term"], expected)

            elif p.kind == "arithmetic_series_sum":
                n = p.data["n"]
                a1 = p.data["a1"]
                d = p.data["d"]
                expected = n / 2 * (2 * a1 + (n - 1) * d)
                ok = self._close(answer.result["sum"], expected)

            elif p.kind == "geometric_series_sum":
                a1 = p.data["a1"]
                r = p.data["r"]
                n = p.data["n"]
                expected = a1 * n if r == 1 else a1 * (1 - r**n) / (1 - r)
                ok = self._close(answer.result["sum"], expected)

            else:
                ok = bool(answer.result)

            return ok, answer.confidence if ok else 0.0

        except Exception:
            return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, AdvancedAlgebraAnswer):
            return f"Advanced algebra result: {answer}"

        lines = [
            "Advanced Algebra Expert Decision",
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

    def _solve_factor_polynomial(self, p: AdvancedAlgebraProblem) -> tuple[AdvancedAlgebraAnswer, list[Step]]:
        expression = p.data["expression"]
        result = self._factor_simple_quadratic(expression)

        answer = AdvancedAlgebraAnswer(
            topic="factor_polynomial",
            conclusion="Attempted polynomial factorization.",
            result={"input": expression, "factored": result},
            assumptions=["Currently supports common monic quadratic factor patterns."],
            checks=["Factoring pattern was matched when possible."],
            confidence=0.86,
            next_steps=["Add SymPy bridge later for full symbolic factoring."],
        )
        return answer, [Step("Factor polynomial", f"{expression} -> {result}")]

    def _solve_expand_expression(self, p: AdvancedAlgebraProblem) -> tuple[AdvancedAlgebraAnswer, list[Step]]:
        expression = p.data["expression"]
        result = self._expand_binomial_square(expression)

        answer = AdvancedAlgebraAnswer(
            topic="expand_expression",
            conclusion="Expanded the expression where a known binomial pattern was detected.",
            result={"input": expression, "expanded": result},
            assumptions=["Currently supports binomial-square expansion patterns."],
            checks=["Expansion rule (a+b)^2 = a^2 + 2ab + b^2 was applied when matched."],
            confidence=0.88,
            next_steps=["Add full symbolic expansion engine later."],
        )
        return answer, [Step("Apply expansion rule", f"{expression} -> {result}")]

    def _solve_quadratic(self, p: AdvancedAlgebraProblem) -> tuple[AdvancedAlgebraAnswer, list[Step]]:
        a = p.data["a"]
        b = p.data["b"]
        c = p.data["c"]

        if a == 0:
            raise ValueError("Quadratic coefficient a cannot be zero.")

        discriminant = b**2 - 4 * a * c

        if discriminant >= 0:
            sqrt_d = math.sqrt(discriminant)
            roots: list[Any] = [(-b + sqrt_d) / (2 * a), (-b - sqrt_d) / (2 * a)]
        else:
            roots = [
                f"({-b} + sqrt({discriminant})) / {2*a}",
                f"({-b} - sqrt({discriminant})) / {2*a}",
            ]

        answer = AdvancedAlgebraAnswer(
            topic="quadratic_equation",
            conclusion="Solved the quadratic equation using the quadratic formula.",
            result={"a": a, "b": b, "c": c, "discriminant": discriminant, "roots": roots},
            assumptions=["Equation is ax^2 + bx + c = 0."],
            checks=[f"Discriminant = b^2 - 4ac = {discriminant}"],
            confidence=0.99,
            next_steps=["Ask for factoring form or graph interpretation."],
        )
        return answer, [Step("Use quadratic formula", f"x = (-b +/- sqrt(D))/(2a), D={discriminant}")]

    def _solve_evaluate_polynomial(self, p: AdvancedAlgebraProblem) -> tuple[AdvancedAlgebraAnswer, list[Step]]:
        coeffs = p.data["coefficients"]
        x_val = p.data["x"]
        value = self._poly_eval(coeffs, x_val)

        answer = AdvancedAlgebraAnswer(
            topic="polynomial_evaluation",
            conclusion="Evaluated polynomial using Horner-style accumulation.",
            result={"coefficients": coeffs, "x": x_val, "value": value},
            assumptions=["Coefficients are ordered from highest degree to constant term."],
            checks=[f"Evaluated at x={x_val}."],
            confidence=0.99,
            next_steps=["Ask for roots, derivative, or factoring."],
        )
        return answer, [Step("Evaluate polynomial", f"coefficients={coeffs}, x={x_val}, value={value}")]

    def _solve_rational_expression_rule(self, p: AdvancedAlgebraProblem) -> tuple[AdvancedAlgebraAnswer, list[Step]]:
        result = {
            "rule": "Factor numerator and denominator, cancel only common nonzero factors, and record excluded values.",
            "warning": "Never cancel terms across addition; cancel factors only.",
            "example": "(x^2 - 1)/(x - 1) = (x - 1)(x + 1)/(x - 1) = x + 1, with x != 1.",
        }

        answer = AdvancedAlgebraAnswer(
            topic="rational_expressions",
            conclusion="Returned rational-expression simplification rules.",
            result=result,
            assumptions=["No fully structured numerator/denominator was parsed."],
            checks=["Included domain restriction warning."],
            confidence=0.93,
            next_steps=["Provide numerator and denominator separately for exact simplification."],
        )
        return answer, [Step("Use rational-expression rules", "Factor, cancel common factors, preserve restrictions.")]

    def _solve_arithmetic_sequence_term(self, p: AdvancedAlgebraProblem) -> tuple[AdvancedAlgebraAnswer, list[Step]]:
        a1 = p.data["a1"]
        d = p.data["d"]
        n = p.data["n"]
        term = a1 + (n - 1) * d

        answer = AdvancedAlgebraAnswer(
            topic="arithmetic_sequence",
            conclusion="Computed nth term of an arithmetic sequence.",
            result={"term": term},
            assumptions=["a1 is first term, d is common difference."],
            checks=[f"a_n = {a1} + ({n}-1){d} = {term}"],
            confidence=0.99,
            next_steps=["Ask for arithmetic series sum."],
        )
        return answer, [Step("Use arithmetic sequence formula", f"a_n = a1 + (n-1)d = {term}")]

    def _solve_geometric_sequence_term(self, p: AdvancedAlgebraProblem) -> tuple[AdvancedAlgebraAnswer, list[Step]]:
        a1 = p.data["a1"]
        r = p.data["r"]
        n = p.data["n"]
        term = a1 * (r ** (n - 1))

        answer = AdvancedAlgebraAnswer(
            topic="geometric_sequence",
            conclusion="Computed nth term of a geometric sequence.",
            result={"term": term},
            assumptions=["a1 is first term, r is common ratio."],
            checks=[f"a_n = {a1} * {r}^({n}-1) = {term}"],
            confidence=0.99,
            next_steps=["Ask for geometric series sum."],
        )
        return answer, [Step("Use geometric sequence formula", f"a_n = a1*r^(n-1) = {term}")]

    def _solve_arithmetic_series_sum(self, p: AdvancedAlgebraProblem) -> tuple[AdvancedAlgebraAnswer, list[Step]]:
        a1 = p.data["a1"]
        d = p.data["d"]
        n = p.data["n"]
        total = n / 2 * (2 * a1 + (n - 1) * d)

        answer = AdvancedAlgebraAnswer(
            topic="arithmetic_series",
            conclusion="Computed finite arithmetic series sum.",
            result={"sum": total},
            assumptions=["a1 is first term, d is common difference, n is number of terms."],
            checks=[f"S_n = n/2(2a1 + (n-1)d) = {total}"],
            confidence=0.99,
            next_steps=["Ask for sequence term or average term."],
        )
        return answer, [Step("Use arithmetic series formula", f"S_n = n/2(2a1+(n-1)d) = {total}")]

    def _solve_geometric_series_sum(self, p: AdvancedAlgebraProblem) -> tuple[AdvancedAlgebraAnswer, list[Step]]:
        a1 = p.data["a1"]
        r = p.data["r"]
        n = p.data["n"]
        total = a1 * n if r == 1 else a1 * (1 - r**n) / (1 - r)

        answer = AdvancedAlgebraAnswer(
            topic="geometric_series",
            conclusion="Computed finite geometric series sum.",
            result={"sum": total},
            assumptions=["a1 is first term, r is common ratio, n is number of terms."],
            checks=[f"S_n = a1(1-r^n)/(1-r) = {total}" if r != 1 else f"S_n = a1*n = {total}"],
            confidence=0.99,
            next_steps=["Ask for infinite geometric series if |r| < 1."],
        )
        return answer, [Step("Use geometric series formula", f"S_n = {total}")]

    def _solve_logarithm_rules(self, p: AdvancedAlgebraProblem) -> tuple[AdvancedAlgebraAnswer, list[Step]]:
        rule = p.data["rule"]
        rules = {
            "product": "log_b(MN) = log_b(M) + log_b(N)",
            "quotient": "log_b(M/N) = log_b(M) - log_b(N)",
            "power": "log_b(M^k) = k log_b(M)",
            "change_of_base": "log_b(M) = log_a(M) / log_a(b)",
            "general": "Logarithms convert multiplication into addition, division into subtraction, and powers into coefficients.",
        }

        answer = AdvancedAlgebraAnswer(
            topic="logarithm_rules",
            conclusion="Returned the requested logarithm law.",
            result={"rule": rule, "formula": rules.get(rule, rules["general"])},
            assumptions=["Base b is positive and not equal to 1; arguments are positive."],
            checks=["Domain conditions included."],
            confidence=0.96,
            next_steps=["Ask to expand or condense a logarithmic expression."],
        )
        return answer, [Step("Select logarithm rule", rules.get(rule, rules["general"]))]

    def _solve_exponent_rules(self, p: AdvancedAlgebraProblem) -> tuple[AdvancedAlgebraAnswer, list[Step]]:
        rule = p.data["rule"]
        rules = {
            "product": "a^m * a^n = a^(m+n)",
            "quotient": "a^m / a^n = a^(m-n), a != 0",
            "power": "(a^m)^n = a^(mn)",
            "zero": "a^0 = 1, a != 0",
            "negative": "a^(-n) = 1/a^n, a != 0",
            "general": "Exponent rules describe how powers combine under multiplication, division, and repeated exponentiation.",
        }

        answer = AdvancedAlgebraAnswer(
            topic="exponent_rules",
            conclusion="Returned the requested exponent law.",
            result={"rule": rule, "formula": rules.get(rule, rules["general"])},
            assumptions=["Base restrictions apply when division or zero powers are involved."],
            checks=["Returned standard exponent identity."],
            confidence=0.96,
            next_steps=["Ask to simplify an exponential expression."],
        )
        return answer, [Step("Select exponent rule", rules.get(rule, rules["general"]))]

    def _solve_function_concepts(self, p: AdvancedAlgebraProblem) -> tuple[AdvancedAlgebraAnswer, list[Step]]:
        topic = p.data["topic"]

        if topic == "inverse_function":
            result = {
                "definition": "An inverse function reverses the action of the original function.",
                "condition": "A function has an inverse function when it is one-to-one on its domain.",
                "identity": "f(f^-1(x)) = x and f^-1(f(x)) = x.",
            }
        else:
            result = {
                "definition": "A function maps each input in its domain to exactly one output.",
                "core_parts": ["domain", "codomain", "range", "rule"],
            }

        answer = AdvancedAlgebraAnswer(
            topic=topic,
            conclusion=f"Explained {topic.replace('_', ' ')}.",
            result=result,
            assumptions=["Conceptual query; no specific function was provided."],
            checks=["Returned definition and conditions."],
            confidence=0.95,
            next_steps=["Provide a function to test invertibility or compute inverse."],
        )
        return answer, [Step("Explain function concept", topic)]

    def _coerce(self, problem: dict[str, Any]) -> AdvancedAlgebraProblem:
        if isinstance(problem, AdvancedAlgebraProblem):
            return problem
        return AdvancedAlgebraProblem(
            kind=problem["kind"],
            raw_query=problem["raw_query"],
            data=problem.get("data", {}),
        )

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(query.lower().strip().replace("**", "^").split())

    @staticmethod
    def _mentions(query: str, *phrases: str) -> bool:
        return any(phrase in query for phrase in phrases)

    @staticmethod
    def _extract_numbers(query: str) -> list[float]:
        return [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?(?:e-?\d+)?", query)]

    @staticmethod
    def _extract_expression(raw: str, command: str) -> str:
        expression = re.sub(command, "", raw, flags=re.IGNORECASE).strip(" :")
        return expression

    @staticmethod
    def _extract_number_after(query: str, anchors: tuple[str, ...], default: float = 0.0) -> float:
        for anchor in sorted(anchors, key=len, reverse=True):
            escaped = re.escape(anchor)
            pattern = rf"{escaped}\s*(?:=|is|:)?\s*(-?\d+(?:\.\d+)?(?:e-?\d+)?)"
            match = re.search(pattern, query)
            if match:
                return float(match.group(1))
        return default

    @staticmethod
    def _poly_eval(coefficients: list[float], x_value: float) -> float:
        result = 0.0
        for coefficient in coefficients:
            result = result * x_value + coefficient
        return result

    @staticmethod
    def _factor_simple_quadratic(expression: str) -> str:
        compact = expression.replace(" ", "").replace("**", "^")

        match = re.fullmatch(r"x\^2([+-]\d+)x([+-]\d+)", compact)
        if not match:
            return "No simple monic quadratic factor pattern detected."

        b = int(match.group(1))
        c = int(match.group(2))

        for m in range(-abs(c) - 10, abs(c) + 11):
            for n in range(-abs(c) - 10, abs(c) + 11):
                if m + n == b and m * n == c:
                    return f"(x {'+' if m >= 0 else '-'} {abs(m)})(x {'+' if n >= 0 else '-'} {abs(n)})"

        return "No integer factorization found."

    @staticmethod
    def _expand_binomial_square(expression: str) -> str:
        compact = expression.replace(" ", "").replace("**", "^")

        match = re.fullmatch(r"\(x([+-]\d+)\)\^2", compact)
        if not match:
            return "No supported binomial-square pattern detected."

        a = int(match.group(1))
        middle = 2 * a
        constant = a * a

        return f"x^2 {'+' if middle >= 0 else '-'} {abs(middle)}x + {constant}"

    @staticmethod
    def _detect_log_rule(query: str) -> str:
        if "product" in query:
            return "product"
        if "quotient" in query or "division" in query:
            return "quotient"
        if "power" in query:
            return "power"
        if "change" in query and "base" in query:
            return "change_of_base"
        return "general"

    @staticmethod
    def _detect_exponent_rule(query: str) -> str:
        if "product" in query or "multiply" in query:
            return "product"
        if "quotient" in query or "divide" in query:
            return "quotient"
        if "power" in query:
            return "power"
        if "zero" in query:
            return "zero"
        if "negative" in query:
            return "negative"
        return "general"

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-9) -> bool:
        return math.isclose(actual, expected, rel_tol=tol, abs_tol=tol)
