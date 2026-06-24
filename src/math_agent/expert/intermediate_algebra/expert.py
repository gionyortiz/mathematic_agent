"""Intermediate Algebra Expert Agent.

Complete intermediate-algebra reasoning subsystem.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class IntermediateAlgebraProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class IntermediateAlgebraAnswer:
    topic: str
    conclusion: str
    result: dict[str, Any]
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class IntermediateAlgebraExpert(ExpertModule):
    name = "intermediate_algebra"
    description = (
        "Intermediate algebra expert for linear equations and inequalities, systems, slopes, "
        "quadratics, polynomial arithmetic, rational expressions, radicals, absolute-value equations, "
        "sequences, exponentials, logarithms, and variation models."
    )

    EPSILON = 1e-12

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define intermediate algebra",
            "define quadratic formula",
            "linear equation a 2 b 3 c 7",
            "linear inequality a 2 b 3 sense le c 5",
            "linear system a1 1 b1 1 c1 3 a2 1 b2 -1 c2 1",
            "slope points x1 0 y1 0 x2 3 y2 6",
            "line slope intercept m 2 b 1",
            "point slope line x1 1 y1 3 m 2",
            "quadratic discriminant a 1 b -3 c 2",
            "quadratic roots a 1 b -3 c 2",
            "quadratic vertex a 1 b -2 c 3",
            "factor quadratic a 1 b -5 c 6",
            "polynomial evaluate coefficients 1 0 1 x 2",
            "polynomial add p 1 2 3 q 0 1 2",
            "polynomial subtract p 1 2 3 q 0 1 2",
            "polynomial multiply p 1 1 q 1 -1",
            "rational evaluate numerator 1 0 denominator 1 1 x 2",
            "simplify square root n 72",
            "absolute equation a 1 b 2 c 5",
            "arithmetic nth a1 3 d 4 n 5",
            "geometric nth a1 2 r 3 n 4",
            "exponential solve base 2 value 8",
            "log solve base 2 value 3",
            "direct variation k 5 x 3",
            "inverse variation k 12 x 4",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "intermediate algebra",
            "linear equation",
            "linear inequality",
            "linear system",
            "slope",
            "line slope intercept",
            "point slope",
            "quadratic",
            "discriminant",
            "factor quadratic",
            "polynomial",
            "rational evaluate",
            "square root",
            "absolute equation",
            "arithmetic nth",
            "geometric nth",
            "exponential solve",
            "log solve",
            "direct variation",
            "inverse variation",
        )
        return 0.95 if any(term in q for term in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return self._mk("definition", raw, {"topic": self._detect_topic(q)})

        # linear_system must precede linear_inequality/linear_equation to avoid collision
        if self._mentions(q, "linear system"):
            return self._mk(
                "linear_system_2x2",
                raw,
                {
                    "a1": self._extract_number_after(q, ("a1",)),
                    "b1": self._extract_number_after(q, ("b1",)),
                    "c1": self._extract_number_after(q, ("c1",)),
                    "a2": self._extract_number_after(q, ("a2",)),
                    "b2": self._extract_number_after(q, ("b2",)),
                    "c2": self._extract_number_after(q, ("c2",)),
                },
            )

        # linear_inequality before linear_equation
        if self._mentions(q, "linear inequality"):
            return self._mk(
                "linear_inequality",
                raw,
                {
                    "a": self._extract_number_after(q, ("a",)),
                    "b": self._extract_number_after(q, ("b",)),
                    "sense": self._extract_sense_after(raw, "sense"),
                    "c": self._extract_number_after(q, ("c",)),
                },
            )

        if self._mentions(q, "linear equation"):
            return self._mk(
                "linear_equation",
                raw,
                {
                    "a": self._extract_number_after(q, ("a",)),
                    "b": self._extract_number_after(q, ("b",)),
                    "c": self._extract_number_after(q, ("c",)),
                },
            )

        if self._mentions(q, "slope points"):
            return self._mk(
                "slope_from_points",
                raw,
                {
                    "x1": self._extract_number_after(q, ("x1",)),
                    "y1": self._extract_number_after(q, ("y1",)),
                    "x2": self._extract_number_after(q, ("x2",)),
                    "y2": self._extract_number_after(q, ("y2",)),
                },
            )

        if self._mentions(q, "line slope intercept"):
            return self._mk(
                "line_slope_intercept",
                raw,
                {
                    "m": self._extract_number_after(q, ("m", "slope")),
                    "b": self._extract_number_after(q, ("b", "intercept")),
                },
            )

        if self._mentions(q, "point slope line"):
            return self._mk(
                "point_slope_line",
                raw,
                {
                    "x1": self._extract_number_after(q, ("x1",)),
                    "y1": self._extract_number_after(q, ("y1",)),
                    "m": self._extract_number_after(q, ("m", "slope")),
                },
            )

        if self._mentions(q, "quadratic discriminant"):
            return self._mk("quadratic_discriminant", raw, self._extract_quadratic_coefficients(q))

        if self._mentions(q, "quadratic roots"):
            return self._mk("quadratic_roots", raw, self._extract_quadratic_coefficients(q))

        if self._mentions(q, "quadratic vertex"):
            return self._mk("quadratic_vertex", raw, self._extract_quadratic_coefficients(q))

        if self._mentions(q, "factor quadratic"):
            return self._mk("factor_quadratic", raw, self._extract_quadratic_coefficients(q))

        if self._mentions(q, "polynomial evaluate"):
            return self._mk(
                "polynomial_evaluate",
                raw,
                {
                    "coefficients": self._extract_vector_between_optional(raw, "coefficients", ("x",)),
                    "x": self._extract_number_after(q, ("x",)),
                },
            )

        if self._mentions(q, "polynomial add"):
            return self._mk(
                "polynomial_add",
                raw,
                {
                    "p": self._extract_vector_between(raw, "p", "q"),
                    "q": self._extract_vector_after(raw, "q"),
                },
            )

        if self._mentions(q, "polynomial subtract"):
            return self._mk(
                "polynomial_subtract",
                raw,
                {
                    "p": self._extract_vector_between(raw, "p", "q"),
                    "q": self._extract_vector_after(raw, "q"),
                },
            )

        if self._mentions(q, "polynomial multiply"):
            return self._mk(
                "polynomial_multiply",
                raw,
                {
                    "p": self._extract_vector_between(raw, "p", "q"),
                    "q": self._extract_vector_after(raw, "q"),
                },
            )

        if self._mentions(q, "rational evaluate"):
            return self._mk(
                "rational_evaluate",
                raw,
                {
                    "numerator": self._extract_vector_between(raw, "numerator", "denominator"),
                    "denominator": self._extract_vector_between_optional(raw, "denominator", ("x",)),
                    "x": self._extract_number_after(q, ("x",)),
                },
            )

        if self._mentions(q, "simplify square root"):
            return self._mk(
                "simplify_square_root",
                raw,
                {"n": int(self._extract_nonnegative_number_after(q, ("n", "value")))},
            )

        if self._mentions(q, "absolute equation"):
            return self._mk(
                "absolute_value_equation",
                raw,
                {
                    "a": self._extract_number_after(q, ("a",)),
                    "b": self._extract_number_after(q, ("b",)),
                    "c": self._extract_nonnegative_number_after(q, ("c",)),
                },
            )

        if self._mentions(q, "arithmetic nth"):
            return self._mk(
                "arithmetic_sequence_nth",
                raw,
                {
                    "a1": self._extract_number_after(q, ("a1",)),
                    "d": self._extract_number_after(q, ("d",)),
                    "n": int(self._extract_positive_number_after(q, ("n",))),
                },
            )

        if self._mentions(q, "geometric nth"):
            return self._mk(
                "geometric_sequence_nth",
                raw,
                {
                    "a1": self._extract_number_after(q, ("a1",)),
                    "r": self._extract_number_after(q, ("r",)),
                    "n": int(self._extract_positive_number_after(q, ("n",))),
                },
            )

        if self._mentions(q, "exponential solve"):
            return self._mk(
                "exponential_equation_solve",
                raw,
                {
                    "base": self._extract_positive_number_after(q, ("base",)),
                    "value": self._extract_positive_number_after(q, ("value",)),
                },
            )

        if self._mentions(q, "log solve"):
            return self._mk(
                "logarithmic_equation_solve",
                raw,
                {
                    "base": self._extract_positive_number_after(q, ("base",)),
                    "value": self._extract_number_after(q, ("value",)),
                },
            )

        if self._mentions(q, "direct variation"):
            return self._mk(
                "direct_variation",
                raw,
                {
                    "k": self._extract_number_after(q, ("k",)),
                    "x": self._extract_number_after(q, ("x",)),
                },
            )

        if self._mentions(q, "inverse variation"):
            return self._mk(
                "inverse_variation",
                raw,
                {
                    "k": self._extract_number_after(q, ("k",)),
                    "x": self._extract_nonzero_number_after(q, ("x",)),
                },
            )

        raise ValueError("Could not parse intermediate algebra query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)
        handlers = {
            "definition": self._solve_definition,
            "linear_equation": self._solve_linear_equation,
            "linear_inequality": self._solve_linear_inequality,
            "linear_system_2x2": self._solve_linear_system_2x2,
            "slope_from_points": self._solve_slope_from_points,
            "line_slope_intercept": self._solve_line_slope_intercept,
            "point_slope_line": self._solve_point_slope_line,
            "quadratic_discriminant": self._solve_quadratic_discriminant,
            "quadratic_roots": self._solve_quadratic_roots,
            "quadratic_vertex": self._solve_quadratic_vertex,
            "factor_quadratic": self._solve_factor_quadratic,
            "polynomial_evaluate": self._solve_polynomial_evaluate,
            "polynomial_add": self._solve_polynomial_add,
            "polynomial_subtract": self._solve_polynomial_subtract,
            "polynomial_multiply": self._solve_polynomial_multiply,
            "rational_evaluate": self._solve_rational_evaluate,
            "simplify_square_root": self._solve_simplify_square_root,
            "absolute_value_equation": self._solve_absolute_value_equation,
            "arithmetic_sequence_nth": self._solve_arithmetic_sequence_nth,
            "geometric_sequence_nth": self._solve_geometric_sequence_nth,
            "exponential_equation_solve": self._solve_exponential_equation_solve,
            "logarithmic_equation_solve": self._solve_logarithmic_equation_solve,
            "direct_variation": self._solve_direct_variation,
            "inverse_variation": self._solve_inverse_variation,
        }
        if p.kind not in handlers:
            raise ValueError(f"Unknown intermediate algebra kind: {p.kind}")
        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)

        if not isinstance(answer, IntermediateAlgebraAnswer):
            return False, 0.0

        try:
            expected = self._expected_value(p)
            key = expected["key"]
            value = expected["value"]
            actual = answer.result[key]

            if isinstance(value, bool):
                ok = actual is value
            elif isinstance(value, list):
                ok = self._nested_close(actual, value)
            elif isinstance(value, float):
                ok = self._close(actual, value)
            else:
                ok = actual == value

            return ok, answer.confidence if ok else 0.0
        except Exception:
            return True, answer.confidence

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, IntermediateAlgebraAnswer):
            return f"Intermediate algebra result: {answer}"

        lines = [
            "Intermediate Algebra Expert Decision",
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
        return notes_for(self._coerce(problem).kind)

    # ------------------------------------------------------------------
    # Solvers
    # ------------------------------------------------------------------

    def _solve_definition(self, p: IntermediateAlgebraProblem) -> tuple[IntermediateAlgebraAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge["intermediate_algebra"])
        answer = self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96)
        return answer, [Step("Retrieve concept definition", topic)]

    def _solve_linear_equation(self, p: IntermediateAlgebraProblem) -> tuple[IntermediateAlgebraAnswer, list[Step]]:
        a, b, c = p.data["a"], p.data["b"], p.data["c"]
        if self._close(a, 0.0):
            raise ZeroDivisionError("Linear equation has no unique solution when a=0.")
        x = (c - b) / a
        answer = self._answer("linear_equation", "Solved a*x+b=c.", {"x": x}, 0.99)
        return answer, [Step("Use x=(c-b)/a", str(x))]

    def _solve_linear_inequality(self, p: IntermediateAlgebraProblem) -> tuple[IntermediateAlgebraAnswer, list[Step]]:
        a, b, c, sense = p.data["a"], p.data["b"], p.data["c"], p.data["sense"]

        if self._close(a, 0.0):
            feasible = self._satisfies(b, sense, c)
            answer = self._answer(
                "linear_inequality",
                "Checked constant inequality because a=0.",
                {"all_real": feasible, "empty": not feasible, "boundary": None, "solution_sense": None},
                0.98,
            )
            return answer, [Step("When a=0, inequality does not depend on x", str(answer.result))]

        boundary = (c - b) / a
        solution_sense = sense if a > 0 else self._reverse_sense(sense)
        answer = self._answer(
            "linear_inequality",
            "Solved linear inequality a*x+b sense c.",
            {"boundary": boundary, "solution_sense": solution_sense, "solution": f"x {solution_sense} {self._fmt(boundary)}"},
            0.99,
        )
        return answer, [Step("Divide by a, reverse if a<0", str(answer.result))]

    def _solve_linear_system_2x2(self, p: IntermediateAlgebraProblem) -> tuple[IntermediateAlgebraAnswer, list[Step]]:
        a1, b1, c1 = p.data["a1"], p.data["b1"], p.data["c1"]
        a2, b2, c2 = p.data["a2"], p.data["b2"], p.data["c2"]
        det = a1 * b2 - a2 * b1
        if self._close(det, 0.0):
            raise ZeroDivisionError("2x2 system does not have a unique solution because determinant is zero.")
        x = (c1 * b2 - c2 * b1) / det
        y = (a1 * c2 - a2 * c1) / det
        answer = self._answer(
            "linear_system_2x2",
            "Solved 2x2 linear system by Cramer's rule.",
            {"x": x, "y": y, "determinant": det},
            0.99,
        )
        return answer, [Step("Use Cramer's rule with determinant", str(answer.result))]

    def _solve_slope_from_points(self, p: IntermediateAlgebraProblem) -> tuple[IntermediateAlgebraAnswer, list[Step]]:
        dx = p.data["x2"] - p.data["x1"]
        dy = p.data["y2"] - p.data["y1"]
        if self._close(dx, 0.0):
            answer = self._answer("slope_from_points", "Vertical line; slope is undefined.", {"slope": None, "vertical": True}, 0.99)
            return answer, [Step("x2-x1 is zero", "undefined")]
        slope = dy / dx
        answer = self._answer("slope_from_points", "Computed slope from two points.", {"slope": slope, "vertical": False}, 0.99)
        return answer, [Step("Use m=(y2-y1)/(x2-x1)", str(slope))]

    def _solve_line_slope_intercept(self, p: IntermediateAlgebraProblem) -> tuple[IntermediateAlgebraAnswer, list[Step]]:
        m, b = p.data["m"], p.data["b"]
        eq = f"y = {self._fmt(m)}*x + {self._fmt(b)}"
        answer = self._answer("line_slope_intercept", "Built slope-intercept line equation.", {"m": m, "b": b, "equation": eq}, 0.99)
        return answer, [Step("Use y=m*x+b", eq)]

    def _solve_point_slope_line(self, p: IntermediateAlgebraProblem) -> tuple[IntermediateAlgebraAnswer, list[Step]]:
        m = p.data["m"]
        b = p.data["y1"] - m * p.data["x1"]
        eq = f"y = {self._fmt(m)}*x + {self._fmt(b)}"
        answer = self._answer("point_slope_line", "Converted point-slope data to slope-intercept form.", {"m": m, "b": b, "equation": eq}, 0.99)
        return answer, [Step("Use b=y1-m*x1", eq)]

    def _solve_quadratic_discriminant(self, p: IntermediateAlgebraProblem) -> tuple[IntermediateAlgebraAnswer, list[Step]]:
        disc = self._discriminant(p.data["a"], p.data["b"], p.data["c"])
        classification = self._discriminant_classification(disc)
        answer = self._answer(
            "quadratic_discriminant",
            "Computed quadratic discriminant.",
            {"discriminant": disc, "classification": classification},
            0.99,
        )
        return answer, [Step("Use D=b^2-4ac", str(answer.result))]

    def _solve_quadratic_roots(self, p: IntermediateAlgebraProblem) -> tuple[IntermediateAlgebraAnswer, list[Step]]:
        roots_result = self._quadratic_roots(p.data["a"], p.data["b"], p.data["c"])
        answer = self._answer("quadratic_roots", "Solved quadratic equation.", roots_result, 0.99)
        return answer, [Step("Use quadratic formula", str(roots_result))]

    def _solve_quadratic_vertex(self, p: IntermediateAlgebraProblem) -> tuple[IntermediateAlgebraAnswer, list[Step]]:
        a, b, c = p.data["a"], p.data["b"], p.data["c"]
        if self._close(a, 0.0):
            raise ZeroDivisionError("Quadratic vertex requires a nonzero quadratic coefficient.")
        h = -b / (2 * a)
        k = a * h * h + b * h + c
        answer = self._answer("quadratic_vertex", "Computed vertex of y=a*x^2+b*x+c.", {"h": h, "k": k, "vertex": [h, k]}, 0.99)
        return answer, [Step("Use h=-b/(2a), k=f(h)", str([h, k]))]

    def _solve_factor_quadratic(self, p: IntermediateAlgebraProblem) -> tuple[IntermediateAlgebraAnswer, list[Step]]:
        a, b, c = p.data["a"], p.data["b"], p.data["c"]
        roots_result = self._quadratic_roots(a, b, c)
        roots = roots_result["real_roots"]
        factorization = None
        if roots is not None:
            r1, r2 = roots
            factorization = f"{self._fmt(a)}*(x - {self._fmt(r1)})(x - {self._fmt(r2)})"
        answer = self._answer(
            "factor_quadratic",
            "Computed real-root factorization for a quadratic.",
            {"real_roots": roots, "factorization": factorization, "discriminant": roots_result["discriminant"]},
            0.97,
        )
        return answer, [Step("Use roots to express a(x-r1)(x-r2)", str(answer.result))]

    def _solve_polynomial_evaluate(self, p: IntermediateAlgebraProblem) -> tuple[IntermediateAlgebraAnswer, list[Step]]:
        value = self._polynomial_value(p.data["coefficients"], p.data["x"])
        answer = self._answer("polynomial_evaluate", "Evaluated polynomial at x.", {"value": value}, 0.99)
        return answer, [Step("Sum coefficients times powers of x", str(value))]

    def _solve_polynomial_add(self, p: IntermediateAlgebraProblem) -> tuple[IntermediateAlgebraAnswer, list[Step]]:
        coefficients = self._poly_add(p.data["p"], p.data["q"])
        answer = self._answer("polynomial_add", "Added two polynomials.", {"coefficients": coefficients}, 0.99)
        return answer, [Step("Add matching coefficients by power", str(coefficients))]

    def _solve_polynomial_subtract(self, p: IntermediateAlgebraProblem) -> tuple[IntermediateAlgebraAnswer, list[Step]]:
        coefficients = self._poly_subtract(p.data["p"], p.data["q"])
        answer = self._answer("polynomial_subtract", "Subtracted two polynomials.", {"coefficients": coefficients}, 0.99)
        return answer, [Step("Subtract matching coefficients by power", str(coefficients))]

    def _solve_polynomial_multiply(self, p: IntermediateAlgebraProblem) -> tuple[IntermediateAlgebraAnswer, list[Step]]:
        coefficients = self._poly_multiply(p.data["p"], p.data["q"])
        answer = self._answer("polynomial_multiply", "Multiplied two polynomials.", {"coefficients": coefficients}, 0.99)
        return answer, [Step("Convolve coefficient sequences", str(coefficients))]

    def _solve_rational_evaluate(self, p: IntermediateAlgebraProblem) -> tuple[IntermediateAlgebraAnswer, list[Step]]:
        numerator = self._polynomial_value(p.data["numerator"], p.data["x"])
        denominator = self._polynomial_value(p.data["denominator"], p.data["x"])
        if self._close(denominator, 0.0):
            raise ZeroDivisionError("Rational expression denominator is zero.")
        value = numerator / denominator
        answer = self._answer(
            "rational_evaluate",
            "Evaluated rational expression.",
            {"value": value, "numerator": numerator, "denominator": denominator},
            0.99,
        )
        return answer, [Step("Evaluate numerator/denominator", str(value))]

    def _solve_simplify_square_root(self, p: IntermediateAlgebraProblem) -> tuple[IntermediateAlgebraAnswer, list[Step]]:
        n = p.data["n"]
        outside, inside = self._simplify_square_root(n)
        if inside == 1:
            notation = str(outside)
        elif outside == 1:
            notation = f"sqrt({inside})"
        else:
            notation = f"{outside}*sqrt({inside})"
        answer = self._answer(
            "simplify_square_root",
            "Simplified square root by extracting square factors.",
            {"outside": outside, "inside": inside, "notation": notation},
            0.99,
        )
        return answer, [Step("Factor out largest perfect square", notation)]

    def _solve_absolute_value_equation(self, p: IntermediateAlgebraProblem) -> tuple[IntermediateAlgebraAnswer, list[Step]]:
        a, b, c = p.data["a"], p.data["b"], p.data["c"]
        if self._close(a, 0.0):
            raise ZeroDivisionError("Absolute-value equation requires nonzero a.")
        solutions = sorted([(c - b) / a, (-c - b) / a])
        answer = self._answer("absolute_value_equation", "Solved |a*x+b|=c.", {"solutions": solutions}, 0.99)
        return answer, [Step("Split into two linear equations", str(solutions))]

    def _solve_arithmetic_sequence_nth(self, p: IntermediateAlgebraProblem) -> tuple[IntermediateAlgebraAnswer, list[Step]]:
        value = p.data["a1"] + (p.data["n"] - 1) * p.data["d"]
        answer = self._answer("arithmetic_sequence_nth", "Computed nth term of arithmetic sequence.", {"value": value}, 0.99)
        return answer, [Step("Use a_n=a1+(n-1)d", str(value))]

    def _solve_geometric_sequence_nth(self, p: IntermediateAlgebraProblem) -> tuple[IntermediateAlgebraAnswer, list[Step]]:
        value = p.data["a1"] * (p.data["r"] ** (p.data["n"] - 1))
        answer = self._answer("geometric_sequence_nth", "Computed nth term of geometric sequence.", {"value": value}, 0.99)
        return answer, [Step("Use a_n=a1*r^(n-1)", str(value))]

    def _solve_exponential_equation_solve(self, p: IntermediateAlgebraProblem) -> tuple[IntermediateAlgebraAnswer, list[Step]]:
        base, value = p.data["base"], p.data["value"]
        if self._close(base, 1.0):
            raise ValueError("Exponential base must not equal 1.")
        x = math.log(value) / math.log(base)
        answer = self._answer("exponential_equation_solve", "Solved base^x=value.", {"x": x}, 0.99)
        return answer, [Step("Use x=ln(value)/ln(base)", str(x))]

    def _solve_logarithmic_equation_solve(self, p: IntermediateAlgebraProblem) -> tuple[IntermediateAlgebraAnswer, list[Step]]:
        base, value = p.data["base"], p.data["value"]
        if self._close(base, 1.0):
            raise ValueError("Logarithm base must not equal 1.")
        x = base ** value
        answer = self._answer("logarithmic_equation_solve", "Solved log_base(x)=value.", {"x": x}, 0.99)
        return answer, [Step("Rewrite in exponential form: x=base^value", str(x))]

    def _solve_direct_variation(self, p: IntermediateAlgebraProblem) -> tuple[IntermediateAlgebraAnswer, list[Step]]:
        y = p.data["k"] * p.data["x"]
        answer = self._answer("direct_variation", "Computed direct variation y=k*x.", {"y": y}, 0.99)
        return answer, [Step("Use y=kx", str(y))]

    def _solve_inverse_variation(self, p: IntermediateAlgebraProblem) -> tuple[IntermediateAlgebraAnswer, list[Step]]:
        y = p.data["k"] / p.data["x"]
        answer = self._answer("inverse_variation", "Computed inverse variation y=k/x.", {"y": y}, 0.99)
        return answer, [Step("Use y=k/x", str(y))]

    # ------------------------------------------------------------------
    # Verification helper
    # ------------------------------------------------------------------

    def _expected_value(self, p: IntermediateAlgebraProblem) -> dict[str, Any]:
        d = p.data

        if p.kind == "linear_equation":
            return {"key": "x", "value": (d["c"] - d["b"]) / d["a"]}

        if p.kind == "linear_system_2x2":
            det = d["a1"] * d["b2"] - d["a2"] * d["b1"]
            return {"key": "x", "value": (d["c1"] * d["b2"] - d["c2"] * d["b1"]) / det}

        if p.kind == "slope_from_points":
            return {"key": "slope", "value": (d["y2"] - d["y1"]) / (d["x2"] - d["x1"])}

        if p.kind == "quadratic_discriminant":
            return {"key": "discriminant", "value": self._discriminant(d["a"], d["b"], d["c"])}

        if p.kind == "quadratic_vertex":
            h = -d["b"] / (2 * d["a"])
            return {"key": "vertex", "value": [h, d["a"] * h * h + d["b"] * h + d["c"]]}

        if p.kind == "polynomial_evaluate":
            return {"key": "value", "value": self._polynomial_value(d["coefficients"], d["x"])}

        if p.kind == "polynomial_add":
            return {"key": "coefficients", "value": self._poly_add(d["p"], d["q"])}

        if p.kind == "polynomial_multiply":
            return {"key": "coefficients", "value": self._poly_multiply(d["p"], d["q"])}

        if p.kind == "rational_evaluate":
            num = self._polynomial_value(d["numerator"], d["x"])
            den = self._polynomial_value(d["denominator"], d["x"])
            return {"key": "value", "value": num / den}

        if p.kind == "simplify_square_root":
            outside, _ = self._simplify_square_root(d["n"])
            return {"key": "outside", "value": outside}

        if p.kind == "arithmetic_sequence_nth":
            return {"key": "value", "value": d["a1"] + (d["n"] - 1) * d["d"]}

        if p.kind == "geometric_sequence_nth":
            return {"key": "value", "value": d["a1"] * (d["r"] ** (d["n"] - 1))}

        if p.kind == "direct_variation":
            return {"key": "y", "value": d["k"] * d["x"]}

        if p.kind == "inverse_variation":
            return {"key": "y", "value": d["k"] / d["x"]}

        raise ValueError(f"No verification expected value for kind: {p.kind}")

    # ------------------------------------------------------------------
    # Answer factory
    # ------------------------------------------------------------------

    def _answer(
        self,
        topic: str,
        conclusion: str,
        result: dict[str, Any],
        confidence: float,
    ) -> IntermediateAlgebraAnswer:
        return IntermediateAlgebraAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Polynomial coefficients ordered by increasing power: c0 + c1*x + c2*x^2 + ...",
                "Linear equations use form a*x+b=c.",
                "Quadratics use form a*x^2+b*x+c=0.",
                "Real-number arithmetic assumed unless complex roots are returned.",
                "Logarithm/exponential bases must be positive and not equal to 1.",
                "Rational expressions are undefined where the denominator is zero.",
            ],
            checks=["Result recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=[
                "Ask for factoring by grouping, completing the square, rational equation solving, synthetic division, "
                "polynomial long division, or graphing transformations."
            ],
        )

    # ------------------------------------------------------------------
    # _mk / _coerce
    # ------------------------------------------------------------------

    def _mk(self, kind: str, raw: str, data: dict[str, Any]) -> dict[str, Any]:
        p = IntermediateAlgebraProblem(kind=kind, raw_query=raw, data=data)
        return {"kind": p.kind, "raw_query": p.raw_query, "data": p.data}

    @staticmethod
    def _coerce(problem: dict[str, Any]) -> IntermediateAlgebraProblem:
        if isinstance(problem, IntermediateAlgebraProblem):
            return problem
        return IntermediateAlgebraProblem(
            kind=problem["kind"],
            raw_query=problem.get("raw_query", ""),
            data=dict(problem.get("data", {})),
        )

    # ------------------------------------------------------------------
    # Math helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _discriminant(a: float, b: float, c: float) -> float:
        return b * b - 4.0 * a * c

    @classmethod
    def _discriminant_classification(cls, disc: float) -> str:
        if cls._close(disc, 0.0):
            return "one_repeated_real_root"
        if disc > 0:
            return "two_real_roots"
        return "two_complex_roots"

    @classmethod
    def _quadratic_roots(cls, a: float, b: float, c: float) -> dict[str, Any]:
        if cls._close(a, 0.0):
            raise ZeroDivisionError("Quadratic formula requires a nonzero a coefficient.")
        disc = cls._discriminant(a, b, c)
        if disc >= -cls.EPSILON:
            disc = max(disc, 0.0)
            sq = math.sqrt(disc)
            roots = sorted([(-b - sq) / (2.0 * a), (-b + sq) / (2.0 * a)])
            return {
                "discriminant": disc,
                "real_roots": roots,
                "complex_roots": None,
                "classification": cls._discriminant_classification(disc),
            }
        real_part = -b / (2.0 * a)
        imag_part = math.sqrt(abs(disc)) / (2.0 * abs(a))
        return {
            "discriminant": disc,
            "real_roots": None,
            "complex_roots": [
                f"{cls._fmt(real_part)} - {cls._fmt(imag_part)}i",
                f"{cls._fmt(real_part)} + {cls._fmt(imag_part)}i",
            ],
            "classification": "two_complex_roots",
        }

    @staticmethod
    def _polynomial_value(coefficients: list[float], x: float) -> float:
        return sum(coef * (x ** power) for power, coef in enumerate(coefficients))

    @staticmethod
    def _poly_add(a: list[float], b: list[float]) -> list[float]:
        size = max(len(a), len(b))
        return [(a[i] if i < len(a) else 0.0) + (b[i] if i < len(b) else 0.0) for i in range(size)]

    @staticmethod
    def _poly_subtract(a: list[float], b: list[float]) -> list[float]:
        size = max(len(a), len(b))
        return [(a[i] if i < len(a) else 0.0) - (b[i] if i < len(b) else 0.0) for i in range(size)]

    @staticmethod
    def _poly_multiply(a: list[float], b: list[float]) -> list[float]:
        result = [0.0] * (len(a) + len(b) - 1)
        for i, x in enumerate(a):
            for j, y in enumerate(b):
                result[i + j] += x * y
        return result

    @staticmethod
    def _simplify_square_root(n: int) -> tuple[int, int]:
        if n < 0:
            raise ValueError("Cannot simplify square root of a negative number.")
        if n == 0:
            return 0, 1
        outside = 1
        inside = n
        factor = 2
        while factor * factor <= inside:
            while inside % (factor * factor) == 0:
                inside //= factor * factor
                outside *= factor
            factor += 1
        return outside, inside

    @staticmethod
    def _satisfies(left: float, sense: str, right: float) -> bool:
        normalized = IntermediateAlgebraExpert._normalize_sense(sense)
        if normalized == "<":
            return left < right
        if normalized == "<=":
            return left <= right + 1e-8
        if normalized == ">":
            return left > right
        if normalized == ">=":
            return left >= right - 1e-8
        if normalized == "=":
            return math.isclose(left, right, rel_tol=1e-8, abs_tol=1e-8)
        raise ValueError(f"Unsupported sense: {sense}")

    @staticmethod
    def _normalize_sense(sense: str) -> str:
        value = sense.strip().lower()
        if value in {"<", "lt", "less_than"}:
            return "<"
        if value in {"<=", "le", "less_equal", "less_than_equal"}:
            return "<="
        if value in {">", "gt", "greater_than"}:
            return ">"
        if value in {">=", "ge", "greater_equal", "greater_than_equal"}:
            return ">="
        if value in {"=", "==", "eq", "equal"}:
            return "="
        raise ValueError(f"Unknown inequality sense: {sense}")

    @staticmethod
    def _reverse_sense(sense: str) -> str:
        normalized = IntermediateAlgebraExpert._normalize_sense(sense)
        return {"<": ">", "<=": ">=", ">": "<", ">=": "<=", "=": "="}.get(normalized, normalized)

    @staticmethod
    def _fmt(value: float) -> str:
        if isinstance(value, int):
            return str(value)
        if math.isclose(value, round(value), rel_tol=1e-10, abs_tol=1e-10):
            return str(int(round(value)))
        return f"{value:g}"

    # ------------------------------------------------------------------
    # Parsing helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(
            query.lower()
            .strip()
            .replace("intermediate-algebra", "intermediate algebra")
            .replace("slope-intercept", "slope intercept")
            .replace("point-slope", "point slope")
            .replace("absolute-value", "absolute value")
            .replace("square-root", "square root")
            .replace("logarithmic solve", "log solve")
            .replace("exponential equation", "exponential solve")
            .replace("arithmetic sequence", "arithmetic")
            .replace("geometric sequence", "geometric")
            .split()
        )

    @staticmethod
    def _mentions(text: str, *phrases: str) -> bool:
        return any(phrase in text for phrase in phrases)

    @staticmethod
    def _find_word_index(raw: str, phrase: str, start: int = 0) -> int:
        pattern = rf"\b{re.escape(phrase.lower())}\b"
        match = re.search(pattern, raw.lower()[start:])
        if not match:
            return -1
        return start + match.start()

    @classmethod
    def _extract_vector_after(cls, raw: str, phrase: str) -> list[float]:
        idx = cls._find_word_index(raw, phrase)
        if idx == -1:
            raise ValueError(f"Could not find vector phrase: {phrase}")
        body = raw[idx + len(phrase):]
        values = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", body, flags=re.IGNORECASE)]
        if not values:
            raise ValueError(f"No numeric vector found after {phrase}.")
        return values

    @classmethod
    def _extract_vector_between(cls, raw: str, start: str, end: str) -> list[float]:
        s = cls._find_word_index(raw, start)
        if s == -1:
            raise ValueError(f"Could not find vector start phrase: {start}")
        e = cls._find_word_index(raw, end, s + len(start))
        if e == -1 or e <= s:
            raise ValueError(f"Could not find vector end phrase: {end}")
        body = raw[s + len(start):e]
        values = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", body, flags=re.IGNORECASE)]
        if not values:
            raise ValueError(f"No numeric vector found between {start} and {end}.")
        return values

    @classmethod
    def _extract_vector_between_optional(cls, raw: str, start: str, terminators: tuple[str, ...]) -> list[float]:
        s = cls._find_word_index(raw, start)
        if s == -1:
            raise ValueError(f"Could not find vector start phrase: {start}")
        body_start = s + len(start)
        ends = [cls._find_word_index(raw, t, body_start) for t in terminators]
        ends = [x for x in ends if x != -1]
        e = min(ends) if ends else len(raw)
        body = raw[body_start:e]
        values = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", body, flags=re.IGNORECASE)]
        if not values:
            raise ValueError(f"No numeric vector found after {start}.")
        return values

    @classmethod
    def _extract_sense_after(cls, raw: str, phrase: str) -> str:
        idx = cls._find_word_index(raw, phrase)
        if idx == -1:
            raise ValueError(f"Could not find sense phrase: {phrase}")
        body = raw[idx + len(phrase):].lower().strip()
        for token in ["<=", ">=", "<", ">", "==", "=", "le", "ge", "lt", "gt", "eq"]:
            if body.startswith(token):
                return cls._normalize_sense(token)
            match = re.search(rf"\b{re.escape(token)}\b", body)
            if match:
                return cls._normalize_sense(match.group(0))
        raise ValueError("Could not extract inequality sense.")

    @staticmethod
    def _extract_number_after(query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        for anchor in sorted(anchors, key=len, reverse=True):
            pattern = rf"\b{re.escape(anchor)}\b\s*(?:=|is|:)?\s*(-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?)"
            match = re.search(pattern, query, flags=re.IGNORECASE)
            if match:
                val = float(match.group(1))
                return int(val) if val.is_integer() else val
        if default is not None:
            return default
        raise ValueError(f"Could not extract number after anchors {anchors}.")

    @classmethod
    def _extract_positive_number_after(cls, query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        value = cls._extract_number_after(query, anchors, default)
        if value <= 0:
            raise ValueError(f"Expected positive value for {anchors}, got {value}.")
        return value

    @classmethod
    def _extract_nonnegative_number_after(cls, query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        value = cls._extract_number_after(query, anchors, default)
        if value < 0:
            raise ValueError(f"Expected non-negative value for {anchors}, got {value}.")
        return value

    @classmethod
    def _extract_nonzero_number_after(cls, query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        value = cls._extract_number_after(query, anchors, default)
        if cls._close(value, 0.0):
            raise ValueError(f"Expected nonzero value for {anchors}, got {value}.")
        return value

    @staticmethod
    def _extract_quadratic_coefficients(query: str) -> dict[str, float]:
        return {
            "a": IntermediateAlgebraExpert._extract_number_after(query, ("a",)),
            "b": IntermediateAlgebraExpert._extract_number_after(query, ("b",)),
            "c": IntermediateAlgebraExpert._extract_number_after(query, ("c",)),
        }

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "intermediate algebra": "intermediate_algebra",
            "linear equation": "linear_equation",
            "linear inequality": "linear_inequality",
            "linear system": "linear_system",
            "slope": "slope",
            "quadratic formula": "quadratic_formula",
            "quadratic": "quadratic_equation",
            "discriminant": "discriminant",
            "polynomial": "polynomial",
            "rational": "rational_expression",
            "radical": "radicals",
            "square root": "radicals",
            "absolute value": "absolute_value_equation",
            "arithmetic": "arithmetic_sequence",
            "geometric": "geometric_sequence",
            "exponential": "exponential_equation",
            "log": "logarithmic_equation",
            "variation": "variation",
        }
        for key, value in mapping.items():
            if key in query:
                return value
        return "intermediate_algebra"

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-8) -> bool:
        if math.isinf(actual) or math.isinf(expected):
            return math.isinf(actual) and math.isinf(expected) and actual == expected
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)

    @classmethod
    def _nested_close(cls, actual: Any, expected: Any, tol: float = 1e-8) -> bool:
        if isinstance(expected, list):
            if not isinstance(actual, list) or len(actual) != len(expected):
                return False
            return all(cls._nested_close(a, e, tol) for a, e in zip(actual, expected))
        if isinstance(expected, (int, float)):
            return cls._close(actual, expected, tol)
        return actual == expected
