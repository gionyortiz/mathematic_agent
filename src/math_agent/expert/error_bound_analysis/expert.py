"""Error Bound Analysis Expert Agent.

Complete error-bound-analysis reasoning subsystem.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class ErrorBoundAnalysisProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class ErrorBoundAnalysisAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class ErrorBoundAnalysisExpert(ExpertModule):
    name = "error_bound_analysis"
    description = (
        "Error bound analysis expert for guaranteed error limits, interval bounds, "
        "absolute/relative error bounds, tolerance checks, propagation bounds, "
        "Taylor remainder bounds, quadrature bounds, bisection bounds, contraction bounds, "
        "condition-number amplification, and convergence guarantees."
    )

    EPSILON = 1e-12

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define error bound analysis",
            "absolute bound approx 98 true 100",
            "absolute interval center 100 bound 2",
            "relative bound absolute_error 2 true 100",
            "relative interval center 100 relative_bound 0.02",
            "percent bound relative_bound 0.02",
            "tolerance bound error_bound 0.03 tolerance 0.05",
            "triangle bound a_bound 0.1 b_bound 0.2",
            "sum bound errors 0.1 0.2 0.3",
            "difference bound errors 0.1 0.2",
            "product relative bound relative_errors 0.01 0.02 0.03",
            "quotient relative bound numerator_error 0.01 denominator_error 0.02",
            "power relative bound relative_error 0.02 exponent 3",
            "condition bound condition 100 input_relative_error 0.001",
            "contraction bound lipschitz 0.5 step_error 0.01",
            "geometric tail bound first_omitted 0.01 ratio 0.5",
            "alternating series bound next_term 0.001",
            "taylor lagrange bound m 2 interval_radius 0.1 order 3",
            "trapezoidal error bound m2 10 a 0 b 1 n 100",
            "simpson error bound m4 10 a 0 b 1 n 100",
            "bisection bound interval_length 10 iterations 20",
            "bisection iterations interval_length 10 tolerance 0.001",
            "newton residual bound residual 0.001 derivative_lower 2",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "error bound analysis",
            "absolute bound",
            "absolute interval",
            "relative bound",
            "relative interval",
            "percent bound",
            "tolerance bound",
            "triangle bound",
            "sum bound",
            "difference bound",
            "product relative bound",
            "quotient relative bound",
            "power relative bound",
            "condition bound",
            "contraction bound",
            "geometric tail bound",
            "alternating series bound",
            "taylor lagrange bound",
            "trapezoidal error bound",
            "simpson error bound",
            "bisection bound",
            "bisection iterations",
            "newton residual bound",
        )
        return 0.95 if any(term in q for term in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "absolute bound approx"):
            return self._mk(
                "absolute_error_bound_from_true",
                raw,
                {
                    "approx": self._extract_number_after(q, ("approx", "measured")),
                    "true": self._extract_number_after(q, ("true", "exact")),
                },
            )
        if self._mentions(q, "absolute interval"):
            return self._mk(
                "absolute_interval",
                raw,
                {
                    "center": self._extract_number_after(q, ("center", "value")),
                    "bound": self._extract_nonnegative_number_after(q, ("bound", "error")),
                },
            )
        if self._mentions(q, "relative bound absolute_error"):
            return self._mk(
                "relative_error_bound",
                raw,
                {
                    "absolute_error": self._extract_nonnegative_number_after(q, ("absolute_error", "error")),
                    "true": self._extract_nonzero_number_after(q, ("true", "exact")),
                },
            )
        if self._mentions(q, "relative interval"):
            return self._mk(
                "relative_interval",
                raw,
                {
                    "center": self._extract_number_after(q, ("center", "value")),
                    "relative_bound": self._extract_nonnegative_number_after(q, ("relative_bound", "bound")),
                },
            )
        if self._mentions(q, "percent bound"):
            return self._mk(
                "percent_bound",
                raw,
                {"relative_bound": self._extract_nonnegative_number_after(q, ("relative_bound", "bound"))},
            )
        if self._mentions(q, "tolerance bound"):
            return self._mk(
                "tolerance_bound_check",
                raw,
                {
                    "error_bound": self._extract_nonnegative_number_after(q, ("error_bound", "bound")),
                    "tolerance": self._extract_nonnegative_number_after(q, ("tolerance", "tol")),
                },
            )
        if self._mentions(q, "triangle bound"):
            return self._mk(
                "triangle_inequality_bound",
                raw,
                {
                    "a_bound": self._extract_nonnegative_number_after(q, ("a_bound",)),
                    "b_bound": self._extract_nonnegative_number_after(q, ("b_bound",)),
                },
            )
        if self._mentions(q, "sum bound"):
            return self._mk(
                "sum_error_bound",
                raw,
                {"errors": self._extract_vector_after(q, "errors")},
            )
        if self._mentions(q, "difference bound"):
            return self._mk(
                "difference_error_bound",
                raw,
                {"errors": self._extract_vector_after(q, "errors")},
            )
        if self._mentions(q, "product relative bound"):
            return self._mk(
                "product_relative_error_bound",
                raw,
                {"relative_errors": self._extract_vector_after(q, "relative_errors")},
            )
        if self._mentions(q, "quotient relative bound"):
            return self._mk(
                "quotient_relative_error_bound",
                raw,
                {
                    "numerator_error": self._extract_nonnegative_number_after(q, ("numerator_error",)),
                    "denominator_error": self._extract_nonnegative_number_after(q, ("denominator_error",)),
                },
            )
        if self._mentions(q, "power relative bound"):
            return self._mk(
                "power_relative_error_bound",
                raw,
                {
                    "relative_error": self._extract_nonnegative_number_after(q, ("relative_error", "error")),
                    "exponent": self._extract_number_after(q, ("exponent", "power")),
                },
            )
        if self._mentions(q, "condition bound"):
            return self._mk(
                "condition_number_bound",
                raw,
                {
                    "condition": self._extract_nonnegative_number_after(q, ("condition", "kappa")),
                    "input_relative_error": self._extract_nonnegative_number_after(
                        q, ("input_relative_error", "input_error")
                    ),
                },
            )
        if self._mentions(q, "contraction bound"):
            return self._mk(
                "contraction_fixed_point_bound",
                raw,
                {
                    "lipschitz": self._extract_nonnegative_number_after(q, ("lipschitz", "l")),
                    "step_error": self._extract_nonnegative_number_after(q, ("step_error", "error")),
                },
            )
        if self._mentions(q, "geometric tail bound"):
            return self._mk(
                "geometric_tail_bound",
                raw,
                {
                    "first_omitted": self._extract_nonnegative_number_after(q, ("first_omitted",)),
                    "ratio": self._extract_nonnegative_number_after(q, ("ratio", "r")),
                },
            )
        if self._mentions(q, "alternating series bound"):
            return self._mk(
                "alternating_series_bound",
                raw,
                {"next_term": self._extract_nonnegative_number_after(q, ("next_term", "term"))},
            )
        if self._mentions(q, "taylor lagrange bound"):
            return self._mk(
                "taylor_lagrange_bound",
                raw,
                {
                    "m": self._extract_nonnegative_number_after(q, ("m", "derivative_bound")),
                    "interval_radius": self._extract_nonnegative_number_after(q, ("interval_radius", "radius")),
                    "order": int(self._extract_nonnegative_number_after(q, ("order", "n"))),
                },
            )
        if self._mentions(q, "trapezoidal error bound"):
            return self._mk(
                "trapezoidal_error_bound",
                raw,
                {
                    "m2": self._extract_nonnegative_number_after(q, ("m2",)),
                    "a": self._extract_number_after(q, ("a",)),
                    "b": self._extract_number_after(q, ("b",)),
                    "n": int(self._extract_positive_number_after(q, ("n",))),
                },
            )
        if self._mentions(q, "simpson error bound"):
            return self._mk(
                "simpson_error_bound",
                raw,
                {
                    "m4": self._extract_nonnegative_number_after(q, ("m4",)),
                    "a": self._extract_number_after(q, ("a",)),
                    "b": self._extract_number_after(q, ("b",)),
                    "n": int(self._extract_positive_number_after(q, ("n",))),
                },
            )
        if self._mentions(q, "bisection iterations"):
            return self._mk(
                "bisection_iterations_needed",
                raw,
                {
                    "interval_length": self._extract_positive_number_after(q, ("interval_length", "length")),
                    "tolerance": self._extract_positive_number_after(q, ("tolerance", "tol")),
                },
            )
        if self._mentions(q, "bisection bound"):
            return self._mk(
                "bisection_error_bound",
                raw,
                {
                    "interval_length": self._extract_positive_number_after(q, ("interval_length", "length")),
                    "iterations": int(self._extract_nonnegative_number_after(q, ("iterations", "n"))),
                },
            )
        if self._mentions(q, "newton residual bound"):
            return self._mk(
                "newton_residual_error_bound",
                raw,
                {
                    "residual": self._extract_nonnegative_number_after(q, ("residual",)),
                    "derivative_lower": self._extract_positive_number_after(q, ("derivative_lower", "m")),
                },
            )
        if self._mentions(q, "define", "what is", "explain"):
            return self._mk("definition", raw, {"topic": self._detect_topic(q)})

        raise ValueError("Could not parse error bound analysis query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)

        handlers = {
            "definition": self._solve_definition,
            "absolute_error_bound_from_true": self._solve_absolute_error_bound_from_true,
            "absolute_interval": self._solve_absolute_interval,
            "relative_error_bound": self._solve_relative_error_bound,
            "relative_interval": self._solve_relative_interval,
            "percent_bound": self._solve_percent_bound,
            "tolerance_bound_check": self._solve_tolerance_bound_check,
            "triangle_inequality_bound": self._solve_triangle_inequality_bound,
            "sum_error_bound": self._solve_sum_error_bound,
            "difference_error_bound": self._solve_difference_error_bound,
            "product_relative_error_bound": self._solve_product_relative_error_bound,
            "quotient_relative_error_bound": self._solve_quotient_relative_error_bound,
            "power_relative_error_bound": self._solve_power_relative_error_bound,
            "condition_number_bound": self._solve_condition_number_bound,
            "contraction_fixed_point_bound": self._solve_contraction_fixed_point_bound,
            "geometric_tail_bound": self._solve_geometric_tail_bound,
            "alternating_series_bound": self._solve_alternating_series_bound,
            "taylor_lagrange_bound": self._solve_taylor_lagrange_bound,
            "trapezoidal_error_bound": self._solve_trapezoidal_error_bound,
            "simpson_error_bound": self._solve_simpson_error_bound,
            "bisection_error_bound": self._solve_bisection_error_bound,
            "bisection_iterations_needed": self._solve_bisection_iterations_needed,
            "newton_residual_error_bound": self._solve_newton_residual_error_bound,
        }

        if p.kind not in handlers:
            raise ValueError(f"Unknown error bound analysis kind: {p.kind}")

        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)

        if not isinstance(answer, ErrorBoundAnalysisAnswer):
            return False, 0.0

        try:
            expected = self._expected_value(p)
            key = expected["key"]
            value = expected["value"]
            actual = answer.result[key]

            if isinstance(value, bool):
                ok = actual is value
            elif isinstance(value, float):
                ok = self._close(actual, value)
            else:
                ok = actual == value

            return ok, answer.confidence if ok else 0.0
        except Exception:
            return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, ErrorBoundAnalysisAnswer):
            return f"Error bound analysis result: {answer}"

        lines = [
            "Error Bound Analysis Expert Decision",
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

    def _solve_definition(self, p: ErrorBoundAnalysisProblem) -> tuple[ErrorBoundAnalysisAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("error_bound_analysis"))
        answer = self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96)
        return answer, [Step("Retrieve definition", topic)]

    def _solve_absolute_error_bound_from_true(
        self, p: ErrorBoundAnalysisProblem
    ) -> tuple[ErrorBoundAnalysisAnswer, list[Step]]:
        bound = abs(p.data["approx"] - p.data["true"])
        answer = self._answer(
            "absolute_error_bound_from_true",
            "Computed exact absolute error as a bound.",
            {"bound": bound},
            0.99,
        )
        return answer, [Step("Use |approx-true|", str(bound))]

    def _solve_absolute_interval(self, p: ErrorBoundAnalysisProblem) -> tuple[ErrorBoundAnalysisAnswer, list[Step]]:
        lower = p.data["center"] - p.data["bound"]
        upper = p.data["center"] + p.data["bound"]
        answer = self._answer(
            "absolute_interval",
            "Built interval from absolute error bound.",
            {"lower": lower, "upper": upper},
            0.99,
        )
        return answer, [Step("Use center +/- bound", f"[{lower}, {upper}]")]

    def _solve_relative_error_bound(self, p: ErrorBoundAnalysisProblem) -> tuple[ErrorBoundAnalysisAnswer, list[Step]]:
        bound = p.data["absolute_error"] / abs(p.data["true"])
        answer = self._answer("relative_error_bound", "Computed relative error bound.", {"relative_bound": bound}, 0.99)
        return answer, [Step("Use absolute_error/|true|", str(bound))]

    def _solve_relative_interval(self, p: ErrorBoundAnalysisProblem) -> tuple[ErrorBoundAnalysisAnswer, list[Step]]:
        absolute = abs(p.data["center"]) * p.data["relative_bound"]
        lower = p.data["center"] - absolute
        upper = p.data["center"] + absolute
        answer = self._answer(
            "relative_interval",
            "Built interval from relative error bound.",
            {"absolute_bound": absolute, "lower": lower, "upper": upper},
            0.99,
        )
        return answer, [Step("Convert relative bound into absolute bound |center|*relative_bound", f"[{lower}, {upper}]")]

    def _solve_percent_bound(self, p: ErrorBoundAnalysisProblem) -> tuple[ErrorBoundAnalysisAnswer, list[Step]]:
        percent = 100 * p.data["relative_bound"]
        answer = self._answer("percent_bound", "Converted relative bound to percent bound.", {"percent_bound": percent}, 0.99)
        return answer, [Step("Use percent=100*relative_bound", str(percent))]

    def _solve_tolerance_bound_check(self, p: ErrorBoundAnalysisProblem) -> tuple[ErrorBoundAnalysisAnswer, list[Step]]:
        guaranteed = p.data["error_bound"] <= p.data["tolerance"] + self.EPSILON
        answer = self._answer(
            "tolerance_bound_check",
            "Checked whether proven bound satisfies tolerance.",
            {"guaranteed": guaranteed},
            0.99,
        )
        return answer, [Step("Guarantee holds if error_bound<=tolerance", str(guaranteed))]

    def _solve_triangle_inequality_bound(
        self, p: ErrorBoundAnalysisProblem
    ) -> tuple[ErrorBoundAnalysisAnswer, list[Step]]:
        bound = p.data["a_bound"] + p.data["b_bound"]
        answer = self._answer("triangle_inequality_bound", "Computed triangle-inequality bound.", {"bound": bound}, 0.99)
        return answer, [Step("Use ||a+b|| <= ||a||+||b||", str(bound))]

    def _solve_sum_error_bound(self, p: ErrorBoundAnalysisProblem) -> tuple[ErrorBoundAnalysisAnswer, list[Step]]:
        bound = sum(abs(e) for e in p.data["errors"])
        rss = math.sqrt(sum(e * e for e in p.data["errors"]))
        answer = self._answer(
            "sum_error_bound",
            "Computed worst-case and RSS sum error bounds.",
            {"worst_case_bound": bound, "rss_bound": rss},
            0.99,
        )
        return answer, [Step("Worst-case bound is sum of absolute component bounds", str(answer.result))]

    def _solve_difference_error_bound(
        self, p: ErrorBoundAnalysisProblem
    ) -> tuple[ErrorBoundAnalysisAnswer, list[Step]]:
        bound = sum(abs(e) for e in p.data["errors"])
        answer = self._answer("difference_error_bound", "Computed worst-case difference error bound.", {"bound": bound}, 0.99)
        return answer, [Step("Subtraction errors also add in worst-case absolute bound", str(bound))]

    def _solve_product_relative_error_bound(
        self, p: ErrorBoundAnalysisProblem
    ) -> tuple[ErrorBoundAnalysisAnswer, list[Step]]:
        linear_bound = sum(abs(e) for e in p.data["relative_errors"])
        multiplicative_bound = math.prod(1 + abs(e) for e in p.data["relative_errors"]) - 1
        answer = self._answer(
            "product_relative_error_bound",
            "Computed product relative-error bounds.",
            {"linear_bound": linear_bound, "multiplicative_bound": multiplicative_bound},
            0.98,
        )
        return answer, [Step("Product relative errors add approximately; multiplicative bound is Pi(1+e_i)-1", str(answer.result))]

    def _solve_quotient_relative_error_bound(
        self, p: ErrorBoundAnalysisProblem
    ) -> tuple[ErrorBoundAnalysisAnswer, list[Step]]:
        if p.data["denominator_error"] >= 1:
            raise ValueError("Denominator relative error must be < 1 for quotient bound.")

        linear_bound = p.data["numerator_error"] + p.data["denominator_error"]
        rigorous_bound = (p.data["numerator_error"] + p.data["denominator_error"]) / (1 - p.data["denominator_error"])
        answer = self._answer(
            "quotient_relative_error_bound",
            "Computed quotient relative-error bounds.",
            {"linear_bound": linear_bound, "rigorous_bound": rigorous_bound},
            0.98,
        )
        return answer, [Step("Quotient bound uses denominator safety factor 1/(1-delta_den)", str(answer.result))]

    def _solve_power_relative_error_bound(
        self, p: ErrorBoundAnalysisProblem
    ) -> tuple[ErrorBoundAnalysisAnswer, list[Step]]:
        linear_bound = abs(p.data["exponent"]) * p.data["relative_error"]
        multiplicative_bound = (1 + p.data["relative_error"]) ** abs(p.data["exponent"]) - 1
        answer = self._answer(
            "power_relative_error_bound",
            "Computed power relative-error bound.",
            {"linear_bound": linear_bound, "multiplicative_bound": multiplicative_bound},
            0.98,
        )
        return answer, [Step("For x^n, relative error scales approximately by |n|", str(answer.result))]

    def _solve_condition_number_bound(
        self, p: ErrorBoundAnalysisProblem
    ) -> tuple[ErrorBoundAnalysisAnswer, list[Step]]:
        output_bound = p.data["condition"] * p.data["input_relative_error"]
        answer = self._answer(
            "condition_number_bound",
            "Estimated output relative-error bound from condition number.",
            {"output_relative_error_bound": output_bound},
            0.98,
        )
        return answer, [Step("Use output relative error <= kappa*input relative error", str(output_bound))]

    def _solve_contraction_fixed_point_bound(
        self, p: ErrorBoundAnalysisProblem
    ) -> tuple[ErrorBoundAnalysisAnswer, list[Step]]:
        if p.data["lipschitz"] >= 1:
            raise ValueError("Contraction bound requires Lipschitz constant < 1.")

        # Treat provided step_error as the certified bound for current iterate.
        bound = p.data["step_error"]
        a_posteriori = p.data["lipschitz"] / (1 - p.data["lipschitz"]) * p.data["step_error"]
        answer = self._answer(
            "contraction_fixed_point_bound",
            "Computed contraction fixed-point bound.",
            {"bound": bound, "a_posteriori_bound": a_posteriori},
            0.97,
        )
        return answer, [Step("Contraction bounds require Lipschitz constant < 1", str(answer.result))]

    def _solve_geometric_tail_bound(
        self, p: ErrorBoundAnalysisProblem
    ) -> tuple[ErrorBoundAnalysisAnswer, list[Step]]:
        if p.data["ratio"] >= 1:
            raise ValueError("Geometric tail bound requires ratio < 1.")
        bound = p.data["first_omitted"] / (1 - p.data["ratio"])
        answer = self._answer("geometric_tail_bound", "Computed geometric tail bound.", {"bound": bound}, 0.99)
        return answer, [Step("Use first_omitted/(1-ratio)", str(bound))]

    def _solve_alternating_series_bound(
        self, p: ErrorBoundAnalysisProblem
    ) -> tuple[ErrorBoundAnalysisAnswer, list[Step]]:
        bound = p.data["next_term"]
        answer = self._answer(
            "alternating_series_bound",
            "Computed alternating-series remainder bound.",
            {"bound": bound},
            0.99,
        )
        return answer, [Step("Alternating remainder is at most next omitted term", str(bound))]

    def _solve_taylor_lagrange_bound(
        self, p: ErrorBoundAnalysisProblem
    ) -> tuple[ErrorBoundAnalysisAnswer, list[Step]]:
        bound = p.data["m"] * (p.data["interval_radius"] ** (p.data["order"] + 1)) / math.factorial(p.data["order"] + 1)
        answer = self._answer("taylor_lagrange_bound", "Computed Taylor Lagrange remainder bound.", {"bound": bound}, 0.99)
        return answer, [Step("Use M|x-a|^(n+1)/(n+1)!", str(bound))]

    def _solve_trapezoidal_error_bound(
        self, p: ErrorBoundAnalysisProblem
    ) -> tuple[ErrorBoundAnalysisAnswer, list[Step]]:
        length = abs(p.data["b"] - p.data["a"])
        bound = p.data["m2"] * (length**3) / (12 * p.data["n"] ** 2)
        answer = self._answer(
            "trapezoidal_error_bound",
            "Computed composite trapezoidal-rule error bound.",
            {"bound": bound},
            0.99,
        )
        return answer, [Step("Use M2(b-a)^3/(12n^2)", str(bound))]

    def _solve_simpson_error_bound(
        self, p: ErrorBoundAnalysisProblem
    ) -> tuple[ErrorBoundAnalysisAnswer, list[Step]]:
        if p.data["n"] % 2 != 0:
            raise ValueError("Composite Simpson rule requires even n.")
        length = abs(p.data["b"] - p.data["a"])
        bound = p.data["m4"] * (length**5) / (180 * p.data["n"] ** 4)
        answer = self._answer("simpson_error_bound", "Computed composite Simpson-rule error bound.", {"bound": bound}, 0.99)
        return answer, [Step("Use M4(b-a)^5/(180n^4)", str(bound))]

    def _solve_bisection_error_bound(
        self, p: ErrorBoundAnalysisProblem
    ) -> tuple[ErrorBoundAnalysisAnswer, list[Step]]:
        bound = p.data["interval_length"] / (2 ** p.data["iterations"])
        answer = self._answer(
            "bisection_error_bound",
            "Computed bisection interval-length error bound after iterations.",
            {"bound": bound},
            0.99,
        )
        return answer, [Step("Use initial interval length / 2^n", str(bound))]

    def _solve_bisection_iterations_needed(
        self, p: ErrorBoundAnalysisProblem
    ) -> tuple[ErrorBoundAnalysisAnswer, list[Step]]:
        iterations = math.ceil(math.log(p.data["interval_length"] / p.data["tolerance"], 2))
        answer = self._answer(
            "bisection_iterations_needed",
            "Computed bisection iterations needed for tolerance.",
            {"iterations": iterations},
            0.99,
        )
        return answer, [Step("Need L/2^n <= tolerance", str(iterations))]

    def _solve_newton_residual_error_bound(
        self, p: ErrorBoundAnalysisProblem
    ) -> tuple[ErrorBoundAnalysisAnswer, list[Step]]:
        bound = p.data["residual"] / p.data["derivative_lower"]
        answer = self._answer("newton_residual_error_bound", "Computed residual-to-root error bound.", {"bound": bound}, 0.97)
        return answer, [Step("If |f'|>=m near root, distance error <= |f(x)|/m", str(bound))]

    def _expected_value(self, p: ErrorBoundAnalysisProblem) -> dict[str, Any]:
        d = p.data

        if p.kind == "absolute_error_bound_from_true":
            return {"key": "bound", "value": abs(d["approx"] - d["true"])}
        if p.kind == "absolute_interval":
            return {"key": "lower", "value": d["center"] - d["bound"]}
        if p.kind == "relative_error_bound":
            return {"key": "relative_bound", "value": d["absolute_error"] / abs(d["true"])}
        if p.kind == "relative_interval":
            return {"key": "lower", "value": d["center"] - abs(d["center"]) * d["relative_bound"]}
        if p.kind == "percent_bound":
            return {"key": "percent_bound", "value": 100 * d["relative_bound"]}
        if p.kind == "tolerance_bound_check":
            return {"key": "guaranteed", "value": d["error_bound"] <= d["tolerance"] + self.EPSILON}
        if p.kind == "triangle_inequality_bound":
            return {"key": "bound", "value": d["a_bound"] + d["b_bound"]}
        if p.kind == "sum_error_bound":
            return {"key": "worst_case_bound", "value": sum(abs(e) for e in d["errors"])}
        if p.kind == "difference_error_bound":
            return {"key": "bound", "value": sum(abs(e) for e in d["errors"])}
        if p.kind == "product_relative_error_bound":
            return {"key": "linear_bound", "value": sum(abs(e) for e in d["relative_errors"])}
        if p.kind == "quotient_relative_error_bound":
            value = (d["numerator_error"] + d["denominator_error"]) / (1 - d["denominator_error"])
            return {"key": "rigorous_bound", "value": value}
        if p.kind == "power_relative_error_bound":
            return {"key": "linear_bound", "value": abs(d["exponent"]) * d["relative_error"]}
        if p.kind == "condition_number_bound":
            return {"key": "output_relative_error_bound", "value": d["condition"] * d["input_relative_error"]}
        if p.kind == "contraction_fixed_point_bound":
            return {"key": "bound", "value": d["step_error"]}
        if p.kind == "geometric_tail_bound":
            return {"key": "bound", "value": d["first_omitted"] / (1 - d["ratio"])}
        if p.kind == "alternating_series_bound":
            return {"key": "bound", "value": d["next_term"]}
        if p.kind == "taylor_lagrange_bound":
            value = d["m"] * (d["interval_radius"] ** (d["order"] + 1)) / math.factorial(d["order"] + 1)
            return {"key": "bound", "value": value}
        if p.kind == "trapezoidal_error_bound":
            length = abs(d["b"] - d["a"])
            return {"key": "bound", "value": d["m2"] * (length**3) / (12 * d["n"] ** 2)}
        if p.kind == "simpson_error_bound":
            length = abs(d["b"] - d["a"])
            return {"key": "bound", "value": d["m4"] * (length**5) / (180 * d["n"] ** 4)}
        if p.kind == "bisection_error_bound":
            return {"key": "bound", "value": d["interval_length"] / (2 ** d["iterations"])}
        if p.kind == "bisection_iterations_needed":
            return {"key": "iterations", "value": math.ceil(math.log(d["interval_length"] / d["tolerance"], 2))}
        if p.kind == "newton_residual_error_bound":
            return {"key": "bound", "value": d["residual"] / d["derivative_lower"]}

        raise ValueError(f"No verification expected value for kind: {p.kind}")

    def _answer(
        self, topic: str, conclusion: str, result: dict[str, Any], confidence: float
    ) -> ErrorBoundAnalysisAnswer:
        return ErrorBoundAnalysisAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Bounds are treated as nonnegative upper bounds.",
                "Worst-case bounds use conservative absolute addition.",
                "RSS bounds assume independent error sources when reported.",
                "Relative-error formulas assume nonzero reference quantities.",
                "Quadrature error bounds assume required derivative bounds are valid over the interval.",
                "Contraction bounds require Lipschitz constant strictly less than 1.",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=[
                "Ask for interval arithmetic, rigorous floating-point bounds, Taylor model bounds, "
                "adaptive quadrature bounds, finite-element error estimates, or certified numerical verification."
            ],
        )

    def _coerce(self, problem: dict[str, Any]) -> ErrorBoundAnalysisProblem:
        if isinstance(problem, ErrorBoundAnalysisProblem):
            return problem
        return ErrorBoundAnalysisProblem(
            kind=problem["kind"],
            raw_query=problem["raw_query"],
            data=problem.get("data", {}),
        )

    @staticmethod
    def _mk(kind: str, raw_query: str, data: dict[str, Any]) -> dict[str, Any]:
        return ErrorBoundAnalysisProblem(kind=kind, raw_query=raw_query, data=data).__dict__

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(
            query.lower()
            .strip()
            .replace("error-bound-analysis", "error bound analysis")
            .replace("error-bound", "error bound")
            .replace("lagrange remainder", "taylor lagrange bound")
            .replace("trapezoid error", "trapezoidal error")
            .split()
        )

    @staticmethod
    def _mentions(query: str, *phrases: str) -> bool:
        return any(phrase in query for phrase in phrases)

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
    def _extract_positive_number_after(
        cls, query: str, anchors: tuple[str, ...], default: float | None = None
    ) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if value <= 0:
            raise ValueError(f"{anchors[0]} must be positive.")
        return value

    @classmethod
    def _extract_nonnegative_number_after(
        cls, query: str, anchors: tuple[str, ...], default: float | None = None
    ) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if value < 0:
            raise ValueError(f"{anchors[0]} must be nonnegative.")
        return value

    @classmethod
    def _extract_nonzero_number_after(
        cls, query: str, anchors: tuple[str, ...], default: float | None = None
    ) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if abs(value) < cls.EPSILON:
            raise ValueError(f"{anchors[0]} must be nonzero.")
        return value

    @staticmethod
    def _extract_vector_after(query: str, phrase: str) -> list[float]:
        idx = query.find(phrase)
        if idx == -1:
            raise ValueError(f"Could not find vector phrase: {phrase}")

        body = query[idx + len(phrase):]
        body = re.split(
            r"\s+relative_errors\s+|\s+errors\s+|\s+exponent\s+|\s+ratio\s+|"
            r"\s+tolerance\s+|\s+condition\s+|\s+input_relative_error\s+",
            body,
            maxsplit=1,
        )[0]

        values = [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", body)]
        if not values:
            raise ValueError(f"No numeric vector found after {phrase}.")
        return values

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "error bound analysis": "error_bound_analysis",
            "absolute": "absolute_error_bound",
            "relative": "relative_error_bound",
            "interval": "interval_bound",
            "tolerance": "tolerance_bound",
            "triangle": "triangle_inequality",
            "sum": "sum_error_bound",
            "difference": "difference_error_bound",
            "product": "product_error_bound",
            "quotient": "quotient_error_bound",
            "condition": "condition_number_bound",
            "contraction": "contraction_bound",
            "geometric": "geometric_tail_bound",
            "alternating": "alternating_series_bound",
            "taylor": "taylor_remainder_bound",
            "trapezoidal": "trapezoidal_rule_bound",
            "simpson": "simpson_rule_bound",
            "bisection": "bisection_error_bound",
            "newton": "newton_residual_bound",
        }
        for key, value in mapping.items():
            if key in query:
                return value
        return "error_bound_analysis"

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-8) -> bool:
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)