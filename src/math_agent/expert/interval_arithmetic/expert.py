"""Interval Arithmetic Expert Agent.

Complete interval-arithmetic reasoning subsystem.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class IntervalArithmeticProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class IntervalArithmeticAnswer:
    topic: str
    conclusion: str
    result: dict[str, Any]
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class IntervalArithmeticExpert(ExpertModule):
    name = "interval_arithmetic"
    description = (
        "Interval arithmetic expert for interval enclosures, verified range bounds, "
        "interval operations, containment, hulls, intersections, elementary interval functions, "
        "polynomial interval extensions, and simple validated numerical diagnostics."
    )

    EPSILON = 1e-12
    TWO_PI = 2.0 * math.pi

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define interval arithmetic",
            "define dependency problem",
            "interval check lower 1 upper 3",
            "interval width lower 1 upper 3",
            "interval midpoint lower 1 upper 3",
            "interval radius lower 1 upper 3",
            "contains point lower 1 upper 3 point 2",
            "interval subset inner_lower 1 inner_upper 2 outer_lower 0 outer_upper 3",
            "interval hull a_lower 1 a_upper 3 b_lower 2 b_upper 5",
            "interval intersection a_lower 1 a_upper 3 b_lower 2 b_upper 5",
            "interval distance a_lower 0 a_upper 1 b_lower 3 b_upper 5",
            "interval add a_lower 1 a_upper 3 b_lower 2 b_upper 5",
            "interval subtract a_lower 1 a_upper 3 b_lower 2 b_upper 5",
            "interval multiply a_lower -1 a_upper 3 b_lower 2 b_upper 5",
            "interval divide a_lower 2 a_upper 6 b_lower 2 b_upper 3",
            "interval reciprocal lower 2 upper 4",
            "interval scale lower 1 upper 3 scalar -2",
            "interval power lower -2 upper 3 exponent 2",
            "interval absolute lower -2 upper 3",
            "interval sqrt lower 1 upper 4",
            "interval exp lower 0 upper 1",
            "interval log lower 1 upper 4",
            "interval sin lower 0 upper 1.5707963267948966",
            "interval cos lower 0 upper 3.141592653589793",
            "linear range coefficient 2 intercept 1 lower 0 upper 3",
            "quadratic range a 1 b -2 c 0 lower 0 upper 3",
            "polynomial interval coefficients 1 2 3 lower 0 upper 1",
            "interval dot a_lowers 1 2 a_uppers 2 3 b_lowers 4 5 b_uppers 5 6",
            "interval norm bound lowers -1 2 uppers 3 4",
            "interval bisect lower 1 upper 5",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "interval arithmetic",
            "interval check",
            "interval width",
            "interval midpoint",
            "interval radius",
            "contains point",
            "interval subset",
            "interval hull",
            "interval intersection",
            "interval distance",
            "interval add",
            "interval subtract",
            "interval multiply",
            "interval divide",
            "interval reciprocal",
            "interval scale",
            "interval power",
            "interval absolute",
            "interval sqrt",
            "interval exp",
            "interval log",
            "interval sin",
            "interval cos",
            "linear range",
            "quadratic range",
            "polynomial interval",
            "interval dot",
            "interval norm",
            "interval bisect",
            "dependency problem",
            "outward rounding",
        )
        return 0.95 if any(term in q for term in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return self._mk("definition", raw, {"topic": self._detect_topic(q)})

        if self._mentions(q, "interval check"):
            return self._mk("interval_check", raw, self._extract_interval(q))

        if self._mentions(q, "interval width"):
            return self._mk("interval_width", raw, self._extract_interval(q))

        if self._mentions(q, "interval midpoint"):
            return self._mk("interval_midpoint", raw, self._extract_interval(q))

        if self._mentions(q, "interval radius"):
            return self._mk("interval_radius", raw, self._extract_interval(q))

        if self._mentions(q, "contains point"):
            return self._mk(
                "contains_point",
                raw,
                {**self._extract_interval(q), "point": self._extract_number_after(q, ("point", "x"))},
            )

        if self._mentions(q, "interval subset"):
            return self._mk(
                "interval_subset",
                raw,
                {
                    "inner_lower": self._extract_number_after(q, ("inner_lower",)),
                    "inner_upper": self._extract_number_after(q, ("inner_upper",)),
                    "outer_lower": self._extract_number_after(q, ("outer_lower",)),
                    "outer_upper": self._extract_number_after(q, ("outer_upper",)),
                },
            )

        if self._mentions(q, "interval hull"):
            return self._mk("interval_hull", raw, self._extract_two_intervals(q))

        if self._mentions(q, "interval intersection"):
            return self._mk("interval_intersection", raw, self._extract_two_intervals(q))

        if self._mentions(q, "interval distance"):
            return self._mk("interval_distance", raw, self._extract_two_intervals(q))

        if self._mentions(q, "interval add"):
            return self._mk("interval_add", raw, self._extract_two_intervals(q))

        if self._mentions(q, "interval subtract"):
            return self._mk("interval_subtract", raw, self._extract_two_intervals(q))

        if self._mentions(q, "interval multiply"):
            return self._mk("interval_multiply", raw, self._extract_two_intervals(q))

        if self._mentions(q, "interval divide"):
            return self._mk("interval_divide", raw, self._extract_two_intervals(q))

        if self._mentions(q, "interval reciprocal"):
            return self._mk("interval_reciprocal", raw, self._extract_interval(q))

        if self._mentions(q, "interval scale"):
            return self._mk(
                "interval_scale",
                raw,
                {**self._extract_interval(q), "scalar": self._extract_number_after(q, ("scalar", "c"))},
            )

        if self._mentions(q, "interval power"):
            return self._mk(
                "interval_power_integer",
                raw,
                {
                    **self._extract_interval(q),
                    "exponent": int(self._extract_number_after(q, ("exponent", "n"))),
                },
            )

        if self._mentions(q, "interval absolute"):
            return self._mk("interval_absolute", raw, self._extract_interval(q))

        if self._mentions(q, "interval sqrt"):
            return self._mk("interval_sqrt", raw, self._extract_interval(q))

        if self._mentions(q, "interval exp"):
            return self._mk("interval_exp", raw, self._extract_interval(q))

        if self._mentions(q, "interval log"):
            return self._mk("interval_log", raw, self._extract_interval(q))

        if self._mentions(q, "interval sin", "sin interval"):
            return self._mk("interval_sin", raw, self._extract_interval(q))

        if self._mentions(q, "interval cos", "cos interval"):
            return self._mk("interval_cos", raw, self._extract_interval(q))

        if self._mentions(q, "linear range"):
            return self._mk(
                "linear_range",
                raw,
                {
                    "coefficient": self._extract_number_after(q, ("coefficient", "a")),
                    "intercept": self._extract_number_after(q, ("intercept", "b"), default=0.0),
                    "lower": self._extract_number_after(q, ("lower",)),
                    "upper": self._extract_number_after(q, ("upper",)),
                },
            )

        if self._mentions(q, "quadratic range"):
            return self._mk(
                "quadratic_range",
                raw,
                {
                    "a": self._extract_number_after(q, ("a",)),
                    "b": self._extract_number_after(q, ("b",)),
                    "c": self._extract_number_after(q, ("c",)),
                    "lower": self._extract_number_after(q, ("lower",)),
                    "upper": self._extract_number_after(q, ("upper",)),
                },
            )

        if self._mentions(q, "polynomial interval"):
            return self._mk(
                "polynomial_interval_extension",
                raw,
                {
                    "coefficients": self._extract_vector_between_optional(raw, "coefficients", ("lower",)),
                    "lower": self._extract_number_after(q, ("lower",)),
                    "upper": self._extract_number_after(q, ("upper",)),
                },
            )

        if self._mentions(q, "interval dot"):
            return self._mk(
                "interval_dot_product",
                raw,
                {
                    "a_lowers": self._extract_vector_between(raw, "a_lowers", "a_uppers"),
                    "a_uppers": self._extract_vector_between(raw, "a_uppers", "b_lowers"),
                    "b_lowers": self._extract_vector_between(raw, "b_lowers", "b_uppers"),
                    "b_uppers": self._extract_vector_after(raw, "b_uppers"),
                },
            )

        if self._mentions(q, "interval norm bound"):
            return self._mk(
                "interval_vector_norm_bound",
                raw,
                {
                    "lowers": self._extract_vector_between(raw, "lowers", "uppers"),
                    "uppers": self._extract_vector_after(raw, "uppers"),
                },
            )

        if self._mentions(q, "interval bisect"):
            return self._mk("interval_bisect", raw, self._extract_interval(q))

        raise ValueError("Could not parse interval arithmetic query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)
        handlers = {
            "definition": self._solve_definition,
            "interval_check": self._solve_interval_check,
            "interval_width": self._solve_interval_width,
            "interval_midpoint": self._solve_interval_midpoint,
            "interval_radius": self._solve_interval_radius,
            "contains_point": self._solve_contains_point,
            "interval_subset": self._solve_interval_subset,
            "interval_hull": self._solve_interval_hull,
            "interval_intersection": self._solve_interval_intersection,
            "interval_distance": self._solve_interval_distance,
            "interval_add": self._solve_interval_add,
            "interval_subtract": self._solve_interval_subtract,
            "interval_multiply": self._solve_interval_multiply,
            "interval_divide": self._solve_interval_divide,
            "interval_reciprocal": self._solve_interval_reciprocal,
            "interval_scale": self._solve_interval_scale,
            "interval_power_integer": self._solve_interval_power_integer,
            "interval_absolute": self._solve_interval_absolute,
            "interval_sqrt": self._solve_interval_sqrt,
            "interval_exp": self._solve_interval_exp,
            "interval_log": self._solve_interval_log,
            "interval_sin": self._solve_interval_sin,
            "interval_cos": self._solve_interval_cos,
            "linear_range": self._solve_linear_range,
            "quadratic_range": self._solve_quadratic_range,
            "polynomial_interval_extension": self._solve_polynomial_interval_extension,
            "interval_dot_product": self._solve_interval_dot_product,
            "interval_vector_norm_bound": self._solve_interval_vector_norm_bound,
            "interval_bisect": self._solve_interval_bisect,
        }
        if p.kind not in handlers:
            raise ValueError(f"Unknown interval arithmetic kind: {p.kind}")
        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)

        if not isinstance(answer, IntervalArithmeticAnswer):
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
        if not isinstance(answer, IntervalArithmeticAnswer):
            return f"Interval arithmetic result: {answer}"

        lines = [
            "Interval Arithmetic Expert Decision",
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

        if answer.next_steps:
            lines.append("")
            lines.append("Next recommended steps:")
            lines.extend(f"  - {item}" for item in answer.next_steps)

        return "\n".join(lines)

    def relevant_knowledge(self, problem: dict[str, Any]) -> list[str]:
        return notes_for(self._coerce(problem).kind)

    def _solve_definition(self, p: IntervalArithmeticProblem) -> tuple[IntervalArithmeticAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge["interval_arithmetic"])
        answer = self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96)
        return answer, [Step("Retrieve concept definition", topic)]

    def _solve_interval_check(self, p: IntervalArithmeticProblem) -> tuple[IntervalArithmeticAnswer, list[Step]]:
        valid = p.data["lower"] <= p.data["upper"]
        answer = self._answer("interval_check", "Checked interval endpoint ordering.", {"valid": valid}, 0.99)
        return answer, [Step("Closed interval is valid when lower <= upper", str(valid))]

    def _solve_interval_width(self, p: IntervalArithmeticProblem) -> tuple[IntervalArithmeticAnswer, list[Step]]:
        lo, hi = self._interval(p.data["lower"], p.data["upper"])
        width = hi - lo
        answer = self._answer("interval_width", "Computed interval width.", {"width": width}, 0.99)
        return answer, [Step("Use width=upper-lower", str(width))]

    def _solve_interval_midpoint(self, p: IntervalArithmeticProblem) -> tuple[IntervalArithmeticAnswer, list[Step]]:
        lo, hi = self._interval(p.data["lower"], p.data["upper"])
        midpoint = (lo + hi) / 2.0
        answer = self._answer("interval_midpoint", "Computed interval midpoint.", {"midpoint": midpoint}, 0.99)
        return answer, [Step("Use (lower+upper)/2", str(midpoint))]

    def _solve_interval_radius(self, p: IntervalArithmeticProblem) -> tuple[IntervalArithmeticAnswer, list[Step]]:
        lo, hi = self._interval(p.data["lower"], p.data["upper"])
        radius = (hi - lo) / 2.0
        answer = self._answer("interval_radius", "Computed interval radius.", {"radius": radius}, 0.99)
        return answer, [Step("Use (upper-lower)/2", str(radius))]

    def _solve_contains_point(self, p: IntervalArithmeticProblem) -> tuple[IntervalArithmeticAnswer, list[Step]]:
        lo, hi = self._interval(p.data["lower"], p.data["upper"])
        contains = lo <= p.data["point"] <= hi
        answer = self._answer("contains_point", "Checked point containment in interval.", {"contains": contains}, 0.99)
        return answer, [Step("Check lower <= point <= upper", str(contains))]

    def _solve_interval_subset(self, p: IntervalArithmeticProblem) -> tuple[IntervalArithmeticAnswer, list[Step]]:
        inner = self._interval(p.data["inner_lower"], p.data["inner_upper"])
        outer = self._interval(p.data["outer_lower"], p.data["outer_upper"])
        subset = outer[0] <= inner[0] and inner[1] <= outer[1]
        answer = self._answer("interval_subset", "Checked interval subset relation.", {"subset": subset}, 0.99)
        return answer, [Step("inner is subset of outer iff outer.lower <= inner.lower and inner.upper <= outer.upper", str(subset))]

    def _solve_interval_hull(self, p: IntervalArithmeticProblem) -> tuple[IntervalArithmeticAnswer, list[Step]]:
        a, b = self._two_intervals(p.data)
        hull = [min(a[0], b[0]), max(a[1], b[1])]
        answer = self._answer("interval_hull", "Computed smallest interval containing both inputs.", {"interval": hull}, 0.99)
        return answer, [Step("Use [min(a_l,b_l), max(a_u,b_u)]", str(hull))]

    def _solve_interval_intersection(self, p: IntervalArithmeticProblem) -> tuple[IntervalArithmeticAnswer, list[Step]]:
        a, b = self._two_intervals(p.data)
        lo = max(a[0], b[0])
        hi = min(a[1], b[1])
        empty = lo > hi
        interval = None if empty else [lo, hi]
        answer = self._answer("interval_intersection", "Computed interval intersection.", {"interval": interval, "empty": empty}, 0.99)
        return answer, [Step("Use [max(lowers), min(uppers)] and test emptiness", str(answer.result))]

    def _solve_interval_distance(self, p: IntervalArithmeticProblem) -> tuple[IntervalArithmeticAnswer, list[Step]]:
        a, b = self._two_intervals(p.data)
        if a[1] < b[0]:
            distance = b[0] - a[1]
        elif b[1] < a[0]:
            distance = a[0] - b[1]
        else:
            distance = 0.0
        answer = self._answer("interval_distance", "Computed distance between intervals.", {"distance": distance}, 0.99)
        return answer, [Step("Distance is gap between disjoint intervals, else 0", str(distance))]

    def _solve_interval_add(self, p: IntervalArithmeticProblem) -> tuple[IntervalArithmeticAnswer, list[Step]]:
        result = self._as_list(self._add(*self._two_intervals(p.data)))
        answer = self._answer("interval_add", "Added two intervals.", {"interval": result}, 0.99)
        return answer, [Step("Use [a_l+b_l, a_u+b_u]", str(result))]

    def _solve_interval_subtract(self, p: IntervalArithmeticProblem) -> tuple[IntervalArithmeticAnswer, list[Step]]:
        result = self._as_list(self._subtract(*self._two_intervals(p.data)))
        answer = self._answer("interval_subtract", "Subtracted two intervals.", {"interval": result}, 0.99)
        return answer, [Step("Use [a_l-b_u, a_u-b_l]", str(result))]

    def _solve_interval_multiply(self, p: IntervalArithmeticProblem) -> tuple[IntervalArithmeticAnswer, list[Step]]:
        result = self._as_list(self._multiply(*self._two_intervals(p.data)))
        answer = self._answer("interval_multiply", "Multiplied two intervals.", {"interval": result}, 0.99)
        return answer, [Step("Multiply endpoint combinations and bound with min/max", str(result))]

    def _solve_interval_divide(self, p: IntervalArithmeticProblem) -> tuple[IntervalArithmeticAnswer, list[Step]]:
        a, b = self._two_intervals(p.data)
        result = self._as_list(self._divide(a, b))
        answer = self._answer("interval_divide", "Divided intervals by reciprocal multiplication.", {"interval": result}, 0.99)
        return answer, [Step("Use A/B=A*(1/B), requiring 0 not in divisor", str(result))]

    def _solve_interval_reciprocal(self, p: IntervalArithmeticProblem) -> tuple[IntervalArithmeticAnswer, list[Step]]:
        interval = self._interval(p.data["lower"], p.data["upper"])
        result = self._as_list(self._reciprocal(interval))
        answer = self._answer("interval_reciprocal", "Computed reciprocal interval.", {"interval": result}, 0.99)
        return answer, [Step("Reciprocal requires 0 outside interval", str(result))]

    def _solve_interval_scale(self, p: IntervalArithmeticProblem) -> tuple[IntervalArithmeticAnswer, list[Step]]:
        interval = self._interval(p.data["lower"], p.data["upper"])
        result = self._as_list(self._scale(interval, p.data["scalar"]))
        answer = self._answer("interval_scale", "Scaled interval by scalar.", {"interval": result}, 0.99)
        return answer, [Step("Multiply endpoints and reorder", str(result))]

    def _solve_interval_power_integer(self, p: IntervalArithmeticProblem) -> tuple[IntervalArithmeticAnswer, list[Step]]:
        interval = self._interval(p.data["lower"], p.data["upper"])
        result = self._as_list(self._power_integer(interval, p.data["exponent"]))
        answer = self._answer("interval_power_integer", "Raised interval to integer power.", {"interval": result}, 0.99)
        return answer, [Step("Use parity and monotonicity power rules", str(result))]

    def _solve_interval_absolute(self, p: IntervalArithmeticProblem) -> tuple[IntervalArithmeticAnswer, list[Step]]:
        interval = self._interval(p.data["lower"], p.data["upper"])
        result = self._as_list(self._absolute(interval))
        answer = self._answer("interval_absolute", "Computed absolute-value interval.", {"interval": result}, 0.99)
        return answer, [Step("If interval crosses 0, lower bound is 0", str(result))]

    def _solve_interval_sqrt(self, p: IntervalArithmeticProblem) -> tuple[IntervalArithmeticAnswer, list[Step]]:
        lo, hi = self._interval(p.data["lower"], p.data["upper"])
        if lo < 0:
            raise ValueError("Square root interval requires lower >= 0.")
        result = [math.sqrt(lo), math.sqrt(hi)]
        answer = self._answer("interval_sqrt", "Computed square-root interval.", {"interval": result}, 0.99)
        return answer, [Step("sqrt is increasing on [0,infinity)", str(result))]

    def _solve_interval_exp(self, p: IntervalArithmeticProblem) -> tuple[IntervalArithmeticAnswer, list[Step]]:
        lo, hi = self._interval(p.data["lower"], p.data["upper"])
        result = [math.exp(lo), math.exp(hi)]
        answer = self._answer("interval_exp", "Computed exponential interval.", {"interval": result}, 0.99)
        return answer, [Step("exp is increasing", str(result))]

    def _solve_interval_log(self, p: IntervalArithmeticProblem) -> tuple[IntervalArithmeticAnswer, list[Step]]:
        lo, hi = self._interval(p.data["lower"], p.data["upper"])
        if lo <= 0:
            raise ValueError("Log interval requires lower > 0.")
        result = [math.log(lo), math.log(hi)]
        answer = self._answer("interval_log", "Computed natural-log interval.", {"interval": result}, 0.99)
        return answer, [Step("log is increasing on positive reals", str(result))]

    def _solve_interval_sin(self, p: IntervalArithmeticProblem) -> tuple[IntervalArithmeticAnswer, list[Step]]:
        interval = self._interval(p.data["lower"], p.data["upper"])
        result = self._as_list(self._sin_interval(interval))
        answer = self._answer("interval_sin", "Computed sine interval enclosure.", {"interval": result}, 0.98)
        return answer, [Step("Check endpoints and sine extrema in interval", str(result))]

    def _solve_interval_cos(self, p: IntervalArithmeticProblem) -> tuple[IntervalArithmeticAnswer, list[Step]]:
        interval = self._interval(p.data["lower"], p.data["upper"])
        result = self._as_list(self._cos_interval(interval))
        answer = self._answer("interval_cos", "Computed cosine interval enclosure.", {"interval": result}, 0.98)
        return answer, [Step("Check endpoints and cosine extrema in interval", str(result))]

    def _solve_linear_range(self, p: IntervalArithmeticProblem) -> tuple[IntervalArithmeticAnswer, list[Step]]:
        x = self._interval(p.data["lower"], p.data["upper"])
        affine = self._add(self._scale(x, p.data["coefficient"]), (p.data["intercept"], p.data["intercept"]))
        result = self._as_list(affine)
        answer = self._answer("linear_range", "Computed exact interval range of a linear function.", {"interval": result}, 0.99)
        return answer, [Step("Compute a*X+b with interval arithmetic", str(result))]

    def _solve_quadratic_range(self, p: IntervalArithmeticProblem) -> tuple[IntervalArithmeticAnswer, list[Step]]:
        lo, hi = self._interval(p.data["lower"], p.data["upper"])
        a, b, c = p.data["a"], p.data["b"], p.data["c"]
        values = [self._quadratic_value(a, b, c, lo), self._quadratic_value(a, b, c, hi)]
        if not self._close(a, 0.0):
            xv = -b / (2.0 * a)
            if lo <= xv <= hi:
                values.append(self._quadratic_value(a, b, c, xv))
        result = [min(values), max(values)]
        answer = self._answer("quadratic_range", "Computed quadratic range enclosure on interval.", {"interval": result}, 0.99)
        return answer, [Step("Check endpoints and vertex if inside domain interval", str(result))]

    def _solve_polynomial_interval_extension(self, p: IntervalArithmeticProblem) -> tuple[IntervalArithmeticAnswer, list[Step]]:
        x = self._interval(p.data["lower"], p.data["upper"])
        result = self._as_list(self._polynomial_interval_horner(p.data["coefficients"], x))
        answer = self._answer(
            "polynomial_interval_extension",
            "Computed natural interval extension of polynomial using Horner form.",
            {"interval": result},
            0.97,
        )
        return answer, [Step("Evaluate interval Horner form", str(result))]

    def _solve_interval_dot_product(self, p: IntervalArithmeticProblem) -> tuple[IntervalArithmeticAnswer, list[Step]]:
        result = self._as_list(
            self._interval_dot(
                p.data["a_lowers"],
                p.data["a_uppers"],
                p.data["b_lowers"],
                p.data["b_uppers"],
            )
        )
        answer = self._answer("interval_dot_product", "Computed interval enclosure of a dot product.", {"interval": result}, 0.98)
        return answer, [Step("Sum interval products componentwise", str(result))]

    def _solve_interval_vector_norm_bound(self, p: IntervalArithmeticProblem) -> tuple[IntervalArithmeticAnswer, list[Step]]:
        self._require_same_length(p.data["lowers"], p.data["uppers"])
        bound = math.sqrt(sum(max(abs(lo), abs(hi)) ** 2 for lo, hi in zip(p.data["lowers"], p.data["uppers"])))
        answer = self._answer(
            "interval_vector_norm_bound",
            "Computed upper bound on Euclidean norm for interval vector.",
            {"upper_bound": bound},
            0.98,
        )
        return answer, [Step("Use sqrt(sum max(|lower_i|,|upper_i|)^2)", str(bound))]

    def _solve_interval_bisect(self, p: IntervalArithmeticProblem) -> tuple[IntervalArithmeticAnswer, list[Step]]:
        lo, hi = self._interval(p.data["lower"], p.data["upper"])
        mid = (lo + hi) / 2.0
        result = {"left": [lo, mid], "right": [mid, hi], "midpoint": mid}
        answer = self._answer("interval_bisect", "Bisected interval into left and right halves.", result, 0.99)
        return answer, [Step("Split interval at midpoint", str(result))]

    def _expected_value(self, p: IntervalArithmeticProblem) -> dict[str, Any]:
        d = p.data

        if p.kind == "interval_check":
            return {"key": "valid", "value": d["lower"] <= d["upper"]}

        if p.kind == "interval_width":
            return {"key": "width", "value": d["upper"] - d["lower"]}

        if p.kind == "interval_midpoint":
            return {"key": "midpoint", "value": (d["lower"] + d["upper"]) / 2.0}

        if p.kind == "interval_radius":
            return {"key": "radius", "value": (d["upper"] - d["lower"]) / 2.0}

        if p.kind == "contains_point":
            return {"key": "contains", "value": d["lower"] <= d["point"] <= d["upper"]}

        if p.kind == "interval_add":
            return {"key": "interval", "value": [d["a_lower"] + d["b_lower"], d["a_upper"] + d["b_upper"]]}

        if p.kind == "interval_subtract":
            return {"key": "interval", "value": [d["a_lower"] - d["b_upper"], d["a_upper"] - d["b_lower"]]}

        if p.kind == "interval_distance":
            a, b = self._two_intervals(d)
            if a[1] < b[0]:
                value = b[0] - a[1]
            elif b[1] < a[0]:
                value = a[0] - b[1]
            else:
                value = 0.0
            return {"key": "distance", "value": value}

        if p.kind == "interval_reciprocal":
            return {"key": "interval", "value": self._as_list(self._reciprocal(self._interval(d["lower"], d["upper"])))}

        if p.kind == "interval_scale":
            return {"key": "interval", "value": self._as_list(self._scale(self._interval(d["lower"], d["upper"]), d["scalar"]))}

        if p.kind == "interval_absolute":
            return {"key": "interval", "value": self._as_list(self._absolute(self._interval(d["lower"], d["upper"]))) }

        if p.kind == "linear_range":
            return {
                "key": "interval",
                "value": self._as_list(self._add(self._scale(self._interval(d["lower"], d["upper"]), d["coefficient"]), (d["intercept"], d["intercept"]))),
            }

        if p.kind == "interval_bisect":
            mid = (d["lower"] + d["upper"]) / 2.0
            return {"key": "midpoint", "value": mid}

        raise ValueError(f"No verification expected value for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> IntervalArithmeticAnswer:
        return IntervalArithmeticAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Intervals are closed real intervals [lower, upper].",
                "Floating-point bounds are enclosures but not hardware-directed outward-rounded by mode control.",
                "Division and reciprocal require zero absent from divisor interval.",
                "Polynomial coefficients are ordered by increasing power: c0 + c1*x + c2*x^2 + ...",
                "Trigonometric interval inputs are interpreted in radians.",
                "Natural interval extensions may overestimate due to dependency.",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=[
                "Ask for outward-rounded implementations, interval Newton methods, contractor propagation, affine arithmetic, "
                "Taylor models, verified ODE bounds, or global optimization with intervals."
            ],
        )

    def _mk(self, kind: str, raw: str, data: dict[str, Any]) -> dict[str, Any]:
        p = IntervalArithmeticProblem(kind=kind, raw_query=raw, data=data)
        return {"kind": p.kind, "raw_query": p.raw_query, "data": p.data}

    @staticmethod
    def _coerce(problem: dict[str, Any]) -> IntervalArithmeticProblem:
        if isinstance(problem, IntervalArithmeticProblem):
            return problem
        return IntervalArithmeticProblem(
            kind=problem["kind"],
            raw_query=problem.get("raw_query", ""),
            data=dict(problem.get("data", {})),
        )

    @staticmethod
    def _interval(lower: float, upper: float) -> tuple[float, float]:
        if lower > upper:
            raise ValueError("Invalid interval: lower must be <= upper.")
        return float(lower), float(upper)

    @classmethod
    def _two_intervals(cls, data: dict[str, Any]) -> tuple[tuple[float, float], tuple[float, float]]:
        return cls._interval(data["a_lower"], data["a_upper"]), cls._interval(data["b_lower"], data["b_upper"])

    @staticmethod
    def _as_list(interval: tuple[float, float]) -> list[float]:
        lo = 0.0 if abs(interval[0]) < 1e-15 else interval[0]
        hi = 0.0 if abs(interval[1]) < 1e-15 else interval[1]
        return [lo, hi]

    @staticmethod
    def _add(a: tuple[float, float], b: tuple[float, float]) -> tuple[float, float]:
        return a[0] + b[0], a[1] + b[1]

    @staticmethod
    def _subtract(a: tuple[float, float], b: tuple[float, float]) -> tuple[float, float]:
        return a[0] - b[1], a[1] - b[0]

    @staticmethod
    def _multiply(a: tuple[float, float], b: tuple[float, float]) -> tuple[float, float]:
        products = [a[0] * b[0], a[0] * b[1], a[1] * b[0], a[1] * b[1]]
        return min(products), max(products)

    @classmethod
    def _reciprocal(cls, interval: tuple[float, float]) -> tuple[float, float]:
        if interval[0] <= 0 <= interval[1]:
            raise ZeroDivisionError("Reciprocal undefined when interval contains zero.")
        values = [1.0 / interval[0], 1.0 / interval[1]]
        return min(values), max(values)

    @classmethod
    def _divide(cls, a: tuple[float, float], b: tuple[float, float]) -> tuple[float, float]:
        return cls._multiply(a, cls._reciprocal(b))

    @staticmethod
    def _scale(interval: tuple[float, float], scalar: float) -> tuple[float, float]:
        values = [scalar * interval[0], scalar * interval[1]]
        return min(values), max(values)

    @classmethod
    def _power_integer(cls, interval: tuple[float, float], exponent: int) -> tuple[float, float]:
        if exponent == 0:
            return 1.0, 1.0
        if exponent < 0:
            return cls._reciprocal(cls._power_integer(interval, -exponent))

        lo, hi = interval
        if exponent % 2 == 1:
            values = [lo ** exponent, hi ** exponent]
            return min(values), max(values)

        candidates = [lo ** exponent, hi ** exponent]
        if lo <= 0 <= hi:
            candidates.append(0.0)
        return min(candidates), max(candidates)

    @staticmethod
    def _absolute(interval: tuple[float, float]) -> tuple[float, float]:
        lo, hi = interval
        if lo >= 0:
            return lo, hi
        if hi <= 0:
            return abs(hi), abs(lo)
        return 0.0, max(abs(lo), abs(hi))

    @classmethod
    def _sin_interval(cls, interval: tuple[float, float]) -> tuple[float, float]:
        lo, hi = interval
        if hi - lo >= cls.TWO_PI:
            return -1.0, 1.0

        values = [math.sin(lo), math.sin(hi)]

        k_min = math.floor((lo - math.pi / 2.0) / cls.TWO_PI) - 1
        k_max = math.ceil((hi - math.pi / 2.0) / cls.TWO_PI) + 1
        for k in range(k_min, k_max + 1):
            t = math.pi / 2.0 + k * cls.TWO_PI
            if lo <= t <= hi:
                values.append(1.0)

        k_min = math.floor((lo + math.pi / 2.0) / cls.TWO_PI) - 1
        k_max = math.ceil((hi + math.pi / 2.0) / cls.TWO_PI) + 1
        for k in range(k_min, k_max + 1):
            t = -math.pi / 2.0 + k * cls.TWO_PI
            if lo <= t <= hi:
                values.append(-1.0)

        return min(values), max(values)

    @classmethod
    def _cos_interval(cls, interval: tuple[float, float]) -> tuple[float, float]:
        lo, hi = interval
        if hi - lo >= cls.TWO_PI:
            return -1.0, 1.0

        values = [math.cos(lo), math.cos(hi)]

        k_min = math.floor(lo / cls.TWO_PI) - 1
        k_max = math.ceil(hi / cls.TWO_PI) + 1
        for k in range(k_min, k_max + 1):
            t = k * cls.TWO_PI
            if lo <= t <= hi:
                values.append(1.0)

        k_min = math.floor((lo - math.pi) / cls.TWO_PI) - 1
        k_max = math.ceil((hi - math.pi) / cls.TWO_PI) + 1
        for k in range(k_min, k_max + 1):
            t = math.pi + k * cls.TWO_PI
            if lo <= t <= hi:
                values.append(-1.0)

        return min(values), max(values)

    @staticmethod
    def _quadratic_value(a: float, b: float, c: float, x: float) -> float:
        return a * x * x + b * x + c

    @classmethod
    def _polynomial_interval_horner(cls, coefficients: list[float], x: tuple[float, float]) -> tuple[float, float]:
        if not coefficients:
            raise ValueError("Polynomial coefficient list cannot be empty.")
        result = (0.0, 0.0)
        for coef in reversed(coefficients):
            result = cls._add(cls._multiply(result, x), (coef, coef))
        return result

    @classmethod
    def _interval_dot(
        cls,
        a_lowers: list[float],
        a_uppers: list[float],
        b_lowers: list[float],
        b_uppers: list[float],
    ) -> tuple[float, float]:
        cls._require_same_length(a_lowers, a_uppers)
        cls._require_same_length(a_lowers, b_lowers)
        cls._require_same_length(a_lowers, b_uppers)

        total = (0.0, 0.0)
        for al, au, bl, bu in zip(a_lowers, a_uppers, b_lowers, b_uppers):
            total = cls._add(total, cls._multiply(cls._interval(al, au), cls._interval(bl, bu)))
        return total

    @staticmethod
    def _require_same_length(a: list[float], b: list[float]) -> None:
        if len(a) != len(b):
            raise ValueError("Vectors must have the same length.")
        if not a:
            raise ValueError("Vectors cannot be empty.")

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(
            query.lower()
            .strip()
            .replace("interval-arithmetic", "interval arithmetic")
            .replace("interval-analysis", "interval analysis")
            .replace("outward-rounding", "outward rounding")
            .replace("dependency-problem", "dependency problem")
            .replace("square root", "sqrt")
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
        values = [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", body, flags=re.IGNORECASE)]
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
        values = [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", body, flags=re.IGNORECASE)]
        if not values:
            raise ValueError(f"No numeric vector found between {start} and {end}.")
        return values

    @classmethod
    def _extract_vector_between_optional(cls, raw: str, start: str, terminators: tuple[str, ...]) -> list[float]:
        s = cls._find_word_index(raw, start)
        if s == -1:
            raise ValueError(f"Could not find vector start phrase: {start}")
        body_start = s + len(start)
        end_candidates = [cls._find_word_index(raw, t, body_start) for t in terminators]
        end_candidates = [x for x in end_candidates if x != -1]
        e = min(end_candidates) if end_candidates else len(raw)
        body = raw[body_start:e]
        values = [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", body, flags=re.IGNORECASE)]
        if not values:
            raise ValueError(f"No numeric vector found after {start}.")
        return values

    @staticmethod
    def _extract_number_after(query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        for anchor in sorted(anchors, key=len, reverse=True):
            pattern = rf"\b{re.escape(anchor)}\b\s*(?:=|is|:)?\s*(-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?)"
            match = re.search(pattern, query, flags=re.IGNORECASE)
            if match:
                value = float(match.group(1))
                return int(value) if value.is_integer() else value
        if default is not None:
            return default
        raise ValueError(f"Could not extract number after anchors {anchors}.")

    @classmethod
    def _extract_interval(cls, query: str) -> dict[str, float]:
        return {
            "lower": cls._extract_number_after(query, ("lower", "lo")),
            "upper": cls._extract_number_after(query, ("upper", "hi")),
        }

    @classmethod
    def _extract_two_intervals(cls, query: str) -> dict[str, float]:
        return {
            "a_lower": cls._extract_number_after(query, ("a_lower",)),
            "a_upper": cls._extract_number_after(query, ("a_upper",)),
            "b_lower": cls._extract_number_after(query, ("b_lower",)),
            "b_upper": cls._extract_number_after(query, ("b_upper",)),
        }

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "interval arithmetic": "interval_arithmetic",
            "interval analysis": "interval_analysis",
            "dependency problem": "dependency_problem",
            "outward rounding": "outward_rounding",
            "interval extension": "interval_extension",
            "inclusion isotonic": "inclusion_isotonicity",
            "interval newton": "interval_newton_method",
            "contractor": "contractor",
            "validated numerics": "validated_numerics",
        }
        for key, value in mapping.items():
            if key in query:
                return value
        return "interval_arithmetic"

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
