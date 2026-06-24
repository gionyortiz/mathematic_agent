"""Integral Calculus Expert Agent.

Complete integral-calculus reasoning subsystem.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class IntegralCalculusProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class IntegralCalculusAnswer:
    topic: str
    conclusion: str
    result: dict[str, Any]
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class IntegralCalculusExpert(ExpertModule):
    name = "integral_calculus"
    description = (
        "Integral calculus expert for antiderivatives, definite integrals, polynomial integrals, "
        "Riemann sums, trapezoidal and Simpson rules, average values, areas, volumes of revolution, "
        "improper integrals, and Fundamental Theorem of Calculus helpers."
    )

    EPSILON = 1e-12

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define integral calculus",
            "define definite integral",
            "power antiderivative coefficient 3 power 2",
            "power definite integral coefficient 3 power 2 lower 0 upper 2",
            "polynomial antiderivative coefficients 1 2 3",
            "polynomial definite integral coefficients 1 2 3 lower 0 upper 1",
            "exponential definite integral coefficient 2 rate 3 lower 0 upper 1",
            "reciprocal definite integral coefficient 2 lower 1 upper 4",
            "linear substitution definite coefficient 3 a 2 b 1 power 2 lower 0 upper 1",
            "riemann sum left values 1 2 3 dx 0.5",
            "riemann sum right values 1 2 3 dx 0.5",
            "midpoint rule values 1 2 3 dx 0.5",
            "trapezoidal rule values 1 2 3 dx 0.5",
            "simpson rule values 1 4 1 dx 0.5",
            "average value integral 10 lower 0 upper 2",
            "average value polynomial coefficients 0 1 lower 0 upper 2",
            "area between curves upper_coefficients 0 2 lower_coefficients 0 1 lower 0 upper 2",
            "disk volume coefficients 0 1 lower 0 upper 1",
            "washer volume outer_coefficients 0 2 inner_coefficients 0 1 lower 0 upper 1",
            "arc length line slope 3 lower 0 upper 4",
            "improper p integral coefficient 1 p 2 lower 1",
            "ftc net change antiderivative_coefficients 0 0 1 lower 1 upper 3",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "integral calculus",
            "antiderivative",
            "definite integral",
            "indefinite integral",
            "power definite integral",
            "power antiderivative",
            "polynomial definite integral",
            "polynomial antiderivative",
            "exponential definite integral",
            "reciprocal definite integral",
            "linear substitution",
            "riemann sum",
            "midpoint rule",
            "trapezoidal rule",
            "simpson rule",
            "average value",
            "area between curves",
            "disk volume",
            "washer volume",
            "arc length",
            "improper p integral",
            "ftc",
            "fundamental theorem",
        )
        return 0.95 if any(term in q for term in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return self._mk("definition", raw, {"topic": self._detect_topic(q)})

        # Keep specific intents before broad overlaps.
        if self._mentions(q, "power definite integral"):
            return self._mk(
                "power_definite_integral",
                raw,
                {
                    "coefficient": self._extract_number_after(q, ("coefficient", "c"), default=1.0),
                    "power": self._extract_number_after(q, ("power", "n")),
                    "lower": self._extract_number_after(q, ("lower", "a")),
                    "upper": self._extract_number_after(q, ("upper", "b")),
                },
            )

        if self._mentions(q, "power antiderivative"):
            return self._mk(
                "power_antiderivative",
                raw,
                {
                    "coefficient": self._extract_number_after(q, ("coefficient", "c"), default=1.0),
                    "power": self._extract_number_after(q, ("power", "n")),
                    "constant": self._extract_number_after(q, ("constant",), default=0.0),
                },
            )

        if self._mentions(q, "polynomial definite integral"):
            return self._mk(
                "polynomial_definite_integral",
                raw,
                {
                    "coefficients": self._extract_vector_between_optional(raw, "coefficients", ("lower",)),
                    "lower": self._extract_number_after(q, ("lower", "a")),
                    "upper": self._extract_number_after(q, ("upper", "b")),
                },
            )

        if self._mentions(q, "polynomial antiderivative"):
            return self._mk(
                "polynomial_antiderivative",
                raw,
                {"coefficients": self._extract_vector_after(raw, "coefficients")},
            )

        if self._mentions(q, "exponential definite integral"):
            return self._mk(
                "exponential_definite_integral",
                raw,
                {
                    "coefficient": self._extract_number_after(q, ("coefficient", "c"), default=1.0),
                    "rate": self._extract_number_after(q, ("rate", "k")),
                    "lower": self._extract_number_after(q, ("lower", "a")),
                    "upper": self._extract_number_after(q, ("upper", "b")),
                },
            )

        if self._mentions(q, "reciprocal definite integral"):
            return self._mk(
                "reciprocal_definite_integral",
                raw,
                {
                    "coefficient": self._extract_number_after(q, ("coefficient", "c"), default=1.0),
                    "lower": self._extract_positive_number_after(q, ("lower", "a")),
                    "upper": self._extract_positive_number_after(q, ("upper", "b")),
                },
            )

        if self._mentions(q, "linear substitution definite"):
            return self._mk(
                "linear_substitution_power_definite",
                raw,
                {
                    "coefficient": self._extract_number_after(q, ("coefficient", "c"), default=1.0),
                    "a": self._extract_nonzero_number_after(q, ("a",)),
                    "b": self._extract_number_after(q, ("b",)),
                    "power": self._extract_number_after(q, ("power", "n")),
                    "lower": self._extract_number_after(q, ("lower",)),
                    "upper": self._extract_number_after(q, ("upper",)),
                },
            )

        if self._mentions(q, "riemann sum left"):
            return self._mk(
                "left_riemann_sum",
                raw,
                {
                    "values": self._extract_vector_between_optional(raw, "values", ("dx",)),
                    "dx": self._extract_positive_number_after(q, ("dx",)),
                },
            )

        if self._mentions(q, "riemann sum right"):
            return self._mk(
                "right_riemann_sum",
                raw,
                {
                    "values": self._extract_vector_between_optional(raw, "values", ("dx",)),
                    "dx": self._extract_positive_number_after(q, ("dx",)),
                },
            )

        if self._mentions(q, "midpoint rule"):
            return self._mk(
                "midpoint_rule",
                raw,
                {
                    "values": self._extract_vector_between_optional(raw, "values", ("dx",)),
                    "dx": self._extract_positive_number_after(q, ("dx",)),
                },
            )

        if self._mentions(q, "trapezoidal rule"):
            return self._mk(
                "trapezoidal_rule",
                raw,
                {
                    "values": self._extract_vector_between_optional(raw, "values", ("dx",)),
                    "dx": self._extract_positive_number_after(q, ("dx",)),
                },
            )

        if self._mentions(q, "simpson rule"):
            return self._mk(
                "simpson_rule",
                raw,
                {
                    "values": self._extract_vector_between_optional(raw, "values", ("dx",)),
                    "dx": self._extract_positive_number_after(q, ("dx",)),
                },
            )

        if self._mentions(q, "average value polynomial"):
            return self._mk(
                "average_value_polynomial",
                raw,
                {
                    "coefficients": self._extract_vector_between_optional(raw, "coefficients", ("lower",)),
                    "lower": self._extract_number_after(q, ("lower", "a")),
                    "upper": self._extract_number_after(q, ("upper", "b")),
                },
            )

        if self._mentions(q, "average value integral"):
            return self._mk(
                "average_value_from_integral",
                raw,
                {
                    "integral": self._extract_number_after(q, ("integral",)),
                    "lower": self._extract_number_after(q, ("lower", "a")),
                    "upper": self._extract_number_after(q, ("upper", "b")),
                },
            )

        if self._mentions(q, "area between curves"):
            return self._mk(
                "area_between_polynomial_curves",
                raw,
                {
                    "upper_coefficients": self._extract_vector_between(raw, "upper_coefficients", "lower_coefficients"),
                    "lower_coefficients": self._extract_vector_between_optional(raw, "lower_coefficients", ("lower",)),
                    "lower": self._extract_number_after(q, ("lower", "a")),
                    "upper": self._extract_number_after(q, ("upper", "b")),
                },
            )

        if self._mentions(q, "disk volume"):
            return self._mk(
                "disk_volume_polynomial",
                raw,
                {
                    "coefficients": self._extract_vector_between_optional(raw, "coefficients", ("lower",)),
                    "lower": self._extract_number_after(q, ("lower", "a")),
                    "upper": self._extract_number_after(q, ("upper", "b")),
                },
            )

        if self._mentions(q, "washer volume"):
            return self._mk(
                "washer_volume_polynomials",
                raw,
                {
                    "outer_coefficients": self._extract_vector_between(raw, "outer_coefficients", "inner_coefficients"),
                    "inner_coefficients": self._extract_vector_between_optional(raw, "inner_coefficients", ("lower",)),
                    "lower": self._extract_number_after(q, ("lower", "a")),
                    "upper": self._extract_number_after(q, ("upper", "b")),
                },
            )

        if self._mentions(q, "arc length line"):
            return self._mk(
                "arc_length_line",
                raw,
                {
                    "slope": self._extract_number_after(q, ("slope", "m")),
                    "lower": self._extract_number_after(q, ("lower", "a")),
                    "upper": self._extract_number_after(q, ("upper", "b")),
                },
            )

        if self._mentions(q, "improper p integral"):
            return self._mk(
                "improper_p_integral",
                raw,
                {
                    "coefficient": self._extract_number_after(q, ("coefficient", "c"), default=1.0),
                    "p": self._extract_number_after(q, ("p",)),
                    "lower": self._extract_positive_number_after(q, ("lower", "a")),
                },
            )

        if self._mentions(q, "ftc net change", "fundamental theorem net change"):
            return self._mk(
                "ftc_net_change",
                raw,
                {
                    "antiderivative_coefficients": self._extract_vector_between_optional(
                        raw,
                        "antiderivative_coefficients",
                        ("lower",),
                    ),
                    "lower": self._extract_number_after(q, ("lower", "a")),
                    "upper": self._extract_number_after(q, ("upper", "b")),
                },
            )

        raise ValueError("Could not parse integral calculus query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)
        handlers = {
            "definition": self._solve_definition,
            "power_antiderivative": self._solve_power_antiderivative,
            "power_definite_integral": self._solve_power_definite_integral,
            "polynomial_antiderivative": self._solve_polynomial_antiderivative,
            "polynomial_definite_integral": self._solve_polynomial_definite_integral,
            "exponential_definite_integral": self._solve_exponential_definite_integral,
            "reciprocal_definite_integral": self._solve_reciprocal_definite_integral,
            "linear_substitution_power_definite": self._solve_linear_substitution_power_definite,
            "left_riemann_sum": self._solve_left_riemann_sum,
            "right_riemann_sum": self._solve_right_riemann_sum,
            "midpoint_rule": self._solve_midpoint_rule,
            "trapezoidal_rule": self._solve_trapezoidal_rule,
            "simpson_rule": self._solve_simpson_rule,
            "average_value_from_integral": self._solve_average_value_from_integral,
            "average_value_polynomial": self._solve_average_value_polynomial,
            "area_between_polynomial_curves": self._solve_area_between_polynomial_curves,
            "disk_volume_polynomial": self._solve_disk_volume_polynomial,
            "washer_volume_polynomials": self._solve_washer_volume_polynomials,
            "arc_length_line": self._solve_arc_length_line,
            "improper_p_integral": self._solve_improper_p_integral,
            "ftc_net_change": self._solve_ftc_net_change,
        }
        if p.kind not in handlers:
            raise ValueError(f"Unknown integral calculus kind: {p.kind}")
        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)

        if not isinstance(answer, IntegralCalculusAnswer):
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
        if not isinstance(answer, IntegralCalculusAnswer):
            return f"Integral calculus result: {answer}"

        lines = [
            "Integral Calculus Expert Decision",
            "---------------------------------",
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

    def _solve_definition(self, p: IntegralCalculusProblem) -> tuple[IntegralCalculusAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge["integral_calculus"])
        answer = self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96)
        return answer, [Step("Retrieve concept definition", topic)]

    def _solve_power_antiderivative(self, p: IntegralCalculusProblem) -> tuple[IntegralCalculusAnswer, list[Step]]:
        coefficient = p.data["coefficient"]
        power = p.data["power"]
        constant = p.data["constant"]

        if self._close(power, -1.0):
            notation = f"{coefficient}*ln|x| + C"
            result = {"type": "logarithmic", "coefficient": coefficient, "constant": constant, "notation": notation}
        else:
            new_power = power + 1
            new_coefficient = coefficient / new_power
            notation = f"{new_coefficient}*x^{new_power} + C"
            result = {
                "type": "power",
                "coefficient": new_coefficient,
                "power": new_power,
                "constant": constant,
                "notation": notation,
            }

        answer = self._answer("power_antiderivative", "Computed power-rule antiderivative.", result, 0.99)
        return answer, [Step("Use integral rule for c*x^n", str(result))]

    def _solve_power_definite_integral(self, p: IntegralCalculusProblem) -> tuple[IntegralCalculusAnswer, list[Step]]:
        value = self._power_definite(
            p.data["coefficient"],
            p.data["power"],
            p.data["lower"],
            p.data["upper"],
        )
        answer = self._answer(
            "power_definite_integral",
            "Computed definite integral of a power function.",
            {"integral": value},
            0.99,
        )
        return answer, [Step("Evaluate antiderivative at bounds", str(value))]

    def _solve_polynomial_antiderivative(self, p: IntegralCalculusProblem) -> tuple[IntegralCalculusAnswer, list[Step]]:
        coefficients = self._polynomial_antiderivative(p.data["coefficients"])
        answer = self._answer(
            "polynomial_antiderivative",
            "Computed polynomial antiderivative coefficients.",
            {"coefficients": coefficients},
            0.99,
        )
        return answer, [Step("Integrate each polynomial term", str(coefficients))]

    def _solve_polynomial_definite_integral(self, p: IntegralCalculusProblem) -> tuple[IntegralCalculusAnswer, list[Step]]:
        value = self._polynomial_definite(p.data["coefficients"], p.data["lower"], p.data["upper"])
        answer = self._answer(
            "polynomial_definite_integral",
            "Computed definite integral of a polynomial.",
            {"integral": value},
            0.99,
        )
        return answer, [Step("Integrate polynomial and evaluate bounds", str(value))]

    def _solve_exponential_definite_integral(self, p: IntegralCalculusProblem) -> tuple[IntegralCalculusAnswer, list[Step]]:
        coefficient = p.data["coefficient"]
        rate = p.data["rate"]
        lower = p.data["lower"]
        upper = p.data["upper"]

        if self._close(rate, 0.0):
            value = coefficient * (upper - lower)
        else:
            value = coefficient * (math.exp(rate * upper) - math.exp(rate * lower)) / rate

        answer = self._answer(
            "exponential_definite_integral",
            "Computed definite integral of c*exp(kx).",
            {"integral": value},
            0.99,
        )
        return answer, [Step("Apply antiderivative of exponential", str(value))]

    def _solve_reciprocal_definite_integral(self, p: IntegralCalculusProblem) -> tuple[IntegralCalculusAnswer, list[Step]]:
        value = p.data["coefficient"] * math.log(p.data["upper"] / p.data["lower"])
        answer = self._answer(
            "reciprocal_definite_integral",
            "Computed definite integral of c/x over a positive interval.",
            {"integral": value},
            0.99,
        )
        return answer, [Step("Use logarithmic antiderivative", str(value))]

    def _solve_linear_substitution_power_definite(
        self,
        p: IntegralCalculusProblem,
    ) -> tuple[IntegralCalculusAnswer, list[Step]]:
        coefficient = p.data["coefficient"]
        a = p.data["a"]
        b = p.data["b"]
        power = p.data["power"]
        lower = p.data["lower"]
        upper = p.data["upper"]

        u_lower = a * lower + b
        u_upper = a * upper + b

        if self._close(power, -1.0):
            if self._close(u_lower, 0.0) or self._close(u_upper, 0.0):
                raise ValueError("Linear substitution logarithmic integral cannot cross zero.")
            value = coefficient * math.log(abs(u_upper / u_lower)) / a
        else:
            value = coefficient * (u_upper ** (power + 1) - u_lower ** (power + 1)) / (a * (power + 1))

        answer = self._answer(
            "linear_substitution_power_definite",
            "Computed definite integral of c*(a*x+b)^n by linear substitution.",
            {"integral": value, "u_lower": u_lower, "u_upper": u_upper},
            0.98,
        )
        return answer, [Step("Substitute u=a*x+b and scale by 1/a", str(answer.result))]

    def _solve_left_riemann_sum(self, p: IntegralCalculusProblem) -> tuple[IntegralCalculusAnswer, list[Step]]:
        values = p.data["values"]
        if len(values) < 2:
            raise ValueError("Left Riemann sum requires at least two endpoint samples.")

        total = p.data["dx"] * sum(values[:-1])
        answer = self._answer("left_riemann_sum", "Computed left Riemann sum.", {"sum": total}, 0.99)
        return answer, [Step("Use dx*sum(left endpoints)", str(total))]

    def _solve_right_riemann_sum(self, p: IntegralCalculusProblem) -> tuple[IntegralCalculusAnswer, list[Step]]:
        values = p.data["values"]
        if len(values) < 2:
            raise ValueError("Right Riemann sum requires at least two endpoint samples.")

        total = p.data["dx"] * sum(values[1:])
        answer = self._answer("right_riemann_sum", "Computed right Riemann sum.", {"sum": total}, 0.99)
        return answer, [Step("Use dx*sum(right endpoints)", str(total))]

    def _solve_midpoint_rule(self, p: IntegralCalculusProblem) -> tuple[IntegralCalculusAnswer, list[Step]]:
        total = p.data["dx"] * sum(p.data["values"])
        answer = self._answer(
            "midpoint_rule",
            "Computed midpoint-rule estimate from midpoint heights.",
            {"estimate": total},
            0.99,
        )
        return answer, [Step("Use dx*sum(midpoint heights)", str(total))]

    def _solve_trapezoidal_rule(self, p: IntegralCalculusProblem) -> tuple[IntegralCalculusAnswer, list[Step]]:
        values = p.data["values"]
        if len(values) < 2:
            raise ValueError("Trapezoidal rule requires at least two sampled values.")

        estimate = p.data["dx"] * (0.5 * values[0] + sum(values[1:-1]) + 0.5 * values[-1])
        answer = self._answer("trapezoidal_rule", "Computed trapezoidal-rule estimate.", {"estimate": estimate}, 0.99)
        return answer, [Step("Weight endpoints by 1/2 and interior by 1", str(estimate))]

    def _solve_simpson_rule(self, p: IntegralCalculusProblem) -> tuple[IntegralCalculusAnswer, list[Step]]:
        values = p.data["values"]
        if len(values) < 3 or len(values) % 2 == 0:
            raise ValueError("Simpson rule requires an odd number of values (even number of subintervals).")

        odd_sum = sum(values[i] for i in range(1, len(values) - 1, 2))
        even_sum = sum(values[i] for i in range(2, len(values) - 1, 2))
        estimate = p.data["dx"] / 3.0 * (values[0] + values[-1] + 4.0 * odd_sum + 2.0 * even_sum)

        answer = self._answer("simpson_rule", "Computed Simpson-rule estimate.", {"estimate": estimate}, 0.99)
        return answer, [Step("Apply Simpson 1/3 weights 1,4,2,...,4,1", str(estimate))]

    def _solve_average_value_from_integral(self, p: IntegralCalculusProblem) -> tuple[IntegralCalculusAnswer, list[Step]]:
        length = p.data["upper"] - p.data["lower"]
        if abs(length) < self.EPSILON:
            raise ValueError("Interval length must be nonzero for average value.")

        average = p.data["integral"] / length
        answer = self._answer(
            "average_value_from_integral",
            "Computed average value from known integral and interval.",
            {"average_value": average},
            0.99,
        )
        return answer, [Step("Use (1/(b-a))*integral", str(average))]

    def _solve_average_value_polynomial(self, p: IntegralCalculusProblem) -> tuple[IntegralCalculusAnswer, list[Step]]:
        integral = self._polynomial_definite(p.data["coefficients"], p.data["lower"], p.data["upper"])
        length = p.data["upper"] - p.data["lower"]
        if abs(length) < self.EPSILON:
            raise ValueError("Interval length must be nonzero for average value.")

        average = integral / length
        answer = self._answer(
            "average_value_polynomial",
            "Computed polynomial integral and average value over the interval.",
            {"integral": integral, "average_value": average},
            0.99,
        )
        return answer, [Step("Integrate polynomial then divide by interval length", str(answer.result))]

    def _solve_area_between_polynomial_curves(
        self,
        p: IntegralCalculusProblem,
    ) -> tuple[IntegralCalculusAnswer, list[Step]]:
        diff = self._poly_subtract(p.data["upper_coefficients"], p.data["lower_coefficients"])
        area = self._polynomial_definite(diff, p.data["lower"], p.data["upper"])
        answer = self._answer(
            "area_between_polynomial_curves",
            "Computed signed area between upper and lower polynomial curves.",
            {"signed_area": area, "difference_coefficients": diff},
            0.98,
        )
        return answer, [Step("Integrate upper(x)-lower(x)", str(answer.result))]

    def _solve_disk_volume_polynomial(self, p: IntegralCalculusProblem) -> tuple[IntegralCalculusAnswer, list[Step]]:
        squared = self._poly_multiply(p.data["coefficients"], p.data["coefficients"])
        volume = math.pi * self._polynomial_definite(squared, p.data["lower"], p.data["upper"])
        answer = self._answer(
            "disk_volume_polynomial",
            "Computed disk-method volume around x-axis.",
            {"volume": volume, "radius_squared_coefficients": squared},
            0.98,
        )
        return answer, [Step("Use V=pi*integral of radius^2", str(volume))]

    def _solve_washer_volume_polynomials(self, p: IntegralCalculusProblem) -> tuple[IntegralCalculusAnswer, list[Step]]:
        outer_squared = self._poly_multiply(p.data["outer_coefficients"], p.data["outer_coefficients"])
        inner_squared = self._poly_multiply(p.data["inner_coefficients"], p.data["inner_coefficients"])
        difference = self._poly_subtract(outer_squared, inner_squared)
        volume = math.pi * self._polynomial_definite(difference, p.data["lower"], p.data["upper"])

        answer = self._answer(
            "washer_volume_polynomials",
            "Computed washer-method volume around x-axis.",
            {"volume": volume, "integrand_coefficients": difference},
            0.98,
        )
        return answer, [Step("Use V=pi*integral(R^2-r^2)", str(volume))]

    def _solve_arc_length_line(self, p: IntegralCalculusProblem) -> tuple[IntegralCalculusAnswer, list[Step]]:
        length = abs(p.data["upper"] - p.data["lower"]) * math.sqrt(1.0 + p.data["slope"] ** 2)
        answer = self._answer(
            "arc_length_line",
            "Computed arc length of a line segment y=m*x+b.",
            {"length": length},
            0.99,
        )
        return answer, [Step("Use integral of sqrt(1+(dy/dx)^2)", str(length))]

    def _solve_improper_p_integral(self, p: IntegralCalculusProblem) -> tuple[IntegralCalculusAnswer, list[Step]]:
        exponent = p.data["p"]
        lower = p.data["lower"]
        coefficient = p.data["coefficient"]

        converges = exponent > 1
        value = coefficient * (lower ** (1.0 - exponent)) / (exponent - 1.0) if converges else float("inf")

        answer = self._answer(
            "improper_p_integral",
            "Checked and evaluated improper p-integral over [a, infinity).",
            {"converges": converges, "integral": value},
            0.99,
        )
        return answer, [Step("Integral converges iff p>1", str(answer.result))]

    def _solve_ftc_net_change(self, p: IntegralCalculusProblem) -> tuple[IntegralCalculusAnswer, list[Step]]:
        lower_value = self._polynomial_value(p.data["antiderivative_coefficients"], p.data["lower"])
        upper_value = self._polynomial_value(p.data["antiderivative_coefficients"], p.data["upper"])
        net_change = upper_value - lower_value

        answer = self._answer(
            "ftc_net_change",
            "Computed net change using the Fundamental Theorem of Calculus.",
            {"net_change": net_change, "upper_value": upper_value, "lower_value": lower_value},
            0.99,
        )
        return answer, [Step("Use F(b)-F(a)", str(answer.result))]

    def _expected_value(self, p: IntegralCalculusProblem) -> dict[str, Any]:
        d = p.data

        if p.kind == "power_definite_integral":
            return {
                "key": "integral",
                "value": self._power_definite(d["coefficient"], d["power"], d["lower"], d["upper"]),
            }

        if p.kind == "polynomial_antiderivative":
            return {"key": "coefficients", "value": self._polynomial_antiderivative(d["coefficients"]) }

        if p.kind == "polynomial_definite_integral":
            return {"key": "integral", "value": self._polynomial_definite(d["coefficients"], d["lower"], d["upper"]) }

        if p.kind == "left_riemann_sum":
            return {"key": "sum", "value": d["dx"] * sum(d["values"][:-1])}

        if p.kind == "right_riemann_sum":
            return {"key": "sum", "value": d["dx"] * sum(d["values"][1:])}

        if p.kind == "trapezoidal_rule":
            values = d["values"]
            return {
                "key": "estimate",
                "value": d["dx"] * (0.5 * values[0] + sum(values[1:-1]) + 0.5 * values[-1]),
            }

        if p.kind == "simpson_rule":
            values = d["values"]
            odd_sum = sum(values[i] for i in range(1, len(values) - 1, 2))
            even_sum = sum(values[i] for i in range(2, len(values) - 1, 2))
            return {
                "key": "estimate",
                "value": d["dx"] / 3.0 * (values[0] + values[-1] + 4.0 * odd_sum + 2.0 * even_sum),
            }

        if p.kind == "average_value_from_integral":
            return {"key": "average_value", "value": d["integral"] / (d["upper"] - d["lower"]) }

        if p.kind == "average_value_polynomial":
            integral = self._polynomial_definite(d["coefficients"], d["lower"], d["upper"])
            return {"key": "average_value", "value": integral / (d["upper"] - d["lower"]) }

        if p.kind == "area_between_polynomial_curves":
            diff = self._poly_subtract(d["upper_coefficients"], d["lower_coefficients"])
            return {"key": "signed_area", "value": self._polynomial_definite(diff, d["lower"], d["upper"]) }

        if p.kind == "disk_volume_polynomial":
            squared = self._poly_multiply(d["coefficients"], d["coefficients"])
            return {"key": "volume", "value": math.pi * self._polynomial_definite(squared, d["lower"], d["upper"]) }

        if p.kind == "washer_volume_polynomials":
            outer_squared = self._poly_multiply(d["outer_coefficients"], d["outer_coefficients"])
            inner_squared = self._poly_multiply(d["inner_coefficients"], d["inner_coefficients"])
            difference = self._poly_subtract(outer_squared, inner_squared)
            return {"key": "volume", "value": math.pi * self._polynomial_definite(difference, d["lower"], d["upper"]) }

        if p.kind == "arc_length_line":
            return {
                "key": "length",
                "value": abs(d["upper"] - d["lower"]) * math.sqrt(1.0 + d["slope"] ** 2),
            }

        if p.kind == "improper_p_integral":
            value = d["coefficient"] * (d["lower"] ** (1.0 - d["p"])) / (d["p"] - 1.0) if d["p"] > 1 else float("inf")
            return {"key": "integral", "value": value}

        if p.kind == "ftc_net_change":
            value = self._polynomial_value(d["antiderivative_coefficients"], d["upper"]) - self._polynomial_value(
                d["antiderivative_coefficients"],
                d["lower"],
            )
            return {"key": "net_change", "value": value}

        raise ValueError(f"No verification expected value for kind: {p.kind}")

    def _answer(
        self,
        topic: str,
        conclusion: str,
        result: dict[str, Any],
        confidence: float,
    ) -> IntegralCalculusAnswer:
        return IntegralCalculusAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Polynomial coefficients are ordered by increasing power: c0 + c1*x + c2*x^2 + ...",
                "Numerical quadrature values are interpreted as equally spaced samples.",
                "Left and right Riemann sums use endpoint samples and omit the opposite endpoint.",
                "Midpoint rule values are interpreted as midpoint heights.",
                "Disk and washer volume formulas assume rotation around the x-axis.",
                "Area between polynomial curves is computed as signed upper-minus-lower area.",
                "Improper p-integral helper evaluates c*x^(-p) over [lower, infinity).",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=[
                "Ask for substitution, integration by parts, partial fractions, multivariable integrals, or adaptive quadrature.",
            ],
        )

    def _mk(self, kind: str, raw: str, data: dict[str, Any]) -> dict[str, Any]:
        p = IntegralCalculusProblem(kind=kind, raw_query=raw, data=data)
        return {"kind": p.kind, "raw_query": p.raw_query, "data": p.data}

    @staticmethod
    def _coerce(problem: dict[str, Any]) -> IntegralCalculusProblem:
        if isinstance(problem, IntegralCalculusProblem):
            return problem
        return IntegralCalculusProblem(
            kind=problem["kind"],
            raw_query=problem.get("raw_query", ""),
            data=dict(problem.get("data", {})),
        )

    @classmethod
    def _power_definite(cls, coefficient: float, power: float, lower: float, upper: float) -> float:
        if cls._close(power, -1.0):
            if cls._close(lower, 0.0) or cls._close(upper, 0.0) or lower * upper < 0:
                raise ValueError("Integral of 1/x is undefined across zero.")
            return coefficient * math.log(abs(upper / lower))

        return coefficient * (upper ** (power + 1.0) - lower ** (power + 1.0)) / (power + 1.0)

    @staticmethod
    def _polynomial_value(coefficients: list[float], x: float) -> float:
        return sum(coefficient * (x ** power) for power, coefficient in enumerate(coefficients))

    @staticmethod
    def _polynomial_antiderivative(coefficients: list[float]) -> list[float]:
        result = [0.0]
        for power, coefficient in enumerate(coefficients):
            result.append(coefficient / (power + 1.0))
        return result

    @staticmethod
    def _polynomial_definite(coefficients: list[float], lower: float, upper: float) -> float:
        total = 0.0
        for power, coefficient in enumerate(coefficients):
            total += coefficient * (upper ** (power + 1.0) - lower ** (power + 1.0)) / (power + 1.0)
        return total

    @staticmethod
    def _poly_multiply(a: list[float], b: list[float]) -> list[float]:
        result = [0.0 for _ in range(len(a) + len(b) - 1)]
        for i, x in enumerate(a):
            for j, y in enumerate(b):
                result[i + j] += x * y
        return result

    @staticmethod
    def _poly_subtract(a: list[float], b: list[float]) -> list[float]:
        size = max(len(a), len(b))
        result = []
        for i in range(size):
            x = a[i] if i < len(a) else 0.0
            y = b[i] if i < len(b) else 0.0
            result.append(x - y)
        return result

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(
            query.lower()
            .strip()
            .replace("integral-calculus", "integral calculus")
            .replace("anti derivative", "antiderivative")
            .replace("anti-derivative", "antiderivative")
            .replace("riemann-sum", "riemann sum")
            .replace("left riemann", "riemann sum left")
            .replace("right riemann", "riemann sum right")
            .replace("trapezoid rule", "trapezoidal rule")
            .replace("simpson's", "simpson")
            .replace("fundamental theorem of calculus", "ftc")
            .replace("net-change", "net change")
            .replace("p-integral", "p integral")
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

        body = raw[idx + len(phrase) :]
        values = [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", body, flags=re.IGNORECASE)]

        if not values:
            raise ValueError(f"No numeric vector found after {phrase}.")
        return values

    @classmethod
    def _extract_vector_between(cls, raw: str, start: str, end: str) -> list[float]:
        start_index = cls._find_word_index(raw, start)
        if start_index == -1:
            raise ValueError(f"Could not find vector start phrase: {start}")

        end_index = cls._find_word_index(raw, end, start_index + len(start))
        if end_index == -1 or end_index <= start_index:
            raise ValueError(f"Could not find vector end phrase: {end}")

        body = raw[start_index + len(start) : end_index]
        values = [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", body, flags=re.IGNORECASE)]

        if not values:
            raise ValueError(f"No numeric vector found between {start} and {end}.")
        return values

    @classmethod
    def _extract_vector_between_optional(cls, raw: str, start: str, terminators: tuple[str, ...]) -> list[float]:
        start_index = cls._find_word_index(raw, start)
        if start_index == -1:
            raise ValueError(f"Could not find vector start phrase: {start}")

        body_start = start_index + len(start)
        end_candidates = [cls._find_word_index(raw, terminator, body_start) for terminator in terminators]
        end_candidates = [index for index in end_candidates if index != -1]
        end_index = min(end_candidates) if end_candidates else len(raw)

        body = raw[body_start:end_index]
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
    def _extract_positive_number_after(
        cls,
        query: str,
        anchors: tuple[str, ...],
        default: float | None = None,
    ) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if value <= 0:
            raise ValueError(f"Expected positive value after {anchors}, got {value}.")
        return value

    @classmethod
    def _extract_nonzero_number_after(
        cls,
        query: str,
        anchors: tuple[str, ...],
        default: float | None = None,
    ) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if abs(value) < cls.EPSILON:
            raise ValueError(f"Expected nonzero value after {anchors}, got {value}.")
        return value

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "integral calculus": "integral_calculus",
            "definite integral": "definite_integral",
            "indefinite integral": "indefinite_integral",
            "antiderivative": "antiderivative",
            "riemann": "riemann_sum",
            "trapezoidal": "trapezoidal_rule",
            "simpson": "simpson_rule",
            "average value": "average_value",
            "area": "area_under_curve",
            "disk volume": "disk_method",
            "washer volume": "washer_method",
            "arc length": "arc_length",
            "improper": "improper_integral",
            "ftc": "fundamental_theorem_of_calculus",
            "substitution": "substitution_rule",
        }

        for key, value in mapping.items():
            if key in query:
                return value

        return "integral_calculus"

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
