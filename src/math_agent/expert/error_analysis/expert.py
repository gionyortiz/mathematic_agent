"""Error Analysis Expert Agent.

Complete error-analysis reasoning subsystem.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class ErrorAnalysisProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class ErrorAnalysisAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class ErrorAnalysisExpert(ExpertModule):
    name = "error_analysis"
    description = (
        "Error analysis expert for absolute error, relative error, percent error, "
        "signed error, MAE, MSE, RMSE, maximum error, tolerance checks, rounding bounds, "
        "uncertainty propagation, residuals, convergence estimates, and condition-number amplification."
    )

    EPSILON = 1e-12

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define error analysis",
            "define numerical stability",
            "define measurement reliability",
            "measurement reliability samples 10 10.1 9.9 10.0",
            "absolute error measured 98 true 100",
            "signed error measured 98 true 100",
            "relative error measured 98 true 100",
            "percent error measured 98 true 100",
            "mae actual 1 2 3 predicted 1.1 1.9 2.5",
            "mse actual 1 2 3 predicted 1.1 1.9 2.5",
            "rmse actual 1 2 3 predicted 1.1 1.9 2.5",
            "max absolute error actual 1 2 3 predicted 1.1 1.9 2.5",
            "tolerance check measured 9.98 target 10 tolerance 0.05",
            "rounding error bound unit 0.01",
            "significant figures true 100 measured 99.8",
            "truncation error concept",
            "propagate sum errors 0.1 0.2 0.3",
            "propagate product relative_errors 0.01 0.02",
            "propagate power relative_error 0.02 exponent 3",
            "residuals actual 2 4 6 predicted 2 5 5",
            "condition amplification condition 100 input_relative_error 0.001",
            "convergence order errors 0.1 0.025 0.00625 ratio 2",
            "absolute bound true 100 absolute_error 2",
            "relative bound true 100 relative_error 0.02",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "error analysis",
            "absolute error",
            "signed error",
            "relative error",
            "percent error",
            "mae",
            "mse",
            "rmse",
            "max absolute error",
            "tolerance check",
            "rounding error",
            "significant figures",
            "propagate sum",
            "propagate product",
            "propagate power",
            "residuals",
            "condition amplification",
            "convergence order",
            "truncation error",
            "numerical stability",
            "measurement reliability",
            "measurement reliability samples",
            "absolute bound",
            "relative bound",
        )
        return 0.95 if any(term in q for term in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "max absolute error"):
            return self._mk(
                "max_absolute_error",
                raw,
                {
                    "actual": self._extract_vector_after(q, "actual"),
                    "predicted": self._extract_vector_after(q, "predicted"),
                },
            )
        if self._mentions(q, "absolute error"):
            return self._mk("absolute_error", raw, self._extract_measured_true(q))
        if self._mentions(q, "signed error"):
            return self._mk("signed_error", raw, self._extract_measured_true(q))
        if self._mentions(q, "percent error"):
            return self._mk("percent_error", raw, self._extract_measured_true(q))
        if self._mentions(q, "relative error"):
            return self._mk("relative_error", raw, self._extract_measured_true(q))
        if self._mentions(q, "rmse"):
            return self._mk(
                "root_mean_squared_error",
                raw,
                {
                    "actual": self._extract_vector_after(q, "actual"),
                    "predicted": self._extract_vector_after(q, "predicted"),
                },
            )
        if self._mentions(q, "mse"):
            return self._mk(
                "mean_squared_error",
                raw,
                {
                    "actual": self._extract_vector_after(q, "actual"),
                    "predicted": self._extract_vector_after(q, "predicted"),
                },
            )
        if self._mentions(q, "mae"):
            return self._mk(
                "mean_absolute_error",
                raw,
                {
                    "actual": self._extract_vector_after(q, "actual"),
                    "predicted": self._extract_vector_after(q, "predicted"),
                },
            )
        if self._mentions(q, "tolerance check"):
            return self._mk(
                "tolerance_check",
                raw,
                {
                    "measured": self._extract_number_after(q, ("measured",)),
                    "target": self._extract_number_after(q, ("target", "true")),
                    "tolerance": self._extract_nonnegative_number_after(q, ("tolerance", "tol")),
                },
            )
        if self._mentions(q, "rounding error bound"):
            return self._mk(
                "rounding_error_bound",
                raw,
                {"unit": self._extract_positive_number_after(q, ("unit", "step"))},
            )
        if self._mentions(q, "truncation error"):
            return self._mk("truncation_error_concept", raw, {})
        if self._mentions(q, "measurement reliability") and self._mentions(q, "samples"):
            return self._mk(
                "measurement_reliability_metrics",
                raw,
                {"samples": self._extract_vector_after(q, "samples")},
            )
        if self._mentions(q, "significant figures"):
            return self._mk("significant_figures_estimate", raw, self._extract_measured_true(q))
        if self._mentions(q, "propagate sum"):
            return self._mk(
                "propagate_sum_errors",
                raw,
                {"errors": self._extract_vector_after(q, "errors")},
            )
        if self._mentions(q, "propagate product"):
            return self._mk(
                "propagate_product_relative_errors",
                raw,
                {"relative_errors": self._extract_vector_after(q, "relative_errors")},
            )
        if self._mentions(q, "propagate power"):
            return self._mk(
                "propagate_power_relative_error",
                raw,
                {
                    "relative_error": self._extract_nonnegative_number_after(q, ("relative_error", "error")),
                    "exponent": self._extract_number_after(q, ("exponent", "power")),
                },
            )
        if self._mentions(q, "residuals"):
            return self._mk(
                "residuals",
                raw,
                {
                    "actual": self._extract_vector_after(q, "actual"),
                    "predicted": self._extract_vector_after(q, "predicted"),
                },
            )
        if self._mentions(q, "condition amplification"):
            return self._mk(
                "condition_amplification",
                raw,
                {
                    "condition": self._extract_nonnegative_number_after(q, ("condition", "kappa")),
                    "input_relative_error": self._extract_nonnegative_number_after(
                        q, ("input_relative_error", "input_error")
                    ),
                },
            )
        if self._mentions(q, "convergence order"):
            return self._mk(
                "convergence_order",
                raw,
                {
                    "errors": self._extract_vector_after(q, "errors"),
                    "ratio": self._extract_positive_number_after(q, ("ratio", "refinement")),
                },
            )
        if self._mentions(q, "absolute bound"):
            return self._mk(
                "absolute_error_interval",
                raw,
                {
                    "true": self._extract_number_after(q, ("true",)),
                    "absolute_error": self._extract_nonnegative_number_after(q, ("absolute_error", "error")),
                },
            )
        if self._mentions(q, "relative bound"):
            return self._mk(
                "relative_error_interval",
                raw,
                {
                    "true": self._extract_number_after(q, ("true",)),
                    "relative_error": self._extract_nonnegative_number_after(q, ("relative_error", "error")),
                },
            )
        if self._mentions(q, "define", "what is", "explain"):
            return self._mk("definition", raw, {"topic": self._detect_topic(q)})

        raise ValueError("Could not parse error analysis query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)

        handlers = {
            "definition": self._solve_definition,
            "absolute_error": self._solve_absolute_error,
            "signed_error": self._solve_signed_error,
            "relative_error": self._solve_relative_error,
            "percent_error": self._solve_percent_error,
            "mean_absolute_error": self._solve_mean_absolute_error,
            "mean_squared_error": self._solve_mean_squared_error,
            "root_mean_squared_error": self._solve_root_mean_squared_error,
            "max_absolute_error": self._solve_max_absolute_error,
            "tolerance_check": self._solve_tolerance_check,
            "rounding_error_bound": self._solve_rounding_error_bound,
            "truncation_error_concept": self._solve_truncation_error_concept,
            "measurement_reliability_metrics": self._solve_measurement_reliability_metrics,
            "significant_figures_estimate": self._solve_significant_figures_estimate,
            "propagate_sum_errors": self._solve_propagate_sum_errors,
            "propagate_product_relative_errors": self._solve_propagate_product_relative_errors,
            "propagate_power_relative_error": self._solve_propagate_power_relative_error,
            "residuals": self._solve_residuals,
            "condition_amplification": self._solve_condition_amplification,
            "convergence_order": self._solve_convergence_order,
            "absolute_error_interval": self._solve_absolute_error_interval,
            "relative_error_interval": self._solve_relative_error_interval,
        }

        if p.kind not in handlers:
            raise ValueError(f"Unknown error analysis kind: {p.kind}")

        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)

        if not isinstance(answer, ErrorAnalysisAnswer):
            return False, 0.0

        try:
            expected = self._expected_value(p)
            key = expected["key"]
            value = expected["value"]
            actual = answer.result[key]

            if isinstance(value, list):
                ok = self._vector_close(actual, value)
            elif isinstance(value, bool):
                ok = actual is value
            elif isinstance(value, float):
                ok = self._close(actual, value)
            else:
                ok = actual == value

            return ok, answer.confidence if ok else 0.0
        except Exception:
            return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, ErrorAnalysisAnswer):
            return f"Error analysis result: {answer}"

        lines = [
            "Error Analysis Expert Decision",
            "------------------------------",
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

    def _solve_definition(self, p: ErrorAnalysisProblem) -> tuple[ErrorAnalysisAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("error_analysis"))
        answer = self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96)
        return answer, [Step("Retrieve definition", topic)]

    def _solve_absolute_error(self, p: ErrorAnalysisProblem) -> tuple[ErrorAnalysisAnswer, list[Step]]:
        error = abs(p.data["measured"] - p.data["true"])
        answer = self._answer("absolute_error", "Computed absolute error.", {"absolute_error": error}, 0.99)
        return answer, [Step("Use |measured-true|", str(error))]

    def _solve_signed_error(self, p: ErrorAnalysisProblem) -> tuple[ErrorAnalysisAnswer, list[Step]]:
        error = p.data["measured"] - p.data["true"]
        answer = self._answer("signed_error", "Computed signed error.", {"signed_error": error}, 0.99)
        return answer, [Step("Use measured-true", str(error))]

    def _solve_relative_error(self, p: ErrorAnalysisProblem) -> tuple[ErrorAnalysisAnswer, list[Step]]:
        if abs(p.data["true"]) < self.EPSILON:
            raise ValueError("True value must be nonzero for relative error.")
        value = abs(p.data["measured"] - p.data["true"]) / abs(p.data["true"])
        answer = self._answer("relative_error", "Computed relative error.", {"relative_error": value}, 0.99)
        return answer, [Step("Use |measured-true|/|true|", str(value))]

    def _solve_percent_error(self, p: ErrorAnalysisProblem) -> tuple[ErrorAnalysisAnswer, list[Step]]:
        if abs(p.data["true"]) < self.EPSILON:
            raise ValueError("True value must be nonzero for percent error.")
        value = abs(p.data["measured"] - p.data["true"]) / abs(p.data["true"]) * 100
        answer = self._answer("percent_error", "Computed percent error.", {"percent_error": value}, 0.99)
        return answer, [Step("Percent error is 100 times relative error", str(value))]

    def _solve_mean_absolute_error(self, p: ErrorAnalysisProblem) -> tuple[ErrorAnalysisAnswer, list[Step]]:
        actual, predicted = self._validated_pair(p.data["actual"], p.data["predicted"])
        value = sum(abs(a - b) for a, b in zip(actual, predicted)) / len(actual)
        answer = self._answer("mean_absolute_error", "Computed mean absolute error.", {"mae": value}, 0.99)
        return answer, [Step("Average absolute residuals", str(value))]

    def _solve_mean_squared_error(self, p: ErrorAnalysisProblem) -> tuple[ErrorAnalysisAnswer, list[Step]]:
        actual, predicted = self._validated_pair(p.data["actual"], p.data["predicted"])
        value = sum((a - b) ** 2 for a, b in zip(actual, predicted)) / len(actual)
        answer = self._answer("mean_squared_error", "Computed mean squared error.", {"mse": value}, 0.99)
        return answer, [Step("Average squared residuals", str(value))]

    def _solve_root_mean_squared_error(self, p: ErrorAnalysisProblem) -> tuple[ErrorAnalysisAnswer, list[Step]]:
        actual, predicted = self._validated_pair(p.data["actual"], p.data["predicted"])
        mse = sum((a - b) ** 2 for a, b in zip(actual, predicted)) / len(actual)
        value = math.sqrt(mse)
        answer = self._answer("root_mean_squared_error", "Computed root mean squared error.", {"rmse": value}, 0.99)
        return answer, [Step("Square root of MSE", str(value))]

    def _solve_max_absolute_error(self, p: ErrorAnalysisProblem) -> tuple[ErrorAnalysisAnswer, list[Step]]:
        actual, predicted = self._validated_pair(p.data["actual"], p.data["predicted"])
        value = max(abs(a - b) for a, b in zip(actual, predicted))
        answer = self._answer("max_absolute_error", "Computed maximum absolute error.", {"max_error": value}, 0.99)
        return answer, [Step("Take maximum absolute residual", str(value))]

    def _solve_tolerance_check(self, p: ErrorAnalysisProblem) -> tuple[ErrorAnalysisAnswer, list[Step]]:
        error = abs(p.data["measured"] - p.data["target"])
        passes = error <= p.data["tolerance"] + self.EPSILON
        answer = self._answer(
            "tolerance_check",
            "Checked whether measurement lies within tolerance.",
            {"passes": passes, "absolute_error": error},
            0.99,
        )
        return answer, [Step("Compare |measured-target| against tolerance", str(passes))]

    def _solve_rounding_error_bound(self, p: ErrorAnalysisProblem) -> tuple[ErrorAnalysisAnswer, list[Step]]:
        bound = p.data["unit"] / 2
        answer = self._answer(
            "rounding_error_bound",
            "Computed maximum rounding error for nearest-unit rounding.",
            {"bound": bound},
            0.99,
        )
        return answer, [Step("Nearest rounding absolute error bound is unit/2", str(bound))]

    def _solve_truncation_error_concept(self, p: ErrorAnalysisProblem) -> tuple[ErrorAnalysisAnswer, list[Step]]:
        concept = self.knowledge.get("truncation_error", "Truncation error concept is unavailable.")
        answer = self._answer(
            "truncation_error_concept",
            "Provided truncation-error concept summary.",
            {"concept": concept},
            0.96,
        )
        return answer, [Step("Return truncation error concept note", concept)]

    def _solve_measurement_reliability_metrics(
        self, p: ErrorAnalysisProblem
    ) -> tuple[ErrorAnalysisAnswer, list[Step]]:
        samples = p.data["samples"]
        if len(samples) < 2:
            raise ValueError("Need at least two samples for measurement reliability metrics.")

        n = len(samples)
        mean = sum(samples) / n
        sample_variance = sum((x - mean) ** 2 for x in samples) / (n - 1)
        sample_std = math.sqrt(sample_variance)
        coeff_variation = math.inf if abs(mean) < self.EPSILON else sample_std / abs(mean)

        answer = self._answer(
            "measurement_reliability_metrics",
            "Computed reliability metrics from repeated measurements.",
            {
                "count": n,
                "mean": mean,
                "sample_std": sample_std,
                "coefficient_of_variation": coeff_variation,
            },
            0.98,
        )
        return answer, [Step("Compute sample mean, sample standard deviation, and coefficient of variation", str(answer.result))]

    def _solve_significant_figures_estimate(self, p: ErrorAnalysisProblem) -> tuple[ErrorAnalysisAnswer, list[Step]]:
        measured = p.data["measured"]
        true = p.data["true"]
        if abs(true) < self.EPSILON:
            raise ValueError("True value must be nonzero for significant-figures estimate.")

        rel = abs(measured - true) / abs(true)
        if rel < self.EPSILON:
            sig = 16
        else:
            sig = max(0, int(math.floor(-math.log10(2 * rel))))

        answer = self._answer(
            "significant_figures_estimate",
            "Estimated reliable significant figures from relative error.",
            {"significant_figures": sig, "relative_error": rel},
            0.95,
        )
        return answer, [Step("Use criterion relative_error < 0.5*10^{-n}", str(sig))]

    def _solve_propagate_sum_errors(self, p: ErrorAnalysisProblem) -> tuple[ErrorAnalysisAnswer, list[Step]]:
        worst_case = sum(abs(e) for e in p.data["errors"])
        rss = math.sqrt(sum(e * e for e in p.data["errors"]))
        answer = self._answer(
            "propagate_sum_errors",
            "Computed worst-case and independent RSS error for sum/difference.",
            {"worst_case_error": worst_case, "rss_error": rss},
            0.98,
        )
        return answer, [Step("Sum absolute errors for worst case; RSS for independent errors", str(answer.result))]

    def _solve_propagate_product_relative_errors(self, p: ErrorAnalysisProblem) -> tuple[ErrorAnalysisAnswer, list[Step]]:
        worst_case = sum(abs(e) for e in p.data["relative_errors"])
        rss = math.sqrt(sum(e * e for e in p.data["relative_errors"]))
        answer = self._answer(
            "propagate_product_relative_errors",
            "Computed relative error propagation for product/quotient.",
            {"worst_case_relative_error": worst_case, "rss_relative_error": rss},
            0.98,
        )
        return answer, [Step("For products, relative errors add approximately", str(answer.result))]

    def _solve_propagate_power_relative_error(self, p: ErrorAnalysisProblem) -> tuple[ErrorAnalysisAnswer, list[Step]]:
        value = abs(p.data["exponent"]) * p.data["relative_error"]
        answer = self._answer(
            "propagate_power_relative_error",
            "Computed relative error propagation for power y=x^n.",
            {"relative_error": value},
            0.99,
        )
        return answer, [Step("For y=x^n, relative error scales by |n|", str(value))]

    def _solve_residuals(self, p: ErrorAnalysisProblem) -> tuple[ErrorAnalysisAnswer, list[Step]]:
        actual, predicted = self._validated_pair(p.data["actual"], p.data["predicted"])
        residuals = [a - b for a, b in zip(actual, predicted)]
        answer = self._answer("residuals", "Computed residuals actual - predicted.", {"residuals": residuals}, 0.99)
        return answer, [Step("Use residual_i=actual_i-predicted_i", str(residuals))]

    def _solve_condition_amplification(self, p: ErrorAnalysisProblem) -> tuple[ErrorAnalysisAnswer, list[Step]]:
        output_error = p.data["condition"] * p.data["input_relative_error"]
        answer = self._answer(
            "condition_amplification",
            "Estimated output relative error from condition number.",
            {"output_relative_error_bound": output_error},
            0.98,
        )
        return answer, [Step("Use relative output error <= condition number * relative input error", str(output_error))]

    def _solve_convergence_order(self, p: ErrorAnalysisProblem) -> tuple[ErrorAnalysisAnswer, list[Step]]:
        errors = p.data["errors"]
        ratio = p.data["ratio"]
        if len(errors) < 2:
            raise ValueError("Need at least two error levels to estimate convergence order.")
        if ratio <= 1:
            raise ValueError("Refinement ratio must be greater than 1.")
        if any(e <= 0 for e in errors):
            raise ValueError("All errors must be positive for convergence-order estimation.")

        orders = [math.log(errors[i] / errors[i + 1], ratio) for i in range(len(errors) - 1)]
        average_order = sum(orders) / len(orders)
        answer = self._answer(
            "convergence_order",
            "Estimated observed convergence order from successive error reductions.",
            {"orders": orders, "average_order": average_order},
            0.96,
        )
        return answer, [Step("Compute p_i = log(e_i/e_{i+1}) / log(ratio)", str(answer.result))]

    def _solve_absolute_error_interval(self, p: ErrorAnalysisProblem) -> tuple[ErrorAnalysisAnswer, list[Step]]:
        lower = p.data["true"] - p.data["absolute_error"]
        upper = p.data["true"] + p.data["absolute_error"]
        answer = self._answer(
            "absolute_error_interval",
            "Computed interval from absolute error bound.",
            {"lower": lower, "upper": upper},
            0.99,
        )
        return answer, [Step("Use true +/- absolute_error", f"[{lower}, {upper}]")]

    def _solve_relative_error_interval(self, p: ErrorAnalysisProblem) -> tuple[ErrorAnalysisAnswer, list[Step]]:
        absolute = abs(p.data["true"]) * p.data["relative_error"]
        lower = p.data["true"] - absolute
        upper = p.data["true"] + absolute
        answer = self._answer(
            "relative_error_interval",
            "Computed interval from relative error bound.",
            {"lower": lower, "upper": upper, "absolute_error": absolute},
            0.99,
        )
        return answer, [Step("Convert relative error to absolute bound |true|*relative_error", f"[{lower}, {upper}]")]

    def _expected_value(self, p: ErrorAnalysisProblem) -> dict[str, Any]:
        d = p.data

        if p.kind == "absolute_error":
            return {"key": "absolute_error", "value": abs(d["measured"] - d["true"])}
        if p.kind == "signed_error":
            return {"key": "signed_error", "value": d["measured"] - d["true"]}
        if p.kind == "relative_error":
            return {"key": "relative_error", "value": abs(d["measured"] - d["true"]) / abs(d["true"])}
        if p.kind == "percent_error":
            value = abs(d["measured"] - d["true"]) / abs(d["true"]) * 100
            return {"key": "percent_error", "value": value}
        if p.kind == "mean_absolute_error":
            actual, predicted = self._validated_pair(d["actual"], d["predicted"])
            value = sum(abs(a - b) for a, b in zip(actual, predicted)) / len(actual)
            return {"key": "mae", "value": value}
        if p.kind == "mean_squared_error":
            actual, predicted = self._validated_pair(d["actual"], d["predicted"])
            value = sum((a - b) ** 2 for a, b in zip(actual, predicted)) / len(actual)
            return {"key": "mse", "value": value}
        if p.kind == "root_mean_squared_error":
            actual, predicted = self._validated_pair(d["actual"], d["predicted"])
            mse = sum((a - b) ** 2 for a, b in zip(actual, predicted)) / len(actual)
            return {"key": "rmse", "value": math.sqrt(mse)}
        if p.kind == "max_absolute_error":
            actual, predicted = self._validated_pair(d["actual"], d["predicted"])
            return {"key": "max_error", "value": max(abs(a - b) for a, b in zip(actual, predicted))}
        if p.kind == "tolerance_check":
            value = abs(d["measured"] - d["target"]) <= d["tolerance"] + self.EPSILON
            return {"key": "passes", "value": value}
        if p.kind == "rounding_error_bound":
            return {"key": "bound", "value": d["unit"] / 2}
        if p.kind == "truncation_error_concept":
            return {"key": "concept", "value": self.knowledge.get("truncation_error")}
        if p.kind == "measurement_reliability_metrics":
            samples = d["samples"]
            mean = sum(samples) / len(samples)
            sample_variance = sum((x - mean) ** 2 for x in samples) / (len(samples) - 1)
            return {"key": "sample_std", "value": math.sqrt(sample_variance)}
        if p.kind == "significant_figures_estimate":
            rel = abs(d["measured"] - d["true"]) / abs(d["true"])
            sig = 16 if rel < self.EPSILON else max(0, int(math.floor(-math.log10(2 * rel))))
            return {"key": "significant_figures", "value": sig}
        if p.kind == "propagate_sum_errors":
            return {"key": "worst_case_error", "value": sum(abs(e) for e in d["errors"])}
        if p.kind == "propagate_product_relative_errors":
            value = sum(abs(e) for e in d["relative_errors"])
            return {"key": "worst_case_relative_error", "value": value}
        if p.kind == "propagate_power_relative_error":
            return {"key": "relative_error", "value": abs(d["exponent"]) * d["relative_error"]}
        if p.kind == "residuals":
            return {"key": "residuals", "value": [a - b for a, b in zip(d["actual"], d["predicted"])]}
        if p.kind == "condition_amplification":
            value = d["condition"] * d["input_relative_error"]
            return {"key": "output_relative_error_bound", "value": value}
        if p.kind == "convergence_order":
            orders = [math.log(d["errors"][i] / d["errors"][i + 1], d["ratio"]) for i in range(len(d["errors"]) - 1)]
            return {"key": "average_order", "value": sum(orders) / len(orders)}
        if p.kind == "absolute_error_interval":
            return {"key": "lower", "value": d["true"] - d["absolute_error"]}
        if p.kind == "relative_error_interval":
            absolute = abs(d["true"]) * d["relative_error"]
            return {"key": "lower", "value": d["true"] - absolute}

        raise ValueError(f"No verification expected value for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> ErrorAnalysisAnswer:
        return ErrorAnalysisAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Measured value is the approximate/observed value.",
                "True value is the exact/reference value.",
                "Relative and percent errors require nonzero true/reference value.",
                "Independent uncertainty propagation uses root-sum-square approximation.",
                "Worst-case uncertainty propagation uses absolute-sum bounds.",
                "Convergence order estimates assume errors come from consistent refinement steps.",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=[
                "Ask for interval arithmetic, floating-point roundoff analysis, backward error, "
                "forward error, condition numbers, uncertainty propagation with covariance, or numerical stability audits."
            ],
        )

    def _coerce(self, problem: dict[str, Any]) -> ErrorAnalysisProblem:
        if isinstance(problem, ErrorAnalysisProblem):
            return problem
        return ErrorAnalysisProblem(
            kind=problem["kind"],
            raw_query=problem["raw_query"],
            data=problem.get("data", {}),
        )

    @staticmethod
    def _mk(kind: str, raw_query: str, data: dict[str, Any]) -> dict[str, Any]:
        return ErrorAnalysisProblem(kind=kind, raw_query=raw_query, data=data).__dict__

    @staticmethod
    def _validated_pair(actual: list[float], predicted: list[float]) -> tuple[list[float], list[float]]:
        if len(actual) != len(predicted):
            raise ValueError("Actual and predicted vectors must have the same length.")
        if not actual:
            raise ValueError("Vectors cannot be empty.")
        return actual, predicted

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(
            query.lower()
            .strip()
            .replace("error-analysis", "error analysis")
            .replace("root mean squared error", "rmse")
            .replace("mean squared error", "mse")
            .replace("mean absolute error", "mae")
            .replace("maximum absolute error", "max absolute error")
            .replace("condition-number", "condition")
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
    def _extract_measured_true(cls, query: str) -> dict[str, float]:
        return {
            "measured": cls._extract_number_after(query, ("measured", "approx", "observed")),
            "true": cls._extract_number_after(query, ("true", "exact", "reference")),
        }

    @staticmethod
    def _extract_vector_after(query: str, phrase: str) -> list[float]:
        idx = query.find(phrase)
        if idx == -1:
            raise ValueError(f"Could not find vector phrase: {phrase}")

        body = query[idx + len(phrase):]
        body = re.split(
            r"\s+actual\s+|\s+predicted\s+|\s+errors\s+|\s+relative_errors\s+|"
            r"\s+ratio\s+|\s+exponent\s+|\s+target\s+|\s+tolerance\s+|\s+samples\s+",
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
            "error analysis": "error_analysis",
            "absolute error": "absolute_error",
            "signed error": "signed_error",
            "relative error": "relative_error",
            "percent error": "percent_error",
            "mae": "mean_absolute_error",
            "mse": "mean_squared_error",
            "rmse": "root_mean_squared_error",
            "tolerance": "tolerance",
            "rounding": "rounding_error",
            "truncation": "truncation_error",
            "propagate": "error_propagation",
            "residual": "residuals",
            "condition": "condition_number",
            "convergence": "convergence_error",
            "numerical stability": "numerical_stability",
            "measurement reliability": "measurement_reliability",
        }
        for key, value in mapping.items():
            if key in query:
                return value
        return "error_analysis"

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-8) -> bool:
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)

    @classmethod
    def _vector_close(cls, actual: list[float], expected: list[float], tol: float = 1e-8) -> bool:
        return len(actual) == len(expected) and all(cls._close(a, b, tol) for a, b in zip(actual, expected))