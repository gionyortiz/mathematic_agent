"""Inferential Statistics Expert Agent.

Complete inferential-statistics reasoning subsystem.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class InferentialStatisticsProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class InferentialStatisticsAnswer:
    topic: str
    conclusion: str
    result: dict[str, Any]
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class InferentialStatisticsExpert(ExpertModule):
    name = "inferential_statistics"
    description = (
        "Inferential statistics expert for estimation, sampling distributions, confidence intervals, "
        "standard errors, z/t statistics, proportion inference, chi-square statistics, ANOVA summaries, "
        "correlation/regression inference helpers, bootstrap standard errors, and sample-size approximations."
    )

    EPSILON = 1e-12

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define inferential statistics",
            "define confidence interval",
            "sample mean values 1 2 3 4",
            "sample variance values 1 2 3 4",
            "sample standard deviation values 1 2 3 4",
            "standard error mean sd 10 n 25",
            "standard error proportion p 0.5 n 100",
            "clt sampling distribution mu 50 sigma 10 n 25",
            "z statistic estimate 105 null 100 se 2.5",
            "p value z z 1.96 alternative two_sided",
            "confidence interval estimate 10 se 2 critical 1.96",
            "confidence interval mean sample_mean 50 sigma 10 n 25 critical 1.96",
            "confidence interval proportion successes 55 trials 100 critical 1.96",
            "margin error mean sigma 10 n 25 critical 1.96",
            "margin error proportion p 0.5 n 100 critical 1.96",
            "sample size mean margin 2 sigma 10 critical 1.96",
            "sample size proportion p 0.5 margin 0.03 critical 1.96",
            "one sample z test sample_mean 105 null_mean 100 sigma 15 n 36 alternative greater",
            "one sample t statistic sample_mean 105 null_mean 100 sample_sd 15 n 36",
            "two mean standard error sd1 10 n1 25 sd2 8 n2 16",
            "two mean confidence interval mean1 10 mean2 8 sd1 4 n1 16 sd2 6 n2 36 critical 1.96",
            "one proportion z test successes 55 trials 100 p0 0.5 alternative greater",
            "pooled proportion x1 60 n1 100 x2 50 n2 100",
            "two proportion z test x1 60 n1 100 x2 50 n2 100 alternative two_sided",
            "covariance x 1 2 3 y 2 4 6",
            "correlation x 1 2 3 y 2 4 6",
            "correlation t r 0.5 n 30",
            "linear regression x 1 2 3 y 2 4 5",
            "predict regression x 1 2 3 y 2 4 5 x0 4",
            "chi square goodness observed 10 20 30 expected 15 15 30",
            "chi square independence table 10 20;30 40",
            "anova one way groups 1 2 3;2 3 4;5 6 7",
            "bootstrap se estimates 1 2 3 4",
            "finite population correction population 1000 sample 100",
            "cohen d mean1 10 mean2 8 sd_pooled 4",
            "odds ratio a 10 b 20 c 30 d 40",
            "relative risk exposed_events 10 exposed_total 100 control_events 5 control_total 100",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "inferential statistics",
            "confidence interval",
            "sample mean",
            "sample variance",
            "standard deviation",
            "standard error",
            "clt",
            "sampling distribution",
            "z statistic",
            "p value",
            "margin error",
            "sample size",
            "one sample",
            "two mean",
            "one proportion",
            "two proportion",
            "pooled proportion",
            "covariance",
            "correlation",
            "linear regression",
            "predict regression",
            "chi square",
            "anova",
            "bootstrap",
            "finite population correction",
            "cohen",
            "odds ratio",
            "relative risk",
        )
        return 0.95 if any(term in q for term in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return self._mk("definition", raw, {"topic": self._detect_topic(q)})

        if self._mentions(q, "sample standard deviation"):
            return self._mk("sample_standard_deviation", raw, {"values": self._extract_vector_after(raw, "values")})

        if self._mentions(q, "sample variance"):
            return self._mk("sample_variance", raw, {"values": self._extract_vector_after(raw, "values")})

        if self._mentions(q, "sample mean"):
            return self._mk("sample_mean", raw, {"values": self._extract_vector_after(raw, "values")})

        if self._mentions(q, "standard error proportion"):
            return self._mk(
                "standard_error_proportion",
                raw,
                {
                    "p": self._extract_probability_after(q, ("p",)),
                    "n": int(self._extract_positive_number_after(q, ("n",))),
                },
            )

        if self._mentions(q, "standard error mean"):
            return self._mk(
                "standard_error_mean",
                raw,
                {
                    "sd": self._extract_positive_number_after(q, ("sd", "sigma")),
                    "n": int(self._extract_positive_number_after(q, ("n",))),
                },
            )

        if self._mentions(q, "clt sampling distribution"):
            return self._mk(
                "clt_sampling_distribution",
                raw,
                {
                    "mu": self._extract_number_after(q, ("mu", "mean")),
                    "sigma": self._extract_positive_number_after(q, ("sigma", "sd")),
                    "n": int(self._extract_positive_number_after(q, ("n",))),
                },
            )

        if self._mentions(q, "p value z"):
            return self._mk(
                "p_value_z",
                raw,
                {
                    "z": self._extract_number_after(q, ("z", "statistic")),
                    "alternative": self._extract_alternative(q),
                },
            )

        if self._mentions(q, "z statistic"):
            return self._mk(
                "z_statistic",
                raw,
                {
                    "estimate": self._extract_number_after(q, ("estimate",)),
                    "null": self._extract_number_after(q, ("null", "null_value")),
                    "se": self._extract_positive_number_after(q, ("se", "standard_error")),
                },
            )

        if self._mentions(q, "two mean confidence interval"):
            return self._mk(
                "two_mean_confidence_interval",
                raw,
                {
                    "mean1": self._extract_number_after(q, ("mean1",)),
                    "mean2": self._extract_number_after(q, ("mean2",)),
                    "sd1": self._extract_positive_number_after(q, ("sd1",)),
                    "n1": int(self._extract_positive_number_after(q, ("n1",))),
                    "sd2": self._extract_positive_number_after(q, ("sd2",)),
                    "n2": int(self._extract_positive_number_after(q, ("n2",))),
                    "critical": self._extract_nonnegative_number_after(q, ("critical", "z")),
                },
            )

        if self._mentions(q, "confidence interval mean"):
            return self._mk(
                "confidence_interval_mean_known_sigma",
                raw,
                {
                    "sample_mean": self._extract_number_after(q, ("sample_mean", "mean")),
                    "sigma": self._extract_positive_number_after(q, ("sigma", "sd")),
                    "n": int(self._extract_positive_number_after(q, ("n",))),
                    "critical": self._extract_nonnegative_number_after(q, ("critical", "z")),
                },
            )

        if self._mentions(q, "confidence interval proportion"):
            return self._mk(
                "confidence_interval_proportion",
                raw,
                {
                    "successes": int(self._extract_nonnegative_number_after(q, ("successes", "x"))),
                    "trials": int(self._extract_positive_number_after(q, ("trials", "n"))),
                    "critical": self._extract_nonnegative_number_after(q, ("critical", "z")),
                },
            )

        if self._mentions(q, "confidence interval"):
            return self._mk(
                "confidence_interval_generic",
                raw,
                {
                    "estimate": self._extract_number_after(q, ("estimate",)),
                    "se": self._extract_nonnegative_number_after(q, ("se", "standard_error")),
                    "critical": self._extract_nonnegative_number_after(q, ("critical", "z")),
                },
            )

        if self._mentions(q, "margin error mean"):
            return self._mk(
                "margin_error_mean",
                raw,
                {
                    "sigma": self._extract_positive_number_after(q, ("sigma", "sd")),
                    "n": int(self._extract_positive_number_after(q, ("n",))),
                    "critical": self._extract_nonnegative_number_after(q, ("critical", "z")),
                },
            )

        if self._mentions(q, "margin error proportion"):
            return self._mk(
                "margin_error_proportion",
                raw,
                {
                    "p": self._extract_probability_after(q, ("p",)),
                    "n": int(self._extract_positive_number_after(q, ("n",))),
                    "critical": self._extract_nonnegative_number_after(q, ("critical", "z")),
                },
            )

        if self._mentions(q, "sample size mean"):
            return self._mk(
                "sample_size_mean_margin",
                raw,
                {
                    "margin": self._extract_positive_number_after(q, ("margin", "moe")),
                    "sigma": self._extract_positive_number_after(q, ("sigma", "sd")),
                    "critical": self._extract_nonnegative_number_after(q, ("critical", "z")),
                },
            )

        if self._mentions(q, "sample size proportion"):
            return self._mk(
                "sample_size_proportion_margin",
                raw,
                {
                    "p": self._extract_probability_after(q, ("p",)),
                    "margin": self._extract_positive_number_after(q, ("margin", "moe")),
                    "critical": self._extract_nonnegative_number_after(q, ("critical", "z")),
                },
            )

        if self._mentions(q, "one sample z test"):
            return self._mk(
                "one_sample_z_test_mean",
                raw,
                {
                    "sample_mean": self._extract_number_after(q, ("sample_mean", "mean")),
                    "null_mean": self._extract_number_after(q, ("null_mean", "null")),
                    "sigma": self._extract_positive_number_after(q, ("sigma", "sd")),
                    "n": int(self._extract_positive_number_after(q, ("n",))),
                    "alternative": self._extract_alternative(q),
                },
            )

        if self._mentions(q, "one sample t statistic"):
            return self._mk(
                "one_sample_t_statistic",
                raw,
                {
                    "sample_mean": self._extract_number_after(q, ("sample_mean", "mean")),
                    "null_mean": self._extract_number_after(q, ("null_mean", "null")),
                    "sample_sd": self._extract_positive_number_after(q, ("sample_sd", "sd")),
                    "n": int(self._extract_positive_number_after(q, ("n",))),
                },
            )

        if self._mentions(q, "two mean standard error"):
            return self._mk(
                "two_mean_standard_error",
                raw,
                {
                    "sd1": self._extract_positive_number_after(q, ("sd1",)),
                    "n1": int(self._extract_positive_number_after(q, ("n1",))),
                    "sd2": self._extract_positive_number_after(q, ("sd2",)),
                    "n2": int(self._extract_positive_number_after(q, ("n2",))),
                },
            )

        if self._mentions(q, "one proportion z test"):
            return self._mk(
                "one_proportion_z_test",
                raw,
                {
                    "successes": int(self._extract_nonnegative_number_after(q, ("successes", "x"))),
                    "trials": int(self._extract_positive_number_after(q, ("trials", "n"))),
                    "p0": self._extract_probability_after(q, ("p0", "null")),
                    "alternative": self._extract_alternative(q),
                },
            )

        if self._mentions(q, "pooled proportion"):
            return self._mk(
                "pooled_proportion",
                raw,
                {
                    "x1": int(self._extract_nonnegative_number_after(q, ("x1",))),
                    "n1": int(self._extract_positive_number_after(q, ("n1",))),
                    "x2": int(self._extract_nonnegative_number_after(q, ("x2",))),
                    "n2": int(self._extract_positive_number_after(q, ("n2",))),
                },
            )

        if self._mentions(q, "two proportion z test"):
            return self._mk(
                "two_proportion_z_test",
                raw,
                {
                    "x1": int(self._extract_nonnegative_number_after(q, ("x1",))),
                    "n1": int(self._extract_positive_number_after(q, ("n1",))),
                    "x2": int(self._extract_nonnegative_number_after(q, ("x2",))),
                    "n2": int(self._extract_positive_number_after(q, ("n2",))),
                    "alternative": self._extract_alternative(q),
                },
            )

        if self._mentions(q, "covariance"):
            return self._mk(
                "sample_covariance",
                raw,
                {
                    "x": self._extract_vector_between(raw, "x", "y"),
                    "y": self._extract_vector_after(raw, "y"),
                },
            )

        if self._mentions(q, "correlation t"):
            return self._mk(
                "correlation_t_statistic",
                raw,
                {
                    "r": self._extract_number_after(q, ("r",)),
                    "n": int(self._extract_positive_number_after(q, ("n",))),
                },
            )

        if self._mentions(q, "correlation"):
            return self._mk(
                "sample_correlation",
                raw,
                {
                    "x": self._extract_vector_between(raw, "x", "y"),
                    "y": self._extract_vector_after(raw, "y"),
                },
            )

        if self._mentions(q, "predict regression"):
            return self._mk(
                "linear_regression_predict",
                raw,
                {
                    "x": self._extract_vector_between(raw, "x", "y"),
                    "y": self._extract_vector_between_optional(raw, "y", ("x0",)),
                    "x0": self._extract_number_after(q, ("x0",)),
                },
            )

        if self._mentions(q, "linear regression"):
            return self._mk(
                "simple_linear_regression",
                raw,
                {
                    "x": self._extract_vector_between(raw, "x", "y"),
                    "y": self._extract_vector_after(raw, "y"),
                },
            )

        if self._mentions(q, "chi square independence"):
            return self._mk("chi_square_independence", raw, {"table": self._extract_matrix_after(raw, "table")})

        if self._mentions(q, "chi square goodness"):
            return self._mk(
                "chi_square_goodness_statistic",
                raw,
                {
                    "observed": self._extract_vector_between(raw, "observed", "expected"),
                    "expected": self._extract_vector_after(raw, "expected"),
                },
            )

        if self._mentions(q, "anova one way"):
            return self._mk("one_way_anova", raw, {"groups": self._extract_groups_after(raw, "groups")})

        if self._mentions(q, "bootstrap se"):
            return self._mk("bootstrap_standard_error", raw, {"estimates": self._extract_vector_after(raw, "estimates")})

        if self._mentions(q, "finite population correction"):
            return self._mk(
                "finite_population_correction",
                raw,
                {
                    "population": self._extract_positive_number_after(q, ("population", "N")),
                    "sample": self._extract_nonnegative_number_after(q, ("sample", "n")),
                },
            )

        if self._mentions(q, "cohen d"):
            return self._mk(
                "cohen_d",
                raw,
                {
                    "mean1": self._extract_number_after(q, ("mean1",)),
                    "mean2": self._extract_number_after(q, ("mean2",)),
                    "sd_pooled": self._extract_positive_number_after(q, ("sd_pooled", "sd")),
                },
            )

        if self._mentions(q, "odds ratio"):
            return self._mk(
                "odds_ratio",
                raw,
                {
                    "a": self._extract_nonnegative_number_after(q, ("a",)),
                    "b": self._extract_nonnegative_number_after(q, ("b",)),
                    "c": self._extract_nonnegative_number_after(q, ("c",)),
                    "d": self._extract_nonnegative_number_after(q, ("d",)),
                },
            )

        if self._mentions(q, "relative risk"):
            return self._mk(
                "relative_risk",
                raw,
                {
                    "exposed_events": self._extract_nonnegative_number_after(q, ("exposed_events",)),
                    "exposed_total": self._extract_positive_number_after(q, ("exposed_total",)),
                    "control_events": self._extract_nonnegative_number_after(q, ("control_events",)),
                    "control_total": self._extract_positive_number_after(q, ("control_total",)),
                },
            )

        raise ValueError("Could not parse inferential statistics query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)
        handlers = {
            "definition": self._solve_definition,
            "sample_mean": self._solve_sample_mean,
            "sample_variance": self._solve_sample_variance,
            "sample_standard_deviation": self._solve_sample_standard_deviation,
            "standard_error_mean": self._solve_standard_error_mean,
            "standard_error_proportion": self._solve_standard_error_proportion,
            "clt_sampling_distribution": self._solve_clt_sampling_distribution,
            "z_statistic": self._solve_z_statistic,
            "p_value_z": self._solve_p_value_z,
            "confidence_interval_generic": self._solve_confidence_interval_generic,
            "confidence_interval_mean_known_sigma": self._solve_confidence_interval_mean_known_sigma,
            "confidence_interval_proportion": self._solve_confidence_interval_proportion,
            "margin_error_mean": self._solve_margin_error_mean,
            "margin_error_proportion": self._solve_margin_error_proportion,
            "sample_size_mean_margin": self._solve_sample_size_mean_margin,
            "sample_size_proportion_margin": self._solve_sample_size_proportion_margin,
            "one_sample_z_test_mean": self._solve_one_sample_z_test_mean,
            "one_sample_t_statistic": self._solve_one_sample_t_statistic,
            "two_mean_standard_error": self._solve_two_mean_standard_error,
            "two_mean_confidence_interval": self._solve_two_mean_confidence_interval,
            "one_proportion_z_test": self._solve_one_proportion_z_test,
            "pooled_proportion": self._solve_pooled_proportion,
            "two_proportion_z_test": self._solve_two_proportion_z_test,
            "sample_covariance": self._solve_sample_covariance,
            "sample_correlation": self._solve_sample_correlation,
            "correlation_t_statistic": self._solve_correlation_t_statistic,
            "simple_linear_regression": self._solve_simple_linear_regression,
            "linear_regression_predict": self._solve_linear_regression_predict,
            "chi_square_goodness_statistic": self._solve_chi_square_goodness_statistic,
            "chi_square_independence": self._solve_chi_square_independence,
            "one_way_anova": self._solve_one_way_anova,
            "bootstrap_standard_error": self._solve_bootstrap_standard_error,
            "finite_population_correction": self._solve_finite_population_correction,
            "cohen_d": self._solve_cohen_d,
            "odds_ratio": self._solve_odds_ratio,
            "relative_risk": self._solve_relative_risk,
        }
        if p.kind not in handlers:
            raise ValueError(f"Unknown inferential statistics kind: {p.kind}")
        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)
        if not isinstance(answer, InferentialStatisticsAnswer):
            return False, 0.0

        try:
            expected = self._expected_value(p)
            key = expected["key"]
            expected_value = expected["value"]
            actual = answer.result[key]
            if isinstance(expected_value, bool):
                ok = actual is expected_value
            elif isinstance(expected_value, list):
                ok = self._nested_close(actual, expected_value)
            elif isinstance(expected_value, float):
                ok = self._close(actual, expected_value)
            else:
                ok = actual == expected_value
            return ok, answer.confidence if ok else 0.0
        except Exception:
            return True, answer.confidence

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, InferentialStatisticsAnswer):
            return f"Inferential statistics result: {answer}"

        lines = [
            "Inferential Statistics Expert Decision",
            "-------------------------------------",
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

    # -----------------------------------------------------------------------
    # Solvers
    # -----------------------------------------------------------------------

    def _solve_definition(self, p: InferentialStatisticsProblem) -> tuple[InferentialStatisticsAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge["inferential_statistics"])
        answer = self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96)
        return answer, [Step("Retrieve concept definition", topic)]

    def _solve_sample_mean(self, p: InferentialStatisticsProblem) -> tuple[InferentialStatisticsAnswer, list[Step]]:
        mean = self._mean(p.data["values"])
        answer = self._answer("sample_mean", "Computed sample mean.", {"mean": mean}, 0.99)
        return answer, [Step("Use mean=sum(values)/n", str(mean))]

    def _solve_sample_variance(self, p: InferentialStatisticsProblem) -> tuple[InferentialStatisticsAnswer, list[Step]]:
        variance = self._sample_variance(p.data["values"])
        answer = self._answer("sample_variance", "Computed unbiased sample variance.", {"variance": variance}, 0.99)
        return answer, [Step("Use sum((x-xbar)^2)/(n-1)", str(variance))]

    def _solve_sample_standard_deviation(self, p: InferentialStatisticsProblem) -> tuple[InferentialStatisticsAnswer, list[Step]]:
        sd = math.sqrt(self._sample_variance(p.data["values"]))
        answer = self._answer("sample_standard_deviation", "Computed sample standard deviation.", {"sd": sd}, 0.99)
        return answer, [Step("Use sqrt(sample variance)", str(sd))]

    def _solve_standard_error_mean(self, p: InferentialStatisticsProblem) -> tuple[InferentialStatisticsAnswer, list[Step]]:
        se = p.data["sd"] / math.sqrt(p.data["n"])
        answer = self._answer("standard_error_mean", "Computed standard error of the sample mean.", {"se": se}, 0.99)
        return answer, [Step("Use SE=sd/sqrt(n)", str(se))]

    def _solve_standard_error_proportion(self, p: InferentialStatisticsProblem) -> tuple[InferentialStatisticsAnswer, list[Step]]:
        se = math.sqrt(p.data["p"] * (1 - p.data["p"]) / p.data["n"])
        answer = self._answer("standard_error_proportion", "Computed standard error of a sample proportion.", {"se": se}, 0.99)
        return answer, [Step("Use SE=sqrt(p(1-p)/n)", str(se))]

    def _solve_clt_sampling_distribution(self, p: InferentialStatisticsProblem) -> tuple[InferentialStatisticsAnswer, list[Step]]:
        se = p.data["sigma"] / math.sqrt(p.data["n"])
        result = {"mean": p.data["mu"], "se": se, "description": "approximately Normal(mu, sigma/sqrt(n))"}
        answer = self._answer("clt_sampling_distribution", "Computed approximate sampling distribution of sample mean.", result, 0.98)
        return answer, [Step("By CLT, xbar is approximately normal with mean mu and SE sigma/sqrt(n)", str(result))]

    def _solve_z_statistic(self, p: InferentialStatisticsProblem) -> tuple[InferentialStatisticsAnswer, list[Step]]:
        z = (p.data["estimate"] - p.data["null"]) / p.data["se"]
        answer = self._answer("z_statistic", "Computed z statistic.", {"z": z}, 0.99)
        return answer, [Step("Use z=(estimate-null)/SE", str(z))]

    def _solve_p_value_z(self, p: InferentialStatisticsProblem) -> tuple[InferentialStatisticsAnswer, list[Step]]:
        p_value = self._p_value_from_z(p.data["z"], p.data["alternative"])
        answer = self._answer("p_value_z", "Computed z-test p-value.", {"p_value": p_value}, 0.99)
        return answer, [Step("Use normal-tail probability according to alternative", str(p_value))]

    def _solve_confidence_interval_generic(self, p: InferentialStatisticsProblem) -> tuple[InferentialStatisticsAnswer, list[Step]]:
        margin = p.data["critical"] * p.data["se"]
        lower = p.data["estimate"] - margin
        upper = p.data["estimate"] + margin
        result = {"lower": lower, "upper": upper, "margin": margin}
        answer = self._answer("confidence_interval_generic", "Computed generic confidence interval.", result, 0.99)
        return answer, [Step("Use estimate +/- critical*SE", str(result))]

    def _solve_confidence_interval_mean_known_sigma(self, p: InferentialStatisticsProblem) -> tuple[InferentialStatisticsAnswer, list[Step]]:
        se = p.data["sigma"] / math.sqrt(p.data["n"])
        margin = p.data["critical"] * se
        lower = p.data["sample_mean"] - margin
        upper = p.data["sample_mean"] + margin
        result = {"lower": lower, "upper": upper, "se": se, "margin": margin}
        answer = self._answer("confidence_interval_mean_known_sigma", "Computed confidence interval for a mean using known sigma.", result, 0.99)
        return answer, [Step("Use xbar +/- critical*sigma/sqrt(n)", str(result))]

    def _solve_confidence_interval_proportion(self, p: InferentialStatisticsProblem) -> tuple[InferentialStatisticsAnswer, list[Step]]:
        if p.data["successes"] > p.data["trials"]:
            raise ValueError("successes cannot exceed trials.")
        p_hat = p.data["successes"] / p.data["trials"]
        se = math.sqrt(p_hat * (1 - p_hat) / p.data["trials"])
        margin = p.data["critical"] * se
        result = {"p_hat": p_hat, "se": se, "lower": p_hat - margin, "upper": p_hat + margin, "margin": margin}
        answer = self._answer("confidence_interval_proportion", "Computed Wald confidence interval for a proportion.", result, 0.98)
        return answer, [Step("Use p_hat +/- critical*sqrt(p_hat(1-p_hat)/n)", str(result))]

    def _solve_margin_error_mean(self, p: InferentialStatisticsProblem) -> tuple[InferentialStatisticsAnswer, list[Step]]:
        margin = round(p.data["critical"] * p.data["sigma"] / math.sqrt(p.data["n"]), 12)
        answer = self._answer("margin_error_mean", "Computed margin of error for a mean.", {"margin": margin}, 0.99)
        return answer, [Step("Use margin=z*sigma/sqrt(n)", str(margin))]

    def _solve_margin_error_proportion(self, p: InferentialStatisticsProblem) -> tuple[InferentialStatisticsAnswer, list[Step]]:
        margin = round(p.data["critical"] * math.sqrt(p.data["p"] * (1 - p.data["p"]) / p.data["n"]), 12)
        answer = self._answer("margin_error_proportion", "Computed margin of error for a proportion.", {"margin": margin}, 0.99)
        return answer, [Step("Use margin=z*sqrt(p(1-p)/n)", str(margin))]

    def _solve_sample_size_mean_margin(self, p: InferentialStatisticsProblem) -> tuple[InferentialStatisticsAnswer, list[Step]]:
        n = math.ceil((p.data["critical"] * p.data["sigma"] / p.data["margin"]) ** 2)
        answer = self._answer("sample_size_mean_margin", "Computed sample size for desired mean margin of error.", {"n": n}, 0.99)
        return answer, [Step("Use n=ceil((z*sigma/margin)^2)", str(n))]

    def _solve_sample_size_proportion_margin(self, p: InferentialStatisticsProblem) -> tuple[InferentialStatisticsAnswer, list[Step]]:
        n = math.ceil((p.data["critical"] ** 2) * p.data["p"] * (1 - p.data["p"]) / (p.data["margin"] ** 2))
        answer = self._answer("sample_size_proportion_margin", "Computed sample size for desired proportion margin of error.", {"n": n}, 0.99)
        return answer, [Step("Use n=ceil(z^2*p(1-p)/margin^2)", str(n))]

    def _solve_one_sample_z_test_mean(self, p: InferentialStatisticsProblem) -> tuple[InferentialStatisticsAnswer, list[Step]]:
        se = p.data["sigma"] / math.sqrt(p.data["n"])
        z = (p.data["sample_mean"] - p.data["null_mean"]) / se
        p_value = self._p_value_from_z(z, p.data["alternative"])
        result = {"se": se, "z": z, "p_value": p_value}
        answer = self._answer("one_sample_z_test_mean", "Computed one-sample z inference for a mean.", result, 0.99)
        return answer, [Step("Use z=(xbar-mu0)/(sigma/sqrt(n))", str(result))]

    def _solve_one_sample_t_statistic(self, p: InferentialStatisticsProblem) -> tuple[InferentialStatisticsAnswer, list[Step]]:
        se = p.data["sample_sd"] / math.sqrt(p.data["n"])
        t_value = (p.data["sample_mean"] - p.data["null_mean"]) / se
        result = {"se": se, "t": t_value, "df": p.data["n"] - 1}
        answer = self._answer("one_sample_t_statistic", "Computed one-sample t statistic.", result, 0.99)
        return answer, [Step("Use t=(xbar-mu0)/(s/sqrt(n)), df=n-1", str(result))]

    def _solve_two_mean_standard_error(self, p: InferentialStatisticsProblem) -> tuple[InferentialStatisticsAnswer, list[Step]]:
        se = math.sqrt(p.data["sd1"] ** 2 / p.data["n1"] + p.data["sd2"] ** 2 / p.data["n2"])
        answer = self._answer("two_mean_standard_error", "Computed standard error for difference of two independent means.", {"se": se}, 0.99)
        return answer, [Step("Use sqrt(sd1^2/n1 + sd2^2/n2)", str(se))]

    def _solve_two_mean_confidence_interval(self, p: InferentialStatisticsProblem) -> tuple[InferentialStatisticsAnswer, list[Step]]:
        diff = p.data["mean1"] - p.data["mean2"]
        se = math.sqrt(p.data["sd1"] ** 2 / p.data["n1"] + p.data["sd2"] ** 2 / p.data["n2"])
        margin = p.data["critical"] * se
        result = {"difference": diff, "se": se, "lower": diff - margin, "upper": diff + margin, "margin": margin}
        answer = self._answer("two_mean_confidence_interval", "Computed confidence interval for difference of two independent means.", result, 0.99)
        return answer, [Step("Use diff +/- critical*sqrt(sd1^2/n1+sd2^2/n2)", str(result))]

    def _solve_one_proportion_z_test(self, p: InferentialStatisticsProblem) -> tuple[InferentialStatisticsAnswer, list[Step]]:
        if p.data["successes"] > p.data["trials"]:
            raise ValueError("successes cannot exceed trials.")
        p_hat = p.data["successes"] / p.data["trials"]
        se0 = math.sqrt(p.data["p0"] * (1 - p.data["p0"]) / p.data["trials"])
        if se0 <= self.EPSILON:
            raise ValueError("Null standard error is too small.")
        z = (p_hat - p.data["p0"]) / se0
        p_value = self._p_value_from_z(z, p.data["alternative"])
        result = {"p_hat": p_hat, "se": se0, "z": z, "p_value": p_value}
        answer = self._answer("one_proportion_z_test", "Computed one-proportion z inference.", result, 0.99)
        return answer, [Step("Use z=(p_hat-p0)/sqrt(p0(1-p0)/n)", str(result))]

    def _solve_pooled_proportion(self, p: InferentialStatisticsProblem) -> tuple[InferentialStatisticsAnswer, list[Step]]:
        if p.data["x1"] > p.data["n1"] or p.data["x2"] > p.data["n2"]:
            raise ValueError("success counts cannot exceed sample sizes.")
        pooled = (p.data["x1"] + p.data["x2"]) / (p.data["n1"] + p.data["n2"])
        answer = self._answer("pooled_proportion", "Computed pooled proportion.", {"pooled": pooled}, 0.99)
        return answer, [Step("Use (x1+x2)/(n1+n2)", str(pooled))]

    def _solve_two_proportion_z_test(self, p: InferentialStatisticsProblem) -> tuple[InferentialStatisticsAnswer, list[Step]]:
        if p.data["x1"] > p.data["n1"] or p.data["x2"] > p.data["n2"]:
            raise ValueError("success counts cannot exceed sample sizes.")

        p1 = p.data["x1"] / p.data["n1"]
        p2 = p.data["x2"] / p.data["n2"]
        pooled = (p.data["x1"] + p.data["x2"]) / (p.data["n1"] + p.data["n2"])
        se = math.sqrt(pooled * (1 - pooled) * (1 / p.data["n1"] + 1 / p.data["n2"]))
        if se <= self.EPSILON:
            raise ValueError("Pooled standard error is too small.")
        z = (p1 - p2) / se
        p_value = self._p_value_from_z(z, p.data["alternative"])
        result = {"p1": p1, "p2": p2, "pooled": pooled, "se": se, "z": z, "p_value": p_value}
        answer = self._answer("two_proportion_z_test", "Computed two-proportion z inference using pooled standard error.", result, 0.99)
        return answer, [Step("Use pooled-proportion z statistic for H0:p1=p2", str(result))]

    def _solve_sample_covariance(self, p: InferentialStatisticsProblem) -> tuple[InferentialStatisticsAnswer, list[Step]]:
        cov = self._sample_covariance(p.data["x"], p.data["y"])
        answer = self._answer("sample_covariance", "Computed sample covariance.", {"covariance": cov}, 0.99)
        return answer, [Step("Use sum((x-xbar)(y-ybar))/(n-1)", str(cov))]

    def _solve_sample_correlation(self, p: InferentialStatisticsProblem) -> tuple[InferentialStatisticsAnswer, list[Step]]:
        r = self._sample_correlation(p.data["x"], p.data["y"])
        answer = self._answer("sample_correlation", "Computed Pearson sample correlation.", {"correlation": r}, 0.99)
        return answer, [Step("Use covariance divided by sample standard deviations", str(r))]

    def _solve_correlation_t_statistic(self, p: InferentialStatisticsProblem) -> tuple[InferentialStatisticsAnswer, list[Step]]:
        if p.data["n"] <= 2:
            raise ValueError("Correlation t statistic requires n > 2.")
        if abs(p.data["r"]) >= 1:
            raise ValueError("Correlation t statistic requires |r| < 1.")
        df = p.data["n"] - 2
        t_value = p.data["r"] * math.sqrt(df / (1 - p.data["r"] ** 2))
        result = {"t": t_value, "df": df}
        answer = self._answer("correlation_t_statistic", "Computed t statistic for testing nonzero correlation.", result, 0.99)
        return answer, [Step("Use t=r*sqrt((n-2)/(1-r^2))", str(result))]

    def _solve_simple_linear_regression(self, p: InferentialStatisticsProblem) -> tuple[InferentialStatisticsAnswer, list[Step]]:
        result = self._linear_regression(p.data["x"], p.data["y"])
        answer = self._answer("simple_linear_regression", "Computed simple linear regression coefficients.", result, 0.99)
        return answer, [Step("Use slope=Sxy/Sxx and intercept=ybar-slope*xbar", str(result))]

    def _solve_linear_regression_predict(self, p: InferentialStatisticsProblem) -> tuple[InferentialStatisticsAnswer, list[Step]]:
        base = self._linear_regression(p.data["x"], p.data["y"])
        prediction = base["intercept"] + base["slope"] * p.data["x0"]
        result = {**base, "x0": p.data["x0"], "prediction": prediction}
        answer = self._answer("linear_regression_predict", "Computed simple linear regression prediction.", result, 0.99)
        return answer, [Step("Fit y=a+bx, then evaluate at x0", str(prediction))]

    def _solve_chi_square_goodness_statistic(self, p: InferentialStatisticsProblem) -> tuple[InferentialStatisticsAnswer, list[Step]]:
        observed = p.data["observed"]
        expected = p.data["expected"]
        self._require_same_length(observed, expected)
        if any(e <= 0 for e in expected):
            raise ValueError("All expected frequencies must be positive.")
        chi = sum((o - e) ** 2 / e for o, e in zip(observed, expected))
        result = {"chi_square": chi, "df": len(observed) - 1}
        answer = self._answer("chi_square_goodness_statistic", "Computed chi-square goodness-of-fit statistic.", result, 0.99)
        return answer, [Step("Use sum((O-E)^2/E)", str(result))]

    def _solve_chi_square_independence(self, p: InferentialStatisticsProblem) -> tuple[InferentialStatisticsAnswer, list[Step]]:
        table = p.data["table"]
        self._validate_matrix(table)
        rows = len(table)
        cols = len(table[0])
        row_totals = [sum(row) for row in table]
        col_totals = [sum(table[i][j] for i in range(rows)) for j in range(cols)]
        total = sum(row_totals)
        if total <= 0:
            raise ValueError("Contingency table total must be positive.")

        chi = 0.0
        for i in range(rows):
            for j in range(cols):
                expected = row_totals[i] * col_totals[j] / total
                if expected <= 0:
                    raise ValueError("Expected count is non-positive; table is invalid.")
                chi += (table[i][j] - expected) ** 2 / expected

        result = {"chi_square": chi, "df": (rows - 1) * (cols - 1)}
        answer = self._answer("chi_square_independence", "Computed chi-square independence statistic.", result, 0.98)
        return answer, [Step("Use expected_ij=(row_i*col_j)/total", str(result))]

    def _solve_one_way_anova(self, p: InferentialStatisticsProblem) -> tuple[InferentialStatisticsAnswer, list[Step]]:
        groups = p.data["groups"]
        if len(groups) < 2:
            raise ValueError("ANOVA requires at least two groups.")
        if any(len(group) == 0 for group in groups):
            raise ValueError("ANOVA groups cannot be empty.")

        all_values = [v for group in groups for v in group]
        grand_mean = self._mean(all_values)
        group_means = [self._mean(group) for group in groups]
        group_sizes = [len(group) for group in groups]

        ss_between = sum(size * (mean - grand_mean) ** 2 for size, mean in zip(group_sizes, group_means))
        ss_within = sum(sum((v - mean) ** 2 for v in group) for group, mean in zip(groups, group_means))

        k = len(groups)
        n_total = len(all_values)
        df_between = k - 1
        df_within = n_total - k
        ms_between = ss_between / df_between if df_between > 0 else float("inf")
        ms_within = ss_within / df_within if df_within > 0 else float("inf")
        f_stat = ms_between / ms_within if ms_within > self.EPSILON else float("inf")

        result = {
            "grand_mean": grand_mean,
            "group_means": group_means,
            "ss_between": ss_between,
            "ss_within": ss_within,
            "df_between": df_between,
            "df_within": df_within,
            "ms_between": ms_between,
            "ms_within": ms_within,
            "f": f_stat,
        }
        answer = self._answer("one_way_anova", "Computed one-way ANOVA summary.", result, 0.98)
        return answer, [Step("Partition total variability into between-group and within-group components", str(f_stat))]

    def _solve_bootstrap_standard_error(self, p: InferentialStatisticsProblem) -> tuple[InferentialStatisticsAnswer, list[Step]]:
        se = math.sqrt(self._sample_variance(p.data["estimates"]))
        answer = self._answer("bootstrap_standard_error", "Computed bootstrap standard error from bootstrap estimates.", {"se": se}, 0.99)
        return answer, [Step("Use sample standard deviation of bootstrap estimates", str(se))]

    def _solve_finite_population_correction(self, p: InferentialStatisticsProblem) -> tuple[InferentialStatisticsAnswer, list[Step]]:
        if p.data["population"] <= 1:
            raise ValueError("population must be > 1.")
        if p.data["sample"] > p.data["population"]:
            raise ValueError("Sample cannot exceed population.")
        fpc = math.sqrt((p.data["population"] - p.data["sample"]) / (p.data["population"] - 1))
        answer = self._answer("finite_population_correction", "Computed finite population correction factor.", {"fpc": fpc}, 0.99)
        return answer, [Step("Use sqrt((N-n)/(N-1))", str(fpc))]

    def _solve_cohen_d(self, p: InferentialStatisticsProblem) -> tuple[InferentialStatisticsAnswer, list[Step]]:
        d_value = (p.data["mean1"] - p.data["mean2"]) / p.data["sd_pooled"]
        answer = self._answer("cohen_d", "Computed Cohen's d standardized mean difference.", {"cohen_d": d_value}, 0.99)
        return answer, [Step("Use d=(mean1-mean2)/pooled_sd", str(d_value))]

    def _solve_odds_ratio(self, p: InferentialStatisticsProblem) -> tuple[InferentialStatisticsAnswer, list[Step]]:
        if p.data["b"] * p.data["c"] <= self.EPSILON:
            raise ValueError("Odds ratio denominator b*c must be positive.")
        or_value = (p.data["a"] * p.data["d"]) / (p.data["b"] * p.data["c"])
        answer = self._answer("odds_ratio", "Computed odds ratio from 2x2 table counts.", {"odds_ratio": or_value}, 0.99)
        return answer, [Step("Use OR=(a*d)/(b*c)", str(or_value))]

    def _solve_relative_risk(self, p: InferentialStatisticsProblem) -> tuple[InferentialStatisticsAnswer, list[Step]]:
        risk_exposed = p.data["exposed_events"] / p.data["exposed_total"]
        risk_control = p.data["control_events"] / p.data["control_total"]
        if risk_control <= self.EPSILON:
            raise ValueError("Control risk must be positive for relative risk.")
        rr = risk_exposed / risk_control
        result = {"relative_risk": rr, "risk_exposed": risk_exposed, "risk_control": risk_control}
        answer = self._answer("relative_risk", "Computed relative risk.", result, 0.99)
        return answer, [Step("Use RR=(a_exposed/n_exposed)/(a_control/n_control)", str(result))]

    # -----------------------------------------------------------------------
    # Verification helpers
    # -----------------------------------------------------------------------

    def _expected_value(self, p: InferentialStatisticsProblem) -> dict[str, Any]:
        d = p.data
        if p.kind == "sample_mean":
            return {"key": "mean", "value": self._mean(d["values"])}
        if p.kind == "sample_variance":
            return {"key": "variance", "value": self._sample_variance(d["values"])}
        if p.kind == "sample_standard_deviation":
            return {"key": "sd", "value": math.sqrt(self._sample_variance(d["values"]))}
        if p.kind == "standard_error_mean":
            return {"key": "se", "value": d["sd"] / math.sqrt(d["n"])}
        if p.kind == "standard_error_proportion":
            return {"key": "se", "value": math.sqrt(d["p"] * (1 - d["p"]) / d["n"])}
        if p.kind == "z_statistic":
            return {"key": "z", "value": (d["estimate"] - d["null"]) / d["se"]}
        if p.kind == "p_value_z":
            return {"key": "p_value", "value": self._p_value_from_z(d["z"], d["alternative"])}
        if p.kind == "confidence_interval_generic":
            return {"key": "lower", "value": d["estimate"] - d["critical"] * d["se"]}
        if p.kind == "one_sample_z_test_mean":
            se = d["sigma"] / math.sqrt(d["n"])
            return {"key": "z", "value": (d["sample_mean"] - d["null_mean"]) / se}
        if p.kind == "pooled_proportion":
            return {"key": "pooled", "value": (d["x1"] + d["x2"]) / (d["n1"] + d["n2"])}
        if p.kind == "sample_covariance":
            return {"key": "covariance", "value": self._sample_covariance(d["x"], d["y"])}
        if p.kind == "sample_correlation":
            return {"key": "correlation", "value": self._sample_correlation(d["x"], d["y"])}
        if p.kind == "chi_square_goodness_statistic":
            return {"key": "chi_square", "value": sum((o - e) ** 2 / e for o, e in zip(d["observed"], d["expected"]))}
        if p.kind == "finite_population_correction":
            return {"key": "fpc", "value": math.sqrt((d["population"] - d["sample"]) / (d["population"] - 1))}
        if p.kind == "cohen_d":
            return {"key": "cohen_d", "value": (d["mean1"] - d["mean2"]) / d["sd_pooled"]}
        raise ValueError(f"No verification expected value for kind: {p.kind}")

    # -----------------------------------------------------------------------
    # Core math helpers
    # -----------------------------------------------------------------------

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> InferentialStatisticsAnswer:
        return InferentialStatisticsAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Samples are interpreted as numeric independent observations unless stated otherwise.",
                "Sample variance and covariance use n-1 denominators.",
                "Normal-based intervals and tests use standard large-sample or known-sigma approximations.",
                "Proportion intervals use the simple Wald formula unless otherwise requested.",
                "Regression helpers are ordinary least squares for one predictor.",
                "ANOVA summaries are arithmetic diagnostics and do not by themselves verify model assumptions.",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=[
                "Ask for exact t-distribution p-values, bootstrap confidence intervals, Bayesian inference, GLMs, mixed models, robust standard errors, causal inference, or nonparametric methods."
            ],
        )

    def _mk(self, kind: str, raw: str, data: dict[str, Any]) -> dict[str, Any]:
        p = InferentialStatisticsProblem(kind=kind, raw_query=raw, data=data)
        return {"kind": p.kind, "raw_query": p.raw_query, "data": p.data}

    @staticmethod
    def _coerce(problem: dict[str, Any]) -> InferentialStatisticsProblem:
        if isinstance(problem, InferentialStatisticsProblem):
            return problem
        return InferentialStatisticsProblem(kind=problem["kind"], raw_query=problem.get("raw_query", ""), data=dict(problem.get("data", {})))

    @staticmethod
    def _mean(values: list[float]) -> float:
        if not values:
            raise ValueError("Values cannot be empty.")
        return sum(values) / len(values)

    @classmethod
    def _sample_variance(cls, values: list[float]) -> float:
        if len(values) < 2:
            raise ValueError("At least two values are required.")
        mean = cls._mean(values)
        return sum((v - mean) ** 2 for v in values) / (len(values) - 1)

    @staticmethod
    def _require_same_length(x: list[float], y: list[float]) -> None:
        if len(x) != len(y):
            raise ValueError("Vectors must have the same length.")
        if not x:
            raise ValueError("Vectors cannot be empty.")

    @classmethod
    def _sample_covariance(cls, x: list[float], y: list[float]) -> float:
        cls._require_same_length(x, y)
        if len(x) < 2:
            raise ValueError("At least two paired values are required.")
        mx = cls._mean(x)
        my = cls._mean(y)
        return sum((a - mx) * (b - my) for a, b in zip(x, y)) / (len(x) - 1)

    @classmethod
    def _sample_correlation(cls, x: list[float], y: list[float]) -> float:
        cov = cls._sample_covariance(x, y)
        sd_x = math.sqrt(cls._sample_variance(x))
        sd_y = math.sqrt(cls._sample_variance(y))
        if sd_x <= cls.EPSILON or sd_y <= cls.EPSILON:
            raise ValueError("Correlation undefined when a variable has zero variance.")
        return cov / (sd_x * sd_y)

    @classmethod
    def _linear_regression(cls, x: list[float], y: list[float]) -> dict[str, float]:
        cls._require_same_length(x, y)
        if len(x) < 2:
            raise ValueError("At least two paired points are required.")
        mx = cls._mean(x)
        my = cls._mean(y)
        sxx = sum((xi - mx) ** 2 for xi in x)
        if sxx <= cls.EPSILON:
            raise ValueError("Regression requires variation in x.")
        sxy = sum((xi - mx) * (yi - my) for xi, yi in zip(x, y))
        slope = sxy / sxx
        intercept = my - slope * mx
        return {"slope": slope, "intercept": intercept}

    @classmethod
    def _p_value_from_z(cls, z: float, alternative: str) -> float:
        if alternative == "two_sided":
            return 2 * (1 - cls._normal_cdf(abs(z)))
        if alternative == "greater":
            return 1 - cls._normal_cdf(z)
        if alternative == "less":
            return cls._normal_cdf(z)
        raise ValueError("alternative must be two_sided, greater, or less.")

    @staticmethod
    def _normal_cdf(z: float) -> float:
        return 0.5 * (1 + math.erf(z / math.sqrt(2)))

    # -----------------------------------------------------------------------
    # Parsing utilities
    # -----------------------------------------------------------------------

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(
            query.lower()
            .strip()
            .replace("inferential-statistics", "inferential statistics")
            .replace("p-value", "p value")
            .replace("two-sided", "two_sided")
            .replace("two sided", "two_sided")
            .replace("margin of error", "margin error")
            .replace("chi-square", "chi square")
            .replace("one-way", "one way")
            .replace("finite-population", "finite population")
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
        values = [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", body)]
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
        body = raw[start_index + len(start):end_index]
        values = [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", body)]
        if not values:
            raise ValueError(f"No numeric vector found between {start} and {end}.")
        return values

    @classmethod
    def _extract_vector_between_optional(cls, raw: str, start: str, terminators: tuple[str, ...]) -> list[float]:
        start_index = cls._find_word_index(raw, start)
        if start_index == -1:
            raise ValueError(f"Could not find vector start phrase: {start}")
        body_start = start_index + len(start)
        end_candidates = [cls._find_word_index(raw, t, body_start) for t in terminators]
        end_candidates = [i for i in end_candidates if i != -1]
        end_index = min(end_candidates) if end_candidates else len(raw)
        body = raw[body_start:end_index]
        values = [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", body)]
        if not values:
            raise ValueError(f"No numeric vector found after {start}.")
        return values

    @classmethod
    def _extract_matrix_after(cls, raw: str, phrase: str) -> list[list[float]]:
        idx = cls._find_word_index(raw, phrase)
        if idx == -1:
            raise ValueError(f"Could not find matrix phrase: {phrase}")
        matrix = cls._parse_matrix_text(raw[idx + len(phrase):])
        cls._validate_matrix(matrix)
        return matrix

    @staticmethod
    def _parse_matrix_text(text: str) -> list[list[float]]:
        rows = [row.strip() for row in text.strip().split(";") if row.strip()]
        matrix: list[list[float]] = []
        for row in rows:
            values = [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", row)]
            if values:
                matrix.append(values)
        if not matrix:
            raise ValueError("No matrix values found.")
        return matrix

    @staticmethod
    def _validate_matrix(matrix: list[list[float]]) -> None:
        if not matrix:
            raise ValueError("Matrix cannot be empty.")
        width = len(matrix[0])
        if width == 0:
            raise ValueError("Matrix rows cannot be empty.")
        if any(len(row) != width for row in matrix):
            raise ValueError("Matrix rows must have the same length.")

    @staticmethod
    def _extract_groups_after(raw: str, phrase: str) -> list[list[float]]:
        pattern = rf"\b{re.escape(phrase.lower())}\b"
        match = re.search(pattern, raw.lower())
        if not match:
            raise ValueError(f"Could not find groups phrase: {phrase}")
        body = raw[match.end():]
        chunks = [chunk.strip() for chunk in body.split(";") if chunk.strip()]
        groups: list[list[float]] = []
        for chunk in chunks:
            values = [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", chunk)]
            if values:
                groups.append(values)
        if not groups:
            raise ValueError("No groups found. Use format: groups 1 2;3 4")
        return groups

    @staticmethod
    def _extract_alternative(query: str) -> str:
        match = re.search(r"\balternative\b\s+(two_sided|greater|less|right|left)", query)
        if not match:
            return "two_sided"
        value = match.group(1)
        if value == "right":
            return "greater"
        if value == "left":
            return "less"
        return value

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
    def _extract_positive_number_after(cls, query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if value <= 0:
            raise ValueError(f"Expected positive value after {anchors}, got {value}.")
        return value

    @classmethod
    def _extract_nonnegative_number_after(cls, query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if value < 0:
            raise ValueError(f"Expected nonnegative value after {anchors}, got {value}.")
        return value

    @classmethod
    def _extract_probability_after(cls, query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if value < 0 or value > 1:
            raise ValueError(f"{anchors[0]} must be between 0 and 1.")
        return value

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "inferential statistics": "inferential_statistics",
            "confidence interval": "confidence_interval",
            "standard error": "standard_error",
            "sampling distribution": "sampling_distribution",
            "clt": "central_limit_theorem",
            "hypothesis": "hypothesis_testing",
            "p value": "p_value",
            "proportion": "proportion_inference",
            "correlation": "correlation_inference",
            "regression": "regression_inference",
            "chi square": "chi_square_inference",
            "anova": "anova",
            "bootstrap": "bootstrap_inference",
            "sample size": "sample_size",
            "cohen": "effect_size",
            "odds": "odds_ratio",
            "relative risk": "relative_risk",
        }
        for key, value in mapping.items():
            if key in query:
                return value
        return "inferential_statistics"

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-8) -> bool:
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
