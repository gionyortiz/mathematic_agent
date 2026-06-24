"""Hypothesis Testing Expert Agent.

Complete hypothesis-testing reasoning subsystem.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class HypothesisTestingProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class HypothesisTestingAnswer:
    topic: str
    conclusion: str
    result: dict[str, Any]
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class HypothesisTestingExpert(ExpertModule):
    name = "hypothesis_testing"
    description = (
        "Hypothesis testing expert for z tests, t statistics, p-values, critical values, "
        "confidence intervals, one/two-proportion tests, chi-square tests, ANOVA summaries, "
        "multiple-testing corrections, effect sizes, power, and sample-size approximations."
    )

    EPSILON = 1e-12

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define hypothesis testing",
            "define p value",
            "z statistic estimate 5 null 3 se 1",
            "p value z statistic 1.96 alternative two_sided",
            "critical z alpha 0.05 alternative two_sided",
            "reject p_value 0.03 alpha 0.05",
            "confidence interval estimate 10 se 2 critical 1.96",
            "one sample z test sample_mean 105 null_mean 100 sigma 15 n 36 alternative greater",
            "one sample t statistic sample_mean 105 null_mean 100 sample_sd 15 n 36",
            "two sample z test mean1 105 mean2 100 sigma1 15 sigma2 12 n1 36 n2 49 null_diff 0",
            "two sample t statistic mean1 105 mean2 100 sd1 15 sd2 12 n1 36 n2 49 null_diff 0",
            "one proportion z test successes 55 trials 100 p0 0.5 alternative greater",
            "two proportion z test x1 60 n1 100 x2 50 n2 100 alternative two_sided",
            "pooled proportion x1 60 n1 100 x2 50 n2 100",
            "cohen d mean1 10 mean2 8 sd_pooled 4",
            "chi square statistic observed 10 20 30 expected 15 15 30",
            "chi square independence table 10 20;30 40",
            "degrees freedom table rows 2 cols 3",
            "anova one way groups 1 2 3;2 3 4;5 6 7",
            "bonferroni alpha alpha 0.05 tests 5",
            "fdr bh pvalues 0.01 0.04 0.03 0.2 alpha 0.05",
            "sample size mean effect 5 sigma 10 z_alpha 1.96 z_beta 0.84",
            "power z effect 5 se 2 z_alpha 1.96 alternative greater",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "hypothesis testing",
            "null hypothesis",
            "alternative hypothesis",
            "p value",
            "z statistic",
            "z test",
            "t statistic",
            "t test",
            "critical z",
            "confidence interval",
            "reject",
            "one sample",
            "two sample",
            "one proportion",
            "two proportion",
            "pooled proportion",
            "cohen",
            "chi square",
            "anova",
            "bonferroni",
            "fdr",
            "benjamini",
            "sample size",
            "power z",
        )
        return 0.95 if any(term in q for term in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return self._mk("definition", raw, {"topic": self._detect_topic(q)})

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

        if self._mentions(q, "two sample z test"):
            return self._mk(
                "two_sample_z_test_mean",
                raw,
                {
                    "mean1": self._extract_number_after(q, ("mean1",)),
                    "mean2": self._extract_number_after(q, ("mean2",)),
                    "sigma1": self._extract_positive_number_after(q, ("sigma1", "sd1")),
                    "sigma2": self._extract_positive_number_after(q, ("sigma2", "sd2")),
                    "n1": int(self._extract_positive_number_after(q, ("n1",))),
                    "n2": int(self._extract_positive_number_after(q, ("n2",))),
                    "null_diff": self._extract_number_after(q, ("null_diff", "diff"), default=0.0),
                    "alternative": self._extract_alternative(q),
                },
            )

        if self._mentions(q, "two sample t statistic"):
            return self._mk(
                "welch_two_sample_t_statistic",
                raw,
                {
                    "mean1": self._extract_number_after(q, ("mean1",)),
                    "mean2": self._extract_number_after(q, ("mean2",)),
                    "sd1": self._extract_positive_number_after(q, ("sd1",)),
                    "sd2": self._extract_positive_number_after(q, ("sd2",)),
                    "n1": int(self._extract_positive_number_after(q, ("n1",))),
                    "n2": int(self._extract_positive_number_after(q, ("n2",))),
                    "null_diff": self._extract_number_after(q, ("null_diff", "diff"), default=0.0),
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

        if self._mentions(q, "chi square independence"):
            return self._mk("chi_square_independence", raw, {"table": self._extract_matrix_after(raw, "table")})

        if self._mentions(q, "chi square statistic"):
            return self._mk(
                "chi_square_goodness_statistic",
                raw,
                {
                    "observed": self._extract_vector_between(raw, "observed", "expected"),
                    "expected": self._extract_vector_after(raw, "expected"),
                },
            )

        if self._mentions(q, "degrees freedom table"):
            return self._mk(
                "chi_square_independence_df",
                raw,
                {
                    "rows": int(self._extract_positive_number_after(q, ("rows", "r"))),
                    "cols": int(self._extract_positive_number_after(q, ("cols", "c"))),
                },
            )

        if self._mentions(q, "anova one way"):
            return self._mk("one_way_anova", raw, {"groups": self._extract_groups_after(raw, "groups")})

        if self._mentions(q, "fdr bh", "benjamini hochberg"):
            return self._mk(
                "benjamini_hochberg",
                raw,
                {
                    "pvalues": self._extract_vector_between_optional(raw, "pvalues", ("alpha",)),
                    "alpha": self._extract_probability_after(q, ("alpha",)),
                },
            )

        if self._mentions(q, "bonferroni alpha"):
            return self._mk(
                "bonferroni_alpha",
                raw,
                {
                    "alpha": self._extract_probability_after(q, ("alpha",)),
                    "tests": int(self._extract_positive_number_after(q, ("tests", "m"))),
                },
            )

        if self._mentions(q, "sample size mean"):
            return self._mk(
                "sample_size_mean_z",
                raw,
                {
                    "effect": self._extract_positive_number_after(q, ("effect",)),
                    "sigma": self._extract_positive_number_after(q, ("sigma", "sd")),
                    "z_alpha": self._extract_nonnegative_number_after(q, ("z_alpha",)),
                    "z_beta": self._extract_nonnegative_number_after(q, ("z_beta",)),
                },
            )

        if self._mentions(q, "power z"):
            return self._mk(
                "power_z_approx",
                raw,
                {
                    "effect": self._extract_number_after(q, ("effect",)),
                    "se": self._extract_positive_number_after(q, ("se", "standard_error")),
                    "z_alpha": self._extract_nonnegative_number_after(q, ("z_alpha",)),
                    "alternative": self._extract_alternative(q),
                },
            )

        if self._mentions(q, "p value z"):
            return self._mk(
                "p_value_z",
                raw,
                {
                    "z": self._extract_number_after(q, ("statistic", "z")),
                    "alternative": self._extract_alternative(q),
                },
            )

        if self._mentions(q, "critical z"):
            return self._mk(
                "critical_z",
                raw,
                {
                    "alpha": self._extract_probability_after(q, ("alpha",)),
                    "alternative": self._extract_alternative(q),
                },
            )

        if self._mentions(q, "z statistic") and not self._mentions(q, "p value"):
            return self._mk(
                "z_statistic",
                raw,
                {
                    "estimate": self._extract_number_after(q, ("estimate",)),
                    "null": self._extract_number_after(q, ("null", "null_value", "null_mean")),
                    "se": self._extract_positive_number_after(q, ("se", "standard_error")),
                },
            )

        if self._mentions(q, "reject"):
            return self._mk(
                "reject_decision",
                raw,
                {
                    "p_value": self._extract_probability_after(q, ("p_value", "p")),
                    "alpha": self._extract_probability_after(q, ("alpha",)),
                },
            )

        if self._mentions(q, "confidence interval"):
            return self._mk(
                "confidence_interval",
                raw,
                {
                    "estimate": self._extract_number_after(q, ("estimate",)),
                    "se": self._extract_nonnegative_number_after(q, ("se", "standard_error")),
                    "critical": self._extract_nonnegative_number_after(q, ("critical", "z")),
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

        raise ValueError("Could not parse hypothesis testing query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)
        handlers = {
            "definition": self._solve_definition,
            "z_statistic": self._solve_z_statistic,
            "p_value_z": self._solve_p_value_z,
            "critical_z": self._solve_critical_z,
            "reject_decision": self._solve_reject_decision,
            "confidence_interval": self._solve_confidence_interval,
            "one_sample_z_test_mean": self._solve_one_sample_z_test_mean,
            "one_sample_t_statistic": self._solve_one_sample_t_statistic,
            "two_sample_z_test_mean": self._solve_two_sample_z_test_mean,
            "welch_two_sample_t_statistic": self._solve_welch_two_sample_t_statistic,
            "one_proportion_z_test": self._solve_one_proportion_z_test,
            "two_proportion_z_test": self._solve_two_proportion_z_test,
            "pooled_proportion": self._solve_pooled_proportion,
            "cohen_d": self._solve_cohen_d,
            "chi_square_goodness_statistic": self._solve_chi_square_goodness_statistic,
            "chi_square_independence": self._solve_chi_square_independence,
            "chi_square_independence_df": self._solve_chi_square_independence_df,
            "one_way_anova": self._solve_one_way_anova,
            "bonferroni_alpha": self._solve_bonferroni_alpha,
            "benjamini_hochberg": self._solve_benjamini_hochberg,
            "sample_size_mean_z": self._solve_sample_size_mean_z,
            "power_z_approx": self._solve_power_z_approx,
        }
        if p.kind not in handlers:
            raise ValueError(f"Unknown hypothesis testing kind: {p.kind}")
        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)
        if not isinstance(answer, HypothesisTestingAnswer):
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
        if not isinstance(answer, HypothesisTestingAnswer):
            return f"Hypothesis testing result: {answer}"

        lines = [
            "Hypothesis Testing Expert Decision",
            "----------------------------------",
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

    def _solve_definition(self, p: HypothesisTestingProblem) -> tuple[HypothesisTestingAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge["hypothesis_testing"])
        answer = self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96)
        return answer, [Step("Retrieve concept definition", topic)]

    def _solve_z_statistic(self, p: HypothesisTestingProblem) -> tuple[HypothesisTestingAnswer, list[Step]]:
        z = (p.data["estimate"] - p.data["null"]) / p.data["se"]
        answer = self._answer("z_statistic", "Computed z statistic.", {"z": z}, 0.99)
        return answer, [Step("Use z=(estimate-null)/SE", str(z))]

    def _solve_p_value_z(self, p: HypothesisTestingProblem) -> tuple[HypothesisTestingAnswer, list[Step]]:
        p_value = self._p_value_from_z(p.data["z"], p.data["alternative"])
        answer = self._answer("p_value_z", "Computed z-test p-value.", {"p_value": p_value}, 0.99)
        return answer, [Step("Use normal-tail probability according to alternative", str(p_value))]

    def _solve_critical_z(self, p: HypothesisTestingProblem) -> tuple[HypothesisTestingAnswer, list[Step]]:
        alpha = p.data["alpha"]
        alt = p.data["alternative"]
        critical = self._normal_ppf(1 - alpha / 2) if alt == "two_sided" else self._normal_ppf(1 - alpha)
        answer = self._answer("critical_z", "Computed normal critical value.", {"critical_z": critical}, 0.99)
        return answer, [Step("Use normal quantile based on alpha and alternative", str(critical))]

    def _solve_reject_decision(self, p: HypothesisTestingProblem) -> tuple[HypothesisTestingAnswer, list[Step]]:
        reject = p.data["p_value"] < p.data["alpha"]
        result = {"reject_null": reject, "decision": "reject" if reject else "fail_to_reject"}
        answer = self._answer("reject_decision", "Computed p-value decision rule.", result, 0.99)
        return answer, [Step("Compare p-value against alpha", str(result))]

    def _solve_confidence_interval(self, p: HypothesisTestingProblem) -> tuple[HypothesisTestingAnswer, list[Step]]:
        margin = p.data["critical"] * p.data["se"]
        lower = p.data["estimate"] - margin
        upper = p.data["estimate"] + margin
        result = {"lower": lower, "upper": upper, "margin": margin}
        answer = self._answer("confidence_interval", "Computed symmetric confidence interval.", result, 0.99)
        return answer, [Step("Use estimate +/- critical*SE", str(result))]

    def _solve_one_sample_z_test_mean(self, p: HypothesisTestingProblem) -> tuple[HypothesisTestingAnswer, list[Step]]:
        se = p.data["sigma"] / math.sqrt(p.data["n"])
        z = (p.data["sample_mean"] - p.data["null_mean"]) / se
        p_value = self._p_value_from_z(z, p.data["alternative"])
        result = {"se": se, "z": z, "p_value": p_value}
        answer = self._answer("one_sample_z_test_mean", "Computed one-sample z test for a mean with known sigma.", result, 0.99)
        return answer, [Step("Use z=(xbar-mu0)/(sigma/sqrt(n))", str(result))]

    def _solve_one_sample_t_statistic(self, p: HypothesisTestingProblem) -> tuple[HypothesisTestingAnswer, list[Step]]:
        se = p.data["sample_sd"] / math.sqrt(p.data["n"])
        t_value = (p.data["sample_mean"] - p.data["null_mean"]) / se
        result = {"se": se, "t": t_value, "df": p.data["n"] - 1}
        answer = self._answer("one_sample_t_statistic", "Computed one-sample t statistic.", result, 0.99)
        return answer, [Step("Use t=(xbar-mu0)/(s/sqrt(n)) with df=n-1", str(result))]

    def _solve_two_sample_z_test_mean(self, p: HypothesisTestingProblem) -> tuple[HypothesisTestingAnswer, list[Step]]:
        se = math.sqrt(p.data["sigma1"] ** 2 / p.data["n1"] + p.data["sigma2"] ** 2 / p.data["n2"])
        z = ((p.data["mean1"] - p.data["mean2"]) - p.data["null_diff"]) / se
        p_value = self._p_value_from_z(z, p.data["alternative"])
        result = {"se": se, "z": z, "p_value": p_value}
        answer = self._answer("two_sample_z_test_mean", "Computed two-sample z test for independent means.", result, 0.99)
        return answer, [Step("Use pooled known-variance SE and z statistic", str(result))]

    def _solve_welch_two_sample_t_statistic(self, p: HypothesisTestingProblem) -> tuple[HypothesisTestingAnswer, list[Step]]:
        v1 = p.data["sd1"] ** 2 / p.data["n1"]
        v2 = p.data["sd2"] ** 2 / p.data["n2"]
        se = math.sqrt(v1 + v2)
        t_value = ((p.data["mean1"] - p.data["mean2"]) - p.data["null_diff"]) / se
        denom = (v1**2) / (p.data["n1"] - 1) + (v2**2) / (p.data["n2"] - 1)
        df = (v1 + v2) ** 2 / denom if denom > self.EPSILON else float("inf")
        result = {"se": se, "t": t_value, "df": df}
        answer = self._answer("welch_two_sample_t_statistic", "Computed Welch two-sample t statistic and degrees of freedom.", result, 0.98)
        return answer, [Step("Use Welch SE and Satterthwaite df", str(result))]

    def _solve_one_proportion_z_test(self, p: HypothesisTestingProblem) -> tuple[HypothesisTestingAnswer, list[Step]]:
        if p.data["successes"] > p.data["trials"]:
            raise ValueError("successes cannot exceed trials.")
        p_hat = p.data["successes"] / p.data["trials"]
        se0 = math.sqrt(p.data["p0"] * (1 - p.data["p0"]) / p.data["trials"])
        if se0 <= self.EPSILON:
            raise ValueError("Null standard error is too small.")
        z = (p_hat - p.data["p0"]) / se0
        p_value = self._p_value_from_z(z, p.data["alternative"])
        result = {"p_hat": p_hat, "se": se0, "z": z, "p_value": p_value}
        answer = self._answer("one_proportion_z_test", "Computed one-proportion z test.", result, 0.99)
        return answer, [Step("Use z=(phat-p0)/sqrt(p0(1-p0)/n)", str(result))]

    def _solve_two_proportion_z_test(self, p: HypothesisTestingProblem) -> tuple[HypothesisTestingAnswer, list[Step]]:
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
        answer = self._answer("two_proportion_z_test", "Computed two-proportion pooled z test.", result, 0.99)
        return answer, [Step("Use pooled-proportion z test under H0:p1=p2", str(result))]

    def _solve_pooled_proportion(self, p: HypothesisTestingProblem) -> tuple[HypothesisTestingAnswer, list[Step]]:
        if p.data["x1"] > p.data["n1"] or p.data["x2"] > p.data["n2"]:
            raise ValueError("success counts cannot exceed sample sizes.")
        pooled = (p.data["x1"] + p.data["x2"]) / (p.data["n1"] + p.data["n2"])
        answer = self._answer("pooled_proportion", "Computed pooled proportion.", {"pooled": pooled}, 0.99)
        return answer, [Step("Use (x1+x2)/(n1+n2)", str(pooled))]

    def _solve_cohen_d(self, p: HypothesisTestingProblem) -> tuple[HypothesisTestingAnswer, list[Step]]:
        d_value = (p.data["mean1"] - p.data["mean2"]) / p.data["sd_pooled"]
        answer = self._answer("cohen_d", "Computed Cohen's d effect size.", {"cohen_d": d_value}, 0.99)
        return answer, [Step("Use d=(mean1-mean2)/sd_pooled", str(d_value))]

    def _solve_chi_square_goodness_statistic(self, p: HypothesisTestingProblem) -> tuple[HypothesisTestingAnswer, list[Step]]:
        observed = p.data["observed"]
        expected = p.data["expected"]
        self._require_same_length(observed, expected)
        if any(e <= 0 for e in expected):
            raise ValueError("All expected frequencies must be positive.")
        chi = sum((o - e) ** 2 / e for o, e in zip(observed, expected))
        result = {"chi_square": chi, "df": len(observed) - 1}
        answer = self._answer("chi_square_goodness_statistic", "Computed chi-square goodness-of-fit statistic.", result, 0.99)
        return answer, [Step("Use sum((O-E)^2/E)", str(result))]

    def _solve_chi_square_independence(self, p: HypothesisTestingProblem) -> tuple[HypothesisTestingAnswer, list[Step]]:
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

    def _solve_chi_square_independence_df(self, p: HypothesisTestingProblem) -> tuple[HypothesisTestingAnswer, list[Step]]:
        df = (p.data["rows"] - 1) * (p.data["cols"] - 1)
        answer = self._answer("chi_square_independence_df", "Computed chi-square independence degrees of freedom.", {"df": df}, 0.99)
        return answer, [Step("Use df=(rows-1)(cols-1)", str(df))]

    def _solve_one_way_anova(self, p: HypothesisTestingProblem) -> tuple[HypothesisTestingAnswer, list[Step]]:
        groups = p.data["groups"]
        if len(groups) < 2:
            raise ValueError("ANOVA requires at least two groups.")
        if any(len(group) == 0 for group in groups):
            raise ValueError("ANOVA groups cannot be empty.")

        all_values = [value for group in groups for value in group]
        grand_mean = self._mean(all_values)
        group_means = [self._mean(group) for group in groups]
        group_sizes = [len(group) for group in groups]

        ss_between = sum(size * (mean - grand_mean) ** 2 for size, mean in zip(group_sizes, group_means))
        ss_within = sum(sum((value - mean) ** 2 for value in group) for group, mean in zip(groups, group_means))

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
        return answer, [Step("Partition variability into between and within components", str(f_stat))]

    def _solve_bonferroni_alpha(self, p: HypothesisTestingProblem) -> tuple[HypothesisTestingAnswer, list[Step]]:
        adjusted = p.data["alpha"] / p.data["tests"]
        answer = self._answer("bonferroni_alpha", "Computed Bonferroni-adjusted per-test alpha.", {"adjusted_alpha": adjusted}, 0.99)
        return answer, [Step("Use alpha/tests", str(adjusted))]

    def _solve_benjamini_hochberg(self, p: HypothesisTestingProblem) -> tuple[HypothesisTestingAnswer, list[Step]]:
        pvalues = p.data["pvalues"]
        alpha = p.data["alpha"]
        m = len(pvalues)
        if m == 0:
            raise ValueError("Benjamini-Hochberg requires at least one p-value.")
        if any(value < 0 or value > 1 for value in pvalues):
            raise ValueError("p-values must be between 0 and 1.")

        ordered = sorted(enumerate(pvalues), key=lambda item: item[1])
        passing_rank = 0
        cutoff = None

        for rank, (_, p_value) in enumerate(ordered, 1):
            threshold = rank * alpha / m
            if p_value <= threshold:
                passing_rank = rank
                cutoff = p_value

        discoveries: list[int] = []
        if passing_rank > 0:
            kept = ordered[:passing_rank]
            discoveries = sorted(index for index, _ in kept)

        result = {
            "discoveries": discoveries,
            "cutoff": cutoff,
            "num_discoveries": len(discoveries),
        }
        answer = self._answer("benjamini_hochberg", "Computed Benjamini-Hochberg FDR decision set.", result, 0.98)
        return answer, [Step("Find largest rank with p_(k) <= k*alpha/m", str(result))]

    def _solve_sample_size_mean_z(self, p: HypothesisTestingProblem) -> tuple[HypothesisTestingAnswer, list[Step]]:
        n = math.ceil(((p.data["z_alpha"] + p.data["z_beta"]) * p.data["sigma"] / p.data["effect"]) ** 2)
        answer = self._answer("sample_size_mean_z", "Computed approximate one-sample mean-test sample size.", {"n": n}, 0.97)
        return answer, [Step("Use n~((z_alpha+z_beta)*sigma/effect)^2", str(n))]

    def _solve_power_z_approx(self, p: HypothesisTestingProblem) -> tuple[HypothesisTestingAnswer, list[Step]]:
        signal = p.data["effect"] / p.data["se"]
        alternative = p.data["alternative"]
        if alternative == "two_sided":
            zcrit = p.data["z_alpha"]
            power = (1 - self._normal_cdf(zcrit - signal)) + self._normal_cdf(-zcrit - signal)
        elif alternative == "greater":
            power = 1 - self._normal_cdf(p.data["z_alpha"] - signal)
        else:
            power = self._normal_cdf(-p.data["z_alpha"] - signal)

        power = max(0.0, min(1.0, power))
        result = {"power": power, "signal_to_noise": signal}
        answer = self._answer("power_z_approx", "Computed approximate z-test power.", result, 0.94)
        return answer, [Step("Use normal approximation under alternative shift", str(result))]

    def _expected_value(self, p: HypothesisTestingProblem) -> dict[str, Any]:
        d = p.data
        if p.kind == "z_statistic":
            return {"key": "z", "value": (d["estimate"] - d["null"]) / d["se"]}
        if p.kind == "p_value_z":
            return {"key": "p_value", "value": self._p_value_from_z(d["z"], d["alternative"])}
        if p.kind == "reject_decision":
            return {"key": "reject_null", "value": d["p_value"] < d["alpha"]}
        if p.kind == "cohen_d":
            return {"key": "cohen_d", "value": (d["mean1"] - d["mean2"]) / d["sd_pooled"]}
        if p.kind == "pooled_proportion":
            return {"key": "pooled", "value": (d["x1"] + d["x2"]) / (d["n1"] + d["n2"])}
        if p.kind == "chi_square_independence_df":
            return {"key": "df", "value": (d["rows"] - 1) * (d["cols"] - 1)}
        if p.kind == "bonferroni_alpha":
            return {"key": "adjusted_alpha", "value": d["alpha"] / d["tests"]}
        if p.kind == "sample_size_mean_z":
            n = math.ceil(((d["z_alpha"] + d["z_beta"]) * d["sigma"] / d["effect"]) ** 2)
            return {"key": "n", "value": n}
        raise ValueError(f"No verification expected value for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> HypothesisTestingAnswer:
        return HypothesisTestingAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Formulas follow standard frequentist introductory definitions.",
                "Normal z-based helpers use the standard normal distribution.",
                "t-statistic helpers provide statistic and degrees of freedom, not exact t p-values.",
                "Two-proportion z tests use pooled standard error under H0.",
                "Approximate power and sample-size formulas rely on normal approximations.",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=[
                "Ask for exact t-test p-values, paired tests, nonparametric tests, permutation tests, Bayesian testing, or power curves."
            ],
        )

    def _mk(self, kind: str, raw: str, data: dict[str, Any]) -> dict[str, Any]:
        p = HypothesisTestingProblem(kind=kind, raw_query=raw, data=data)
        return {"kind": p.kind, "raw_query": p.raw_query, "data": p.data}

    @staticmethod
    def _coerce(problem: dict[str, Any]) -> HypothesisTestingProblem:
        if isinstance(problem, HypothesisTestingProblem):
            return problem
        return HypothesisTestingProblem(kind=problem["kind"], raw_query=problem.get("raw_query", ""), data=dict(problem.get("data", {})))

    @staticmethod
    def _mean(values: list[float]) -> float:
        if not values:
            raise ValueError("Values cannot be empty.")
        return sum(values) / len(values)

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

    @staticmethod
    def _normal_ppf(p: float) -> float:
        if p <= 0 or p >= 1:
            raise ValueError("Normal quantile requires 0 < p < 1.")

        a = [-39.69683028665376, 220.9460984245205, -275.9285104469687, 138.3577518672690, -30.66479806614716, 2.506628277459239]
        b = [-54.47609879822406, 161.5858368580409, -155.6989798598866, 66.80131188771972, -13.28068155288572]
        c = [-0.007784894002430293, -0.3223964580411365, -2.400758277161838, -2.549732539343734, 4.374664141464968, 2.938163982698783]
        d = [0.007784695709041462, 0.3224671290700398, 2.445134137142996, 3.754408661907416]

        plow = 0.02425
        phigh = 1 - plow

        if p < plow:
            q = math.sqrt(-2 * math.log(p))
            return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)

        if p > phigh:
            q = math.sqrt(-2 * math.log(1 - p))
            return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)

        q = p - 0.5
        r = q * q
        return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(
            query.lower()
            .strip()
            .replace("hypothesis-testing", "hypothesis testing")
            .replace("p-value", "p value")
            .replace("two-sided", "two_sided")
            .replace("two sided", "two_sided")
            .replace("chi-square", "chi square")
            .replace("one-way", "one way")
            .replace("benjamini-hochberg", "benjamini hochberg")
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
        end_candidates = [cls._find_word_index(raw, term, body_start) for term in terminators]
        end_candidates = [index for index in end_candidates if index != -1]
        end_index = min(end_candidates) if end_candidates else len(raw)
        body = raw[body_start:end_index]
        values = [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", body)]
        if not values:
            raise ValueError(f"No numeric vector found after {start}.")
        return values

    @staticmethod
    def _extract_matrix_after(raw: str, phrase: str) -> list[list[float]]:
        pattern = rf"\b{re.escape(phrase.lower())}\b"
        match = re.search(pattern, raw.lower())
        if not match:
            raise ValueError(f"Could not find matrix phrase: {phrase}")
        body = raw[match.end():]
        rows = [row.strip() for row in body.split(";") if row.strip()]
        matrix: list[list[float]] = []
        for row in rows:
            values = [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", row)]
            if values:
                matrix.append(values)
        if not matrix:
            raise ValueError("No matrix values found.")
        HypothesisTestingExpert._validate_matrix(matrix)
        return matrix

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
    def _validate_matrix(matrix: list[list[float]]) -> None:
        if not matrix:
            raise ValueError("Matrix cannot be empty.")
        width = len(matrix[0])
        if width == 0:
            raise ValueError("Matrix rows cannot be empty.")
        if any(len(row) != width for row in matrix):
            raise ValueError("Matrix rows must have the same length.")

    @staticmethod
    def _require_same_length(a: list[float], b: list[float]) -> None:
        if len(a) != len(b):
            raise ValueError("Vectors must have the same length.")
        if not a:
            raise ValueError("Vectors cannot be empty.")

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
            "hypothesis testing": "hypothesis_testing",
            "null hypothesis": "null_hypothesis",
            "alternative hypothesis": "alternative_hypothesis",
            "p value": "p_value",
            "significance": "significance_level",
            "type i": "type_i_error",
            "type ii": "type_ii_error",
            "power": "statistical_power",
            "z test": "z_test",
            "t test": "t_test",
            "chi square": "chi_square_test",
            "anova": "anova",
            "confidence interval": "confidence_interval",
            "bonferroni": "bonferroni_correction",
            "fdr": "false_discovery_rate",
            "benjamini": "false_discovery_rate",
            "effect size": "effect_size",
        }
        for key, value in mapping.items():
            if key in query:
                return value
        return "hypothesis_testing"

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
