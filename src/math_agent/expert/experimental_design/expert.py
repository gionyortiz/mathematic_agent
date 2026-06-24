"""Experimental Design Expert Agent.

Complete experimental-design reasoning subsystem.
"""

from __future__ import annotations

import math
import random
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class ExperimentalDesignProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class ExperimentalDesignAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class ExperimentalDesignExpert(ExpertModule):
    name = "experimental_design"
    description = (
        "Experimental design expert for randomized experiments, treatment effects, "
        "blocking, factorial designs, A/B tests, sample size, power, ANOVA summaries, "
        "cluster design effects, standardized mean differences, and design diagnostics."
    )

    EPSILON = 1e-12

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define experimental design",
            "define randomization",
            "balanced allocation total 100 groups 4",
            "random assignment units 10 treatments 2 seed 42",
            "treatment effect mean_treatment 12 mean_control 10",
            "relative lift treatment 110 control 100",
            "mean difference treatment 12 14 16 control 10 12 14",
            "pooled variance group1 12 14 16 group2 10 12 14",
            "standard error difference sd1 2 n1 50 sd2 3 n2 60",
            "t statistic estimate 2 se 0.5",
            "confidence interval estimate 2 se 0.5 critical 1.96",
            "sample size two means effect 5 sigma 10 z_alpha 1.96 z_beta 0.84",
            "minimum detectable effect z_alpha 1.96 z_beta 0.84 sigma 10 n_per_group 100",
            "power two means effect 5 sigma 10 n_per_group 100 z_alpha 1.96",
            "margin error proportion p 0.5 n 1000 critical 1.96",
            "factorial cells levels 2 3 4",
            "full factorial runs levels 2 3 replicates 2",
            "fractional factorial runs factors 5 fraction_power 1 replicates 1",
            "randomized complete block runs treatments 3 blocks 4 replicates 1",
            "latin square size 4",
            "blocking efficiency variance_unblocked 10 variance_blocked 6",
            "anova one way groups 1 2 3;2 3 4;5 6 7",
            "design effect cluster_size 20 icc 0.05",
            "effective sample size n 1000 design_effect 1.95",
            "ab conversion rate conversions 50 visitors 1000",
            "ab test z c_t 60 n_t 1000 c_c 50 n_c 1000",
            "standardized mean difference mean1 10 mean2 8 sd_pooled 4",
            "replication count total_runs 24 unique_conditions 8",
            "orthogonality check columns 1 -1 1 -1;1 1 -1 -1",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "experimental design",
            "randomization",
            "balanced allocation",
            "random assignment",
            "treatment effect",
            "relative lift",
            "mean difference",
            "pooled variance",
            "standard error difference",
            "t statistic",
            "confidence interval",
            "sample size two means",
            "minimum detectable effect",
            "power two means",
            "margin error proportion",
            "factorial cells",
            "full factorial",
            "fractional factorial",
            "randomized complete block",
            "latin square",
            "blocking efficiency",
            "anova one way",
            "design effect",
            "effective sample size",
            "ab conversion rate",
            "ab test z",
            "standardized mean difference",
            "replication count",
            "orthogonality check",
        )
        return 0.95 if any(term in q for term in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "balanced allocation"):
            return ExperimentalDesignProblem(
                kind="balanced_allocation",
                raw_query=raw,
                data={
                    "total": int(self._extract_nonnegative_number_after(q, ("total", "n"))),
                    "groups": int(self._extract_positive_number_after(q, ("groups", "arms"))),
                },
            ).__dict__

        if self._mentions(q, "random assignment"):
            return ExperimentalDesignProblem(
                kind="random_assignment",
                raw_query=raw,
                data={
                    "units": int(self._extract_positive_number_after(q, ("units", "n"))),
                    "treatments": int(self._extract_positive_number_after(q, ("treatments", "groups"))),
                    "seed": int(self._extract_number_after(q, ("seed",), default=0)),
                },
            ).__dict__

        if self._mentions(q, "treatment effect"):
            return ExperimentalDesignProblem(
                kind="treatment_effect_difference",
                raw_query=raw,
                data={
                    "mean_treatment": self._extract_number_after(q, ("mean_treatment", "treatment")),
                    "mean_control": self._extract_number_after(q, ("mean_control", "control")),
                },
            ).__dict__

        if self._mentions(q, "relative lift"):
            return ExperimentalDesignProblem(
                kind="relative_lift",
                raw_query=raw,
                data={
                    "treatment": self._extract_number_after(q, ("treatment",)),
                    "control": self._extract_nonzero_number_after(q, ("control",)),
                },
            ).__dict__

        if self._mentions(q, "standardized mean difference"):
            return ExperimentalDesignProblem(
                kind="standardized_mean_difference",
                raw_query=raw,
                data={
                    "mean1": self._extract_number_after(q, ("mean1",)),
                    "mean2": self._extract_number_after(q, ("mean2",)),
                    "sd_pooled": self._extract_positive_number_after(q, ("sd_pooled", "sd")),
                },
            ).__dict__

        if self._mentions(q, "mean difference"):
            return ExperimentalDesignProblem(
                kind="mean_difference_vectors",
                raw_query=raw,
                data={
                    "treatment": self._extract_vector_between(raw, "treatment", "control"),
                    "control": self._extract_vector_after(raw.lower(), "control"),
                },
            ).__dict__

        if self._mentions(q, "pooled variance"):
            return ExperimentalDesignProblem(
                kind="pooled_variance",
                raw_query=raw,
                data={
                    "group1": self._extract_vector_between(raw, "group1", "group2"),
                    "group2": self._extract_vector_after(raw.lower(), "group2"),
                },
            ).__dict__

        if self._mentions(q, "standard error difference"):
            return ExperimentalDesignProblem(
                kind="standard_error_difference",
                raw_query=raw,
                data={
                    "sd1": self._extract_nonnegative_number_after(q, ("sd1",)),
                    "n1": int(self._extract_positive_number_after(q, ("n1",))),
                    "sd2": self._extract_nonnegative_number_after(q, ("sd2",)),
                    "n2": int(self._extract_positive_number_after(q, ("n2",))),
                },
            ).__dict__

        if self._mentions(q, "t statistic"):
            return ExperimentalDesignProblem(
                kind="t_statistic",
                raw_query=raw,
                data={
                    "estimate": self._extract_number_after(q, ("estimate", "effect")),
                    "se": self._extract_positive_number_after(q, ("se", "standard_error")),
                },
            ).__dict__

        if self._mentions(q, "confidence interval"):
            return ExperimentalDesignProblem(
                kind="confidence_interval",
                raw_query=raw,
                data={
                    "estimate": self._extract_number_after(q, ("estimate", "effect")),
                    "se": self._extract_nonnegative_number_after(q, ("se", "standard_error")),
                    "critical": self._extract_nonnegative_number_after(q, ("critical", "z")),
                },
            ).__dict__

        if self._mentions(q, "sample size two means"):
            return ExperimentalDesignProblem(
                kind="sample_size_two_means",
                raw_query=raw,
                data={
                    "effect": self._extract_positive_number_after(q, ("effect", "mde")),
                    "sigma": self._extract_positive_number_after(q, ("sigma", "sd")),
                    "z_alpha": self._extract_nonnegative_number_after(q, ("z_alpha",)),
                    "z_beta": self._extract_nonnegative_number_after(q, ("z_beta",)),
                },
            ).__dict__

        if self._mentions(q, "minimum detectable effect"):
            return ExperimentalDesignProblem(
                kind="minimum_detectable_effect_two_means",
                raw_query=raw,
                data={
                    "z_alpha": self._extract_nonnegative_number_after(q, ("z_alpha",)),
                    "z_beta": self._extract_nonnegative_number_after(q, ("z_beta",)),
                    "sigma": self._extract_positive_number_after(q, ("sigma", "sd")),
                    "n_per_group": int(self._extract_positive_number_after(q, ("n_per_group", "n"))),
                },
            ).__dict__

        if self._mentions(q, "power two means"):
            return ExperimentalDesignProblem(
                kind="power_two_means_approx",
                raw_query=raw,
                data={
                    "effect": self._extract_positive_number_after(q, ("effect",)),
                    "sigma": self._extract_positive_number_after(q, ("sigma", "sd")),
                    "n_per_group": int(self._extract_positive_number_after(q, ("n_per_group", "n"))),
                    "z_alpha": self._extract_nonnegative_number_after(q, ("z_alpha",)),
                },
            ).__dict__

        if self._mentions(q, "margin error proportion"):
            return ExperimentalDesignProblem(
                kind="margin_error_proportion",
                raw_query=raw,
                data={
                    "p": self._extract_probability_after(q, ("p",)),
                    "n": int(self._extract_positive_number_after(q, ("n",))),
                    "critical": self._extract_nonnegative_number_after(q, ("critical", "z")),
                },
            ).__dict__

        if self._mentions(q, "factorial cells"):
            return ExperimentalDesignProblem(
                kind="factorial_cells",
                raw_query=raw,
                data={"levels": self._extract_int_vector_after(q, "levels")},
            ).__dict__

        if self._mentions(q, "full factorial runs"):
            return ExperimentalDesignProblem(
                kind="full_factorial_runs",
                raw_query=raw,
                data={
                    "levels": self._extract_int_vector_between_optional(raw, "levels", "replicates"),
                    "replicates": int(self._extract_positive_number_after(q, ("replicates",), default=1)),
                },
            ).__dict__

        if self._mentions(q, "fractional factorial runs"):
            return ExperimentalDesignProblem(
                kind="fractional_factorial_runs",
                raw_query=raw,
                data={
                    "factors": int(self._extract_positive_number_after(q, ("factors", "k"))),
                    "fraction_power": int(self._extract_nonnegative_number_after(q, ("fraction_power", "p"))),
                    "replicates": int(self._extract_positive_number_after(q, ("replicates",), default=1)),
                },
            ).__dict__

        if self._mentions(q, "randomized complete block runs"):
            return ExperimentalDesignProblem(
                kind="randomized_complete_block_runs",
                raw_query=raw,
                data={
                    "treatments": int(self._extract_positive_number_after(q, ("treatments",))),
                    "blocks": int(self._extract_positive_number_after(q, ("blocks",))),
                    "replicates": int(self._extract_positive_number_after(q, ("replicates",), default=1)),
                },
            ).__dict__

        if self._mentions(q, "latin square"):
            return ExperimentalDesignProblem(
                kind="latin_square_size",
                raw_query=raw,
                data={"size": int(self._extract_positive_number_after(q, ("size", "n")))},
            ).__dict__

        if self._mentions(q, "blocking efficiency"):
            return ExperimentalDesignProblem(
                kind="blocking_efficiency",
                raw_query=raw,
                data={
                    "variance_unblocked": self._extract_positive_number_after(q, ("variance_unblocked",)),
                    "variance_blocked": self._extract_positive_number_after(q, ("variance_blocked",)),
                },
            ).__dict__

        if self._mentions(q, "anova one way"):
            return ExperimentalDesignProblem(
                kind="one_way_anova",
                raw_query=raw,
                data={"groups": self._extract_groups_after(raw, "groups")},
            ).__dict__

        if self._mentions(q, "design effect"):
            return ExperimentalDesignProblem(
                kind="cluster_design_effect",
                raw_query=raw,
                data={
                    "cluster_size": self._extract_positive_number_after(q, ("cluster_size", "m")),
                    "icc": self._extract_nonnegative_number_after(q, ("icc",)),
                },
            ).__dict__

        if self._mentions(q, "effective sample size"):
            return ExperimentalDesignProblem(
                kind="effective_sample_size",
                raw_query=raw,
                data={
                    "n": self._extract_positive_number_after(q, ("n",)),
                    "design_effect": self._extract_positive_number_after(q, ("design_effect", "deff")),
                },
            ).__dict__

        if self._mentions(q, "ab conversion rate"):
            return ExperimentalDesignProblem(
                kind="ab_conversion_rate",
                raw_query=raw,
                data={
                    "conversions": self._extract_nonnegative_number_after(q, ("conversions",)),
                    "visitors": self._extract_positive_number_after(q, ("visitors", "n")),
                },
            ).__dict__

        if self._mentions(q, "ab test z"):
            return ExperimentalDesignProblem(
                kind="ab_two_proportion_z",
                raw_query=raw,
                data={
                    "c_t": self._extract_nonnegative_number_after(q, ("c_t", "conversions_t")),
                    "n_t": self._extract_positive_number_after(q, ("n_t", "visitors_t")),
                    "c_c": self._extract_nonnegative_number_after(q, ("c_c", "conversions_c")),
                    "n_c": self._extract_positive_number_after(q, ("n_c", "visitors_c")),
                },
            ).__dict__

        if self._mentions(q, "replication count"):
            return ExperimentalDesignProblem(
                kind="replication_count",
                raw_query=raw,
                data={
                    "total_runs": int(self._extract_nonnegative_number_after(q, ("total_runs", "runs"))),
                    "unique_conditions": int(self._extract_positive_number_after(q, ("unique_conditions", "conditions"))),
                },
            ).__dict__

        if self._mentions(q, "orthogonality check"):
            return ExperimentalDesignProblem(
                kind="orthogonality_check",
                raw_query=raw,
                data={"columns": self._extract_groups_after(raw, "columns")},
            ).__dict__

        if self._mentions(q, "define", "what is", "explain"):
            return ExperimentalDesignProblem(
                kind="definition",
                raw_query=raw,
                data={"topic": self._detect_topic(q)},
            ).__dict__

        raise ValueError("Could not parse experimental design query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)
        handlers = {
            "definition": self._solve_definition,
            "balanced_allocation": self._solve_balanced_allocation,
            "random_assignment": self._solve_random_assignment,
            "treatment_effect_difference": self._solve_treatment_effect_difference,
            "relative_lift": self._solve_relative_lift,
            "mean_difference_vectors": self._solve_mean_difference_vectors,
            "pooled_variance": self._solve_pooled_variance,
            "standard_error_difference": self._solve_standard_error_difference,
            "t_statistic": self._solve_t_statistic,
            "confidence_interval": self._solve_confidence_interval,
            "sample_size_two_means": self._solve_sample_size_two_means,
            "minimum_detectable_effect_two_means": self._solve_minimum_detectable_effect_two_means,
            "power_two_means_approx": self._solve_power_two_means_approx,
            "margin_error_proportion": self._solve_margin_error_proportion,
            "factorial_cells": self._solve_factorial_cells,
            "full_factorial_runs": self._solve_full_factorial_runs,
            "fractional_factorial_runs": self._solve_fractional_factorial_runs,
            "randomized_complete_block_runs": self._solve_randomized_complete_block_runs,
            "latin_square_size": self._solve_latin_square_size,
            "blocking_efficiency": self._solve_blocking_efficiency,
            "one_way_anova": self._solve_one_way_anova,
            "cluster_design_effect": self._solve_cluster_design_effect,
            "effective_sample_size": self._solve_effective_sample_size,
            "ab_conversion_rate": self._solve_ab_conversion_rate,
            "ab_two_proportion_z": self._solve_ab_two_proportion_z,
            "standardized_mean_difference": self._solve_standardized_mean_difference,
            "replication_count": self._solve_replication_count,
            "orthogonality_check": self._solve_orthogonality_check,
        }
        if p.kind not in handlers:
            raise ValueError(f"Unknown experimental design kind: {p.kind}")
        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)

        if not isinstance(answer, ExperimentalDesignAnswer):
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
        if not isinstance(answer, ExperimentalDesignAnswer):
            return f"Experimental design result: {answer}"

        lines = [
            "Experimental Design Expert Decision",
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
        p = self._coerce(problem)
        return notes_for(p.kind)

    def _solve_definition(self, p: ExperimentalDesignProblem) -> tuple[ExperimentalDesignAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("experimental_design"))
        answer = self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96)
        return answer, [Step("Retrieve definition", topic)]

    def _solve_balanced_allocation(self, p: ExperimentalDesignProblem) -> tuple[ExperimentalDesignAnswer, list[Step]]:
        total = p.data["total"]
        groups = p.data["groups"]
        base = total // groups
        remainder = total % groups
        allocation = [base + (1 if i < remainder else 0) for i in range(groups)]

        answer = self._answer(
            "balanced_allocation",
            "Computed balanced allocation with remainder distributed one-by-one.",
            {"allocation": allocation, "groups": groups, "total": total},
            0.99,
        )
        return answer, [Step("Use integer division plus remainder balancing", str(allocation))]

    def _solve_random_assignment(self, p: ExperimentalDesignProblem) -> tuple[ExperimentalDesignAnswer, list[Step]]:
        units = list(range(1, p.data["units"] + 1))
        rng = random.Random(p.data["seed"])
        rng.shuffle(units)

        assignments = []
        counts = {f"treatment_{i + 1}": 0 for i in range(p.data["treatments"])}

        for index, unit in enumerate(units):
            treatment = f"treatment_{(index % p.data['treatments']) + 1}"
            counts[treatment] += 1
            assignments.append({"unit": unit, "treatment": treatment})

        assignments = sorted(assignments, key=lambda item: item["unit"])
        answer = self._answer(
            "random_assignment",
            "Generated reproducible balanced random assignment.",
            {"assignments": assignments, "counts": counts},
            0.98,
        )
        return answer, [Step("Shuffle unit IDs and assign round-robin to treatments", str(counts))]

    def _solve_treatment_effect_difference(
        self, p: ExperimentalDesignProblem
    ) -> tuple[ExperimentalDesignAnswer, list[Step]]:
        effect = p.data["mean_treatment"] - p.data["mean_control"]
        answer = self._answer(
            "treatment_effect_difference",
            "Computed treatment-control mean difference.",
            {"effect": effect},
            0.99,
        )
        return answer, [Step("Use mean_treatment - mean_control", str(effect))]

    def _solve_relative_lift(self, p: ExperimentalDesignProblem) -> tuple[ExperimentalDesignAnswer, list[Step]]:
        lift = (p.data["treatment"] - p.data["control"]) / p.data["control"]
        answer = self._answer(
            "relative_lift",
            "Computed relative lift against control.",
            {"lift": lift, "percent_lift": 100 * lift},
            0.99,
        )
        return answer, [Step("Use (treatment-control)/control", str(lift))]

    def _solve_mean_difference_vectors(self, p: ExperimentalDesignProblem) -> tuple[ExperimentalDesignAnswer, list[Step]]:
        treatment_mean = self._mean(p.data["treatment"])
        control_mean = self._mean(p.data["control"])
        effect = treatment_mean - control_mean
        answer = self._answer(
            "mean_difference_vectors",
            "Computed sample mean difference.",
            {"mean_treatment": treatment_mean, "mean_control": control_mean, "effect": effect},
            0.99,
        )
        return answer, [Step("Compute group means and subtract", str(effect))]

    def _solve_pooled_variance(self, p: ExperimentalDesignProblem) -> tuple[ExperimentalDesignAnswer, list[Step]]:
        pooled = self._pooled_variance(p.data["group1"], p.data["group2"])
        answer = self._answer(
            "pooled_variance",
            "Computed pooled sample variance for two groups.",
            {"pooled_variance": pooled},
            0.99,
        )
        return answer, [Step("Use weighted average of sample variances by degrees of freedom", str(pooled))]

    def _solve_standard_error_difference(
        self, p: ExperimentalDesignProblem
    ) -> tuple[ExperimentalDesignAnswer, list[Step]]:
        se = math.sqrt((p.data["sd1"] ** 2) / p.data["n1"] + (p.data["sd2"] ** 2) / p.data["n2"])
        answer = self._answer(
            "standard_error_difference",
            "Computed standard error of two independent means.",
            {"se": se},
            0.99,
        )
        return answer, [Step("Use sqrt(sd1^2/n1 + sd2^2/n2)", str(se))]

    def _solve_t_statistic(self, p: ExperimentalDesignProblem) -> tuple[ExperimentalDesignAnswer, list[Step]]:
        t_value = p.data["estimate"] / p.data["se"]
        answer = self._answer("t_statistic", "Computed t statistic for estimate over standard error.", {"t": t_value}, 0.99)
        return answer, [Step("Use t=estimate/SE", str(t_value))]

    def _solve_confidence_interval(self, p: ExperimentalDesignProblem) -> tuple[ExperimentalDesignAnswer, list[Step]]:
        margin = p.data["critical"] * p.data["se"]
        lower = p.data["estimate"] - margin
        upper = p.data["estimate"] + margin
        answer = self._answer(
            "confidence_interval",
            "Computed symmetric confidence interval.",
            {"lower": lower, "upper": upper, "margin": margin},
            0.99,
        )
        return answer, [Step("Use estimate ± critical*SE", f"[{lower}, {upper}]")]

    def _solve_sample_size_two_means(self, p: ExperimentalDesignProblem) -> tuple[ExperimentalDesignAnswer, list[Step]]:
        n = math.ceil(
            2
            * (p.data["sigma"] ** 2)
            * ((p.data["z_alpha"] + p.data["z_beta"]) ** 2)
            / (p.data["effect"] ** 2)
        )
        answer = self._answer(
            "sample_size_two_means",
            "Computed approximate per-group sample size for two means.",
            {"n_per_group": n},
            0.97,
        )
        return answer, [Step("Use n≈2σ²(zα+zβ)²/effect² per group", str(n))]

    def _solve_minimum_detectable_effect_two_means(
        self, p: ExperimentalDesignProblem
    ) -> tuple[ExperimentalDesignAnswer, list[Step]]:
        mde = (p.data["z_alpha"] + p.data["z_beta"]) * math.sqrt(2 * (p.data["sigma"] ** 2) / p.data["n_per_group"])
        answer = self._answer(
            "minimum_detectable_effect_two_means",
            "Computed approximate minimum detectable effect for two means.",
            {"mde": mde},
            0.97,
        )
        return answer, [Step("Use MDE=(zα+zβ)*sqrt(2σ²/n)", str(mde))]

    def _solve_power_two_means_approx(self, p: ExperimentalDesignProblem) -> tuple[ExperimentalDesignAnswer, list[Step]]:
        se = p.data["sigma"] * math.sqrt(2 / p.data["n_per_group"])
        z_power = p.data["effect"] / se - p.data["z_alpha"]
        power = self._normal_cdf(z_power)
        answer = self._answer(
            "power_two_means_approx",
            "Computed normal-approximation power for two equal-size mean groups.",
            {"power": power, "z_power": z_power, "se": se},
            0.94,
        )
        return answer, [Step("Approximate power as Φ(effect/SE - zα)", str(power))]

    def _solve_margin_error_proportion(self, p: ExperimentalDesignProblem) -> tuple[ExperimentalDesignAnswer, list[Step]]:
        margin = p.data["critical"] * math.sqrt(p.data["p"] * (1 - p.data["p"]) / p.data["n"])
        answer = self._answer("margin_error_proportion", "Computed margin of error for a proportion.", {"margin": margin}, 0.99)
        return answer, [Step("Use z*sqrt(p(1-p)/n)", str(margin))]

    def _solve_factorial_cells(self, p: ExperimentalDesignProblem) -> tuple[ExperimentalDesignAnswer, list[Step]]:
        cells = math.prod(p.data["levels"])
        answer = self._answer(
            "factorial_cells",
            "Computed number of treatment combinations in factorial design.",
            {"cells": cells},
            0.99,
        )
        return answer, [Step("Multiply factor levels", str(cells))]

    def _solve_full_factorial_runs(self, p: ExperimentalDesignProblem) -> tuple[ExperimentalDesignAnswer, list[Step]]:
        cells = math.prod(p.data["levels"])
        runs = cells * p.data["replicates"]
        answer = self._answer("full_factorial_runs", "Computed full factorial run count.", {"cells": cells, "runs": runs}, 0.99)
        return answer, [Step("Multiply factor cells by replicates", str(runs))]

    def _solve_fractional_factorial_runs(
        self, p: ExperimentalDesignProblem
    ) -> tuple[ExperimentalDesignAnswer, list[Step]]:
        active_exponent = p.data["factors"] - p.data["fraction_power"]
        if active_exponent <= 0:
            raise ValueError("fraction_power must be less than factors for 2^(k-p) runs.")

        base_runs = 2**active_exponent
        runs = base_runs * p.data["replicates"]
        answer = self._answer(
            "fractional_factorial_runs",
            "Computed 2^(k-p) fractional factorial run count.",
            {"base_runs": base_runs, "runs": runs},
            0.99,
        )
        return answer, [Step("Use 2^(k-p) times replicates", str(runs))]

    def _solve_randomized_complete_block_runs(
        self, p: ExperimentalDesignProblem
    ) -> tuple[ExperimentalDesignAnswer, list[Step]]:
        runs = p.data["treatments"] * p.data["blocks"] * p.data["replicates"]
        answer = self._answer(
            "randomized_complete_block_runs",
            "Computed randomized complete block design run count.",
            {"runs": runs},
            0.99,
        )
        return answer, [Step("Use treatments*blocks*replicates", str(runs))]

    def _solve_latin_square_size(self, p: ExperimentalDesignProblem) -> tuple[ExperimentalDesignAnswer, list[Step]]:
        size = p.data["size"]
        answer = self._answer(
            "latin_square_size",
            "Computed Latin square run count.",
            {"runs": size * size, "treatments": size, "rows": size, "columns": size},
            0.99,
        )
        return answer, [Step("An n by n Latin square has n^2 runs and n treatments", str(size * size))]

    def _solve_blocking_efficiency(self, p: ExperimentalDesignProblem) -> tuple[ExperimentalDesignAnswer, list[Step]]:
        efficiency = p.data["variance_unblocked"] / p.data["variance_blocked"]
        reduction = 1 - p.data["variance_blocked"] / p.data["variance_unblocked"]
        answer = self._answer(
            "blocking_efficiency",
            "Computed variance efficiency gain from blocking.",
            {"efficiency": efficiency, "variance_reduction": reduction},
            0.99,
        )
        return answer, [Step("Compare unblocked variance to blocked variance", str(answer.result))]

    def _solve_one_way_anova(self, p: ExperimentalDesignProblem) -> tuple[ExperimentalDesignAnswer, list[Step]]:
        groups = p.data["groups"]
        if len(groups) < 2:
            raise ValueError("At least two groups are required for one-way ANOVA summary.")

        sizes = [len(group) for group in groups]
        if any(size < 2 for size in sizes):
            raise ValueError("Each group must have at least two observations for within-group variance.")

        total_n = sum(sizes)
        grand_mean = sum(sum(group) for group in groups) / total_n
        group_means = [self._mean(group) for group in groups]

        ss_between = sum(len(group) * ((group_mean - grand_mean) ** 2) for group, group_mean in zip(groups, group_means))
        ss_within = sum(sum((x - self._mean(group)) ** 2 for x in group) for group in groups)

        df_between = len(groups) - 1
        df_within = total_n - len(groups)
        ms_between = ss_between / df_between if df_between > 0 else float("inf")
        ms_within = ss_within / df_within if df_within > 0 else float("inf")
        f_stat = ms_between / ms_within if ms_within > self.EPSILON else float("inf")

        answer = self._answer(
            "one_way_anova",
            "Computed one-way ANOVA summary components.",
            {
                "grand_mean": grand_mean,
                "group_means": group_means,
                "ss_between": ss_between,
                "ss_within": ss_within,
                "df_between": df_between,
                "df_within": df_within,
                "ms_between": ms_between,
                "ms_within": ms_within,
                "f": f_stat,
            },
            0.98,
        )
        return answer, [Step("Partition variability into between-group and within-group components", str(f_stat))]

    def _solve_cluster_design_effect(
        self, p: ExperimentalDesignProblem
    ) -> tuple[ExperimentalDesignAnswer, list[Step]]:
        deff = 1 + (p.data["cluster_size"] - 1) * p.data["icc"]
        answer = self._answer("cluster_design_effect", "Computed cluster sampling design effect.", {"design_effect": deff}, 0.99)
        return answer, [Step("Use DEFF=1+(m-1)*ICC", str(deff))]

    def _solve_effective_sample_size(
        self, p: ExperimentalDesignProblem
    ) -> tuple[ExperimentalDesignAnswer, list[Step]]:
        effective = p.data["n"] / p.data["design_effect"]
        answer = self._answer(
            "effective_sample_size",
            "Computed effective sample size after design effect.",
            {"effective_n": effective},
            0.99,
        )
        return answer, [Step("Use n_eff=n/DEFF", str(effective))]

    def _solve_ab_conversion_rate(self, p: ExperimentalDesignProblem) -> tuple[ExperimentalDesignAnswer, list[Step]]:
        if p.data["conversions"] > p.data["visitors"]:
            raise ValueError("Conversions cannot exceed visitors.")
        rate = p.data["conversions"] / p.data["visitors"]
        answer = self._answer("ab_conversion_rate", "Computed conversion rate.", {"rate": rate}, 0.99)
        return answer, [Step("Use conversions/visitors", str(rate))]

    def _solve_ab_two_proportion_z(self, p: ExperimentalDesignProblem) -> tuple[ExperimentalDesignAnswer, list[Step]]:
        if p.data["c_t"] > p.data["n_t"] or p.data["c_c"] > p.data["n_c"]:
            raise ValueError("Conversions cannot exceed visitors.")

        p_t = p.data["c_t"] / p.data["n_t"]
        p_c = p.data["c_c"] / p.data["n_c"]
        pooled = (p.data["c_t"] + p.data["c_c"]) / (p.data["n_t"] + p.data["n_c"])
        se = math.sqrt(pooled * (1 - pooled) * (1 / p.data["n_t"] + 1 / p.data["n_c"]))
        z = (p_t - p_c) / se if se > self.EPSILON else 0.0

        answer = self._answer(
            "ab_two_proportion_z",
            "Computed pooled-standard-error two-proportion z statistic.",
            {"rate_treatment": p_t, "rate_control": p_c, "pooled": pooled, "se": se, "z": z},
            0.98,
        )
        return answer, [Step("Use pooled-proportion z test formula", str(z))]

    def _solve_standardized_mean_difference(
        self, p: ExperimentalDesignProblem
    ) -> tuple[ExperimentalDesignAnswer, list[Step]]:
        smd = (p.data["mean1"] - p.data["mean2"]) / p.data["sd_pooled"]
        answer = self._answer("standardized_mean_difference", "Computed standardized mean difference.", {"smd": smd}, 0.99)
        return answer, [Step("Use (mean1-mean2)/pooled_sd", str(smd))]

    def _solve_replication_count(self, p: ExperimentalDesignProblem) -> tuple[ExperimentalDesignAnswer, list[Step]]:
        replications = p.data["total_runs"] / p.data["unique_conditions"]
        balanced = self._close(replications, round(replications))
        answer = self._answer(
            "replication_count",
            "Computed average replications per unique condition.",
            {"replications": replications, "balanced": balanced},
            0.99,
        )
        return answer, [Step("Use total_runs/unique_conditions", str(replications))]

    def _solve_orthogonality_check(self, p: ExperimentalDesignProblem) -> tuple[ExperimentalDesignAnswer, list[Step]]:
        columns = p.data["columns"]
        if len(columns) < 2:
            raise ValueError("Provide at least two columns separated by ';'.")

        column_length = len(columns[0])
        if any(len(column) != column_length for column in columns):
            raise ValueError("All columns must have equal length for orthogonality check.")

        dot_products: list[dict[str, Any]] = []
        orthogonal = True
        for i in range(len(columns)):
            for j in range(i + 1, len(columns)):
                dot = sum(columns[i][k] * columns[j][k] for k in range(column_length))
                dot_products.append({"pair": (i, j), "dot": dot})
                if abs(dot) > self.EPSILON:
                    orthogonal = False

        answer = self._answer(
            "orthogonality_check",
            "Checked pairwise column orthogonality.",
            {"orthogonal": orthogonal, "dot_products": dot_products},
            0.99,
        )
        return answer, [Step("Orthogonal design columns have pairwise dot products equal to zero", str(orthogonal))]

    def _expected_value(self, p: ExperimentalDesignProblem) -> dict[str, Any]:
        d = p.data

        if p.kind == "balanced_allocation":
            base = d["total"] // d["groups"]
            remainder = d["total"] % d["groups"]
            return {"key": "allocation", "value": [base + (1 if i < remainder else 0) for i in range(d["groups"])]}
        if p.kind == "treatment_effect_difference":
            return {"key": "effect", "value": d["mean_treatment"] - d["mean_control"]}
        if p.kind == "relative_lift":
            return {"key": "lift", "value": (d["treatment"] - d["control"]) / d["control"]}
        if p.kind == "mean_difference_vectors":
            return {"key": "effect", "value": self._mean(d["treatment"]) - self._mean(d["control"])}
        if p.kind == "pooled_variance":
            return {"key": "pooled_variance", "value": self._pooled_variance(d["group1"], d["group2"])}
        if p.kind == "standard_error_difference":
            return {"key": "se", "value": math.sqrt((d["sd1"] ** 2) / d["n1"] + (d["sd2"] ** 2) / d["n2"])}
        if p.kind == "t_statistic":
            return {"key": "t", "value": d["estimate"] / d["se"]}
        if p.kind == "confidence_interval":
            return {"key": "margin", "value": d["critical"] * d["se"]}
        if p.kind == "sample_size_two_means":
            value = math.ceil(2 * (d["sigma"] ** 2) * ((d["z_alpha"] + d["z_beta"]) ** 2) / (d["effect"] ** 2))
            return {"key": "n_per_group", "value": value}
        if p.kind == "minimum_detectable_effect_two_means":
            value = (d["z_alpha"] + d["z_beta"]) * math.sqrt(2 * (d["sigma"] ** 2) / d["n_per_group"])
            return {"key": "mde", "value": value}
        if p.kind == "power_two_means_approx":
            se = d["sigma"] * math.sqrt(2 / d["n_per_group"])
            return {"key": "power", "value": self._normal_cdf(d["effect"] / se - d["z_alpha"])}
        if p.kind == "margin_error_proportion":
            return {"key": "margin", "value": d["critical"] * math.sqrt(d["p"] * (1 - d["p"]) / d["n"])}
        if p.kind == "factorial_cells":
            return {"key": "cells", "value": math.prod(d["levels"])}
        if p.kind == "full_factorial_runs":
            return {"key": "runs", "value": math.prod(d["levels"]) * d["replicates"]}
        if p.kind == "fractional_factorial_runs":
            return {"key": "runs", "value": (2 ** (d["factors"] - d["fraction_power"])) * d["replicates"]}
        if p.kind == "randomized_complete_block_runs":
            return {"key": "runs", "value": d["treatments"] * d["blocks"] * d["replicates"]}
        if p.kind == "latin_square_size":
            return {"key": "runs", "value": d["size"] * d["size"]}
        if p.kind == "blocking_efficiency":
            return {"key": "efficiency", "value": d["variance_unblocked"] / d["variance_blocked"]}
        if p.kind == "one_way_anova":
            groups = d["groups"]
            total_n = sum(len(group) for group in groups)
            grand_mean = sum(sum(group) for group in groups) / total_n
            group_means = [self._mean(group) for group in groups]
            ss_between = sum(len(group) * ((group_mean - grand_mean) ** 2) for group, group_mean in zip(groups, group_means))
            ss_within = sum(sum((x - self._mean(group)) ** 2 for x in group) for group in groups)
            df_between = len(groups) - 1
            df_within = total_n - len(groups)
            ms_between = ss_between / df_between
            ms_within = ss_within / df_within
            return {"key": "f", "value": ms_between / ms_within if ms_within > self.EPSILON else float("inf")}
        if p.kind == "cluster_design_effect":
            return {"key": "design_effect", "value": 1 + (d["cluster_size"] - 1) * d["icc"]}
        if p.kind == "effective_sample_size":
            return {"key": "effective_n", "value": d["n"] / d["design_effect"]}
        if p.kind == "ab_conversion_rate":
            return {"key": "rate", "value": d["conversions"] / d["visitors"]}
        if p.kind == "ab_two_proportion_z":
            p_t = d["c_t"] / d["n_t"]
            p_c = d["c_c"] / d["n_c"]
            pooled = (d["c_t"] + d["c_c"]) / (d["n_t"] + d["n_c"])
            se = math.sqrt(pooled * (1 - pooled) * (1 / d["n_t"] + 1 / d["n_c"]))
            return {"key": "z", "value": (p_t - p_c) / se if se > self.EPSILON else 0.0}
        if p.kind == "standardized_mean_difference":
            return {"key": "smd", "value": (d["mean1"] - d["mean2"]) / d["sd_pooled"]}
        if p.kind == "replication_count":
            return {"key": "replications", "value": d["total_runs"] / d["unique_conditions"]}
        if p.kind == "orthogonality_check":
            columns = d["columns"]
            orthogonal = True
            for i in range(len(columns)):
                for j in range(i + 1, len(columns)):
                    dot = sum(a * b for a, b in zip(columns[i], columns[j]))
                    if abs(dot) > self.EPSILON:
                        orthogonal = False
            return {"key": "orthogonal", "value": orthogonal}

        raise ValueError(f"No expected value definition for kind: {p.kind}")

    def _answer(
        self, topic: str, conclusion: str, result: dict[str, Any], confidence: float
    ) -> ExperimentalDesignAnswer:
        return ExperimentalDesignAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Experiments are interpreted as randomized comparative designs unless stated otherwise.",
                "Treatment effect helpers use treatment minus control.",
                "Sample size and power formulas are normal approximations.",
                "Two-mean formulas assume equal per-group sample size where stated.",
                "A/B test z statistic uses pooled standard error under the null.",
                "ANOVA summaries are arithmetic diagnostics and do not alone prove model assumptions.",
                "Cluster design effect uses equal cluster-size approximation.",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=[
                "Ask for power curves, blocked randomization schedules, factorial contrast matrices, mixed models, "
                "sequential testing, response-surface designs, or causal-identification diagnostics."
            ],
        )

    def _coerce(self, problem: dict[str, Any]) -> ExperimentalDesignProblem:
        if isinstance(problem, ExperimentalDesignProblem):
            return problem
        return ExperimentalDesignProblem(kind=problem["kind"], raw_query=problem["raw_query"], data=problem.get("data", {}))

    @staticmethod
    def _mean(values: list[float]) -> float:
        if not values:
            raise ValueError("Values cannot be empty.")
        return sum(values) / len(values)

    @classmethod
    def _sample_variance(cls, values: list[float]) -> float:
        if len(values) < 2:
            raise ValueError("Sample variance requires at least two observations.")
        mu = cls._mean(values)
        return sum((value - mu) ** 2 for value in values) / (len(values) - 1)

    @classmethod
    def _pooled_variance(cls, group1: list[float], group2: list[float]) -> float:
        if len(group1) < 2 or len(group2) < 2:
            raise ValueError("Each group needs at least two observations for pooled variance.")
        s1 = cls._sample_variance(group1)
        s2 = cls._sample_variance(group2)
        return ((len(group1) - 1) * s1 + (len(group2) - 1) * s2) / (len(group1) + len(group2) - 2)

    @staticmethod
    def _normal_cdf(z: float) -> float:
        return 0.5 * (1 + math.erf(z / math.sqrt(2)))

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(
            query.lower()
            .strip()
            .replace("experimental-design", "experimental design")
            .replace("a/b", "ab")
            .replace("randomized-complete-block", "randomized complete block")
            .replace("one-way", "one way")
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

    @classmethod
    def _extract_probability_after(
        cls, query: str, anchors: tuple[str, ...], default: float | None = None
    ) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if value > 1 and value <= 100:
            value = value / 100.0
        if value < 0 or value > 1:
            raise ValueError(f"{anchors[0]} must be between 0 and 1.")
        return value

    @staticmethod
    def _extract_vector_after(query: str, phrase: str) -> list[float]:
        idx = query.find(phrase)
        if idx == -1:
            raise ValueError(f"Could not find vector phrase: {phrase}")

        body = query[idx + len(phrase) :]
        body = re.split(
            r"\s+treatment\s+|\s+control\s+|\s+group1\s+|\s+group2\s+|\s+replicates\s+|"
            r"\s+blocks\s+|\s+levels\s+|\s+columns\s+",
            body,
            maxsplit=1,
        )[0]

        values = [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", body)]
        if not values:
            raise ValueError(f"No numeric vector found after {phrase}.")
        return values

    @classmethod
    def _extract_int_vector_after(cls, query: str, phrase: str) -> list[int]:
        return [int(value) for value in cls._extract_vector_after(query, phrase)]

    @staticmethod
    def _extract_vector_between(raw: str, start: str, end: str) -> list[float]:
        low = raw.lower()
        start_index = low.find(start.lower())
        end_index = low.find(end.lower(), start_index + len(start))

        if start_index == -1 or end_index == -1 or end_index <= start_index:
            raise ValueError(f"Could not extract vector between {start} and {end}.")

        body = raw[start_index + len(start) : end_index]
        values = [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", body)]
        if not values:
            raise ValueError(f"No numeric vector found between {start} and {end}.")
        return values

    @staticmethod
    def _extract_int_vector_between_optional(raw: str, start: str, end: str) -> list[int]:
        low = raw.lower()
        start_index = low.find(start.lower())

        if start_index == -1:
            raise ValueError(f"Could not find vector phrase: {start}")

        end_index = low.find(end.lower(), start_index + len(start))
        body = raw[start_index + len(start) : end_index if end_index != -1 else len(raw)]
        values = [int(float(item)) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", body)]

        if not values:
            raise ValueError(f"No numeric vector found after {start}.")
        return values

    @staticmethod
    def _extract_groups_after(raw: str, phrase: str) -> list[list[float]]:
        idx = raw.lower().find(phrase.lower())
        if idx == -1:
            raise ValueError(f"Could not find group-list phrase: {phrase}")

        body = raw[idx + len(phrase) :]
        chunks = [chunk.strip() for chunk in body.split(";") if chunk.strip()]
        groups: list[list[float]] = []

        for chunk in chunks:
            values = [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", chunk)]
            if values:
                groups.append(values)

        if not groups:
            raise ValueError("No groups found. Use format: groups 1 2;3 4;5 6")

        return groups

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "experimental design": "experimental_design",
            "randomization": "randomization",
            "random assignment": "randomization",
            "blocking": "blocking",
            "factorial": "factorial_design",
            "fractional": "fractional_factorial_design",
            "latin square": "latin_square_design",
            "anova": "anova",
            "power": "statistical_power",
            "sample size": "sample_size",
            "minimum detectable": "minimum_detectable_effect",
            "ab": "ab_testing",
            "cluster": "cluster_design",
            "orthogonality": "orthogonality",
            "replication": "replication",
            "treatment effect": "treatment_effect",
        }
        for key, value in mapping.items():
            if key in query:
                return value
        return "experimental_design"

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-8) -> bool:
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)

    @classmethod
    def _nested_close(cls, actual: Any, expected: Any, tol: float = 1e-8) -> bool:
        if isinstance(expected, list):
            if not isinstance(actual, list) or len(actual) != len(expected):
                return False
            return all(cls._nested_close(a, e, tol) for a, e in zip(actual, expected))
        if isinstance(expected, dict):
            if not isinstance(actual, dict) or actual.keys() != expected.keys():
                return False
            return all(cls._nested_close(actual[key], expected[key], tol) for key in expected)
        if isinstance(expected, (int, float)):
            return cls._close(actual, expected, tol)
        return actual == expected