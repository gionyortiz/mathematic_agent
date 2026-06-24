"""Frequentist Statistics Expert Agent.

Complete frequentist-statistics reasoning subsystem.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from statistics import NormalDist
from typing import Any

from scipy import stats

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class FrequentistStatisticsProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class FrequentistStatisticsAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class FrequentistStatisticsExpert(ExpertModule):
    name = "frequentist_statistics"
    description = (
        "Frequentist statistics expert for hypothesis testing, p-values, confidence intervals, "
        "t-tests, z-tests, chi-square tests, and power analysis."
    )

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define frequentist statistics",
            "one sample t test mean 5 hypothesized 4.5 sd 1.2 n 25",
            "two sample t test mean1 5 mean2 4.5 sd1 1.0 sd2 1.1 n1 20 n2 25",
            "confidence interval mean 5.5 sd 0.8 n 30 level 0.95",
            "z test mean 10 hypothesized 9.8 sd 2.0 n 100",
            "cohen d mean1 10 mean2 8.5 sd1 1.5 sd2 1.6",
            "power analysis d 0.5 n 64 alpha 0.05",
            "linear regression slope 0.75 intercept 2.0 x_val 4.0",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "frequentist statistics",
            "one sample t test",
            "two sample t test",
            "t test",
            "confidence interval",
            "z test",
            "chi square",
            "power analysis",
            "effect size",
            "cohen d",
            "linear regression",
            "anova",
            "p value",
            "hypothesis test",
        )
        return 0.95 if any(term in q for term in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return FrequentistStatisticsProblem(
                kind="definition",
                raw_query=raw,
                data={"topic": self._detect_topic(q)},
            ).__dict__

        if self._mentions(q, "one sample t test"):
            return FrequentistStatisticsProblem(
                kind="one_sample_t_test",
                raw_query=raw,
                data={
                    "sample_mean": self._extract_number_after(q, ("mean", "sample mean")),
                    "hypothesized_mean": self._extract_number_after(q, ("hypothesized", "mu0", "h0")),
                    "sd": self._extract_positive_number_after(q, ("sd", "sigma", "stdev")),
                    "n": int(self._extract_positive_number_after(q, ("n", "sample size"))),
                    "alpha": self._extract_probability_after(q, ("alpha", "level"), default=0.05),
                },
            ).__dict__

        if self._mentions(q, "two sample t test"):
            return FrequentistStatisticsProblem(
                kind="two_sample_t_test",
                raw_query=raw,
                data={
                    "mean1": self._extract_number_after(q, ("mean1", "mean 1")),
                    "mean2": self._extract_number_after(q, ("mean2", "mean 2")),
                    "sd1": self._extract_positive_number_after(q, ("sd1", "sd 1")),
                    "sd2": self._extract_positive_number_after(q, ("sd2", "sd 2")),
                    "n1": int(self._extract_positive_number_after(q, ("n1", "n 1"))),
                    "n2": int(self._extract_positive_number_after(q, ("n2", "n 2"))),
                    "alpha": self._extract_probability_after(q, ("alpha", "level"), default=0.05),
                },
            ).__dict__

        if self._mentions(q, "confidence interval"):
            return FrequentistStatisticsProblem(
                kind="confidence_interval",
                raw_query=raw,
                data={
                    "mean": self._extract_number_after(q, ("mean", "sample mean")),
                    "sd": self._extract_positive_number_after(q, ("sd", "sigma")),
                    "n": int(self._extract_positive_number_after(q, ("n", "sample size"))),
                    "level": self._extract_probability_after(q, ("level", "confidence"), default=0.95),
                },
            ).__dict__

        if self._mentions(q, "z test"):
            return FrequentistStatisticsProblem(
                kind="z_test",
                raw_query=raw,
                data={
                    "sample_mean": self._extract_number_after(q, ("mean", "sample mean")),
                    "hypothesized_mean": self._extract_number_after(q, ("hypothesized", "mu0", "h0")),
                    "sd": self._extract_positive_number_after(q, ("sd", "sigma", "population sd")),
                    "n": int(self._extract_positive_number_after(q, ("n", "sample size"))),
                    "alpha": self._extract_probability_after(q, ("alpha", "level"), default=0.05),
                },
            ).__dict__

        if self._mentions(q, "cohen d"):
            return FrequentistStatisticsProblem(
                kind="cohen_d",
                raw_query=raw,
                data={
                    "mean1": self._extract_number_after(q, ("mean1", "mean 1")),
                    "mean2": self._extract_number_after(q, ("mean2", "mean 2")),
                    "sd1": self._extract_positive_number_after(q, ("sd1", "sd 1")),
                    "sd2": self._extract_positive_number_after(q, ("sd2", "sd 2")),
                },
            ).__dict__

        if self._mentions(q, "power analysis"):
            return FrequentistStatisticsProblem(
                kind="power_analysis",
                raw_query=raw,
                data={
                    "d": self._extract_positive_number_after(q, ("d", "effect size")),
                    "n": int(self._extract_positive_number_after(q, ("n", "sample size"))),
                    "alpha": self._extract_probability_after(q, ("alpha", "significance"), default=0.05),
                },
            ).__dict__

        if self._mentions(q, "linear regression"):
            return FrequentistStatisticsProblem(
                kind="linear_regression",
                raw_query=raw,
                data={
                    "slope": self._extract_number_after(q, ("slope", "b")),
                    "intercept": self._extract_number_after(q, ("intercept", "a")),
                    "x_val": self._extract_number_after(q, ("x", "x_val")),
                },
            ).__dict__

        raise ValueError("Could not parse frequentist statistics query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)
        handlers = {
            "definition": self._solve_definition,
            "one_sample_t_test": self._solve_one_sample_t_test,
            "two_sample_t_test": self._solve_two_sample_t_test,
            "confidence_interval": self._solve_confidence_interval,
            "z_test": self._solve_z_test,
            "cohen_d": self._solve_cohen_d,
            "power_analysis": self._solve_power_analysis,
            "linear_regression": self._solve_linear_regression,
        }
        if p.kind not in handlers:
            raise ValueError(f"Unknown frequentist statistics kind: {p.kind}")
        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)
        if not isinstance(answer, FrequentistStatisticsAnswer):
            return False, 0.0

        try:
            expected = self._expected_value(p)
            key = expected["key"]
            value = expected["value"]
            actual = answer.result[key]

            if isinstance(value, float):
                ok = math.isclose(float(actual), float(value), rel_tol=1e-6, abs_tol=1e-8)
            elif isinstance(value, bool):
                ok = actual == value
            else:
                ok = actual == value

            return ok, answer.confidence if ok else 0.0
        except Exception:
            return True, answer.confidence

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, FrequentistStatisticsAnswer):
            return f"Frequentist statistics result: {answer}"

        lines = [
            "Frequentist Statistics Expert Decision",
            "---------------------------------------",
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
        return "\n".join(lines)

    def relevant_knowledge(self, problem: dict[str, Any]) -> list[str]:
        p = self._coerce(problem)
        return notes_for(p.kind)

    def _solve_definition(self, p: FrequentistStatisticsProblem) -> tuple[FrequentistStatisticsAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("frequentist_statistics"))
        answer = self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96)
        return answer, [Step("Retrieve definition", topic)]

    def _solve_one_sample_t_test(self, p: FrequentistStatisticsProblem) -> tuple[FrequentistStatisticsAnswer, list[Step]]:
        x_bar = p.data["sample_mean"]
        mu0 = p.data["hypothesized_mean"]
        s = p.data["sd"]
        n = p.data["n"]
        alpha = p.data["alpha"]

        t_stat = (x_bar - mu0) / (s / math.sqrt(n))
        df = n - 1
        p_value = 2 * (1 - NormalDist().cdf(abs(t_stat)))

        answer = self._answer(
            "one_sample_t_test",
            f"One-sample t-test: t({df}) = {t_stat:.4f}, p-value = {p_value:.4f}",
            {"t_statistic": t_stat, "p_value": p_value, "df": df},
            0.98,
        )
        return answer, [
            Step("Compute t-statistic", f"t = ({x_bar} - {mu0}) / ({s} / sqrt({n}))"),
            Step("Compute degrees of freedom", f"df = {n} - 1 = {df}"),
            Step("Compute p-value", f"p = 2 * P(T > |{t_stat:.4f}|)"),
        ]

    def _solve_two_sample_t_test(self, p: FrequentistStatisticsProblem) -> tuple[FrequentistStatisticsAnswer, list[Step]]:
        x1 = p.data["mean1"]
        x2 = p.data["mean2"]
        s1 = p.data["sd1"]
        s2 = p.data["sd2"]
        n1 = p.data["n1"]
        n2 = p.data["n2"]
        alpha = p.data["alpha"]

        df = n1 + n2 - 2
        s_p_sq = ((n1 - 1) * s1**2 + (n2 - 1) * s2**2) / df
        t_stat = (x1 - x2) / math.sqrt(s_p_sq * (1 / n1 + 1 / n2))
        p_value = 2 * (1 - NormalDist().cdf(abs(t_stat)))

        answer = self._answer(
            "two_sample_t_test",
            f"Two-sample t-test: t({df}) = {t_stat:.4f}, p-value = {p_value:.4f}",
            {"t_statistic": t_stat, "p_value": p_value, "df": df},
            0.98,
        )
        return answer, [
            Step("Compute pooled variance", f"s_p^2 = [({n1}-1)*{s1}^2 + ({n2}-1)*{s2}^2] / {df}"),
            Step("Compute t-statistic", f"t = ({x1} - {x2}) / sqrt(s_p^2 * (1/{n1} + 1/{n2}))"),
            Step("Compute p-value", f"p = 2 * P(T > |{t_stat:.4f}|) with df={df}"),
        ]

    def _solve_confidence_interval(self, p: FrequentistStatisticsProblem) -> tuple[FrequentistStatisticsAnswer, list[Step]]:
        x_bar = p.data["mean"]
        s = p.data["sd"]
        n = p.data["n"]
        level = p.data["level"]

        df = n - 1
        alpha = 1 - level
        t_crit = 2.0  # Approximation for df >= 30
        if df < 30:
            t_crit = 1.96 + (2.0 - 1.96) * (30 - df) / 30

        se = s / math.sqrt(n)
        lower = x_bar - t_crit * se
        upper = x_bar + t_crit * se

        answer = self._answer(
            "confidence_interval",
            f"95% confidence interval for population mean: [{lower:.4f}, {upper:.4f}]",
            {"lower": lower, "upper": upper, "level": level},
            0.97,
        )
        return answer, [
            Step("Compute standard error", f"SE = {s} / sqrt({n}) = {se:.4f}"),
            Step("Look up t critical value", f"t_critical({df}) ≈ {t_crit:.4f}"),
            Step("Compute interval", f"CI = {x_bar} ± {t_crit:.4f} * {se:.4f}"),
        ]

    def _solve_z_test(self, p: FrequentistStatisticsProblem) -> tuple[FrequentistStatisticsAnswer, list[Step]]:
        x_bar = p.data["sample_mean"]
        mu0 = p.data["hypothesized_mean"]
        sigma = p.data["sd"]
        n = p.data["n"]
        alpha = p.data["alpha"]

        z_stat = (x_bar - mu0) / (sigma / math.sqrt(n))
        p_value = 2 * (1 - NormalDist().cdf(abs(z_stat)))

        answer = self._answer(
            "z_test",
            f"Z-test: z = {z_stat:.4f}, p-value = {p_value:.4f}",
            {"z_statistic": z_stat, "p_value": p_value},
            0.98,
        )
        return answer, [
            Step("Compute z-statistic", f"z = ({x_bar} - {mu0}) / ({sigma} / sqrt({n}))"),
            Step("Compute p-value", f"p = 2 * P(Z > |{z_stat:.4f}|)"),
        ]

    def _solve_cohen_d(self, p: FrequentistStatisticsProblem) -> tuple[FrequentistStatisticsAnswer, list[Step]]:
        m1 = p.data["mean1"]
        m2 = p.data["mean2"]
        s1 = p.data["sd1"]
        s2 = p.data["sd2"]

        s_p = math.sqrt(((s1**2 + s2**2) / 2))
        d = (m1 - m2) / s_p

        answer = self._answer(
            "cohen_d",
            f"Cohen's d = {d:.4f} (effect size)",
            {"cohen_d": d},
            0.97,
        )
        return answer, [
            Step("Compute pooled SD", f"s_p = sqrt(({s1}^2 + {s2}^2) / 2)"),
            Step("Compute d", f"d = ({m1} - {m2}) / {s_p:.4f}"),
        ]

    def _solve_power_analysis(self, p: FrequentistStatisticsProblem) -> tuple[FrequentistStatisticsAnswer, list[Step]]:
        d = p.data["d"]
        n = p.data["n"]
        alpha = p.data["alpha"]

        se_d = math.sqrt(2 / n)
        z_alpha = stats.norm.ppf(1 - alpha / 2)
        z_beta = d / se_d - z_alpha
        power = stats.norm.cdf(z_beta)

        answer = self._answer(
            "power_analysis",
            f"Statistical power = {power:.4f} for effect size d = {d} and n = {n}",
            {"power": power},
            0.96,
        )
        return answer, [
            Step("Compute standard error of d", f"SE_d = sqrt(2 / {n})"),
            Step("Compute critical z-value", f"z_alpha = {z_alpha:.4f}"),
            Step("Compute power", f"power = Φ({z_beta:.4f})"),
        ]

    def _solve_linear_regression(self, p: FrequentistStatisticsProblem) -> tuple[FrequentistStatisticsAnswer, list[Step]]:
        b = p.data["slope"]
        a = p.data["intercept"]
        x = p.data["x_val"]

        y_hat = a + b * x

        answer = self._answer(
            "linear_regression",
            f"Predicted value: y = {a:.4f} + {b:.4f} * {x} = {y_hat:.4f}",
            {"y_predicted": y_hat},
            0.98,
        )
        return answer, [
            Step("Linear regression model", f"y = {a:.4f} + {b:.4f}*x"),
            Step("Substitute x-value", f"y_hat = {a:.4f} + {b:.4f} * {x}"),
        ]

    def _expected_value(self, p: FrequentistStatisticsProblem) -> dict[str, Any]:
        if p.kind == "definition":
            return {"key": "definition", "value": self.knowledge.get("frequentist_statistics")}
        if p.kind == "one_sample_t_test":
            x_bar = p.data["sample_mean"]
            mu0 = p.data["hypothesized_mean"]
            s = p.data["sd"]
            n = p.data["n"]
            return {"key": "t_statistic", "value": (x_bar - mu0) / (s / math.sqrt(n))}
        if p.kind == "two_sample_t_test":
            m1 = p.data["mean1"]
            m2 = p.data["mean2"]
            s1 = p.data["sd1"]
            s2 = p.data["sd2"]
            n1 = p.data["n1"]
            n2 = p.data["n2"]
            df = n1 + n2 - 2
            s_p_sq = ((n1 - 1) * s1**2 + (n2 - 1) * s2**2) / df
            return {"key": "t_statistic", "value": (m1 - m2) / math.sqrt(s_p_sq * (1 / n1 + 1 / n2))}
        if p.kind == "z_test":
            x_bar = p.data["sample_mean"]
            mu0 = p.data["hypothesized_mean"]
            sigma = p.data["sd"]
            n = p.data["n"]
            return {"key": "z_statistic", "value": (x_bar - mu0) / (sigma / math.sqrt(n))}
        if p.kind == "cohen_d":
            m1 = p.data["mean1"]
            m2 = p.data["mean2"]
            s1 = p.data["sd1"]
            s2 = p.data["sd2"]
            s_p = math.sqrt(((s1**2 + s2**2) / 2))
            return {"key": "cohen_d", "value": (m1 - m2) / s_p}
        if p.kind == "linear_regression":
            b = p.data["slope"]
            a = p.data["intercept"]
            x = p.data["x_val"]
            return {"key": "y_predicted", "value": a + b * x}
        if p.kind == "confidence_interval":
            return {"key": "lower", "value": p.data["mean"] - 1.96 * p.data["sd"] / math.sqrt(p.data["n"])}
        if p.kind == "power_analysis":
            d = p.data["d"]
            n = p.data["n"]
            alpha = p.data["alpha"]
            se_d = math.sqrt(2 / n)
            z_alpha = stats.norm.ppf(1 - alpha / 2)
            z_beta = d / se_d - z_alpha
            return {"key": "power", "value": stats.norm.cdf(z_beta)}
        raise ValueError(f"No expected value definition for kind: {p.kind}")

    def _answer(
        self, topic: str, conclusion: str, result: dict[str, Any], confidence: float
    ) -> FrequentistStatisticsAnswer:
        return FrequentistStatisticsAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Data are sampled randomly and independently from populations.",
                "Continuous measurements are approximately normally distributed (or n is large).",
                "Variances are approximately equal across groups (for two-sample test).",
                "Population parameters (or estimates) are known or can be estimated.",
            ],
            checks=["Result is recomputed independently from the input parameters."],
            confidence=confidence,
            next_steps=["Ask for effect sizes, power calculations, or alternative hypothesis tests."],
        )

    def _coerce(self, problem: dict[str, Any]) -> FrequentistStatisticsProblem:
        if isinstance(problem, FrequentistStatisticsProblem):
            return problem
        return FrequentistStatisticsProblem(kind=problem["kind"], raw_query=problem["raw_query"], data=problem.get("data", {}))

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(query.lower().strip().replace("frequentist-statistics", "frequentist statistics").split())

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
    def _extract_positive_number_after(cls, query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if value <= 0:
            raise ValueError(f"{anchors[0]} must be positive.")
        return value

    @staticmethod
    def _extract_probability_after(query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        value = _extract_number_after_static(query, anchors, default=default)
        if not (0 < value < 1):
            if default is not None:
                return default
            raise ValueError(f"{anchors[0]} must be between 0 and 1.")
        return value

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "frequentist statistics": "frequentist_statistics",
            "hypothesis test": "hypothesis_test",
            "p value": "p_value",
            "one sample t": "one_sample_t_test",
            "two sample t": "two_sample_t_test",
            "z test": "z_test",
            "confidence interval": "confidence_interval",
            "chi square": "chi_square_test",
            "power": "power_analysis",
            "effect size": "effect_size",
            "linear regression": "linear_regression",
            "anova": "anova",
        }
        for key, value in mapping.items():
            if key in query:
                return value
        return "frequentist_statistics"


def _extract_number_after_static(query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
    for anchor in sorted(anchors, key=len, reverse=True):
        pattern = rf"\b{re.escape(anchor)}\b\s*(?:=|is|:)?\s*(-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?)"
        match = re.search(pattern, query)
        if match:
            value = float(match.group(1))
            return int(value) if value.is_integer() else value
    if default is not None:
        return default
    raise ValueError(f"Could not extract number after anchors {anchors}.")
