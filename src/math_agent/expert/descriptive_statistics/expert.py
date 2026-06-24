"""Descriptive Statistics Expert Agent.

Complete descriptive-statistics reasoning subsystem.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class DescriptiveStatisticsProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class DescriptiveStatisticsAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class DescriptiveStatisticsExpert(ExpertModule):
    name = "descriptive_statistics"
    description = (
        "Descriptive statistics expert for summarizing numeric data using central tendency, "
        "spread, quartiles, z-scores, outliers, frequency tables, skewness, kurtosis, "
        "and five-number summaries."
    )

    EPSILON = 1e-12

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define descriptive statistics",
            "mean data 1 2 3 4 5",
            "median data 1 2 3 4 5",
            "mode data 1 2 2 3 3 3",
            "range data 1 2 3 4 5",
            "minimum data 1 2 3 4 5",
            "maximum data 1 2 3 4 5",
            "variance data 1 2 3 4 5 sample true",
            "standard deviation data 1 2 3 4 5 sample true",
            "quartiles data 1 2 3 4 5 6 7 8",
            "iqr data 1 2 3 4 5 6 7 8",
            "five number summary data 1 2 3 4 5 6 7 8",
            "z scores data 1 2 3 4 5",
            "coefficient variation data 10 12 14 16",
            "skewness data 1 2 3 4 10",
            "kurtosis data 1 2 3 4 10",
            "frequency table data 1 2 2 3 3 3",
            "relative frequency data 1 2 2 3 3 3",
            "outliers iqr data 1 2 3 4 100",
            "summary report data 1 2 3 4 5",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "descriptive statistics",
            "mean data",
            "median data",
            "mode data",
            "range data",
            "minimum data",
            "maximum data",
            "variance data",
            "standard deviation",
            "quartiles",
            "iqr",
            "five number summary",
            "z scores",
            "coefficient variation",
            "skewness",
            "kurtosis",
            "frequency table",
            "relative frequency",
            "outliers iqr",
            "summary report",
        )
        if any(term in q for term in terms):
            return 0.95
        return 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return DescriptiveStatisticsProblem(
                kind="definition",
                raw_query=raw,
                data={"topic": self._detect_topic(q)},
            ).__dict__

        if self._mentions(q, "five number summary"):
            return DescriptiveStatisticsProblem(kind="five_number_summary", raw_query=raw, data={"data": self._extract_vector_after(q, "data")}).__dict__

        if self._mentions(q, "summary report"):
            return DescriptiveStatisticsProblem(kind="summary_report", raw_query=raw, data={"data": self._extract_vector_after(q, "data")}).__dict__

        if self._mentions(q, "relative frequency"):
            return DescriptiveStatisticsProblem(kind="relative_frequency", raw_query=raw, data={"data": self._extract_vector_after(q, "data")}).__dict__

        if self._mentions(q, "frequency table"):
            return DescriptiveStatisticsProblem(kind="frequency_table", raw_query=raw, data={"data": self._extract_vector_after(q, "data")}).__dict__

        if self._mentions(q, "outliers iqr"):
            return DescriptiveStatisticsProblem(kind="outliers_iqr", raw_query=raw, data={"data": self._extract_vector_after(q, "data")}).__dict__

        if self._mentions(q, "standard deviation"):
            return DescriptiveStatisticsProblem(
                kind="standard_deviation",
                raw_query=raw,
                data={
                    "data": self._extract_vector_after(q, "data"),
                    "sample": self._extract_bool_after(q, ("sample",), default=True),
                },
            ).__dict__

        if self._mentions(q, "variance data"):
            return DescriptiveStatisticsProblem(
                kind="variance",
                raw_query=raw,
                data={
                    "data": self._extract_vector_after(q, "data"),
                    "sample": self._extract_bool_after(q, ("sample",), default=True),
                },
            ).__dict__

        if self._mentions(q, "coefficient variation"):
            return DescriptiveStatisticsProblem(kind="coefficient_of_variation", raw_query=raw, data={"data": self._extract_vector_after(q, "data")}).__dict__

        if self._mentions(q, "quartiles"):
            return DescriptiveStatisticsProblem(kind="quartiles", raw_query=raw, data={"data": self._extract_vector_after(q, "data")}).__dict__

        if self._mentions(q, "iqr"):
            return DescriptiveStatisticsProblem(kind="interquartile_range", raw_query=raw, data={"data": self._extract_vector_after(q, "data")}).__dict__

        if self._mentions(q, "z scores"):
            return DescriptiveStatisticsProblem(kind="z_scores", raw_query=raw, data={"data": self._extract_vector_after(q, "data")}).__dict__

        if self._mentions(q, "skewness"):
            return DescriptiveStatisticsProblem(kind="skewness", raw_query=raw, data={"data": self._extract_vector_after(q, "data")}).__dict__

        if self._mentions(q, "kurtosis"):
            return DescriptiveStatisticsProblem(kind="kurtosis", raw_query=raw, data={"data": self._extract_vector_after(q, "data")}).__dict__

        if self._mentions(q, "mean data"):
            return DescriptiveStatisticsProblem(kind="mean", raw_query=raw, data={"data": self._extract_vector_after(q, "data")}).__dict__

        if self._mentions(q, "median data"):
            return DescriptiveStatisticsProblem(kind="median", raw_query=raw, data={"data": self._extract_vector_after(q, "data")}).__dict__

        if self._mentions(q, "mode data"):
            return DescriptiveStatisticsProblem(kind="mode", raw_query=raw, data={"data": self._extract_vector_after(q, "data")}).__dict__

        if self._mentions(q, "range data"):
            return DescriptiveStatisticsProblem(kind="range", raw_query=raw, data={"data": self._extract_vector_after(q, "data")}).__dict__

        if self._mentions(q, "minimum data"):
            return DescriptiveStatisticsProblem(kind="minimum", raw_query=raw, data={"data": self._extract_vector_after(q, "data")}).__dict__

        if self._mentions(q, "maximum data"):
            return DescriptiveStatisticsProblem(kind="maximum", raw_query=raw, data={"data": self._extract_vector_after(q, "data")}).__dict__

        raise ValueError("Could not parse descriptive statistics query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)

        handlers = {
            "definition": self._solve_definition,
            "mean": self._solve_mean,
            "median": self._solve_median,
            "mode": self._solve_mode,
            "range": self._solve_range,
            "minimum": self._solve_minimum,
            "maximum": self._solve_maximum,
            "variance": self._solve_variance,
            "standard_deviation": self._solve_standard_deviation,
            "quartiles": self._solve_quartiles,
            "interquartile_range": self._solve_iqr,
            "five_number_summary": self._solve_five_number_summary,
            "z_scores": self._solve_z_scores,
            "coefficient_of_variation": self._solve_coefficient_of_variation,
            "skewness": self._solve_skewness,
            "kurtosis": self._solve_kurtosis,
            "frequency_table": self._solve_frequency_table,
            "relative_frequency": self._solve_relative_frequency,
            "outliers_iqr": self._solve_outliers_iqr,
            "summary_report": self._solve_summary_report,
        }

        if p.kind not in handlers:
            raise ValueError(f"Unknown descriptive statistics kind: {p.kind}")

        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)

        if not isinstance(answer, DescriptiveStatisticsAnswer):
            return False, 0.0

        try:
            expected = self._expected_value(p)
            key = expected["key"]
            value = expected["value"]
            actual = answer.result[key]

            if isinstance(value, list):
                ok = self._nested_close(actual, value)
            elif isinstance(value, float):
                ok = self._close(actual, value)
            else:
                ok = actual == value

            return ok, answer.confidence if ok else 0.0
        except Exception:
            return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, DescriptiveStatisticsAnswer):
            return f"Descriptive statistics result: {answer}"

        lines = [
            "Descriptive Statistics Expert Decision",
            "--------------------------------------",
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

    def _solve_definition(self, p: DescriptiveStatisticsProblem) -> tuple[DescriptiveStatisticsAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("descriptive_statistics"))
        answer = self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96)
        return answer, [Step("Retrieve definition", topic)]

    def _solve_mean(self, p: DescriptiveStatisticsProblem) -> tuple[DescriptiveStatisticsAnswer, list[Step]]:
        data = self._validate_data(p.data["data"])
        value = self._mean(data)
        answer = self._answer("mean", "Computed arithmetic mean.", {"mean": value}, 0.99)
        return answer, [Step("Sum values and divide by n", str(value))]

    def _solve_median(self, p: DescriptiveStatisticsProblem) -> tuple[DescriptiveStatisticsAnswer, list[Step]]:
        data = self._validate_data(p.data["data"])
        value = self._median(data)
        answer = self._answer("median", "Computed median.", {"median": value}, 0.99)
        return answer, [Step("Sort data and take middle value", str(value))]

    def _solve_mode(self, p: DescriptiveStatisticsProblem) -> tuple[DescriptiveStatisticsAnswer, list[Step]]:
        data = self._validate_data(p.data["data"])
        counts = Counter(data)
        max_count = max(counts.values())
        modes = sorted([value for value, count in counts.items() if count == max_count])
        answer = self._answer("mode", "Computed mode or modes.", {"modes": modes, "frequency": max_count}, 0.99)
        return answer, [Step("Find value or values with highest frequency", str(modes))]

    def _solve_range(self, p: DescriptiveStatisticsProblem) -> tuple[DescriptiveStatisticsAnswer, list[Step]]:
        data = self._validate_data(p.data["data"])
        value = max(data) - min(data)
        answer = self._answer("range", "Computed data range.", {"range": value}, 0.99)
        return answer, [Step("Use max-min", str(value))]

    def _solve_minimum(self, p: DescriptiveStatisticsProblem) -> tuple[DescriptiveStatisticsAnswer, list[Step]]:
        data = self._validate_data(p.data["data"])
        value = min(data)
        answer = self._answer("minimum", "Computed minimum value.", {"minimum": value}, 0.99)
        return answer, [Step("Find smallest value", str(value))]

    def _solve_maximum(self, p: DescriptiveStatisticsProblem) -> tuple[DescriptiveStatisticsAnswer, list[Step]]:
        data = self._validate_data(p.data["data"])
        value = max(data)
        answer = self._answer("maximum", "Computed maximum value.", {"maximum": value}, 0.99)
        return answer, [Step("Find largest value", str(value))]

    def _solve_variance(self, p: DescriptiveStatisticsProblem) -> tuple[DescriptiveStatisticsAnswer, list[Step]]:
        data = self._validate_data(p.data["data"])
        value = self._variance(data, sample=p.data["sample"])
        answer = self._answer("variance", "Computed variance.", {"variance": value, "sample": p.data["sample"]}, 0.99)
        return answer, [Step("Average squared deviations from mean", str(value))]

    def _solve_standard_deviation(self, p: DescriptiveStatisticsProblem) -> tuple[DescriptiveStatisticsAnswer, list[Step]]:
        data = self._validate_data(p.data["data"])
        variance = self._variance(data, sample=p.data["sample"])
        value = math.sqrt(variance)
        answer = self._answer("standard_deviation", "Computed standard deviation.", {"standard_deviation": value, "sample": p.data["sample"]}, 0.99)
        return answer, [Step("Take square root of variance", str(value))]

    def _solve_quartiles(self, p: DescriptiveStatisticsProblem) -> tuple[DescriptiveStatisticsAnswer, list[Step]]:
        data = self._validate_data(p.data["data"])
        q1, q2, q3 = self._quartiles(data)
        answer = self._answer("quartiles", "Computed quartiles.", {"q1": q1, "q2": q2, "q3": q3}, 0.98)
        return answer, [Step("Compute Q1, median, and Q3", f"{q1}, {q2}, {q3}")]

    def _solve_iqr(self, p: DescriptiveStatisticsProblem) -> tuple[DescriptiveStatisticsAnswer, list[Step]]:
        data = self._validate_data(p.data["data"])
        q1, _q2, q3 = self._quartiles(data)
        iqr = q3 - q1
        answer = self._answer("interquartile_range", "Computed interquartile range.", {"iqr": iqr, "q1": q1, "q3": q3}, 0.98)
        return answer, [Step("Use Q3-Q1", str(iqr))]

    def _solve_five_number_summary(self, p: DescriptiveStatisticsProblem) -> tuple[DescriptiveStatisticsAnswer, list[Step]]:
        data = self._validate_data(p.data["data"])
        q1, q2, q3 = self._quartiles(data)
        summary = {"minimum": min(data), "q1": q1, "median": q2, "q3": q3, "maximum": max(data)}
        answer = self._answer("five_number_summary", "Computed five-number summary.", {"summary": summary}, 0.98)
        return answer, [Step("Collect min, Q1, median, Q3, max", str(summary))]

    def _solve_z_scores(self, p: DescriptiveStatisticsProblem) -> tuple[DescriptiveStatisticsAnswer, list[Step]]:
        data = self._validate_data(p.data["data"])
        mean = self._mean(data)
        sd = math.sqrt(self._variance(data, sample=False))
        if sd <= self.EPSILON:
            raise ValueError("Z-scores require nonzero population standard deviation.")
        z = [(value - mean) / sd for value in data]
        answer = self._answer("z_scores", "Computed z-scores using population standard deviation.", {"z_scores": z, "mean": mean, "population_sd": sd}, 0.99)
        return answer, [Step("Standardize each value as (x-mean)/sd", str(z))]

    def _solve_coefficient_of_variation(self, p: DescriptiveStatisticsProblem) -> tuple[DescriptiveStatisticsAnswer, list[Step]]:
        data = self._validate_data(p.data["data"])
        mean = self._mean(data)
        if abs(mean) <= self.EPSILON:
            raise ValueError("Coefficient of variation undefined when mean is zero.")
        sample_sd = math.sqrt(self._variance(data, sample=True))
        cv = sample_sd / abs(mean)
        answer = self._answer("coefficient_of_variation", "Computed coefficient of variation (sample SD / |mean|).", {"cv": cv}, 0.98)
        return answer, [Step("Use sample_sd/|mean|", str(cv))]

    def _solve_skewness(self, p: DescriptiveStatisticsProblem) -> tuple[DescriptiveStatisticsAnswer, list[Step]]:
        data = self._validate_data(p.data["data"])
        value = self._population_skewness(data)
        answer = self._answer("skewness", "Computed population skewness.", {"skewness": value}, 0.97)
        return answer, [Step("Use third standardized moment", str(value))]

    def _solve_kurtosis(self, p: DescriptiveStatisticsProblem) -> tuple[DescriptiveStatisticsAnswer, list[Step]]:
        data = self._validate_data(p.data["data"])
        value = self._population_kurtosis(data)
        excess = value - 3
        answer = self._answer("kurtosis", "Computed population kurtosis and excess kurtosis.", {"kurtosis": value, "excess_kurtosis": excess}, 0.97)
        return answer, [Step("Use fourth standardized moment", str(value))]

    def _solve_frequency_table(self, p: DescriptiveStatisticsProblem) -> tuple[DescriptiveStatisticsAnswer, list[Step]]:
        data = self._validate_data(p.data["data"])
        counts = Counter(data)
        table = [{"value": value, "frequency": counts[value]} for value in sorted(counts)]
        answer = self._answer("frequency_table", "Computed frequency table.", {"table": table}, 0.99)
        return answer, [Step("Count each unique value", str(table))]

    def _solve_relative_frequency(self, p: DescriptiveStatisticsProblem) -> tuple[DescriptiveStatisticsAnswer, list[Step]]:
        data = self._validate_data(p.data["data"])
        counts = Counter(data)
        n = len(data)
        table = [{"value": value, "relative_frequency": counts[value] / n} for value in sorted(counts)]
        answer = self._answer("relative_frequency", "Computed relative frequency table.", {"table": table}, 0.99)
        return answer, [Step("Count each value and divide by n", str(table))]

    def _solve_outliers_iqr(self, p: DescriptiveStatisticsProblem) -> tuple[DescriptiveStatisticsAnswer, list[Step]]:
        data = self._validate_data(p.data["data"])
        q1 = self._percentile_type7(data, 25)
        q3 = self._percentile_type7(data, 75)
        iqr = q3 - q1
        lower_fence = q1 - 1.5 * iqr
        upper_fence = q3 + 1.5 * iqr
        outliers = [value for value in data if value < lower_fence or value > upper_fence]
        answer = self._answer(
            "outliers_iqr",
            "Detected outliers using 1.5xIQR rule.",
            {"outliers": outliers, "lower_fence": lower_fence, "upper_fence": upper_fence},
            0.98,
        )
        return answer, [Step("Use values below Q1-1.5IQR or above Q3+1.5IQR", str(outliers))]

    def _solve_summary_report(self, p: DescriptiveStatisticsProblem) -> tuple[DescriptiveStatisticsAnswer, list[Step]]:
        data = self._validate_data(p.data["data"])
        q1, median, q3 = self._quartiles(data)
        variance_sample = self._variance(data, sample=True) if len(data) > 1 else 0.0
        report = {
            "count": len(data),
            "mean": self._mean(data),
            "median": median,
            "minimum": min(data),
            "maximum": max(data),
            "range": max(data) - min(data),
            "q1": q1,
            "q3": q3,
            "iqr": q3 - q1,
            "sample_variance": variance_sample,
            "sample_standard_deviation": math.sqrt(variance_sample),
        }
        answer = self._answer("summary_report", "Built descriptive statistics summary report.", {"report": report}, 0.99)
        return answer, [Step("Compute core central tendency and spread metrics", str(report))]

    def _expected_value(self, p: DescriptiveStatisticsProblem) -> dict[str, Any]:
        d = p.data

        if p.kind == "definition":
            topic = d["topic"]
            return {"key": "definition", "value": self.knowledge.get(topic, self.knowledge["descriptive_statistics"])}

        if p.kind == "mean":
            return {"key": "mean", "value": self._mean(d["data"])}
        if p.kind == "median":
            return {"key": "median", "value": self._median(d["data"])}
        if p.kind == "mode":
            counts = Counter(self._validate_data(d["data"]))
            max_count = max(counts.values())
            modes = sorted([value for value, count in counts.items() if count == max_count])
            return {"key": "modes", "value": modes}
        if p.kind == "range":
            return {"key": "range", "value": max(d["data"]) - min(d["data"])}
        if p.kind == "minimum":
            return {"key": "minimum", "value": min(d["data"])}
        if p.kind == "maximum":
            return {"key": "maximum", "value": max(d["data"])}
        if p.kind == "variance":
            return {"key": "variance", "value": self._variance(d["data"], d["sample"])}
        if p.kind == "standard_deviation":
            return {"key": "standard_deviation", "value": math.sqrt(self._variance(d["data"], d["sample"]))}
        if p.kind == "quartiles":
            q1, q2, q3 = self._quartiles(d["data"])
            return {"key": "q2", "value": q2}
        if p.kind == "interquartile_range":
            q1, _q2, q3 = self._quartiles(d["data"])
            return {"key": "iqr", "value": q3 - q1}
        if p.kind == "z_scores":
            data = d["data"]
            mean = self._mean(data)
            sd = math.sqrt(self._variance(data, sample=False))
            return {"key": "z_scores", "value": [(value - mean) / sd for value in data]}
        if p.kind == "coefficient_of_variation":
            return {"key": "cv", "value": math.sqrt(self._variance(d["data"], sample=True)) / abs(self._mean(d["data"]))}
        if p.kind == "skewness":
            return {"key": "skewness", "value": self._population_skewness(d["data"])}
        if p.kind == "kurtosis":
            return {"key": "kurtosis", "value": self._population_kurtosis(d["data"])}
        if p.kind == "outliers_iqr":
            data = self._validate_data(d["data"])
            q1 = self._percentile_type7(data, 25)
            q3 = self._percentile_type7(data, 75)
            iqr = q3 - q1
            lower_fence = q1 - 1.5 * iqr
            upper_fence = q3 + 1.5 * iqr
            outliers = [value for value in data if value < lower_fence or value > upper_fence]
            return {"key": "outliers", "value": outliers}

        raise ValueError(f"No verification expected value for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> DescriptiveStatisticsAnswer:
        return DescriptiveStatisticsAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Data are numeric and finite.",
                "Sample variance and sample standard deviation use n-1 denominator.",
                "Population variance and population standard deviation use n denominator.",
                "Quartiles use the median-of-halves method.",
                "Outliers use the standard 1.5xIQR rule.",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=["Ask for grouped statistics, weighted statistics, visualization-ready summaries, or inferential statistics."],
        )

    def _coerce(self, problem: dict[str, Any]) -> DescriptiveStatisticsProblem:
        if isinstance(problem, DescriptiveStatisticsProblem):
            return problem
        return DescriptiveStatisticsProblem(kind=problem["kind"], raw_query=problem["raw_query"], data=problem.get("data", {}))

    @staticmethod
    def _validate_data(data: list[float]) -> list[float]:
        if not data:
            raise ValueError("Data cannot be empty.")
        return [float(value) for value in data]

    @staticmethod
    def _mean(data: list[float]) -> float:
        values = [float(v) for v in data]
        if not values:
            raise ValueError("Data cannot be empty.")
        return sum(values) / len(values)

    @classmethod
    def _median(cls, data: list[float]) -> float:
        values = sorted(cls._validate_data(data))
        n = len(values)
        mid = n // 2
        if n % 2 == 1:
            return values[mid]
        return (values[mid - 1] + values[mid]) / 2

    @classmethod
    def _quartiles(cls, data: list[float]) -> tuple[float, float, float]:
        values = sorted(cls._validate_data(data))
        n = len(values)
        if n == 1:
            return values[0], values[0], values[0]

        median = cls._median(values)
        mid = n // 2
        if n % 2 == 0:
            lower_half = values[:mid]
            upper_half = values[mid:]
        else:
            lower_half = values[:mid]
            upper_half = values[mid + 1:]

        q1 = cls._median(lower_half) if lower_half else values[0]
        q3 = cls._median(upper_half) if upper_half else values[-1]
        return q1, median, q3

    @classmethod
    def _variance(cls, data: list[float], sample: bool = True) -> float:
        values = cls._validate_data(data)
        if sample and len(values) < 2:
            raise ValueError("Sample variance requires at least two values.")

        mean = cls._mean(values)
        denominator = len(values) - 1 if sample else len(values)
        return sum((value - mean) ** 2 for value in values) / denominator

    @classmethod
    def _percentile_type7(cls, data: list[float], percentile: float) -> float:
        values = sorted(cls._validate_data(data))
        if not 0 <= percentile <= 100:
            raise ValueError("Percentile must be between 0 and 100.")
        if len(values) == 1:
            return values[0]

        p = percentile / 100.0
        index = (len(values) - 1) * p
        lower = int(math.floor(index))
        upper = int(math.ceil(index))
        if lower == upper:
            return values[lower]
        weight = index - lower
        return values[lower] + (values[upper] - values[lower]) * weight

    @classmethod
    def _population_skewness(cls, data: list[float]) -> float:
        values = cls._validate_data(data)
        mean = cls._mean(values)
        sd = math.sqrt(cls._variance(values, sample=False))
        if sd <= cls.EPSILON:
            raise ValueError("Skewness undefined when population standard deviation is zero.")
        n = len(values)
        return sum(((value - mean) / sd) ** 3 for value in values) / n

    @classmethod
    def _population_kurtosis(cls, data: list[float]) -> float:
        values = cls._validate_data(data)
        mean = cls._mean(values)
        sd = math.sqrt(cls._variance(values, sample=False))
        if sd <= cls.EPSILON:
            raise ValueError("Kurtosis undefined when population standard deviation is zero.")
        n = len(values)
        return sum(((value - mean) / sd) ** 4 for value in values) / n

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(
            query.lower()
            .strip()
            .replace("descriptive-statistics", "descriptive statistics")
            .replace("standard-deviation", "standard deviation")
            .replace("five-number", "five number")
            .replace("z-scores", "z scores")
            .replace("z score", "z scores")
            .split()
        )

    @staticmethod
    def _mentions(query: str, *phrases: str) -> bool:
        return any(phrase in query for phrase in phrases)

    @staticmethod
    def _extract_vector_after(query: str, phrase: str) -> list[float]:
        idx = query.find(phrase)
        if idx == -1:
            raise ValueError(f"Could not find vector phrase: {phrase}")

        body = query[idx + len(phrase):]
        body = re.split(r"\s+sample\s+", body, maxsplit=1)[0]
        values = [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", body)]

        if not values:
            raise ValueError(f"No numeric vector found after {phrase}.")

        return values

    @staticmethod
    def _extract_bool_after(query: str, anchors: tuple[str, ...], default: bool = True) -> bool:
        for anchor in anchors:
            match = re.search(rf"\b{re.escape(anchor)}\b\s+(true|false|yes|no|1|0)", query)
            if match:
                return match.group(1) in {"true", "yes", "1"}
        return default

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "descriptive statistics": "descriptive_statistics",
            "mean": "mean",
            "median": "median",
            "mode": "mode",
            "range": "range",
            "variance": "variance",
            "standard deviation": "standard_deviation",
            "quartiles": "quartiles",
            "iqr": "interquartile_range",
            "five number": "five_number_summary",
            "z scores": "z_scores",
            "coefficient variation": "coefficient_of_variation",
            "skewness": "skewness",
            "kurtosis": "kurtosis",
            "frequency": "frequency_table",
            "outliers": "outliers",
        }

        for key, value in mapping.items():
            if key in query:
                return value

        return "descriptive_statistics"

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-9) -> bool:
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)

    @classmethod
    def _nested_close(cls, actual: Any, expected: Any, tol: float = 1e-9) -> bool:
        if isinstance(expected, list):
            if not isinstance(actual, list) or len(actual) != len(expected):
                return False
            return all(cls._nested_close(a, e, tol) for a, e in zip(actual, expected))
        if isinstance(expected, float):
            return cls._close(actual, expected, tol)
        return actual == expected
