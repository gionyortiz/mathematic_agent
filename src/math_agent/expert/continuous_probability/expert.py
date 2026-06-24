"""Continuous Probability Expert Agent.

Complete continuous-probability reasoning subsystem.

Handles:
- continuous random variables
- probability density functions
- cumulative distribution functions
- interval probability
- expected value
- variance
- standard deviation
- uniform distribution
- normal distribution
- standard normal z probability
- normal CDF
- normal quantiles
- exponential distribution
- exponential survival probability
- exponential memoryless property
- probability transformations
- density normalization checks
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from statistics import NormalDist
from typing import Any

import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class ContinuousProbabilityProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class ContinuousProbabilityAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class ContinuousProbabilityExpert(ExpertModule):
    name = "continuous_probability"
    description = (
        "Continuous probability expert for density functions, CDFs, interval probabilities, "
        "expectation, variance, uniform/normal/exponential distributions, z-scores, "
        "quantiles, survival probabilities, transformations, and normalization checks."
    )

    normal = NormalDist()

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define continuous probability",
            "define probability density function",
            "normalize density expression 2*x from 0 to 1",
            "interval probability density expression 2*x from 0 to 1 interval 0.2 0.8",
            "cdf from density expression 2*x from 0 to 1 value 0.5",
            "expected value density expression 2*x from 0 to 1",
            "variance density expression 2*x from 0 to 1",
            "uniform probability a 0 b 10 lower 2 upper 5",
            "uniform mean a 0 b 10",
            "uniform variance a 0 b 10",
            "normal probability mean 0 sd 1 lower -1 upper 1",
            "normal cdf mean 0 sd 1 value 1.96",
            "normal quantile mean 0 sd 1 probability 0.975",
            "z score value 85 mean 70 sd 10",
            "standard normal probability lower -1 upper 1",
            "exponential probability rate 2 lower 0 upper 1",
            "exponential survival rate 2 value 1",
            "exponential mean rate 2",
            "exponential variance rate 2",
            "memoryless exponential rate 2 s 1 t 3",
            "transform linear mean 10 variance 4 a 3 b 2",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)

        terms = (
            "continuous probability",
            "continuous random variable",
            "probability density",
            "density function",
            "pdf",
            "cdf",
            "cumulative distribution",
            "interval probability",
            "expected value",
            "variance",
            "uniform probability",
            "uniform mean",
            "uniform variance",
            "normal probability",
            "normal cdf",
            "normal quantile",
            "z score",
            "standard normal",
            "exponential probability",
            "exponential survival",
            "exponential mean",
            "exponential variance",
            "memoryless exponential",
            "transform linear",
            "normalize density",
        )

        if any(term in q for term in terms):
            return 0.95

        return 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return ContinuousProbabilityProblem(
                kind="definition",
                raw_query=raw,
                data={"topic": self._detect_topic(q)},
            ).__dict__

        if self._mentions(q, "normalize density"):
            return ContinuousProbabilityProblem(
                kind="density_normalization",
                raw_query=raw,
                data={
                    "expr": self._extract_expression_between(raw, "expression", "from"),
                    "lower": self._extract_number_after(q, ("from", "lower")),
                    "upper": self._extract_number_after(q, ("to", "upper")),
                },
            ).__dict__

        if self._mentions(q, "interval probability density"):
            interval = self._extract_interval_after(q, "interval")
            return ContinuousProbabilityProblem(
                kind="density_interval_probability",
                raw_query=raw,
                data={
                    "expr": self._extract_expression_between(raw, "expression", "from"),
                    "support_lower": self._extract_number_after(q, ("from",)),
                    "support_upper": self._extract_number_after(q, ("to",)),
                    "lower": interval[0],
                    "upper": interval[1],
                },
            ).__dict__

        if self._mentions(q, "cdf from density"):
            return ContinuousProbabilityProblem(
                kind="cdf_from_density",
                raw_query=raw,
                data={
                    "expr": self._extract_expression_between(raw, "expression", "from"),
                    "support_lower": self._extract_number_after(q, ("from",)),
                    "support_upper": self._extract_number_after(q, ("to",)),
                    "value": self._extract_number_after(q, ("value", "x")),
                },
            ).__dict__

        if self._mentions(q, "expected value density"):
            return ContinuousProbabilityProblem(
                kind="expected_value_density",
                raw_query=raw,
                data={
                    "expr": self._extract_expression_between(raw, "expression", "from"),
                    "lower": self._extract_number_after(q, ("from",)),
                    "upper": self._extract_number_after(q, ("to",)),
                },
            ).__dict__

        if self._mentions(q, "variance density"):
            return ContinuousProbabilityProblem(
                kind="variance_density",
                raw_query=raw,
                data={
                    "expr": self._extract_expression_between(raw, "expression", "from"),
                    "lower": self._extract_number_after(q, ("from",)),
                    "upper": self._extract_number_after(q, ("to",)),
                },
            ).__dict__

        if self._mentions(q, "uniform probability"):
            return ContinuousProbabilityProblem(
                kind="uniform_interval_probability",
                raw_query=raw,
                data={
                    "a": self._extract_number_after(q, ("a",)),
                    "b": self._extract_number_after(q, ("b",)),
                    "lower": self._extract_number_after(q, ("lower",)),
                    "upper": self._extract_number_after(q, ("upper",)),
                },
            ).__dict__

        if self._mentions(q, "uniform mean"):
            return ContinuousProbabilityProblem(
                kind="uniform_mean",
                raw_query=raw,
                data={"a": self._extract_number_after(q, ("a",)), "b": self._extract_number_after(q, ("b",))},
            ).__dict__

        if self._mentions(q, "uniform variance"):
            return ContinuousProbabilityProblem(
                kind="uniform_variance",
                raw_query=raw,
                data={"a": self._extract_number_after(q, ("a",)), "b": self._extract_number_after(q, ("b",))},
            ).__dict__

        if self._mentions(q, "standard normal probability"):
            return ContinuousProbabilityProblem(
                kind="standard_normal_interval_probability",
                raw_query=raw,
                data={
                    "lower": self._extract_number_after(q, ("lower",)),
                    "upper": self._extract_number_after(q, ("upper",)),
                },
            ).__dict__

        if self._mentions(q, "normal probability"):
            return ContinuousProbabilityProblem(
                kind="normal_interval_probability",
                raw_query=raw,
                data={
                    "mean": self._extract_number_after(q, ("mean", "mu")),
                    "sd": self._extract_positive_number_after(q, ("sd", "sigma")),
                    "lower": self._extract_number_after(q, ("lower",)),
                    "upper": self._extract_number_after(q, ("upper",)),
                },
            ).__dict__

        if self._mentions(q, "normal cdf"):
            return ContinuousProbabilityProblem(
                kind="normal_cdf",
                raw_query=raw,
                data={
                    "mean": self._extract_number_after(q, ("mean", "mu")),
                    "sd": self._extract_positive_number_after(q, ("sd", "sigma")),
                    "value": self._extract_number_after(q, ("value", "x")),
                },
            ).__dict__

        if self._mentions(q, "normal quantile"):
            return ContinuousProbabilityProblem(
                kind="normal_quantile",
                raw_query=raw,
                data={
                    "mean": self._extract_number_after(q, ("mean", "mu")),
                    "sd": self._extract_positive_number_after(q, ("sd", "sigma")),
                    "probability": self._extract_probability_after(q, ("probability", "p")),
                },
            ).__dict__

        if self._mentions(q, "z score"):
            return ContinuousProbabilityProblem(
                kind="z_score",
                raw_query=raw,
                data={
                    "value": self._extract_number_after(q, ("value", "x")),
                    "mean": self._extract_number_after(q, ("mean", "mu")),
                    "sd": self._extract_positive_number_after(q, ("sd", "sigma")),
                },
            ).__dict__

        if self._mentions(q, "exponential probability"):
            return ContinuousProbabilityProblem(
                kind="exponential_interval_probability",
                raw_query=raw,
                data={
                    "rate": self._extract_positive_number_after(q, ("rate", "lambda")),
                    "lower": self._extract_number_after(q, ("lower",)),
                    "upper": self._extract_number_after(q, ("upper",)),
                },
            ).__dict__

        if self._mentions(q, "exponential survival"):
            return ContinuousProbabilityProblem(
                kind="exponential_survival",
                raw_query=raw,
                data={
                    "rate": self._extract_positive_number_after(q, ("rate", "lambda")),
                    "value": self._extract_nonnegative_number_after(q, ("value", "x", "t")),
                },
            ).__dict__

        if self._mentions(q, "exponential mean"):
            return ContinuousProbabilityProblem(
                kind="exponential_mean",
                raw_query=raw,
                data={"rate": self._extract_positive_number_after(q, ("rate", "lambda"))},
            ).__dict__

        if self._mentions(q, "exponential variance"):
            return ContinuousProbabilityProblem(
                kind="exponential_variance",
                raw_query=raw,
                data={"rate": self._extract_positive_number_after(q, ("rate", "lambda"))},
            ).__dict__

        if self._mentions(q, "memoryless exponential"):
            return ContinuousProbabilityProblem(
                kind="exponential_memoryless",
                raw_query=raw,
                data={
                    "rate": self._extract_positive_number_after(q, ("rate", "lambda")),
                    "s": self._extract_nonnegative_number_after(q, ("s",)),
                    "t": self._extract_nonnegative_number_after(q, ("t",)),
                },
            ).__dict__

        if self._mentions(q, "transform linear"):
            return ContinuousProbabilityProblem(
                kind="linear_transformation_mean_variance",
                raw_query=raw,
                data={
                    "mean": self._extract_number_after(q, ("mean", "mu")),
                    "variance": self._extract_nonnegative_number_after(q, ("variance", "var")),
                    "a": self._extract_number_after(q, ("a",)),
                    "b": self._extract_number_after(q, ("b",)),
                },
            ).__dict__

        raise ValueError("Could not parse continuous probability query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)

        handlers = {
            "definition": self._solve_definition,
            "density_normalization": self._solve_density_normalization,
            "density_interval_probability": self._solve_density_interval_probability,
            "cdf_from_density": self._solve_cdf_from_density,
            "expected_value_density": self._solve_expected_value_density,
            "variance_density": self._solve_variance_density,
            "uniform_interval_probability": self._solve_uniform_interval_probability,
            "uniform_mean": self._solve_uniform_mean,
            "uniform_variance": self._solve_uniform_variance,
            "normal_interval_probability": self._solve_normal_interval_probability,
            "normal_cdf": self._solve_normal_cdf,
            "normal_quantile": self._solve_normal_quantile,
            "z_score": self._solve_z_score,
            "standard_normal_interval_probability": self._solve_standard_normal_interval_probability,
            "exponential_interval_probability": self._solve_exponential_interval_probability,
            "exponential_survival": self._solve_exponential_survival,
            "exponential_mean": self._solve_exponential_mean,
            "exponential_variance": self._solve_exponential_variance,
            "exponential_memoryless": self._solve_exponential_memoryless,
            "linear_transformation_mean_variance": self._solve_linear_transformation,
        }

        if p.kind not in handlers:
            raise ValueError(f"Unknown continuous probability kind: {p.kind}")

        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)

        if not isinstance(answer, ContinuousProbabilityAnswer):
            return False, 0.0

        try:
            expected = self._expected_value(p)
            key = expected["key"]
            value = expected["value"]
            actual = answer.result[key]
            ok = self._close(float(actual), float(value), tol=1e-8)
            return ok, answer.confidence if ok else 0.0
        except Exception:
            return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, ContinuousProbabilityAnswer):
            return f"Continuous probability result: {answer}"

        lines = [
            "Continuous Probability Expert Decision",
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

    def _solve_definition(self, p: ContinuousProbabilityProblem) -> tuple[ContinuousProbabilityAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("continuous_probability"))
        answer = self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96)
        return answer, [Step("Retrieve definition", topic)]

    def _solve_density_normalization(self, p: ContinuousProbabilityProblem) -> tuple[ContinuousProbabilityAnswer, list[Step]]:
        x = sp.Symbol("x")
        expr = self._to_expr(p.data["expr"])
        total = sp.integrate(expr, (x, p.data["lower"], p.data["upper"]))
        normalized = math.isclose(float(total), 1.0, rel_tol=1e-9, abs_tol=1e-9)
        answer = self._answer(
            "density_normalization",
            "Checked whether density integrates to 1 over support.",
            {"integral": float(total), "is_normalized": normalized},
            0.98,
        )
        return answer, [Step("Integrate density over support", str(total))]

    def _solve_density_interval_probability(self, p: ContinuousProbabilityProblem) -> tuple[ContinuousProbabilityAnswer, list[Step]]:
        x = sp.Symbol("x")
        expr = self._to_expr(p.data["expr"])
        lower = max(p.data["lower"], p.data["support_lower"])
        upper = min(p.data["upper"], p.data["support_upper"])
        probability = 0.0 if upper <= lower else float(sp.integrate(expr, (x, lower, upper)))
        answer = self._answer(
            "density_interval_probability",
            "Computed interval probability by integrating density.",
            {"probability": probability, "effective_lower": lower, "effective_upper": upper},
            0.98,
        )
        return answer, [Step("Integrate f(x) over requested interval", str(probability))]

    def _solve_cdf_from_density(self, p: ContinuousProbabilityProblem) -> tuple[ContinuousProbabilityAnswer, list[Step]]:
        x = sp.Symbol("x")
        expr = self._to_expr(p.data["expr"])
        value = p.data["value"]
        if value <= p.data["support_lower"]:
            cdf = 0.0
        elif value >= p.data["support_upper"]:
            cdf = 1.0
        else:
            cdf = float(sp.integrate(expr, (x, p.data["support_lower"], value)))
        answer = self._answer("cdf_from_density", "Computed CDF value from density.", {"cdf": cdf}, 0.98)
        return answer, [Step("Integrate density from support lower bound to value", str(cdf))]

    def _solve_expected_value_density(self, p: ContinuousProbabilityProblem) -> tuple[ContinuousProbabilityAnswer, list[Step]]:
        x = sp.Symbol("x")
        expr = self._to_expr(p.data["expr"])
        expected_value = float(sp.integrate(x * expr, (x, p.data["lower"], p.data["upper"])))
        answer = self._answer("expected_value", "Computed E[X] from density.", {"expected_value": expected_value}, 0.98)
        return answer, [Step("Integrate x*f(x)", str(expected_value))]

    def _solve_variance_density(self, p: ContinuousProbabilityProblem) -> tuple[ContinuousProbabilityAnswer, list[Step]]:
        x = sp.Symbol("x")
        expr = self._to_expr(p.data["expr"])
        mean = sp.integrate(x * expr, (x, p.data["lower"], p.data["upper"]))
        second_moment = sp.integrate(x**2 * expr, (x, p.data["lower"], p.data["upper"]))
        variance = float(second_moment - mean**2)
        answer = self._answer("variance", "Computed Var(X)=E[X²]-E[X]² from density.", {"mean": float(mean), "variance": variance}, 0.98)
        return answer, [Step("Compute E[X] and E[X²]", str(variance))]

    def _solve_uniform_interval_probability(self, p: ContinuousProbabilityProblem) -> tuple[ContinuousProbabilityAnswer, list[Step]]:
        a, b = self._validate_interval(p.data["a"], p.data["b"])
        lower = max(p.data["lower"], a)
        upper = min(p.data["upper"], b)
        probability = max(0.0, upper - lower) / (b - a)
        answer = self._answer("uniform_interval_probability", "Computed uniform probability over interval.", {"probability": probability}, 0.99)
        return answer, [Step("Use interval overlap length divided by support length", str(probability))]

    def _solve_uniform_mean(self, p: ContinuousProbabilityProblem) -> tuple[ContinuousProbabilityAnswer, list[Step]]:
        a, b = self._validate_interval(p.data["a"], p.data["b"])
        mean = (a + b) / 2
        answer = self._answer("uniform_mean", "Computed uniform distribution mean.", {"mean": mean}, 0.99)
        return answer, [Step("Use (a+b)/2", str(mean))]

    def _solve_uniform_variance(self, p: ContinuousProbabilityProblem) -> tuple[ContinuousProbabilityAnswer, list[Step]]:
        a, b = self._validate_interval(p.data["a"], p.data["b"])
        variance = (b - a) ** 2 / 12
        answer = self._answer("uniform_variance", "Computed uniform distribution variance.", {"variance": variance}, 0.99)
        return answer, [Step("Use (b-a)^2/12", str(variance))]

    def _solve_normal_interval_probability(self, p: ContinuousProbabilityProblem) -> tuple[ContinuousProbabilityAnswer, list[Step]]:
        dist = NormalDist(mu=p.data["mean"], sigma=p.data["sd"])
        probability = dist.cdf(p.data["upper"]) - dist.cdf(p.data["lower"])
        answer = self._answer("normal_interval_probability", "Computed normal interval probability.", {"probability": probability}, 0.99)
        return answer, [Step("Use normal CDF difference", str(probability))]

    def _solve_normal_cdf(self, p: ContinuousProbabilityProblem) -> tuple[ContinuousProbabilityAnswer, list[Step]]:
        dist = NormalDist(mu=p.data["mean"], sigma=p.data["sd"])
        cdf = dist.cdf(p.data["value"])
        answer = self._answer("normal_cdf", "Computed normal CDF.", {"cdf": cdf}, 0.99)
        return answer, [Step("Evaluate normal CDF", str(cdf))]

    def _solve_normal_quantile(self, p: ContinuousProbabilityProblem) -> tuple[ContinuousProbabilityAnswer, list[Step]]:
        probability = self._strict_probability(p.data["probability"], "probability")
        dist = NormalDist(mu=p.data["mean"], sigma=p.data["sd"])
        quantile = dist.inv_cdf(probability)
        answer = self._answer("normal_quantile", "Computed normal quantile.", {"quantile": quantile}, 0.99)
        return answer, [Step("Invert normal CDF", str(quantile))]

    def _solve_z_score(self, p: ContinuousProbabilityProblem) -> tuple[ContinuousProbabilityAnswer, list[Step]]:
        z = (p.data["value"] - p.data["mean"]) / p.data["sd"]
        answer = self._answer("z_score", "Computed z-score.", {"z_score": z}, 0.99)
        return answer, [Step("Use z=(x-mu)/sigma", str(z))]

    def _solve_standard_normal_interval_probability(self, p: ContinuousProbabilityProblem) -> tuple[ContinuousProbabilityAnswer, list[Step]]:
        probability = self.normal.cdf(p.data["upper"]) - self.normal.cdf(p.data["lower"])
        answer = self._answer("standard_normal_probability", "Computed standard normal interval probability.", {"probability": probability}, 0.99)
        return answer, [Step("Use Φ(upper)-Φ(lower)", str(probability))]

    def _solve_exponential_interval_probability(self, p: ContinuousProbabilityProblem) -> tuple[ContinuousProbabilityAnswer, list[Step]]:
        rate = p.data["rate"]
        lower = max(0.0, p.data["lower"])
        upper = max(0.0, p.data["upper"])
        if upper <= lower:
            probability = 0.0
        else:
            probability = (1 - math.exp(-rate * upper)) - (1 - math.exp(-rate * lower))
        answer = self._answer("exponential_interval_probability", "Computed exponential interval probability.", {"probability": probability}, 0.99)
        return answer, [Step("Use F(b)-F(a)", str(probability))]

    def _solve_exponential_survival(self, p: ContinuousProbabilityProblem) -> tuple[ContinuousProbabilityAnswer, list[Step]]:
        survival = math.exp(-p.data["rate"] * p.data["value"])
        answer = self._answer("exponential_survival", "Computed exponential survival probability P(X>x).", {"survival": survival}, 0.99)
        return answer, [Step("Use exp(-lambda*x)", str(survival))]

    def _solve_exponential_mean(self, p: ContinuousProbabilityProblem) -> tuple[ContinuousProbabilityAnswer, list[Step]]:
        mean = 1 / p.data["rate"]
        answer = self._answer("exponential_mean", "Computed exponential mean.", {"mean": mean}, 0.99)
        return answer, [Step("Use 1/lambda", str(mean))]

    def _solve_exponential_variance(self, p: ContinuousProbabilityProblem) -> tuple[ContinuousProbabilityAnswer, list[Step]]:
        variance = 1 / (p.data["rate"] ** 2)
        answer = self._answer("exponential_variance", "Computed exponential variance.", {"variance": variance}, 0.99)
        return answer, [Step("Use 1/lambda^2", str(variance))]

    def _solve_exponential_memoryless(self, p: ContinuousProbabilityProblem) -> tuple[ContinuousProbabilityAnswer, list[Step]]:
        rate = p.data["rate"]
        conditional = math.exp(-rate * p.data["t"])
        answer = self._answer(
            "exponential_memoryless",
            "Computed P(X>s+t | X>s), which equals P(X>t) for exponential distributions.",
            {"conditional_probability": conditional},
            0.99,
        )
        return answer, [Step("Use memoryless property", str(conditional))]

    def _solve_linear_transformation(self, p: ContinuousProbabilityProblem) -> tuple[ContinuousProbabilityAnswer, list[Step]]:
        transformed_mean = p.data["a"] * p.data["mean"] + p.data["b"]
        transformed_variance = (p.data["a"] ** 2) * p.data["variance"]
        answer = self._answer(
            "linear_transformation",
            "Computed mean and variance under Y=aX+b.",
            {"mean": transformed_mean, "variance": transformed_variance},
            0.99,
        )
        return answer, [Step("Use E[aX+b]=aE[X]+b and Var(aX+b)=a²Var(X)", f"mean={transformed_mean}, variance={transformed_variance}")]

    def _expected_value(self, p: ContinuousProbabilityProblem) -> dict[str, Any]:
        d = p.data

        if p.kind == "uniform_interval_probability":
            a, b = self._validate_interval(d["a"], d["b"])
            return {"key": "probability", "value": max(0.0, min(d["upper"], b) - max(d["lower"], a)) / (b - a)}

        if p.kind == "uniform_mean":
            return {"key": "mean", "value": (d["a"] + d["b"]) / 2}

        if p.kind == "uniform_variance":
            return {"key": "variance", "value": (d["b"] - d["a"]) ** 2 / 12}

        if p.kind == "normal_interval_probability":
            dist = NormalDist(mu=d["mean"], sigma=d["sd"])
            return {"key": "probability", "value": dist.cdf(d["upper"]) - dist.cdf(d["lower"])}

        if p.kind == "normal_cdf":
            return {"key": "cdf", "value": NormalDist(mu=d["mean"], sigma=d["sd"]).cdf(d["value"])}

        if p.kind == "normal_quantile":
            return {"key": "quantile", "value": NormalDist(mu=d["mean"], sigma=d["sd"]).inv_cdf(d["probability"])}

        if p.kind == "z_score":
            return {"key": "z_score", "value": (d["value"] - d["mean"]) / d["sd"]}

        if p.kind == "standard_normal_interval_probability":
            return {"key": "probability", "value": self.normal.cdf(d["upper"]) - self.normal.cdf(d["lower"])}

        if p.kind == "exponential_survival":
            return {"key": "survival", "value": math.exp(-d["rate"] * d["value"])}

        if p.kind == "exponential_mean":
            return {"key": "mean", "value": 1 / d["rate"]}

        if p.kind == "exponential_variance":
            return {"key": "variance", "value": 1 / (d["rate"] ** 2)}

        if p.kind == "linear_transformation_mean_variance":
            return {"key": "mean", "value": d["a"] * d["mean"] + d["b"]}

        raise ValueError(f"No verification expected value for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> ContinuousProbabilityAnswer:
        return ContinuousProbabilityAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Random variables are continuous unless stated otherwise.",
                "Densities are interpreted over their declared support.",
                "Probabilities are areas under a density curve.",
                "Normal calculations use the standard library NormalDist implementation.",
                "Exponential distribution is parameterized by rate lambda.",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=["Ask for gamma, beta, chi-square, t, transformations, joint densities, or multivariate continuous probability."],
        )

    def _coerce(self, problem: dict[str, Any]) -> ContinuousProbabilityProblem:
        if isinstance(problem, ContinuousProbabilityProblem):
            return problem
        return ContinuousProbabilityProblem(
            kind=problem["kind"],
            raw_query=problem["raw_query"],
            data=problem.get("data", {}),
        )

    def _to_expr(self, expression: str) -> sp.Expr:
        x = sp.Symbol("x")
        local_dict = {"x": x, "e": sp.E, "E": sp.E, "pi": sp.pi}
        return parse_expr(
            expression.replace("^", "**"),
            local_dict=local_dict,
            transformations=standard_transformations + (implicit_multiplication_application, convert_xor),
            evaluate=True,
        )

    @staticmethod
    def _validate_interval(a: float, b: float) -> tuple[float, float]:
        if b <= a:
            raise ValueError("Interval requires b > a.")
        return a, b

    @staticmethod
    def _probability(value: float, name: str) -> float:
        if value < 0 or value > 1:
            raise ValueError(f"{name} must be between 0 and 1.")
        return value

    @classmethod
    def _strict_probability(cls, value: float, name: str) -> float:
        cls._probability(value, name)
        if value <= 0 or value >= 1:
            raise ValueError(f"{name} must be strictly between 0 and 1.")
        return value

    @staticmethod
    def _positive(value: float, name: str) -> float:
        if value <= 0:
            raise ValueError(f"{name} must be positive.")
        return value

    @staticmethod
    def _nonnegative(value: float, name: str) -> float:
        if value < 0:
            raise ValueError(f"{name} cannot be negative.")
        return value

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(
            query.lower()
            .strip()
            .replace("continuous-probability", "continuous probability")
            .replace("z-score", "z score")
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
    def _extract_positive_number_after(cls, query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        return cls._positive(value, anchors[0])

    @classmethod
    def _extract_nonnegative_number_after(cls, query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        return cls._nonnegative(value, anchors[0])

    @classmethod
    def _extract_probability_after(cls, query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if value > 1 and value <= 100:
            value = value / 100.0
        return cls._probability(value, anchors[0])

    @staticmethod
    def _extract_expression_between(raw: str, start: str, end: str) -> str:
        low = raw.lower()
        start_index = low.find(start.lower())
        end_index = low.find(end.lower(), start_index + len(start))
        if start_index == -1 or end_index == -1 or end_index <= start_index:
            raise ValueError(f"Could not extract expression between {start!r} and {end!r}.")
        return raw[start_index + len(start) : end_index].strip(" :")

    @staticmethod
    def _extract_interval_after(query: str, phrase: str) -> tuple[float, float]:
        idx = query.find(phrase)
        if idx == -1:
            raise ValueError(f"Could not find interval phrase: {phrase}")
        nums = re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", query[idx + len(phrase) :])
        if len(nums) < 2:
            raise ValueError("Expected interval lower and upper values.")
        return float(nums[-2]), float(nums[-1])

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "continuous probability": "continuous_probability",
            "continuous random variable": "continuous_random_variable",
            "probability density": "probability_density_function",
            "density function": "probability_density_function",
            "pdf": "probability_density_function",
            "cdf": "cumulative_distribution_function",
            "cumulative distribution": "cumulative_distribution_function",
            "expected value": "expected_value",
            "variance": "variance",
            "uniform": "uniform_distribution",
            "normal": "normal_distribution",
            "standard normal": "standard_normal_distribution",
            "z score": "z_score",
            "exponential": "exponential_distribution",
            "memoryless": "memoryless_property",
            "quantile": "quantile",
            "linear": "linear_transformation",
        }

        for key, value in mapping.items():
            if key in query:
                return value

        return "continuous_probability"

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-9) -> bool:
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)
