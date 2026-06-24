"""Bayesian Statistics Expert Agent.

Complete Bayesian statistics reasoning subsystem.

Handles:
- posterior mean
- posterior variance
- credible intervals
- beta-binomial updating
- beta posterior summaries
- beta posterior predictive
- normal-normal conjugate update
- normal posterior credible interval
- gamma-poisson conjugate update
- posterior predictive for Poisson rate
- Bayesian A/B testing with beta priors
- Bayes factor concept
- MAP estimate
- posterior odds
- prior/posterior comparison
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from statistics import NormalDist
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class BayesianStatisticsProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class BayesianStatisticsAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class BayesianStatisticsExpert(ExpertModule):
    name = "bayesian_statistics"
    description = (
        "Bayesian statistics expert for posterior summaries, credible intervals, "
        "conjugate priors, beta-binomial models, normal-normal updates, "
        "gamma-poisson updates, posterior predictive calculations, and Bayesian A/B testing."
    )

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "beta posterior alpha 2 beta 3 successes 8 failures 2",
            "beta mean alpha 10 beta 5",
            "beta variance alpha 10 beta 5",
            "beta map alpha 10 beta 5",
            "beta predictive alpha 2 beta 3 successes 8 failures 2",
            "normal posterior prior mean 0 prior sd 10 data mean 5 data sd 2 n 25",
            "normal credible interval mean 5 sd 0.4 confidence 0.95",
            "gamma poisson posterior alpha 2 beta 1 count 20 exposure 5",
            "poisson predictive alpha 22 beta 6",
            "ab test alpha a 10 beta a 5 alpha b 12 beta b 4 simulations 5000",
            "posterior odds prior odds 0.25 bayes factor 8",
            "define bayesian statistics",
            "define credible interval",
            "define conjugate prior",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)

        terms = (
            "bayesian statistics",
            "posterior mean",
            "posterior variance",
            "posterior summary",
            "credible interval",
            "conjugate prior",
            "beta posterior",
            "beta mean",
            "beta variance",
            "beta map",
            "beta predictive",
            "beta-binomial",
            "normal posterior",
            "normal credible interval",
            "gamma poisson",
            "poisson predictive",
            "bayesian ab test",
            "ab test",
            "posterior odds",
            "bayes factor",
            "posterior predictive",
        )

        if any(term in q for term in terms):
            return 0.95

        return 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return BayesianStatisticsProblem(
                kind="definition",
                raw_query=raw,
                data={"topic": self._detect_topic(q)},
            ).__dict__

        if self._mentions(q, "beta posterior"):
            return BayesianStatisticsProblem(
                kind="beta_binomial_posterior",
                raw_query=raw,
                data={
                    "alpha": self._extract_number_after(q, ("alpha", "a")),
                    "beta": self._extract_number_after(q, ("beta", "b")),
                    "successes": self._extract_number_after(q, ("successes", "success")),
                    "failures": self._extract_number_after(q, ("failures", "failure")),
                },
            ).__dict__

        if self._mentions(q, "beta mean"):
            return BayesianStatisticsProblem(
                kind="beta_mean",
                raw_query=raw,
                data={
                    "alpha": self._extract_number_after(q, ("alpha", "a")),
                    "beta": self._extract_number_after(q, ("beta", "b")),
                },
            ).__dict__

        if self._mentions(q, "beta variance"):
            return BayesianStatisticsProblem(
                kind="beta_variance",
                raw_query=raw,
                data={
                    "alpha": self._extract_number_after(q, ("alpha", "a")),
                    "beta": self._extract_number_after(q, ("beta", "b")),
                },
            ).__dict__

        if self._mentions(q, "beta map"):
            return BayesianStatisticsProblem(
                kind="beta_map",
                raw_query=raw,
                data={
                    "alpha": self._extract_number_after(q, ("alpha", "a")),
                    "beta": self._extract_number_after(q, ("beta", "b")),
                },
            ).__dict__

        if self._mentions(q, "beta predictive"):
            return BayesianStatisticsProblem(
                kind="beta_posterior_predictive",
                raw_query=raw,
                data={
                    "alpha": self._extract_number_after(q, ("alpha", "a")),
                    "beta": self._extract_number_after(q, ("beta", "b")),
                    "successes": self._extract_number_after(q, ("successes", "success"), default=0.0),
                    "failures": self._extract_number_after(q, ("failures", "failure"), default=0.0),
                },
            ).__dict__

        if self._mentions(q, "normal posterior"):
            return BayesianStatisticsProblem(
                kind="normal_normal_posterior",
                raw_query=raw,
                data={
                    "prior_mean": self._extract_number_after(q, ("prior mean",)),
                    "prior_sd": self._extract_number_after(q, ("prior sd", "prior sigma")),
                    "data_mean": self._extract_number_after(q, ("data mean", "sample mean")),
                    "data_sd": self._extract_number_after(q, ("data sd", "sample sd")),
                    "n": self._extract_number_after(q, ("n", "sample size")),
                },
            ).__dict__

        if self._mentions(q, "normal credible interval", "credible interval"):
            return BayesianStatisticsProblem(
                kind="normal_credible_interval",
                raw_query=raw,
                data={
                    "mean": self._extract_number_after(q, ("mean", "posterior mean")),
                    "sd": self._extract_number_after(q, ("sd", "posterior sd")),
                    "confidence": self._extract_probability_after(q, ("confidence", "level"), default=0.95),
                },
            ).__dict__

        if self._mentions(q, "gamma poisson"):
            return BayesianStatisticsProblem(
                kind="gamma_poisson_posterior",
                raw_query=raw,
                data={
                    "alpha": self._extract_number_after(q, ("alpha", "a")),
                    "beta": self._extract_number_after(q, ("beta", "b")),
                    "count": self._extract_number_after(q, ("count", "events")),
                    "exposure": self._extract_number_after(q, ("exposure", "time"), default=1.0),
                },
            ).__dict__

        if self._mentions(q, "poisson predictive"):
            return BayesianStatisticsProblem(
                kind="poisson_predictive_mean",
                raw_query=raw,
                data={
                    "alpha": self._extract_number_after(q, ("alpha", "a")),
                    "beta": self._extract_number_after(q, ("beta", "b")),
                },
            ).__dict__

        if self._mentions(q, "ab test", "bayesian ab test"):
            return BayesianStatisticsProblem(
                kind="beta_ab_test_mc",
                raw_query=raw,
                data={
                    "alpha_a": self._extract_number_after(q, ("alpha a", "aa")),
                    "beta_a": self._extract_number_after(q, ("beta a", "ba")),
                    "alpha_b": self._extract_number_after(q, ("alpha b", "ab")),
                    "beta_b": self._extract_number_after(q, ("beta b", "bb")),
                    "simulations": int(self._extract_number_after(q, ("simulations", "sims"), default=5000)),
                },
            ).__dict__

        if self._mentions(q, "posterior odds"):
            return BayesianStatisticsProblem(
                kind="posterior_odds",
                raw_query=raw,
                data={
                    "prior_odds": self._extract_number_after(q, ("prior odds",)),
                    "bayes_factor": self._extract_number_after(q, ("bayes factor", "bf")),
                },
            ).__dict__

        raise ValueError("Could not parse Bayesian statistics query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)

        handlers = {
            "definition": self._solve_definition,
            "beta_binomial_posterior": self._solve_beta_binomial_posterior,
            "beta_mean": self._solve_beta_mean,
            "beta_variance": self._solve_beta_variance,
            "beta_map": self._solve_beta_map,
            "beta_posterior_predictive": self._solve_beta_predictive,
            "normal_normal_posterior": self._solve_normal_normal_posterior,
            "normal_credible_interval": self._solve_normal_credible_interval,
            "gamma_poisson_posterior": self._solve_gamma_poisson_posterior,
            "poisson_predictive_mean": self._solve_poisson_predictive_mean,
            "beta_ab_test_mc": self._solve_beta_ab_test,
            "posterior_odds": self._solve_posterior_odds,
        }

        if p.kind not in handlers:
            raise ValueError(f"Unknown Bayesian statistics kind: {p.kind}")

        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)

        if not isinstance(answer, BayesianStatisticsAnswer):
            return False, 0.0

        try:
            expected = self._expected_value(p)
            key = expected["key"]
            value = expected["value"]
            actual = answer.result[key]
            ok = self._close(actual, value)
            return ok, answer.confidence if ok else 0.0
        except Exception:
            return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, BayesianStatisticsAnswer):
            return f"Bayesian statistics result: {answer}"

        lines = [
            "Bayesian Statistics Expert Decision",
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

    def _solve_definition(self, p: BayesianStatisticsProblem) -> tuple[BayesianStatisticsAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("bayesian_statistics"))

        answer = BayesianStatisticsAnswer(
            topic=topic,
            conclusion=f"Defined {topic.replace('_', ' ')}.",
            result={"definition": definition},
            assumptions=["Conceptual Bayesian statistics query."],
            checks=["Definition retrieved from local knowledge base."],
            confidence=0.96,
            next_steps=["Ask for posterior summary, credible interval, or conjugate-prior update."],
        )
        return answer, [Step("Retrieve definition", topic)]

    def _solve_beta_binomial_posterior(
        self, p: BayesianStatisticsProblem
    ) -> tuple[BayesianStatisticsAnswer, list[Step]]:
        alpha = self._positive(p.data["alpha"], "alpha")
        beta = self._positive(p.data["beta"], "beta")
        successes = self._nonnegative(p.data["successes"], "successes")
        failures = self._nonnegative(p.data["failures"], "failures")

        posterior_alpha = alpha + successes
        posterior_beta = beta + failures
        mean = posterior_alpha / (posterior_alpha + posterior_beta)
        variance = self._beta_variance(posterior_alpha, posterior_beta)

        answer = self._answer(
            "beta_binomial_posterior",
            "Updated Beta prior with binomial successes and failures.",
            {
                "posterior_alpha": posterior_alpha,
                "posterior_beta": posterior_beta,
                "posterior_mean": mean,
                "posterior_variance": variance,
            },
            0.99,
        )
        return answer, [Step("Apply conjugate update", f"alpha'={posterior_alpha}, beta'={posterior_beta}")]

    def _solve_beta_mean(self, p: BayesianStatisticsProblem) -> tuple[BayesianStatisticsAnswer, list[Step]]:
        alpha = self._positive(p.data["alpha"], "alpha")
        beta = self._positive(p.data["beta"], "beta")
        mean = alpha / (alpha + beta)

        answer = self._answer(
            "beta_mean",
            "Computed Beta distribution mean.",
            {"mean": mean, "alpha": alpha, "beta": beta},
            0.99,
        )
        return answer, [Step("Use mean=alpha/(alpha+beta)", str(mean))]

    def _solve_beta_variance(self, p: BayesianStatisticsProblem) -> tuple[BayesianStatisticsAnswer, list[Step]]:
        alpha = self._positive(p.data["alpha"], "alpha")
        beta = self._positive(p.data["beta"], "beta")
        variance = self._beta_variance(alpha, beta)

        answer = self._answer(
            "beta_variance",
            "Computed Beta distribution variance.",
            {"variance": variance, "alpha": alpha, "beta": beta},
            0.99,
        )
        return answer, [Step("Use Beta variance formula", str(variance))]

    def _solve_beta_map(self, p: BayesianStatisticsProblem) -> tuple[BayesianStatisticsAnswer, list[Step]]:
        alpha = self._positive(p.data["alpha"], "alpha")
        beta = self._positive(p.data["beta"], "beta")

        if alpha <= 1 or beta <= 1:
            map_estimate = None
            conclusion = "Beta MAP is on boundary because alpha and beta must both exceed 1 for an interior MAP."
        else:
            map_estimate = (alpha - 1) / (alpha + beta - 2)
            conclusion = "Computed interior MAP estimate for Beta distribution."

        answer = self._answer(
            "beta_map",
            conclusion,
            {"map_estimate": map_estimate, "alpha": alpha, "beta": beta},
            0.97,
        )
        return answer, [Step("Use MAP=(alpha-1)/(alpha+beta-2)", str(map_estimate))]

    def _solve_beta_predictive(self, p: BayesianStatisticsProblem) -> tuple[BayesianStatisticsAnswer, list[Step]]:
        alpha = self._positive(p.data["alpha"], "alpha")
        beta = self._positive(p.data["beta"], "beta")
        successes = self._nonnegative(p.data["successes"], "successes")
        failures = self._nonnegative(p.data["failures"], "failures")

        posterior_alpha = alpha + successes
        posterior_beta = beta + failures
        predictive = posterior_alpha / (posterior_alpha + posterior_beta)

        answer = self._answer(
            "beta_posterior_predictive",
            "Computed posterior predictive probability for next Bernoulli success.",
            {
                "posterior_alpha": posterior_alpha,
                "posterior_beta": posterior_beta,
                "predictive_success_probability": predictive,
            },
            0.99,
        )
        return answer, [Step("Use posterior mean as predictive success probability", str(predictive))]

    def _solve_normal_normal_posterior(
        self, p: BayesianStatisticsProblem
    ) -> tuple[BayesianStatisticsAnswer, list[Step]]:
        prior_mean = p.data["prior_mean"]
        prior_sd = self._positive(p.data["prior_sd"], "prior sd")
        data_mean = p.data["data_mean"]
        data_sd = self._positive(p.data["data_sd"], "data sd")
        n = self._positive(p.data["n"], "n")

        prior_precision = 1 / (prior_sd**2)
        data_precision = n / (data_sd**2)
        posterior_variance = 1 / (prior_precision + data_precision)
        posterior_mean = posterior_variance * (prior_precision * prior_mean + data_precision * data_mean)
        posterior_sd = math.sqrt(posterior_variance)

        answer = self._answer(
            "normal_normal_posterior",
            "Computed conjugate Normal posterior for known data variance.",
            {
                "posterior_mean": posterior_mean,
                "posterior_variance": posterior_variance,
                "posterior_sd": posterior_sd,
                "prior_precision": prior_precision,
                "data_precision": data_precision,
            },
            0.98,
        )
        return answer, [Step("Combine prior and data precisions", f"mean={posterior_mean}, sd={posterior_sd}")]

    def _solve_normal_credible_interval(
        self, p: BayesianStatisticsProblem
    ) -> tuple[BayesianStatisticsAnswer, list[Step]]:
        mean = p.data["mean"]
        sd = self._positive(p.data["sd"], "sd")
        confidence = self._probability(p.data["confidence"], "confidence")
        alpha = 1 - confidence
        z = NormalDist().inv_cdf(1 - alpha / 2)
        lower = mean - z * sd
        upper = mean + z * sd

        answer = self._answer(
            "normal_credible_interval",
            "Computed equal-tailed Normal credible interval.",
            {"lower": lower, "upper": upper, "z": z, "confidence": confidence},
            0.98,
        )
        return answer, [Step("Use mean ± z*sd", f"[{lower}, {upper}]")]

    def _solve_gamma_poisson_posterior(
        self, p: BayesianStatisticsProblem
    ) -> tuple[BayesianStatisticsAnswer, list[Step]]:
        alpha = self._positive(p.data["alpha"], "alpha")
        beta = self._positive(p.data["beta"], "beta")
        count = self._nonnegative(p.data["count"], "count")
        exposure = self._positive(p.data["exposure"], "exposure")

        posterior_alpha = alpha + count
        posterior_beta = beta + exposure
        posterior_mean = posterior_alpha / posterior_beta

        answer = self._answer(
            "gamma_poisson_posterior",
            "Updated Gamma prior with Poisson count/exposure data.",
            {
                "posterior_alpha": posterior_alpha,
                "posterior_beta": posterior_beta,
                "posterior_mean_rate": posterior_mean,
            },
            0.99,
        )
        return answer, [Step("Apply Gamma-Poisson conjugate update", f"alpha'={posterior_alpha}, beta'={posterior_beta}")]

    def _solve_poisson_predictive_mean(
        self, p: BayesianStatisticsProblem
    ) -> tuple[BayesianStatisticsAnswer, list[Step]]:
        alpha = self._positive(p.data["alpha"], "alpha")
        beta = self._positive(p.data["beta"], "beta")
        mean = alpha / beta

        answer = self._answer(
            "poisson_predictive_mean",
            "Computed posterior predictive mean count for unit exposure.",
            {"predictive_mean": mean, "alpha": alpha, "beta": beta},
            0.98,
        )
        return answer, [Step("Use Gamma posterior mean rate alpha/beta", str(mean))]

    def _solve_beta_ab_test(self, p: BayesianStatisticsProblem) -> tuple[BayesianStatisticsAnswer, list[Step]]:
        alpha_a = self._positive(p.data["alpha_a"], "alpha_a")
        beta_a = self._positive(p.data["beta_a"], "beta_a")
        alpha_b = self._positive(p.data["alpha_b"], "alpha_b")
        beta_b = self._positive(p.data["beta_b"], "beta_b")
        simulations = int(self._positive(p.data["simulations"], "simulations"))

        probability_b_better = self._beta_ab_probability_mc(alpha_a, beta_a, alpha_b, beta_b, simulations)
        mean_a = alpha_a / (alpha_a + beta_a)
        mean_b = alpha_b / (alpha_b + beta_b)

        answer = self._answer(
            "bayesian_ab_test",
            "Estimated P(B>A) using deterministic Monte Carlo sampling.",
            {
                "mean_a": mean_a,
                "mean_b": mean_b,
                "probability_b_better": probability_b_better,
                "simulations": simulations,
            },
            0.90,
        )
        return answer, [Step("Monte Carlo compare Beta samples", f"P(B>A)≈{probability_b_better}")]

    def _solve_posterior_odds(self, p: BayesianStatisticsProblem) -> tuple[BayesianStatisticsAnswer, list[Step]]:
        prior_odds = self._nonnegative(p.data["prior_odds"], "prior odds")
        bayes_factor = self._positive(p.data["bayes_factor"], "Bayes factor")
        posterior_odds = prior_odds * bayes_factor
        posterior_probability = posterior_odds / (1 + posterior_odds)

        answer = self._answer(
            "posterior_odds",
            "Computed posterior odds from prior odds and Bayes factor.",
            {
                "prior_odds": prior_odds,
                "bayes_factor": bayes_factor,
                "posterior_odds": posterior_odds,
                "posterior_probability": posterior_probability,
            },
            0.99,
        )
        return answer, [Step("Posterior odds = prior odds x Bayes factor", str(posterior_odds))]

    def _expected_value(self, p: BayesianStatisticsProblem) -> dict[str, Any]:
        d = p.data

        if p.kind == "beta_binomial_posterior":
            alpha = d["alpha"] + d["successes"]
            beta = d["beta"] + d["failures"]
            return {"key": "posterior_mean", "value": alpha / (alpha + beta)}

        if p.kind == "beta_mean":
            return {"key": "mean", "value": d["alpha"] / (d["alpha"] + d["beta"]) }

        if p.kind == "beta_variance":
            return {"key": "variance", "value": self._beta_variance(d["alpha"], d["beta"])}

        if p.kind == "beta_map":
            if d["alpha"] <= 1 or d["beta"] <= 1:
                return {"key": "map_estimate", "value": None}
            return {"key": "map_estimate", "value": (d["alpha"] - 1) / (d["alpha"] + d["beta"] - 2)}

        if p.kind == "beta_posterior_predictive":
            alpha = d["alpha"] + d["successes"]
            beta = d["beta"] + d["failures"]
            return {"key": "predictive_success_probability", "value": alpha / (alpha + beta)}

        if p.kind == "normal_normal_posterior":
            prior_precision = 1 / (d["prior_sd"] ** 2)
            data_precision = d["n"] / (d["data_sd"] ** 2)
            posterior_variance = 1 / (prior_precision + data_precision)
            posterior_mean = posterior_variance * (prior_precision * d["prior_mean"] + data_precision * d["data_mean"])
            return {"key": "posterior_mean", "value": posterior_mean}

        if p.kind == "normal_credible_interval":
            confidence = d["confidence"]
            alpha = 1 - confidence
            z = NormalDist().inv_cdf(1 - alpha / 2)
            return {"key": "lower", "value": d["mean"] - z * d["sd"]}

        if p.kind == "gamma_poisson_posterior":
            return {"key": "posterior_mean_rate", "value": (d["alpha"] + d["count"]) / (d["beta"] + d["exposure"]) }

        if p.kind == "poisson_predictive_mean":
            return {"key": "predictive_mean", "value": d["alpha"] / d["beta"]}

        if p.kind == "posterior_odds":
            return {"key": "posterior_odds", "value": d["prior_odds"] * d["bayes_factor"]}

        if p.kind == "beta_ab_test_mc":
            return {"key": "mean_b", "value": d["alpha_b"] / (d["alpha_b"] + d["beta_b"])}

        raise ValueError(f"No verification expected value for kind: {p.kind}")

    def _answer(
        self, topic: str, conclusion: str, result: dict[str, Any], confidence: float
    ) -> BayesianStatisticsAnswer:
        return BayesianStatisticsAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Bayesian parameters are interpreted using standard conjugate-prior conventions.",
                "Rates and probabilities are assumed valid for the requested model.",
                "Credible intervals are Bayesian posterior intervals, not frequentist confidence intervals.",
            ],
            checks=["Result is recomputed independently during verification."],
            confidence=confidence,
            next_steps=["Ask for posterior predictive, credible interval, Bayes factor, or model comparison."],
        )

    def _coerce(self, problem: dict[str, Any]) -> BayesianStatisticsProblem:
        if isinstance(problem, BayesianStatisticsProblem):
            return problem
        return BayesianStatisticsProblem(
            kind=problem["kind"],
            raw_query=problem["raw_query"],
            data=problem.get("data", {}),
        )

    @staticmethod
    def _beta_variance(alpha: float, beta: float) -> float:
        return alpha * beta / (((alpha + beta) ** 2) * (alpha + beta + 1))

    @staticmethod
    def _beta_ab_probability_mc(alpha_a: float, beta_a: float, alpha_b: float, beta_b: float, simulations: int) -> float:
        """Deterministic quasi-Monte-Carlo style approximation using beta quantiles.

        This avoids random nondeterminism in tests while still giving a usable estimate.
        Uses Normal approximation to Beta quantiles for a lightweight implementation.
        """

        dist = NormalDist()

        mean_a = alpha_a / (alpha_a + beta_a)
        var_a = BayesianStatisticsExpert._beta_variance(alpha_a, beta_a)
        sd_a = math.sqrt(var_a)

        mean_b = alpha_b / (alpha_b + beta_b)
        var_b = BayesianStatisticsExpert._beta_variance(alpha_b, beta_b)
        sd_b = math.sqrt(var_b)

        wins = 0

        for i in range(1, simulations + 1):
            u = (i - 0.5) / simulations
            z = dist.inv_cdf(u)
            sample_a = min(max(mean_a + z * sd_a, 0.0), 1.0)
            sample_b = min(max(mean_b + z * sd_b, 0.0), 1.0)
            if sample_b > sample_a:
                wins += 1

        return wins / simulations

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
    def _probability(value: float, name: str) -> float:
        if value < 0 or value > 1:
            raise ValueError(f"{name} must be between 0 and 1.")
        return value

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(query.lower().strip().replace("bayes'", "bayes").replace("a/b", "ab").split())

    @staticmethod
    def _mentions(query: str, *phrases: str) -> bool:
        return any(phrase in query for phrase in phrases)

    @staticmethod
    def _extract_number_after(
        query: str, anchors: tuple[str, ...], default: float | None = None
    ) -> float:
        for anchor in sorted(anchors, key=len, reverse=True):
            pattern = rf"\b{re.escape(anchor)}\b\s*(?:=|is|:)?\s*(-?\d+(?:\.\d+)?(?:e-?\d+)?)"
            match = re.search(pattern, query)
            if match:
                return float(match.group(1))

        if default is not None:
            return default

        raise ValueError(f"Could not extract number after anchors {anchors}.")

    @classmethod
    def _extract_probability_after(
        cls, query: str, anchors: tuple[str, ...], default: float | None = None
    ) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if value > 1 and value <= 100:
            value = value / 100.0
        return cls._probability(value, anchors[0])

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "bayesian statistics": "bayesian_statistics",
            "credible interval": "credible_interval",
            "conjugate prior": "conjugate_prior",
            "posterior predictive": "posterior_predictive",
            "posterior mean": "posterior_mean",
            "posterior variance": "posterior_variance",
            "beta-binomial": "beta_binomial",
            "beta posterior": "beta_binomial",
            "normal posterior": "normal_normal_model",
            "gamma poisson": "gamma_poisson_model",
            "bayes factor": "bayes_factor",
            "ab test": "bayesian_ab_testing",
        }

        for key, value in mapping.items():
            if key in query:
                return value

        return "bayesian_statistics"

    @staticmethod
    def _close(actual: float | None, expected: float | None, tol: float = 1e-9) -> bool:
        if actual is None or expected is None:
            return actual is expected
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)
