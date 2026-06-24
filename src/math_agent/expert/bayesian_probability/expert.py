"""Bayesian Probability Expert Agent.

Complete Bayesian probability reasoning subsystem.

Handles:
- Bayes theorem
- conditional probability
- posterior probability
- prior / likelihood / evidence
- diagnostic testing
- sensitivity / specificity
- false positive and false negative rates
- odds form of Bayes theorem
- Bayes factor
- likelihood ratio
- sequential Bayesian updating
- binary hypothesis updates
- beta-binomial posterior
- predictive probability
- MAP estimate for beta posterior
- expected posterior probability
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class BayesianProbabilityProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class BayesianProbabilityAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class BayesianProbabilityExpert(ExpertModule):
    name = "bayesian_probability"
    description = (
        "Bayesian probability expert for Bayes theorem, posterior probability, "
        "priors, likelihoods, evidence, diagnostic testing, odds updates, "
        "Bayes factors, likelihood ratios, beta-binomial updating, and predictive probability."
    )

    EPSILON = 1e-12

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "bayes prior 0.01 likelihood 0.99 false positive 0.05",
            "posterior prior 0.2 likelihood 0.8 evidence 0.5",
            "conditional probability intersection 0.12 given 0.3",
            "diagnostic test prevalence 0.01 sensitivity 0.99 specificity 0.95",
            "odds update prior 0.2 likelihood ratio 5",
            "bayes factor prior odds 0.25 bayes factor 10",
            "likelihood ratio sensitivity 0.99 false positive 0.05",
            "sequential update prior 0.1 likelihood ratios 3 2 0.5",
            "beta posterior alpha 2 beta 3 successes 8 failures 2",
            "beta predictive alpha 2 beta 3 successes 8 failures 2",
            "map beta alpha 10 beta 5",
            "posterior odds prior odds 0.25 likelihood ratio 4",
            "define bayesian probability",
            "define prior",
            "define likelihood",
            "define posterior",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)

        terms = (
            "bayesian probability",
            "bayes",
            "bayes theorem",
            "bayesian",
            "posterior",
            "prior",
            "likelihood",
            "evidence",
            "conditional probability",
            "diagnostic test",
            "prevalence",
            "sensitivity",
            "specificity",
            "false positive",
            "false negative",
            "odds update",
            "posterior odds",
            "prior odds",
            "bayes factor",
            "likelihood ratio",
            "sequential update",
            "beta posterior",
            "beta-binomial",
            "beta predictive",
            "map beta",
        )

        if any(term in q for term in terms):
            return 0.95

        return 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return BayesianProbabilityProblem(
                kind="definition",
                raw_query=raw,
                data={"topic": self._detect_topic(q)},
            ).__dict__

        if self._mentions(q, "diagnostic test"):
            return BayesianProbabilityProblem(
                kind="diagnostic_test_posterior",
                raw_query=raw,
                data={
                    "prevalence": self._extract_probability_after(q, ("prevalence", "prior")),
                    "sensitivity": self._extract_probability_after(q, ("sensitivity", "true positive")),
                    "specificity": self._extract_probability_after(q, ("specificity", "true negative")),
                },
            ).__dict__

        if self._mentions(q, "bayes") and self._mentions(q, "false positive"):
            return BayesianProbabilityProblem(
                kind="bayes_binary_positive_test",
                raw_query=raw,
                data={
                    "prior": self._extract_probability_after(q, ("prior",)),
                    "likelihood": self._extract_probability_after(q, ("likelihood", "sensitivity")),
                    "false_positive": self._extract_probability_after(q, ("false positive", "fp")),
                },
            ).__dict__

        if self._mentions(q, "posterior") and self._mentions(q, "evidence"):
            return BayesianProbabilityProblem(
                kind="posterior_from_evidence",
                raw_query=raw,
                data={
                    "prior": self._extract_probability_after(q, ("prior",)),
                    "likelihood": self._extract_probability_after(q, ("likelihood",)),
                    "evidence": self._extract_probability_after(q, ("evidence",)),
                },
            ).__dict__

        if self._mentions(q, "conditional probability"):
            return BayesianProbabilityProblem(
                kind="conditional_probability",
                raw_query=raw,
                data={
                    "intersection": self._extract_probability_after(q, ("intersection", "joint")),
                    "given": self._extract_probability_after(q, ("given", "condition")),
                },
            ).__dict__

        if self._mentions(q, "likelihood ratio") and self._mentions(q, "sensitivity"):
            return BayesianProbabilityProblem(
                kind="likelihood_ratio_positive",
                raw_query=raw,
                data={
                    "sensitivity": self._extract_probability_after(q, ("sensitivity",)),
                    "false_positive": self._extract_probability_after(q, ("false positive", "fp")),
                },
            ).__dict__

        if self._mentions(q, "odds update"):
            return BayesianProbabilityProblem(
                kind="probability_odds_update",
                raw_query=raw,
                data={
                    "prior": self._extract_probability_after(q, ("prior",)),
                    "likelihood_ratio": self._extract_number_after(q, ("likelihood ratio", "lr")),
                },
            ).__dict__

        if self._mentions(q, "posterior odds"):
            return BayesianProbabilityProblem(
                kind="posterior_odds_from_prior_odds",
                raw_query=raw,
                data={
                    "prior_odds": self._extract_number_after(q, ("prior odds",)),
                    "likelihood_ratio": self._extract_number_after(q, ("likelihood ratio", "lr")),
                },
            ).__dict__

        if self._mentions(q, "bayes factor"):
            return BayesianProbabilityProblem(
                kind="bayes_factor_update",
                raw_query=raw,
                data={
                    "prior_odds": self._extract_number_after(q, ("prior odds",)),
                    "bayes_factor": self._extract_number_after(q, ("bayes factor", "bf")),
                },
            ).__dict__

        if self._mentions(q, "sequential update"):
            prior = self._extract_probability_after(q, ("prior",))
            likelihood_ratios = self._extract_numbers_after_phrase(q, "likelihood ratios")
            return BayesianProbabilityProblem(
                kind="sequential_likelihood_ratio_update",
                raw_query=raw,
                data={"prior": prior, "likelihood_ratios": likelihood_ratios},
            ).__dict__

        if self._mentions(q, "beta posterior"):
            return BayesianProbabilityProblem(
                kind="beta_posterior",
                raw_query=raw,
                data={
                    "alpha": self._extract_number_after(q, ("alpha", "a")),
                    "beta": self._extract_number_after(q, ("beta", "b")),
                    "successes": self._extract_number_after(q, ("successes", "success")),
                    "failures": self._extract_number_after(q, ("failures", "failure")),
                },
            ).__dict__

        if self._mentions(q, "beta predictive"):
            return BayesianProbabilityProblem(
                kind="beta_predictive_probability",
                raw_query=raw,
                data={
                    "alpha": self._extract_number_after(q, ("alpha", "a")),
                    "beta": self._extract_number_after(q, ("beta", "b")),
                    "successes": self._extract_number_after(q, ("successes", "success")),
                    "failures": self._extract_number_after(q, ("failures", "failure")),
                },
            ).__dict__

        if self._mentions(q, "map beta"):
            return BayesianProbabilityProblem(
                kind="beta_map_estimate",
                raw_query=raw,
                data={
                    "alpha": self._extract_number_after(q, ("alpha", "a")),
                    "beta": self._extract_number_after(q, ("beta", "b")),
                },
            ).__dict__

        raise ValueError("Could not parse Bayesian probability query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)

        handlers = {
            "definition": self._solve_definition,
            "posterior_from_evidence": self._solve_posterior_from_evidence,
            "bayes_binary_positive_test": self._solve_bayes_binary_positive_test,
            "diagnostic_test_posterior": self._solve_diagnostic_test,
            "conditional_probability": self._solve_conditional_probability,
            "likelihood_ratio_positive": self._solve_likelihood_ratio_positive,
            "probability_odds_update": self._solve_probability_odds_update,
            "posterior_odds_from_prior_odds": self._solve_posterior_odds,
            "bayes_factor_update": self._solve_bayes_factor_update,
            "sequential_likelihood_ratio_update": self._solve_sequential_update,
            "beta_posterior": self._solve_beta_posterior,
            "beta_predictive_probability": self._solve_beta_predictive,
            "beta_map_estimate": self._solve_beta_map,
        }

        if p.kind not in handlers:
            raise ValueError(f"Unknown Bayesian probability kind: {p.kind}")

        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)

        if not isinstance(answer, BayesianProbabilityAnswer):
            return False, 0.0

        try:
            expected = self._expected_value(p)
            key = expected["key"]
            value = expected["value"]
            ok = self._close(answer.result[key], value)
            return ok, answer.confidence if ok else 0.0
        except Exception:
            return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, BayesianProbabilityAnswer):
            return f"Bayesian probability result: {answer}"

        lines = [
            "Bayesian Probability Expert Decision",
            "------------------------------------",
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

    def _solve_definition(self, p: BayesianProbabilityProblem) -> tuple[BayesianProbabilityAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("bayesian_probability"))

        answer = BayesianProbabilityAnswer(
            topic=topic,
            conclusion=f"Defined {topic.replace('_', ' ')}.",
            result={"definition": definition},
            assumptions=["Conceptual Bayesian probability query."],
            checks=["Definition retrieved from local knowledge base."],
            confidence=0.96,
            next_steps=["Ask for Bayes theorem, diagnostic testing, posterior odds, or beta-binomial update."],
        )
        return answer, [Step("Retrieve definition", topic)]

    def _solve_posterior_from_evidence(
        self, p: BayesianProbabilityProblem
    ) -> tuple[BayesianProbabilityAnswer, list[Step]]:
        prior = self._probability(p.data["prior"], "prior")
        likelihood = self._probability(p.data["likelihood"], "likelihood")
        evidence = self._positive(p.data["evidence"], "evidence")
        posterior = likelihood * prior / evidence

        answer = self._answer(
            "posterior_probability",
            "Computed posterior probability using Bayes theorem.",
            {"posterior": posterior, "prior": prior, "likelihood": likelihood, "evidence": evidence},
            0.99,
        )
        return answer, [Step("Apply Bayes theorem", f"P(H|E)=P(E|H)P(H)/P(E)={posterior}")]

    def _solve_bayes_binary_positive_test(
        self, p: BayesianProbabilityProblem
    ) -> tuple[BayesianProbabilityAnswer, list[Step]]:
        prior = self._probability(p.data["prior"], "prior")
        sensitivity = self._probability(p.data["likelihood"], "likelihood/sensitivity")
        false_positive = self._probability(p.data["false_positive"], "false positive rate")

        evidence = sensitivity * prior + false_positive * (1 - prior)
        posterior = sensitivity * prior / evidence

        answer = self._answer(
            "bayes_binary_positive_test",
            "Computed posterior probability after a positive test.",
            {
                "posterior": posterior,
                "evidence": evidence,
                "prior": prior,
                "sensitivity": sensitivity,
                "false_positive": false_positive,
            },
            0.99,
        )
        return answer, [Step("Compute total positive evidence", str(evidence)), Step("Apply Bayes", str(posterior))]

    def _solve_diagnostic_test(self, p: BayesianProbabilityProblem) -> tuple[BayesianProbabilityAnswer, list[Step]]:
        prevalence = self._probability(p.data["prevalence"], "prevalence")
        sensitivity = self._probability(p.data["sensitivity"], "sensitivity")
        specificity = self._probability(p.data["specificity"], "specificity")
        false_positive = 1 - specificity

        evidence_positive = sensitivity * prevalence + false_positive * (1 - prevalence)
        posterior_positive = sensitivity * prevalence / evidence_positive

        false_negative = 1 - sensitivity
        evidence_negative = false_negative * prevalence + specificity * (1 - prevalence)
        posterior_given_negative = false_negative * prevalence / evidence_negative

        answer = self._answer(
            "diagnostic_testing",
            "Computed positive and negative diagnostic posteriors.",
            {
                "posterior_given_positive": posterior_positive,
                "posterior_given_negative": posterior_given_negative,
                "false_positive_rate": false_positive,
                "false_negative_rate": false_negative,
                "evidence_positive": evidence_positive,
                "evidence_negative": evidence_negative,
            },
            0.99,
        )
        return answer, [
            Step("Compute positive evidence", str(evidence_positive)),
            Step("Compute posterior given positive", str(posterior_positive)),
            Step("Compute posterior given negative", str(posterior_given_negative)),
        ]

    def _solve_conditional_probability(
        self, p: BayesianProbabilityProblem
    ) -> tuple[BayesianProbabilityAnswer, list[Step]]:
        intersection = self._probability(p.data["intersection"], "intersection probability")
        given = self._positive(p.data["given"], "given probability")
        conditional = intersection / given

        answer = self._answer(
            "conditional_probability",
            "Computed conditional probability P(A|B)=P(A∩B)/P(B).",
            {"conditional_probability": conditional, "intersection": intersection, "given": given},
            0.99,
        )
        return answer, [Step("Apply conditional probability", str(conditional))]

    def _solve_likelihood_ratio_positive(
        self, p: BayesianProbabilityProblem
    ) -> tuple[BayesianProbabilityAnswer, list[Step]]:
        sensitivity = self._probability(p.data["sensitivity"], "sensitivity")
        false_positive = self._positive(p.data["false_positive"], "false positive rate")
        likelihood_ratio = sensitivity / false_positive

        answer = self._answer(
            "likelihood_ratio",
            "Computed positive likelihood ratio.",
            {"likelihood_ratio": likelihood_ratio, "sensitivity": sensitivity, "false_positive": false_positive},
            0.99,
        )
        return answer, [Step("Compute LR+ = sensitivity / false positive rate", str(likelihood_ratio))]

    def _solve_probability_odds_update(
        self, p: BayesianProbabilityProblem
    ) -> tuple[BayesianProbabilityAnswer, list[Step]]:
        prior = self._probability(p.data["prior"], "prior")
        lr = self._positive(p.data["likelihood_ratio"], "likelihood ratio")
        prior_odds = self._probability_to_odds(prior)
        posterior_odds = prior_odds * lr
        posterior = self._odds_to_probability(posterior_odds)

        answer = self._answer(
            "odds_update",
            "Updated probability using likelihood-ratio odds form.",
            {
                "prior": prior,
                "prior_odds": prior_odds,
                "likelihood_ratio": lr,
                "posterior_odds": posterior_odds,
                "posterior": posterior,
            },
            0.99,
        )
        return answer, [
            Step("Convert prior to odds", str(prior_odds)),
            Step("Multiply by LR", str(posterior_odds)),
            Step("Convert back to probability", str(posterior)),
        ]

    def _solve_posterior_odds(self, p: BayesianProbabilityProblem) -> tuple[BayesianProbabilityAnswer, list[Step]]:
        prior_odds = self._nonnegative(p.data["prior_odds"], "prior odds")
        lr = self._positive(p.data["likelihood_ratio"], "likelihood ratio")
        posterior_odds = prior_odds * lr
        posterior = self._odds_to_probability(posterior_odds)

        answer = self._answer(
            "posterior_odds",
            "Computed posterior odds and posterior probability.",
            {
                "prior_odds": prior_odds,
                "likelihood_ratio": lr,
                "posterior_odds": posterior_odds,
                "posterior": posterior,
            },
            0.99,
        )
        return answer, [Step("Posterior odds = prior odds x LR", str(posterior_odds))]

    def _solve_bayes_factor_update(
        self, p: BayesianProbabilityProblem
    ) -> tuple[BayesianProbabilityAnswer, list[Step]]:
        prior_odds = self._nonnegative(p.data["prior_odds"], "prior odds")
        bf = self._positive(p.data["bayes_factor"], "Bayes factor")
        posterior_odds = prior_odds * bf
        posterior = self._odds_to_probability(posterior_odds)

        answer = self._answer(
            "bayes_factor_update",
            "Updated odds using Bayes factor.",
            {
                "prior_odds": prior_odds,
                "bayes_factor": bf,
                "posterior_odds": posterior_odds,
                "posterior": posterior,
            },
            0.98,
        )
        return answer, [Step("Posterior odds = prior odds x Bayes factor", str(posterior_odds))]

    def _solve_sequential_update(self, p: BayesianProbabilityProblem) -> tuple[BayesianProbabilityAnswer, list[Step]]:
        prior = self._probability(p.data["prior"], "prior")
        lrs = [self._positive(value, "likelihood ratio") for value in p.data["likelihood_ratios"]]

        odds = self._probability_to_odds(prior)
        trace = [{"step": 0, "odds": odds, "probability": prior}]

        for index, lr in enumerate(lrs, 1):
            odds *= lr
            trace.append(
                {"step": index, "likelihood_ratio": lr, "odds": odds, "probability": self._odds_to_probability(odds)}
            )

        posterior = self._odds_to_probability(odds)

        answer = self._answer(
            "sequential_bayesian_update",
            "Applied sequential likelihood-ratio updates.",
            {
                "prior": prior,
                "likelihood_ratios": lrs,
                "posterior_odds": odds,
                "posterior": posterior,
                "trace": trace,
            },
            0.98,
        )
        return answer, [Step("Apply likelihood ratios in sequence", str(trace))]

    def _solve_beta_posterior(self, p: BayesianProbabilityProblem) -> tuple[BayesianProbabilityAnswer, list[Step]]:
        alpha = self._positive(p.data["alpha"], "alpha")
        beta = self._positive(p.data["beta"], "beta")
        successes = self._nonnegative(p.data["successes"], "successes")
        failures = self._nonnegative(p.data["failures"], "failures")

        posterior_alpha = alpha + successes
        posterior_beta = beta + failures
        posterior_mean = posterior_alpha / (posterior_alpha + posterior_beta)

        answer = self._answer(
            "beta_posterior",
            "Updated Beta prior with Bernoulli/binomial observations.",
            {
                "posterior_alpha": posterior_alpha,
                "posterior_beta": posterior_beta,
                "posterior_mean": posterior_mean,
            },
            0.99,
        )
        return answer, [Step("Update alpha and beta", f"alpha'={posterior_alpha}, beta'={posterior_beta}")]

    def _solve_beta_predictive(self, p: BayesianProbabilityProblem) -> tuple[BayesianProbabilityAnswer, list[Step]]:
        alpha = self._positive(p.data["alpha"], "alpha")
        beta = self._positive(p.data["beta"], "beta")
        successes = self._nonnegative(p.data["successes"], "successes")
        failures = self._nonnegative(p.data["failures"], "failures")

        posterior_alpha = alpha + successes
        posterior_beta = beta + failures
        predictive_success = posterior_alpha / (posterior_alpha + posterior_beta)

        answer = self._answer(
            "beta_predictive_probability",
            "Computed posterior predictive probability of next success.",
            {
                "posterior_alpha": posterior_alpha,
                "posterior_beta": posterior_beta,
                "predictive_success_probability": predictive_success,
            },
            0.99,
        )
        return answer, [Step("Posterior predictive mean", str(predictive_success))]

    def _solve_beta_map(self, p: BayesianProbabilityProblem) -> tuple[BayesianProbabilityAnswer, list[Step]]:
        alpha = self._positive(p.data["alpha"], "alpha")
        beta = self._positive(p.data["beta"], "beta")

        if alpha <= 1 or beta <= 1:
            map_estimate = None
            conclusion = "MAP is on boundary because alpha and beta must both exceed 1 for interior MAP."
        else:
            map_estimate = (alpha - 1) / (alpha + beta - 2)
            conclusion = "Computed interior MAP estimate for Beta distribution."

        answer = self._answer(
            "beta_map_estimate",
            conclusion,
            {"alpha": alpha, "beta": beta, "map_estimate": map_estimate},
            0.97,
        )
        return answer, [Step("Apply Beta MAP formula", str(map_estimate))]

    def _expected_value(self, p: BayesianProbabilityProblem) -> dict[str, Any]:
        d = p.data

        if p.kind == "posterior_from_evidence":
            return {"key": "posterior", "value": d["likelihood"] * d["prior"] / d["evidence"]}

        if p.kind == "bayes_binary_positive_test":
            evidence = d["likelihood"] * d["prior"] + d["false_positive"] * (1 - d["prior"])
            return {"key": "posterior", "value": d["likelihood"] * d["prior"] / evidence}

        if p.kind == "diagnostic_test_posterior":
            fp = 1 - d["specificity"]
            evidence = d["sensitivity"] * d["prevalence"] + fp * (1 - d["prevalence"])
            return {"key": "posterior_given_positive", "value": d["sensitivity"] * d["prevalence"] / evidence}

        if p.kind == "conditional_probability":
            return {"key": "conditional_probability", "value": d["intersection"] / d["given"]}

        if p.kind == "likelihood_ratio_positive":
            return {"key": "likelihood_ratio", "value": d["sensitivity"] / d["false_positive"]}

        if p.kind == "probability_odds_update":
            prior_odds = self._probability_to_odds(d["prior"])
            posterior_odds = prior_odds * d["likelihood_ratio"]
            return {"key": "posterior", "value": self._odds_to_probability(posterior_odds)}

        if p.kind == "posterior_odds_from_prior_odds":
            return {"key": "posterior_odds", "value": d["prior_odds"] * d["likelihood_ratio"]}

        if p.kind == "bayes_factor_update":
            return {"key": "posterior_odds", "value": d["prior_odds"] * d["bayes_factor"]}

        if p.kind == "sequential_likelihood_ratio_update":
            odds = self._probability_to_odds(d["prior"])
            for lr in d["likelihood_ratios"]:
                odds *= lr
            return {"key": "posterior", "value": self._odds_to_probability(odds)}

        if p.kind == "beta_posterior":
            alpha = d["alpha"] + d["successes"]
            beta = d["beta"] + d["failures"]
            return {"key": "posterior_mean", "value": alpha / (alpha + beta)}

        if p.kind == "beta_predictive_probability":
            alpha = d["alpha"] + d["successes"]
            beta = d["beta"] + d["failures"]
            return {"key": "predictive_success_probability", "value": alpha / (alpha + beta)}

        if p.kind == "beta_map_estimate":
            if d["alpha"] <= 1 or d["beta"] <= 1:
                return {"key": "map_estimate", "value": None}
            return {"key": "map_estimate", "value": (d["alpha"] - 1) / (d["alpha"] + d["beta"] - 2)}

        raise ValueError(f"No verification expected value for kind: {p.kind}")

    def _answer(
        self, topic: str, conclusion: str, result: dict[str, Any], confidence: float
    ) -> BayesianProbabilityAnswer:
        return BayesianProbabilityAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Probabilities are treated as values between 0 and 1.",
                "Events and hypotheses are interpreted under classical Bayesian updating.",
                "Inputs are assumed conditionally valid for the requested formula.",
            ],
            checks=["Result is recomputed independently during verification."],
            confidence=confidence,
            next_steps=["Ask for odds form, Bayes factor, sequential update, or beta-binomial model."],
        )

    def _coerce(self, problem: dict[str, Any]) -> BayesianProbabilityProblem:
        if isinstance(problem, BayesianProbabilityProblem):
            return problem
        return BayesianProbabilityProblem(
            kind=problem["kind"],
            raw_query=problem["raw_query"],
            data=problem.get("data", {}),
        )

    @staticmethod
    def _probability_to_odds(probability: float) -> float:
        if probability <= 0:
            return 0.0
        if probability >= 1:
            return math.inf
        return probability / (1 - probability)

    @staticmethod
    def _odds_to_probability(odds: float) -> float:
        if odds == math.inf:
            return 1.0
        return odds / (1 + odds)

    @staticmethod
    def _probability(value: float, name: str) -> float:
        if value < 0 or value > 1:
            raise ValueError(f"{name} must be between 0 and 1.")
        return value

    @classmethod
    def _positive(cls, value: float, name: str) -> float:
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
        return " ".join(query.lower().strip().replace("bayes'", "bayes").split())

    @staticmethod
    def _mentions(query: str, *phrases: str) -> bool:
        return any(phrase in query for phrase in phrases)

    @staticmethod
    def _extract_numbers(query: str) -> list[float]:
        return [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e-?\d+)?", query)]

    @classmethod
    def _extract_numbers_after_phrase(cls, query: str, phrase: str) -> list[float]:
        idx = query.find(phrase)
        if idx == -1:
            raise ValueError(f"Could not find phrase: {phrase}")
        values = cls._extract_numbers(query[idx + len(phrase) :])
        if not values:
            raise ValueError(f"No numeric values found after phrase: {phrase}")
        return values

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
            "bayesian probability": "bayesian_probability",
            "bayes theorem": "bayes_theorem",
            "bayes": "bayes_theorem",
            "prior": "prior_probability",
            "likelihood": "likelihood",
            "posterior": "posterior_probability",
            "evidence": "evidence",
            "conditional probability": "conditional_probability",
            "diagnostic test": "diagnostic_testing",
            "sensitivity": "sensitivity",
            "specificity": "specificity",
            "bayes factor": "bayes_factor",
            "likelihood ratio": "likelihood_ratio",
            "beta posterior": "beta_posterior",
            "beta-binomial": "beta_binomial",
        }

        for key, value in mapping.items():
            if key in query:
                return value

        return "bayesian_probability"

    @staticmethod
    def _close(actual: float | None, expected: float | None, tol: float = 1e-9) -> bool:
        if actual is None or expected is None:
            return actual is expected
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)
