"""Conditional Probability Expert Agent.

Complete conditional-probability reasoning subsystem.

Handles:
- conditional probability P(A|B)
- intersection from conditional probability
- reverse conditional probability
- Bayes theorem bridge
- law of total probability
- independence checks
- multiplication rule
- union probability with conditional inputs
- complement probability
- contingency table probabilities
- odds conversion
- diagnostic-test style conditional probability
- probability tree one-step updates
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class ConditionalProbabilityProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class ConditionalProbabilityAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class ConditionalProbabilityExpert(ExpertModule):
    name = "conditional_probability"
    description = (
        "Conditional probability expert for P(A|B), intersections, independence, "
        "Bayes theorem, total probability, multiplication rule, unions, complements, "
        "contingency tables, diagnostic probability, odds conversion, and probability trees."
    )

    EPSILON = 1e-12

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define conditional probability",
            "conditional probability intersection 0.12 given 0.30",
            "intersection from conditional p_a_given_b 0.4 p_b 0.3",
            "reverse conditional p_a_given_b 0.4 p_b 0.3 p_a 0.5",
            "bayes p_b_given_a 0.8 p_a 0.2 p_b 0.5",
            "total probability p_a_given_b 0.8 p_b 0.3 p_a_given_not_b 0.2",
            "independence check p_a_given_b 0.5 p_a 0.5",
            "multiplication rule p_a 0.5 p_b_given_a 0.4",
            "union conditional p_a 0.5 p_b 0.3 p_a_given_b 0.4",
            "complement probability p 0.73",
            "table probability a_and_b 20 b_total 50 total 100",
            "diagnostic probability prevalence 0.01 sensitivity 0.99 false positive 0.05",
            "odds from probability p 0.2",
            "probability from odds odds 0.25",
            "tree branch p_first 0.3 p_second_given_first 0.8",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)

        terms = (
            "conditional probability",
            "p(a|b)",
            "p a given b",
            "given",
            "intersection from conditional",
            "reverse conditional",
            "bayes",
            "total probability",
            "independence check",
            "multiplication rule",
            "union conditional",
            "complement probability",
            "table probability",
            "contingency table",
            "diagnostic probability",
            "prevalence",
            "sensitivity",
            "false positive",
            "odds from probability",
            "probability from odds",
            "tree branch",
        )

        if any(term in q for term in terms):
            return 0.95

        return 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return ConditionalProbabilityProblem(
                kind="definition",
                raw_query=raw,
                data={"topic": self._detect_topic(q)},
            ).__dict__

        if self._mentions(q, "intersection from conditional"):
            return ConditionalProbabilityProblem(
                kind="intersection_from_conditional",
                raw_query=raw,
                data={
                    "p_a_given_b": self._extract_probability_after(q, ("p_a_given_b", "conditional")),
                    "p_b": self._extract_probability_after(q, ("p_b", "given")),
                },
            ).__dict__

        if self._mentions(q, "reverse conditional"):
            return ConditionalProbabilityProblem(
                kind="reverse_conditional",
                raw_query=raw,
                data={
                    "p_a_given_b": self._extract_probability_after(q, ("p_a_given_b",)),
                    "p_b": self._extract_probability_after(q, ("p_b",)),
                    "p_a": self._extract_probability_after(q, ("p_a",)),
                },
            ).__dict__

        if self._mentions(q, "bayes"):
            return ConditionalProbabilityProblem(
                kind="bayes_theorem",
                raw_query=raw,
                data={
                    "p_b_given_a": self._extract_probability_after(q, ("p_b_given_a", "likelihood")),
                    "p_a": self._extract_probability_after(q, ("p_a", "prior")),
                    "p_b": self._extract_probability_after(q, ("p_b", "evidence")),
                },
            ).__dict__

        if self._mentions(q, "total probability"):
            return ConditionalProbabilityProblem(
                kind="law_total_probability_binary",
                raw_query=raw,
                data={
                    "p_a_given_b": self._extract_probability_after(q, ("p_a_given_b",)),
                    "p_b": self._extract_probability_after(q, ("p_b",)),
                    "p_a_given_not_b": self._extract_probability_after(q, ("p_a_given_not_b",)),
                },
            ).__dict__

        if self._mentions(q, "independence check"):
            return ConditionalProbabilityProblem(
                kind="independence_check",
                raw_query=raw,
                data={
                    "p_a_given_b": self._extract_probability_after(q, ("p_a_given_b",)),
                    "p_a": self._extract_probability_after(q, ("p_a",)),
                },
            ).__dict__

        if self._mentions(q, "multiplication rule"):
            return ConditionalProbabilityProblem(
                kind="multiplication_rule",
                raw_query=raw,
                data={
                    "p_a": self._extract_probability_after(q, ("p_a",)),
                    "p_b_given_a": self._extract_probability_after(q, ("p_b_given_a",)),
                },
            ).__dict__

        if self._mentions(q, "union conditional"):
            return ConditionalProbabilityProblem(
                kind="union_from_conditional",
                raw_query=raw,
                data={
                    "p_a": self._extract_probability_after(q, ("p_a",)),
                    "p_b": self._extract_probability_after(q, ("p_b",)),
                    "p_a_given_b": self._extract_probability_after(q, ("p_a_given_b",)),
                },
            ).__dict__

        if self._mentions(q, "complement probability"):
            return ConditionalProbabilityProblem(
                kind="complement_probability",
                raw_query=raw,
                data={"p": self._extract_probability_after(q, ("p", "probability"))},
            ).__dict__

        if self._mentions(q, "table probability", "contingency table"):
            return ConditionalProbabilityProblem(
                kind="contingency_table_conditional",
                raw_query=raw,
                data={
                    "a_and_b": self._extract_number_after(q, ("a_and_b", "joint")),
                    "b_total": self._extract_number_after(q, ("b_total", "given_total")),
                    "total": self._extract_number_after(q, ("total",)),
                },
            ).__dict__

        if self._mentions(q, "diagnostic probability"):
            return ConditionalProbabilityProblem(
                kind="diagnostic_positive_posterior",
                raw_query=raw,
                data={
                    "prevalence": self._extract_probability_after(q, ("prevalence", "prior")),
                    "sensitivity": self._extract_probability_after(q, ("sensitivity",)),
                    "false_positive": self._extract_probability_after(q, ("false positive", "false_positive")),
                },
            ).__dict__

        if self._mentions(q, "odds from probability"):
            return ConditionalProbabilityProblem(
                kind="odds_from_probability",
                raw_query=raw,
                data={"p": self._extract_probability_after(q, ("p", "probability"))},
            ).__dict__

        if self._mentions(q, "probability from odds"):
            return ConditionalProbabilityProblem(
                kind="probability_from_odds",
                raw_query=raw,
                data={"odds": self._extract_number_after(q, ("odds",))},
            ).__dict__

        if self._mentions(q, "tree branch"):
            return ConditionalProbabilityProblem(
                kind="probability_tree_branch",
                raw_query=raw,
                data={
                    "p_first": self._extract_probability_after(q, ("p_first",)),
                    "p_second_given_first": self._extract_probability_after(q, ("p_second_given_first",)),
                },
            ).__dict__

        if self._mentions(q, "conditional probability"):
            return ConditionalProbabilityProblem(
                kind="conditional_probability",
                raw_query=raw,
                data={
                    "intersection": self._extract_probability_after(q, ("intersection", "joint")),
                    "given": self._extract_probability_after(q, ("given", "condition", "p_b")),
                },
            ).__dict__

        raise ValueError("Could not parse conditional probability query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)

        handlers = {
            "definition": self._solve_definition,
            "conditional_probability": self._solve_conditional_probability,
            "intersection_from_conditional": self._solve_intersection_from_conditional,
            "reverse_conditional": self._solve_reverse_conditional,
            "bayes_theorem": self._solve_bayes_theorem,
            "law_total_probability_binary": self._solve_total_probability,
            "independence_check": self._solve_independence_check,
            "multiplication_rule": self._solve_multiplication_rule,
            "union_from_conditional": self._solve_union_from_conditional,
            "complement_probability": self._solve_complement_probability,
            "contingency_table_conditional": self._solve_contingency_table,
            "diagnostic_positive_posterior": self._solve_diagnostic_posterior,
            "odds_from_probability": self._solve_odds_from_probability,
            "probability_from_odds": self._solve_probability_from_odds,
            "probability_tree_branch": self._solve_probability_tree_branch,
        }

        if p.kind not in handlers:
            raise ValueError(f"Unknown conditional probability kind: {p.kind}")

        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)

        if not isinstance(answer, ConditionalProbabilityAnswer):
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
        if not isinstance(answer, ConditionalProbabilityAnswer):
            return f"Conditional probability result: {answer}"

        lines = [
            "Conditional Probability Expert Decision",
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

    def _solve_definition(self, p: ConditionalProbabilityProblem) -> tuple[ConditionalProbabilityAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("conditional_probability"))

        answer = self._answer(
            topic,
            f"Defined {topic.replace('_', ' ')}.",
            {"definition": definition},
            0.96,
        )
        return answer, [Step("Retrieve definition", topic)]

    def _solve_conditional_probability(self, p: ConditionalProbabilityProblem) -> tuple[ConditionalProbabilityAnswer, list[Step]]:
        intersection = self._probability(p.data["intersection"], "intersection")
        given = self._positive_probability(p.data["given"], "given probability")
        value = intersection / given

        answer = self._answer(
            "conditional_probability",
            "Computed P(A|B)=P(A∩B)/P(B).",
            {"conditional_probability": value, "intersection": intersection, "given": given},
            0.99,
        )
        return answer, [Step("Divide joint probability by given-event probability", str(value))]

    def _solve_intersection_from_conditional(self, p: ConditionalProbabilityProblem) -> tuple[ConditionalProbabilityAnswer, list[Step]]:
        p_a_given_b = self._probability(p.data["p_a_given_b"], "P(A|B)")
        p_b = self._probability(p.data["p_b"], "P(B)")
        intersection = p_a_given_b * p_b

        answer = self._answer(
            "intersection_from_conditional",
            "Computed P(A∩B)=P(A|B)P(B).",
            {"intersection": intersection, "p_a_given_b": p_a_given_b, "p_b": p_b},
            0.99,
        )
        return answer, [Step("Use multiplication form of conditional probability", str(intersection))]

    def _solve_reverse_conditional(self, p: ConditionalProbabilityProblem) -> tuple[ConditionalProbabilityAnswer, list[Step]]:
        p_a_given_b = self._probability(p.data["p_a_given_b"], "P(A|B)")
        p_b = self._probability(p.data["p_b"], "P(B)")
        p_a = self._positive_probability(p.data["p_a"], "P(A)")
        p_b_given_a = p_a_given_b * p_b / p_a

        answer = self._answer(
            "reverse_conditional",
            "Computed P(B|A) from P(A|B), P(B), and P(A).",
            {"p_b_given_a": p_b_given_a},
            0.99,
        )
        return answer, [Step("Use P(B|A)=P(A|B)P(B)/P(A)", str(p_b_given_a))]

    def _solve_bayes_theorem(self, p: ConditionalProbabilityProblem) -> tuple[ConditionalProbabilityAnswer, list[Step]]:
        p_b_given_a = self._probability(p.data["p_b_given_a"], "P(B|A)")
        p_a = self._probability(p.data["p_a"], "P(A)")
        p_b = self._positive_probability(p.data["p_b"], "P(B)")
        posterior = p_b_given_a * p_a / p_b

        answer = self._answer(
            "bayes_theorem",
            "Computed P(A|B) using Bayes theorem.",
            {"p_a_given_b": posterior},
            0.99,
        )
        return answer, [Step("Apply Bayes theorem", str(posterior))]

    def _solve_total_probability(self, p: ConditionalProbabilityProblem) -> tuple[ConditionalProbabilityAnswer, list[Step]]:
        p_a_given_b = self._probability(p.data["p_a_given_b"], "P(A|B)")
        p_b = self._probability(p.data["p_b"], "P(B)")
        p_a_given_not_b = self._probability(p.data["p_a_given_not_b"], "P(A|not B)")
        value = p_a_given_b * p_b + p_a_given_not_b * (1 - p_b)

        answer = self._answer(
            "law_total_probability",
            "Computed P(A)=P(A|B)P(B)+P(A|not B)P(not B).",
            {"p_a": value},
            0.99,
        )
        return answer, [Step("Apply binary law of total probability", str(value))]

    def _solve_independence_check(self, p: ConditionalProbabilityProblem) -> tuple[ConditionalProbabilityAnswer, list[Step]]:
        p_a_given_b = self._probability(p.data["p_a_given_b"], "P(A|B)")
        p_a = self._probability(p.data["p_a"], "P(A)")
        independent = math.isclose(p_a_given_b, p_a, rel_tol=1e-9, abs_tol=1e-9)

        answer = self._answer(
            "independence_check",
            "Checked independence using P(A|B)=P(A).",
            {"independent": independent, "difference": p_a_given_b - p_a},
            0.98,
        )
        return answer, [Step("Compare conditional probability with marginal probability", str(independent))]

    def _solve_multiplication_rule(self, p: ConditionalProbabilityProblem) -> tuple[ConditionalProbabilityAnswer, list[Step]]:
        p_a = self._probability(p.data["p_a"], "P(A)")
        p_b_given_a = self._probability(p.data["p_b_given_a"], "P(B|A)")
        intersection = p_a * p_b_given_a

        answer = self._answer(
            "multiplication_rule",
            "Computed P(A∩B)=P(A)P(B|A).",
            {"intersection": intersection},
            0.99,
        )
        return answer, [Step("Apply multiplication rule", str(intersection))]

    def _solve_union_from_conditional(self, p: ConditionalProbabilityProblem) -> tuple[ConditionalProbabilityAnswer, list[Step]]:
        p_a = self._probability(p.data["p_a"], "P(A)")
        p_b = self._probability(p.data["p_b"], "P(B)")
        p_a_given_b = self._probability(p.data["p_a_given_b"], "P(A|B)")
        intersection = p_a_given_b * p_b
        union = p_a + p_b - intersection

        answer = self._answer(
            "union_from_conditional",
            "Computed P(A∪B)=P(A)+P(B)-P(A∩B), with P(A∩B)=P(A|B)P(B).",
            {"union": union, "intersection": intersection},
            0.99,
        )
        return answer, [Step("Compute intersection then inclusion-exclusion", str(union))]

    def _solve_complement_probability(self, p: ConditionalProbabilityProblem) -> tuple[ConditionalProbabilityAnswer, list[Step]]:
        probability = self._probability(p.data["p"], "P(A)")
        complement = 1 - probability

        answer = self._answer(
            "complement_probability",
            "Computed complement probability.",
            {"complement": complement},
            0.99,
        )
        return answer, [Step("Use P(not A)=1-P(A)", str(complement))]

    def _solve_contingency_table(self, p: ConditionalProbabilityProblem) -> tuple[ConditionalProbabilityAnswer, list[Step]]:
        a_and_b = self._nonnegative(p.data["a_and_b"], "A and B count")
        b_total = self._positive(p.data["b_total"], "B total")
        total = self._positive(p.data["total"], "total")

        if a_and_b > b_total or b_total > total:
            raise ValueError("Counts must satisfy A_and_B <= B_total <= total.")

        conditional = a_and_b / b_total
        joint = a_and_b / total
        given = b_total / total

        answer = self._answer(
            "contingency_table_conditional",
            "Computed conditional probability from a contingency table.",
            {"conditional_probability": conditional, "joint_probability": joint, "given_probability": given},
            0.99,
        )
        return answer, [Step("Use count(A∩B)/count(B)", str(conditional))]

    def _solve_diagnostic_posterior(self, p: ConditionalProbabilityProblem) -> tuple[ConditionalProbabilityAnswer, list[Step]]:
        prevalence = self._probability(p.data["prevalence"], "prevalence")
        sensitivity = self._probability(p.data["sensitivity"], "sensitivity")
        false_positive = self._probability(p.data["false_positive"], "false positive rate")

        evidence_positive = sensitivity * prevalence + false_positive * (1 - prevalence)
        posterior = sensitivity * prevalence / evidence_positive

        answer = self._answer(
            "diagnostic_positive_posterior",
            "Computed P(condition|positive) using conditional probability and total probability.",
            {"posterior_given_positive": posterior, "evidence_positive": evidence_positive},
            0.99,
        )
        return answer, [Step("Apply Bayes with total positive probability", str(posterior))]

    def _solve_odds_from_probability(self, p: ConditionalProbabilityProblem) -> tuple[ConditionalProbabilityAnswer, list[Step]]:
        probability = self._probability(p.data["p"], "probability")
        if probability >= 1:
            odds = math.inf
        else:
            odds = probability / (1 - probability)

        answer = self._answer(
            "odds_from_probability",
            "Converted probability to odds.",
            {"odds": odds},
            0.99,
        )
        return answer, [Step("Use odds=p/(1-p)", str(odds))]

    def _solve_probability_from_odds(self, p: ConditionalProbabilityProblem) -> tuple[ConditionalProbabilityAnswer, list[Step]]:
        odds = self._nonnegative(p.data["odds"], "odds")
        probability = odds / (1 + odds)

        answer = self._answer(
            "probability_from_odds",
            "Converted odds to probability.",
            {"probability": probability},
            0.99,
        )
        return answer, [Step("Use p=odds/(1+odds)", str(probability))]

    def _solve_probability_tree_branch(self, p: ConditionalProbabilityProblem) -> tuple[ConditionalProbabilityAnswer, list[Step]]:
        p_first = self._probability(p.data["p_first"], "P(first)")
        p_second_given_first = self._probability(p.data["p_second_given_first"], "P(second|first)")
        branch_probability = p_first * p_second_given_first

        answer = self._answer(
            "probability_tree_branch",
            "Computed probability of a path through a probability tree.",
            {"branch_probability": branch_probability},
            0.99,
        )
        return answer, [Step("Multiply branch probabilities along path", str(branch_probability))]

    def _expected_value(self, p: ConditionalProbabilityProblem) -> dict[str, Any]:
        d = p.data

        if p.kind == "conditional_probability":
            return {"key": "conditional_probability", "value": d["intersection"] / d["given"]}

        if p.kind == "intersection_from_conditional":
            return {"key": "intersection", "value": d["p_a_given_b"] * d["p_b"]}

        if p.kind == "reverse_conditional":
            return {"key": "p_b_given_a", "value": d["p_a_given_b"] * d["p_b"] / d["p_a"]}

        if p.kind == "bayes_theorem":
            return {"key": "p_a_given_b", "value": d["p_b_given_a"] * d["p_a"] / d["p_b"]}

        if p.kind == "law_total_probability_binary":
            return {"key": "p_a", "value": d["p_a_given_b"] * d["p_b"] + d["p_a_given_not_b"] * (1 - d["p_b"])}

        if p.kind == "multiplication_rule":
            return {"key": "intersection", "value": d["p_a"] * d["p_b_given_a"]}

        if p.kind == "union_from_conditional":
            intersection = d["p_a_given_b"] * d["p_b"]
            return {"key": "union", "value": d["p_a"] + d["p_b"] - intersection}

        if p.kind == "complement_probability":
            return {"key": "complement", "value": 1 - d["p"]}

        if p.kind == "contingency_table_conditional":
            return {"key": "conditional_probability", "value": d["a_and_b"] / d["b_total"]}

        if p.kind == "diagnostic_positive_posterior":
            evidence = d["sensitivity"] * d["prevalence"] + d["false_positive"] * (1 - d["prevalence"])
            return {"key": "posterior_given_positive", "value": d["sensitivity"] * d["prevalence"] / evidence}

        if p.kind == "odds_from_probability":
            return {"key": "odds", "value": math.inf if d["p"] >= 1 else d["p"] / (1 - d["p"])}

        if p.kind == "probability_from_odds":
            return {"key": "probability", "value": d["odds"] / (1 + d["odds"])}

        if p.kind == "probability_tree_branch":
            return {"key": "branch_probability", "value": d["p_first"] * d["p_second_given_first"]}

        raise ValueError(f"No verification expected value for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> ConditionalProbabilityAnswer:
        return ConditionalProbabilityAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Probabilities are represented as decimals between 0 and 1.",
                "Conditioning events must have nonzero probability.",
                "Events are interpreted in classical probability unless stated otherwise.",
                "Diagnostic-test calculations assume binary condition status and binary test result.",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=["Ask for Bayes networks, probability trees, contingency tables, or Bayesian updating."],
        )

    def _coerce(self, problem: dict[str, Any]) -> ConditionalProbabilityProblem:
        if isinstance(problem, ConditionalProbabilityProblem):
            return problem
        return ConditionalProbabilityProblem(
            kind=problem["kind"],
            raw_query=problem["raw_query"],
            data=problem.get("data", {}),
        )

    @staticmethod
    def _probability(value: float, name: str) -> float:
        if value < 0 or value > 1:
            raise ValueError(f"{name} must be between 0 and 1.")
        return value

    @classmethod
    def _positive_probability(cls, value: float, name: str) -> float:
        value = cls._probability(value, name)
        if value <= cls.EPSILON:
            raise ZeroDivisionError(f"{name} must be greater than 0.")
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
            .replace("p(a|b)", "p a given b")
            .replace("p_a|b", "p_a_given_b")
            .replace("p(b|a)", "p_b_given_a")
            .replace("p_b|a", "p_b_given_a")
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
                return float(match.group(1))

        if default is not None:
            return default

        raise ValueError(f"Could not extract number after anchors {anchors}.")

    @classmethod
    def _extract_probability_after(cls, query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if value > 1 and value <= 100:
            value = value / 100.0
        return cls._probability(value, anchors[0])

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "conditional probability": "conditional_probability",
            "bayes": "bayes_theorem",
            "total probability": "law_total_probability",
            "independence": "independence",
            "multiplication rule": "multiplication_rule",
            "union": "union_probability",
            "complement": "complement_probability",
            "contingency table": "contingency_table",
            "diagnostic": "diagnostic_probability",
            "odds": "odds",
            "tree": "probability_tree",
        }

        for key, value in mapping.items():
            if key in query:
                return value

        return "conditional_probability"

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-9) -> bool:
        if actual == math.inf or expected == math.inf:
            return actual == expected
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)
