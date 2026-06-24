"""Cognitive Mathematics Expert Agent.

Complete cognitive-mathematics reasoning subsystem.

Handles:
- cognitive load scoring
- working memory capacity
- attention weighting
- softmax decision probabilities
- utility-based decisions
- expected utility
- Bayesian belief updating
- cosine similarity in cognitive representations
- forgetting/retention curve basics
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class CognitiveMathematicsProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class CognitiveMathematicsAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class CognitiveMathematicsExpert(ExpertModule):
    name = "cognitive_mathematics"
    description = (
        "Cognitive mathematics expert for cognitive load, attention, working memory, "
        "decision probabilities, utility, belief updates, similarity, and cognitive modeling."
    )

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define cognitive mathematics",
            "cognitive load intrinsic 5 extraneous 2 germane 1",
            "working memory capacity chunks 4 chunk size 3",
            "attention weighting scores 1 2 3 temperature 1",
            "softmax decision probabilities utilities 2 1 0 temperature 1",
            "utility choice utilities 0.2 1.4 1.1",
            "expected utility probabilities 0.7 0.3 outcomes 10 -2",
            "belief update prior 0.3 likelihood 0.8 evidence 0.5",
            "cosine similarity a 1 0 1 b 1 1 0",
            "forgetting retention r0 1 time 3 tau 5",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "cognitive mathematics",
            "cognitive load",
            "working memory",
            "attention weighting",
            "softmax",
            "decision",
            "utility",
            "belief update",
            "bayes",
            "similarity",
            "cosine similarity",
            "forgetting",
            "retention",
            "human ai cognitive modeling",
        )
        return 0.95 if any(term in q for term in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return CognitiveMathematicsProblem(
                kind="definition",
                raw_query=raw,
                data={"topic": self._detect_topic(q)},
            ).__dict__

        if self._mentions(q, "cognitive load"):
            return CognitiveMathematicsProblem(
                kind="cognitive_load_score",
                raw_query=raw,
                data={
                    "intrinsic": self._extract_number_after(q, ("intrinsic",)),
                    "extraneous": self._extract_number_after(q, ("extraneous",)),
                    "germane": self._extract_number_after(q, ("germane",), default=0.0),
                },
            ).__dict__

        if self._mentions(q, "working memory capacity"):
            return CognitiveMathematicsProblem(
                kind="working_memory_capacity",
                raw_query=raw,
                data={
                    "chunks": self._extract_number_after(q, ("chunks",)),
                    "chunk_size": self._extract_number_after(q, ("chunk size",), default=1.0),
                },
            ).__dict__

        if self._mentions(q, "attention weighting"):
            scores = self._extract_number_list_after(q, "scores", ("temperature",))
            return CognitiveMathematicsProblem(
                kind="attention_weighting",
                raw_query=raw,
                data={
                    "scores": scores,
                    "temperature": self._extract_number_after(q, ("temperature", "tau"), default=1.0),
                },
            ).__dict__

        if self._mentions(q, "softmax decision probabilities", "softmax"):
            utilities = self._extract_number_list_after(q, "utilities", ("temperature",))
            return CognitiveMathematicsProblem(
                kind="softmax_decision_probabilities",
                raw_query=raw,
                data={
                    "utilities": utilities,
                    "temperature": self._extract_number_after(q, ("temperature", "tau"), default=1.0),
                },
            ).__dict__

        if self._mentions(q, "utility choice", "utility-based"):
            utilities = self._extract_number_list_after(q, "utilities")
            return CognitiveMathematicsProblem(
                kind="utility_choice",
                raw_query=raw,
                data={"utilities": utilities},
            ).__dict__

        if self._mentions(q, "expected utility"):
            probs = self._extract_number_list_after(q, "probabilities", ("outcomes",))
            outcomes = self._extract_number_list_after(q, "outcomes")
            return CognitiveMathematicsProblem(
                kind="expected_utility",
                raw_query=raw,
                data={"probabilities": probs, "outcomes": outcomes},
            ).__dict__

        if self._mentions(q, "belief update", "bayes"):
            return CognitiveMathematicsProblem(
                kind="bayesian_belief_update",
                raw_query=raw,
                data={
                    "prior": self._extract_number_after(q, ("prior",)),
                    "likelihood": self._extract_number_after(q, ("likelihood",)),
                    "evidence": self._extract_number_after(q, ("evidence",)),
                },
            ).__dict__

        if self._mentions(q, "cosine similarity", "similarity"):
            vector_a = self._extract_number_list_after(q, "a", ("b",))
            vector_b = self._extract_number_list_after(q, "b")
            return CognitiveMathematicsProblem(
                kind="cosine_similarity",
                raw_query=raw,
                data={"a": vector_a, "b": vector_b},
            ).__dict__

        if self._mentions(q, "forgetting retention", "forgetting curve"):
            return CognitiveMathematicsProblem(
                kind="forgetting_retention",
                raw_query=raw,
                data={
                    "r0": self._extract_number_after(q, ("r0",), default=1.0),
                    "time": self._extract_number_after(q, ("time", "t")),
                    "tau": self._extract_number_after(q, ("tau",)),
                },
            ).__dict__

        raise ValueError("Could not parse cognitive mathematics query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)
        handlers = {
            "definition": self._solve_definition,
            "cognitive_load_score": self._solve_cognitive_load,
            "working_memory_capacity": self._solve_working_memory_capacity,
            "attention_weighting": self._solve_attention_weighting,
            "softmax_decision_probabilities": self._solve_softmax_decision,
            "utility_choice": self._solve_utility_choice,
            "expected_utility": self._solve_expected_utility,
            "bayesian_belief_update": self._solve_bayesian_update,
            "cosine_similarity": self._solve_cosine_similarity,
            "forgetting_retention": self._solve_forgetting_retention,
        }
        if p.kind not in handlers:
            raise ValueError(f"Unknown cognitive mathematics kind: {p.kind}")
        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)
        if not isinstance(answer, CognitiveMathematicsAnswer):
            return False, 0.0
        try:
            expected = self._expected_value(p)
            key = expected["key"]
            value = expected["value"]
            actual = answer.result[key]
            if isinstance(value, list):
                ok = self._list_close(actual, value)
            elif isinstance(value, float):
                ok = self._close(actual, value)
            else:
                ok = actual == value
            return ok, answer.confidence if ok else 0.0
        except Exception:
            return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, CognitiveMathematicsAnswer):
            return f"Cognitive mathematics result: {answer}"

        lines = [
            "Cognitive Mathematics Expert Decision",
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

    def _solve_definition(self, p: CognitiveMathematicsProblem) -> tuple[CognitiveMathematicsAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("cognitive_mathematics"))
        answer = self._answer(
            topic,
            f"Defined {topic.replace('_', ' ')}.",
            {"definition": definition, "topic": topic},
            0.96,
        )
        return answer, [Step("Retrieve definition", topic)]

    def _solve_cognitive_load(self, p: CognitiveMathematicsProblem) -> tuple[CognitiveMathematicsAnswer, list[Step]]:
        intrinsic = p.data["intrinsic"]
        extraneous = p.data["extraneous"]
        germane = p.data["germane"]
        load = max(0.0, intrinsic + extraneous - germane)
        answer = self._answer(
            "cognitive_load_score",
            "Computed a simple cognitive load score.",
            {"intrinsic": intrinsic, "extraneous": extraneous, "germane": germane, "load_score": load},
            0.97,
        )
        return answer, [Step("Use load=max(0,intrinsic+extraneous-germane)", str(load))]

    def _solve_working_memory_capacity(self, p: CognitiveMathematicsProblem) -> tuple[CognitiveMathematicsAnswer, list[Step]]:
        chunks = p.data["chunks"]
        chunk_size = p.data["chunk_size"]
        capacity = chunks * chunk_size
        answer = self._answer(
            "working_memory_capacity",
            "Computed effective working-memory capacity in represented items.",
            {"chunks": chunks, "chunk_size": chunk_size, "capacity": capacity},
            0.98,
        )
        return answer, [Step("Multiply chunks by chunk size", str(capacity))]

    def _solve_attention_weighting(self, p: CognitiveMathematicsProblem) -> tuple[CognitiveMathematicsAnswer, list[Step]]:
        weights = self._softmax(p.data["scores"], p.data["temperature"])
        answer = self._answer(
            "attention_weighting",
            "Converted salience scores into normalized attention weights.",
            {"scores": p.data["scores"], "temperature": p.data["temperature"], "weights": weights},
            0.98,
        )
        return answer, [Step("Apply softmax normalization", str(weights))]

    def _solve_softmax_decision(self, p: CognitiveMathematicsProblem) -> tuple[CognitiveMathematicsAnswer, list[Step]]:
        probabilities = self._softmax(p.data["utilities"], p.data["temperature"])
        best_index = max(range(len(probabilities)), key=lambda i: probabilities[i])
        answer = self._answer(
            "softmax_decision_probabilities",
            "Computed softmax choice probabilities from utilities.",
            {
                "utilities": p.data["utilities"],
                "temperature": p.data["temperature"],
                "probabilities": probabilities,
                "argmax_probability_index": best_index,
            },
            0.98,
        )
        return answer, [Step("Apply p_i=exp(u_i/tau)/sum_j exp(u_j/tau)", str(probabilities))]

    def _solve_utility_choice(self, p: CognitiveMathematicsProblem) -> tuple[CognitiveMathematicsAnswer, list[Step]]:
        utilities = p.data["utilities"]
        index = max(range(len(utilities)), key=lambda i: utilities[i])
        value = utilities[index]
        answer = self._answer(
            "utility_choice",
            "Selected option with maximum utility.",
            {"utilities": utilities, "best_index": index, "best_utility": value},
            0.99,
        )
        return answer, [Step("Take argmax over utility list", f"index={index}, utility={value}")]

    def _solve_expected_utility(self, p: CognitiveMathematicsProblem) -> tuple[CognitiveMathematicsAnswer, list[Step]]:
        probs = p.data["probabilities"]
        outcomes = p.data["outcomes"]
        if len(probs) != len(outcomes):
            raise ValueError("probabilities and outcomes must have the same length.")
        for prob in probs:
            self._probability(prob, "probability")
        total_p = sum(probs)
        if not self._close(total_p, 1.0, tol=1e-6):
            raise ValueError("probabilities must sum to 1.")
        eu = sum(prob * outcome for prob, outcome in zip(probs, outcomes))
        answer = self._answer(
            "expected_utility",
            "Computed expected utility as probability-weighted outcome sum.",
            {"probabilities": probs, "outcomes": outcomes, "expected_utility": eu},
            0.99,
        )
        return answer, [Step("Use E[U]=sum_i p_i u_i", str(eu))]

    def _solve_bayesian_update(self, p: CognitiveMathematicsProblem) -> tuple[CognitiveMathematicsAnswer, list[Step]]:
        prior = self._probability(p.data["prior"], "prior")
        likelihood = self._probability(p.data["likelihood"], "likelihood")
        evidence = self._probability(p.data["evidence"], "evidence")
        if evidence == 0:
            raise ValueError("evidence must be nonzero.")
        posterior = prior * likelihood / evidence
        posterior = min(max(posterior, 0.0), 1.0)
        answer = self._answer(
            "bayesian_belief_update",
            "Updated belief using Bayes' rule.",
            {
                "prior": prior,
                "likelihood": likelihood,
                "evidence": evidence,
                "posterior": posterior,
            },
            0.98,
        )
        return answer, [Step("Use posterior=prior*likelihood/evidence", str(posterior))]

    def _solve_cosine_similarity(self, p: CognitiveMathematicsProblem) -> tuple[CognitiveMathematicsAnswer, list[Step]]:
        a = p.data["a"]
        b = p.data["b"]
        if len(a) != len(b):
            raise ValueError("Vectors a and b must have equal length.")
        dot = sum(x * y for x, y in zip(a, b))
        norm_a = math.sqrt(sum(x * x for x in a))
        norm_b = math.sqrt(sum(y * y for y in b))
        if norm_a == 0 or norm_b == 0:
            raise ValueError("Cosine similarity is undefined for zero vectors.")
        similarity = dot / (norm_a * norm_b)
        answer = self._answer(
            "cosine_similarity",
            "Computed cosine similarity between two cognitive representation vectors.",
            {"a": a, "b": b, "similarity": similarity},
            0.99,
        )
        return answer, [Step("Use cos(a,b)=dot(a,b)/(||a|| ||b||)", str(similarity))]

    def _solve_forgetting_retention(self, p: CognitiveMathematicsProblem) -> tuple[CognitiveMathematicsAnswer, list[Step]]:
        r0 = p.data["r0"]
        time = p.data["time"]
        tau = p.data["tau"]
        if tau <= 0:
            raise ValueError("tau must be positive.")
        retention = r0 * math.exp(-time / tau)
        answer = self._answer(
            "forgetting_retention",
            "Computed exponential retention under a basic forgetting curve model.",
            {"r0": r0, "time": time, "tau": tau, "retention": retention},
            0.98,
        )
        return answer, [Step("Use R(t)=R0*exp(-t/tau)", str(retention))]

    def _expected_value(self, p: CognitiveMathematicsProblem) -> dict[str, Any]:
        d = p.data
        if p.kind == "definition":
            return {"key": "topic", "value": d["topic"]}
        if p.kind == "cognitive_load_score":
            return {"key": "load_score", "value": max(0.0, d["intrinsic"] + d["extraneous"] - d["germane"]) }
        if p.kind == "working_memory_capacity":
            return {"key": "capacity", "value": d["chunks"] * d["chunk_size"]}
        if p.kind == "attention_weighting":
            return {"key": "weights", "value": self._softmax(d["scores"], d["temperature"]) }
        if p.kind == "softmax_decision_probabilities":
            return {"key": "probabilities", "value": self._softmax(d["utilities"], d["temperature"]) }
        if p.kind == "utility_choice":
            idx = max(range(len(d["utilities"])), key=lambda i: d["utilities"][i])
            return {"key": "best_index", "value": idx}
        if p.kind == "expected_utility":
            return {
                "key": "expected_utility",
                "value": sum(prob * outcome for prob, outcome in zip(d["probabilities"], d["outcomes"])),
            }
        if p.kind == "bayesian_belief_update":
            return {"key": "posterior", "value": min(max(d["prior"] * d["likelihood"] / d["evidence"], 0.0), 1.0)}
        if p.kind == "cosine_similarity":
            dot = sum(x * y for x, y in zip(d["a"], d["b"]))
            norm_a = math.sqrt(sum(x * x for x in d["a"]))
            norm_b = math.sqrt(sum(y * y for y in d["b"]))
            return {"key": "similarity", "value": dot / (norm_a * norm_b)}
        if p.kind == "forgetting_retention":
            return {"key": "retention", "value": d["r0"] * math.exp(-d["time"] / d["tau"]) }
        raise ValueError(f"No verification expected value for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> CognitiveMathematicsAnswer:
        return CognitiveMathematicsAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Cognitive variables are represented with simplified mathematical proxies.",
                "Probabilities are modeled in [0,1].",
                "Attention and decision weighting use softmax under fixed temperature.",
                "These are baseline models for reasoning support, not clinical diagnostics.",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=["Ask for multi-armed bandit updates, RL policies, or richer cognitive architectures."],
        )

    def _coerce(self, problem: dict[str, Any]) -> CognitiveMathematicsProblem:
        if isinstance(problem, CognitiveMathematicsProblem):
            return problem
        return CognitiveMathematicsProblem(
            kind=problem["kind"],
            raw_query=problem["raw_query"],
            data=problem.get("data", {}),
        )

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(query.lower().strip().replace("utility-based", "utility based").split())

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

    @staticmethod
    def _extract_number_list_after(query: str, anchor: str, stop_words: tuple[str, ...] = ()) -> list[float]:
        words = [re.escape(word) for word in stop_words]
        stop_expr = "|".join(words)
        if stop_expr:
            pattern = rf"\b{re.escape(anchor)}\b\s*(.*?)(?=\b(?:{stop_expr})\b|$)"
        else:
            pattern = rf"\b{re.escape(anchor)}\b\s*(.*)$"
        match = re.search(pattern, query)
        if not match:
            raise ValueError(f"Could not extract list after anchor '{anchor}'.")
        values = [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", match.group(1))]
        if not values:
            raise ValueError(f"Expected at least one number after '{anchor}'.")
        return values

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "cognitive mathematics": "cognitive_mathematics",
            "cognitive load": "cognitive_load",
            "working memory": "working_memory",
            "attention": "attention_weighting",
            "softmax": "decision_probability",
            "utility": "utility_theory",
            "belief": "bayesian_belief_update",
            "similarity": "similarity_metrics",
            "forgetting": "forgetting_curve",
        }
        for key, value in mapping.items():
            if key in query:
                return value
        return "cognitive_mathematics"

    @staticmethod
    def _probability(value: float, name: str) -> float:
        if value < 0 or value > 1:
            raise ValueError(f"{name} must be between 0 and 1.")
        return value

    @staticmethod
    def _softmax(values: list[float], temperature: float) -> list[float]:
        if temperature <= 0:
            raise ValueError("temperature must be positive.")
        scaled = [value / temperature for value in values]
        max_value = max(scaled)
        exp_values = [math.exp(value - max_value) for value in scaled]
        total = sum(exp_values)
        return [value / total for value in exp_values]

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-9) -> bool:
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)

    @classmethod
    def _list_close(cls, actual: list[float], expected: list[float]) -> bool:
        return len(actual) == len(expected) and all(cls._close(a, b, tol=1e-8) for a, b in zip(actual, expected))
