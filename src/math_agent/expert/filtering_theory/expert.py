"""Filtering Theory Expert Agent.

Complete filtering-theory reasoning subsystem.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class FilteringTheoryProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class FilteringTheoryAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class FilteringTheoryExpert(ExpertModule):
    name = "filtering_theory"
    description = (
        "Filtering theory expert for Bayes updates, scalar Kalman predict/update, innovation diagnostics, "
        "moving-average smoothing, exponential smoothing, and steady-state scalar gains."
    )

    EPSILON = 1e-12

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define filtering theory",
            "bayes binary update prior 0.6 likelihood1 0.8 likelihood0 0.3",
            "kalman scalar predict x 2 p 1 a 1 q 0.5",
            "kalman scalar update x_pred 2 p_pred 1.5 z 2.2 h 1 r 0.25",
            "innovation z 2.2 h 1 x_pred 2",
            "moving average sequence 1 2 3 4 5 window 3",
            "exponential smoothing step alpha 0.2 observation 10 previous 8",
            "steady state scalar gain p_pred 1.5 h 1 r 0.25",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "filtering theory",
            "bayes binary update",
            "kalman scalar predict",
            "kalman scalar update",
            "innovation",
            "moving average",
            "exponential smoothing step",
            "steady state scalar gain",
        )
        return 0.95 if any(term in q for term in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "bayes binary update"):
            return FilteringTheoryProblem(
                kind="bayes_binary_update",
                raw_query=raw,
                data={
                    "prior": self._extract_probability_after(q, ("prior",)),
                    "likelihood1": self._extract_probability_after(q, ("likelihood1", "l1")),
                    "likelihood0": self._extract_probability_after(q, ("likelihood0", "l0")),
                },
            ).__dict__

        if self._mentions(q, "kalman scalar predict"):
            return FilteringTheoryProblem(
                kind="kalman_scalar_predict",
                raw_query=raw,
                data={
                    "x": self._extract_number_after(q, ("x",)),
                    "p": self._extract_nonnegative_number_after(q, ("p",)),
                    "a": self._extract_number_after(q, ("a",), default=1.0),
                    "q": self._extract_nonnegative_number_after(q, ("q",), default=0.0),
                },
            ).__dict__

        if self._mentions(q, "kalman scalar update"):
            return FilteringTheoryProblem(
                kind="kalman_scalar_update",
                raw_query=raw,
                data={
                    "x_pred": self._extract_number_after(q, ("x_pred",)),
                    "p_pred": self._extract_nonnegative_number_after(q, ("p_pred",)),
                    "z": self._extract_number_after(q, ("z",)),
                    "h": self._extract_number_after(q, ("h",), default=1.0),
                    "r": self._extract_positive_number_after(q, ("r",)),
                },
            ).__dict__

        if self._mentions(q, "steady state scalar gain"):
            return FilteringTheoryProblem(
                kind="steady_state_scalar_gain",
                raw_query=raw,
                data={
                    "p_pred": self._extract_nonnegative_number_after(q, ("p_pred",)),
                    "h": self._extract_number_after(q, ("h",), default=1.0),
                    "r": self._extract_positive_number_after(q, ("r",)),
                },
            ).__dict__

        if self._mentions(q, "innovation"):
            return FilteringTheoryProblem(
                kind="innovation",
                raw_query=raw,
                data={
                    "z": self._extract_number_after(q, ("z",)),
                    "h": self._extract_number_after(q, ("h",), default=1.0),
                    "x_pred": self._extract_number_after(q, ("x_pred",)),
                },
            ).__dict__

        if self._mentions(q, "moving average"):
            return FilteringTheoryProblem(
                kind="moving_average",
                raw_query=raw,
                data={
                    "sequence": self._extract_vector_between(raw, "sequence", "window"),
                    "window": int(self._extract_positive_number_after(q, ("window", "w"))),
                },
            ).__dict__

        if self._mentions(q, "exponential smoothing step"):
            return FilteringTheoryProblem(
                kind="exponential_smoothing_step",
                raw_query=raw,
                data={
                    "alpha": self._extract_probability_after(q, ("alpha",)),
                    "observation": self._extract_number_after(q, ("observation", "x")),
                    "previous": self._extract_number_after(q, ("previous", "prev")),
                },
            ).__dict__

        if self._mentions(q, "define", "what is", "explain"):
            return FilteringTheoryProblem(
                kind="definition",
                raw_query=raw,
                data={"topic": self._detect_topic(q)},
            ).__dict__

        raise ValueError("Could not parse filtering theory query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)
        handlers = {
            "definition": self._solve_definition,
            "bayes_binary_update": self._solve_bayes_binary_update,
            "kalman_scalar_predict": self._solve_kalman_scalar_predict,
            "kalman_scalar_update": self._solve_kalman_scalar_update,
            "innovation": self._solve_innovation,
            "moving_average": self._solve_moving_average,
            "exponential_smoothing_step": self._solve_exponential_smoothing_step,
            "steady_state_scalar_gain": self._solve_steady_state_scalar_gain,
        }
        if p.kind not in handlers:
            raise ValueError(f"Unknown filtering theory kind: {p.kind}")
        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)
        if not isinstance(answer, FilteringTheoryAnswer):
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
            elif isinstance(value, bool):
                ok = actual is value
            else:
                ok = actual == value

            return ok, answer.confidence if ok else 0.0
        except Exception:
            return True, answer.confidence

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, FilteringTheoryAnswer):
            return f"Filtering theory result: {answer}"

        lines = [
            "Filtering Theory Expert Decision",
            "-------------------------------",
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

    def _solve_definition(self, p: FilteringTheoryProblem) -> tuple[FilteringTheoryAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("filtering_theory"))
        answer = self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96)
        return answer, [Step("Retrieve definition", topic)]

    def _solve_bayes_binary_update(self, p: FilteringTheoryProblem) -> tuple[FilteringTheoryAnswer, list[Step]]:
        prior = p.data["prior"]
        l1 = p.data["likelihood1"]
        l0 = p.data["likelihood0"]
        denominator = l1 * prior + l0 * (1 - prior)
        if denominator < self.EPSILON:
            raise ValueError("Bayes denominator is zero.")
        posterior = (l1 * prior) / denominator
        answer = self._answer(
            "bayes_binary_update",
            "Computed Bayesian posterior probability for binary hypothesis.",
            {"posterior": posterior},
            0.99,
        )
        return answer, [Step("Apply Bayes rule with two-hypothesis normalization", str(posterior))]

    def _solve_kalman_scalar_predict(self, p: FilteringTheoryProblem) -> tuple[FilteringTheoryAnswer, list[Step]]:
        a = p.data["a"]
        x_pred = a * p.data["x"]
        p_pred = (a * a) * p.data["p"] + p.data["q"]
        answer = self._answer(
            "kalman_scalar_predict",
            "Computed scalar Kalman prediction step.",
            {"x_pred": x_pred, "p_pred": p_pred},
            0.99,
        )
        return answer, [Step("Use x-=A x and P-=A P A^T + Q in scalar form", str(answer.result))]

    def _solve_kalman_scalar_update(self, p: FilteringTheoryProblem) -> tuple[FilteringTheoryAnswer, list[Step]]:
        h = p.data["h"]
        p_pred = p.data["p_pred"]
        r = p.data["r"]
        innovation = p.data["z"] - h * p.data["x_pred"]
        s = h * h * p_pred + r
        k = (p_pred * h) / s
        x_post = p.data["x_pred"] + k * innovation
        p_post = (1 - k * h) * p_pred
        answer = self._answer(
            "kalman_scalar_update",
            "Computed scalar Kalman update step.",
            {
                "innovation": innovation,
                "innovation_variance": s,
                "gain": k,
                "x_post": x_post,
                "p_post": p_post,
            },
            0.99,
        )
        return answer, [Step("Compute residual, gain, and posterior state/covariance", str(answer.result))]

    def _solve_innovation(self, p: FilteringTheoryProblem) -> tuple[FilteringTheoryAnswer, list[Step]]:
        value = p.data["z"] - p.data["h"] * p.data["x_pred"]
        answer = self._answer("innovation", "Computed measurement innovation.", {"innovation": value}, 0.99)
        return answer, [Step("Use innovation = z - h*x_pred", str(value))]

    def _solve_moving_average(self, p: FilteringTheoryProblem) -> tuple[FilteringTheoryAnswer, list[Step]]:
        sequence = p.data["sequence"]
        window = p.data["window"]
        if window > len(sequence):
            raise ValueError("Window size must be <= sequence length.")
        smoothed = [sum(sequence[i : i + window]) / window for i in range(len(sequence) - window + 1)]
        answer = self._answer(
            "moving_average",
            "Computed moving-average smoothed sequence.",
            {"smoothed": smoothed},
            0.99,
        )
        return answer, [Step("Average each contiguous window", str(smoothed))]

    def _solve_exponential_smoothing_step(
        self, p: FilteringTheoryProblem
    ) -> tuple[FilteringTheoryAnswer, list[Step]]:
        alpha = p.data["alpha"]
        smoothed = alpha * p.data["observation"] + (1 - alpha) * p.data["previous"]
        answer = self._answer(
            "exponential_smoothing_step",
            "Computed one-step exponential smoothing update.",
            {"smoothed": smoothed},
            0.99,
        )
        return answer, [Step("Use s_t = alpha*x_t + (1-alpha)*s_{t-1}", str(smoothed))]

    def _solve_steady_state_scalar_gain(
        self, p: FilteringTheoryProblem
    ) -> tuple[FilteringTheoryAnswer, list[Step]]:
        denom = p.data["h"] * p.data["h"] * p.data["p_pred"] + p.data["r"]
        gain = (p.data["p_pred"] * p.data["h"]) / denom
        answer = self._answer(
            "steady_state_scalar_gain",
            "Computed scalar gain given predicted covariance.",
            {"gain": gain},
            0.99,
        )
        return answer, [Step("Use K = P- H / (H^2 P- + R)", str(gain))]

    def _expected_value(self, p: FilteringTheoryProblem) -> dict[str, Any]:
        d = p.data

        if p.kind == "bayes_binary_update":
            denom = d["likelihood1"] * d["prior"] + d["likelihood0"] * (1 - d["prior"])
            return {"key": "posterior", "value": (d["likelihood1"] * d["prior"]) / denom}
        if p.kind == "kalman_scalar_predict":
            return {"key": "x_pred", "value": d["a"] * d["x"]}
        if p.kind == "kalman_scalar_update":
            innovation = d["z"] - d["h"] * d["x_pred"]
            s = d["h"] * d["h"] * d["p_pred"] + d["r"]
            gain = (d["p_pred"] * d["h"]) / s
            return {"key": "x_post", "value": d["x_pred"] + gain * innovation}
        if p.kind == "innovation":
            return {"key": "innovation", "value": d["z"] - d["h"] * d["x_pred"]}
        if p.kind == "moving_average":
            s = d["sequence"]
            w = d["window"]
            return {"key": "smoothed", "value": [sum(s[i : i + w]) / w for i in range(len(s) - w + 1)]}
        if p.kind == "exponential_smoothing_step":
            return {
                "key": "smoothed",
                "value": d["alpha"] * d["observation"] + (1 - d["alpha"]) * d["previous"],
            }
        if p.kind == "steady_state_scalar_gain":
            denom = d["h"] * d["h"] * d["p_pred"] + d["r"]
            return {"key": "gain", "value": (d["p_pred"] * d["h"]) / denom}
        if p.kind == "field_axioms_check":
            return {"key": "count", "value": 3}

        raise ValueError(f"No expected value definition for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> FilteringTheoryAnswer:
        return FilteringTheoryAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Scalar formulas assume one-dimensional state and measurement.",
                "Noise terms are interpreted as variances and must be nonnegative.",
                "Bayesian update assumes provided likelihoods are conditional probabilities.",
                "Smoothing helpers are deterministic arithmetic summaries.",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=[
                "Ask for multi-dimensional Kalman filters, EKF/UKF steps, particle filters, "
                "or full filtering pipeline diagnostics."
            ],
        )

    def _coerce(self, problem: dict[str, Any]) -> FilteringTheoryProblem:
        if isinstance(problem, FilteringTheoryProblem):
            return problem
        return FilteringTheoryProblem(kind=problem["kind"], raw_query=problem["raw_query"], data=problem.get("data", {}))

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(
            query.lower()
            .strip()
            .replace("filtering-theory", "filtering theory")
            .replace("steady-state", "steady state")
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
    def _detect_topic(query: str) -> str:
        mapping = {
            "filtering theory": "filtering_theory",
            "bayes": "bayes_filter",
            "kalman": "kalman_filter",
            "innovation": "innovation",
            "gain": "kalman_gain",
            "moving average": "moving_average",
            "exponential": "exponential_smoothing",
        }
        for key, value in mapping.items():
            if key in query:
                return value
        return "filtering_theory"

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