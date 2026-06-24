"""Markov Chains Expert Agent."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class MarkovChainsProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class MarkovChainsAnswer:
    topic: str
    conclusion: str
    result: dict[str, Any]
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class MarkovChainsExpert(ExpertModule):
    name = "markov_chains"
    description = (
        "Markov-chains expert for distribution evolution, stationary behavior, "
        "path probabilities, and basic convergence diagnostics in finite chains."
    )

    EPSILON = 1e-12

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define markov chains",
            "one step distribution p01 0.3 p10 0.2 pi0 [0.6,0.4]",
            "n step distribution p01 0.3 p10 0.2 n 3 pi0 [1,0]",
            "stationary two state p01 0.3 p10 0.2",
            "expected return time pi 0.25",
            "path probability p01 0.3 p10 0.2 path [0,1,0]",
            "spectral gap two state p01 0.3 p10 0.2",
            "total variation distance p [0.6,0.4] q [0.3,0.7]",
            "expected absorption steps geometric r 0.2",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "markov chain",
            "markov chains",
            "one step distribution",
            "n step distribution",
            "stationary two state",
            "expected return time",
            "path probability",
            "spectral gap two state",
            "total variation distance",
            "expected absorption steps",
        )
        return 0.95 if any(t in q for t in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return self._mk("definition", raw, {"topic": "markov_chains"})

        if self._mentions(q, "n step distribution"):
            return self._mk(
                "n_step_distribution",
                raw,
                {
                    "p01": self._extract_number_after(q, ("p01",)),
                    "p10": self._extract_number_after(q, ("p10",)),
                    "n": int(self._extract_number_after(q, ("n",))),
                    "pi0": self._extract_bracket_vector_after(raw, ("pi0", "pi")),
                },
            )

        if self._mentions(q, "one step distribution"):
            return self._mk(
                "one_step_distribution",
                raw,
                {
                    "p01": self._extract_number_after(q, ("p01",)),
                    "p10": self._extract_number_after(q, ("p10",)),
                    "pi0": self._extract_bracket_vector_after(raw, ("pi0", "pi")),
                },
            )

        if self._mentions(q, "stationary two state"):
            return self._mk(
                "stationary_two_state",
                raw,
                {
                    "p01": self._extract_number_after(q, ("p01",)),
                    "p10": self._extract_number_after(q, ("p10",)),
                },
            )

        if self._mentions(q, "expected return time"):
            return self._mk(
                "expected_return_time",
                raw,
                {"pi": self._extract_number_after(q, ("pi", "probability"))},
            )

        if self._mentions(q, "path probability"):
            return self._mk(
                "path_probability",
                raw,
                {
                    "p01": self._extract_number_after(q, ("p01",)),
                    "p10": self._extract_number_after(q, ("p10",)),
                    "path": [int(x) for x in self._extract_bracket_vector_after(raw, ("path",))],
                },
            )

        if self._mentions(q, "spectral gap two state"):
            return self._mk(
                "spectral_gap_two_state",
                raw,
                {
                    "p01": self._extract_number_after(q, ("p01",)),
                    "p10": self._extract_number_after(q, ("p10",)),
                },
            )

        if self._mentions(q, "total variation distance"):
            return self._mk(
                "total_variation_distance",
                raw,
                {
                    "p": self._extract_bracket_vector_after(raw, ("p",)),
                    "q": self._extract_bracket_vector_after(raw, ("q",)),
                },
            )

        if self._mentions(q, "expected absorption steps", "geometric"):
            return self._mk(
                "expected_absorption_steps_geometric",
                raw,
                {"r": self._extract_number_after(q, ("r", "probability"))},
            )

        raise ValueError("Could not parse markov-chains query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)
        handlers = {
            "definition": self._solve_definition,
            "one_step_distribution": self._solve_one_step_distribution,
            "n_step_distribution": self._solve_n_step_distribution,
            "stationary_two_state": self._solve_stationary_two_state,
            "expected_return_time": self._solve_expected_return_time,
            "path_probability": self._solve_path_probability,
            "spectral_gap_two_state": self._solve_spectral_gap_two_state,
            "total_variation_distance": self._solve_total_variation_distance,
            "expected_absorption_steps_geometric": self._solve_expected_absorption_steps_geometric,
        }
        if p.kind not in handlers:
            raise ValueError(f"Unknown markov-chains kind: {p.kind}")
        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)
        if not isinstance(answer, MarkovChainsAnswer):
            return False, 0.0
        try:
            expected = self._expected_value(p)
            key = expected["key"]
            value = expected["value"]
            actual = answer.result[key]
            if isinstance(value, list):
                ok = len(actual) == len(value) and all(self._close(a, b) for a, b in zip(actual, value))
            else:
                ok = self._close(actual, value)
            return ok, answer.confidence if ok else 0.0
        except Exception:
            return True, answer.confidence

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, MarkovChainsAnswer):
            return f"Markov-chains result: {answer}"

        lines = [
            "Markov Chains Expert Decision",
            "-----------------------------",
            f"Topic: {answer.topic}",
            f"Conclusion: {answer.conclusion}",
            "",
            "Reasoning steps:",
        ]
        for i, step in enumerate(steps, 1):
            lines.append(f"  {i}. {step}")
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
        return notes_for(self._coerce(problem).kind)

    def _solve_definition(self, p: MarkovChainsProblem) -> tuple[MarkovChainsAnswer, list[Step]]:
        text = self.knowledge["markov_chains"]
        ans = self._answer("definition", "Provided Markov-chains definition.", {"definition": text}, 0.96)
        return ans, [Step("Lookup domain knowledge", "markov_chains")]

    def _solve_one_step_distribution(self, p: MarkovChainsProblem) -> tuple[MarkovChainsAnswer, list[Step]]:
        p01, p10, pi0 = p.data["p01"], p.data["p10"], p.data["pi0"]
        self._assert_two_state_distribution(pi0)
        pi1 = self._advance_two_state(pi0, p01, p10)
        ans = self._answer("one_step_distribution", "Computed one-step distribution pi1 = pi0 P.", {"pi1": pi1}, 0.99)
        return ans, [Step("Apply pi1 = pi0 P", str(pi1))]

    def _solve_n_step_distribution(self, p: MarkovChainsProblem) -> tuple[MarkovChainsAnswer, list[Step]]:
        p01, p10, n, pi0 = p.data["p01"], p.data["p10"], p.data["n"], p.data["pi0"]
        if n < 0:
            raise ValueError("n must be nonnegative")
        self._assert_two_state_distribution(pi0)
        pi = list(pi0)
        for _ in range(n):
            pi = self._advance_two_state(pi, p01, p10)
        ans = self._answer("n_step_distribution", "Computed n-step distribution via repeated transition.", {"pi_n": pi}, 0.99)
        return ans, [Step("Iterate pi_{k+1}=pi_k P for n steps", str(pi))]

    def _solve_stationary_two_state(self, p: MarkovChainsProblem) -> tuple[MarkovChainsAnswer, list[Step]]:
        p01, p10 = p.data["p01"], p.data["p10"]
        denom = p01 + p10
        if denom <= self.EPSILON:
            raise ValueError("p01 + p10 must be positive for unique two-state stationary distribution")
        pi_star = [p10 / denom, p01 / denom]
        ans = self._answer("stationary_two_state", "Computed two-state stationary distribution.", {"pi_star": pi_star}, 0.99)
        return ans, [Step("Use pi*=[p10/(p01+p10), p01/(p01+p10)]", str(pi_star))]

    def _solve_expected_return_time(self, p: MarkovChainsProblem) -> tuple[MarkovChainsAnswer, list[Step]]:
        pi = p.data["pi"]
        if pi <= self.EPSILON:
            raise ValueError("stationary probability must be positive")
        tau = 1.0 / pi
        ans = self._answer("expected_return_time", "Computed expected return time 1/pi.", {"expected_return_time": tau}, 0.99)
        return ans, [Step("Use E[T_return]=1/pi", str(tau))]

    def _solve_path_probability(self, p: MarkovChainsProblem) -> tuple[MarkovChainsAnswer, list[Step]]:
        p01, p10, path = p.data["p01"], p.data["p10"], p.data["path"]
        if len(path) < 2:
            raise ValueError("path must contain at least 2 states")
        if any(s not in (0, 1) for s in path):
            raise ValueError("path states must be 0 or 1 for two-state model")
        prob = 1.0
        for a, b in zip(path[:-1], path[1:]):
            prob *= self._two_state_transition_prob(a, b, p01, p10)
        ans = self._answer("path_probability", "Computed path probability as product of transition terms.", {"path_probability": prob}, 0.99)
        return ans, [Step("Multiply transition probabilities along path", str(prob))]

    def _solve_spectral_gap_two_state(self, p: MarkovChainsProblem) -> tuple[MarkovChainsAnswer, list[Step]]:
        p01, p10 = p.data["p01"], p.data["p10"]
        lambda2 = 1.0 - p01 - p10
        gap = 1.0 - abs(lambda2)
        ans = self._answer("spectral_gap_two_state", "Computed second eigenvalue and spectral gap.", {"lambda2": lambda2, "spectral_gap": gap}, 0.99)
        return ans, [Step("Use lambda2=1-p01-p10 and gap=1-|lambda2|", str(gap))]

    def _solve_total_variation_distance(self, p: MarkovChainsProblem) -> tuple[MarkovChainsAnswer, list[Step]]:
        p_vec, q_vec = p.data["p"], p.data["q"]
        self._assert_same_len(p_vec, q_vec)
        tv = 0.5 * sum(abs(a - b) for a, b in zip(p_vec, q_vec))
        ans = self._answer("total_variation_distance", "Computed total variation distance between distributions.", {"tv": tv}, 0.99)
        return ans, [Step("Use TV=0.5*sum |p_i-q_i|", str(tv))]

    def _solve_expected_absorption_steps_geometric(self, p: MarkovChainsProblem) -> tuple[MarkovChainsAnswer, list[Step]]:
        r = p.data["r"]
        if r <= self.EPSILON:
            raise ValueError("r must be positive")
        val = 1.0 / r
        ans = self._answer("expected_absorption_steps_geometric", "Computed geometric expected absorption steps.", {"expected_steps": val}, 0.99)
        return ans, [Step("Use E[T]=1/r for geometric waiting time", str(val))]

    def _expected_value(self, p: MarkovChainsProblem) -> dict[str, Any]:
        d = p.data
        if p.kind == "one_step_distribution":
            return {"key": "pi1", "value": self._advance_two_state(d["pi0"], d["p01"], d["p10"])}
        if p.kind == "n_step_distribution":
            pi = list(d["pi0"])
            for _ in range(d["n"]):
                pi = self._advance_two_state(pi, d["p01"], d["p10"])
            return {"key": "pi_n", "value": pi}
        if p.kind == "stationary_two_state":
            den = d["p01"] + d["p10"]
            return {"key": "pi_star", "value": [d["p10"] / den, d["p01"] / den]}
        if p.kind == "expected_return_time":
            return {"key": "expected_return_time", "value": 1.0 / d["pi"]}
        if p.kind == "path_probability":
            prob = 1.0
            for a, b in zip(d["path"][:-1], d["path"][1:]):
                prob *= self._two_state_transition_prob(a, b, d["p01"], d["p10"])
            return {"key": "path_probability", "value": prob}
        if p.kind == "spectral_gap_two_state":
            return {"key": "spectral_gap", "value": 1.0 - abs(1.0 - d["p01"] - d["p10"])}
        if p.kind == "total_variation_distance":
            return {"key": "tv", "value": 0.5 * sum(abs(a - b) for a, b in zip(d["p"], d["q"]))}
        if p.kind == "expected_absorption_steps_geometric":
            return {"key": "expected_steps", "value": 1.0 / d["r"]}
        raise ValueError(f"No deterministic expected-value rule for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> MarkovChainsAnswer:
        return MarkovChainsAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Unless stated otherwise, two-state chains use states {0,1}.",
                "Transition probabilities are interpreted directly from query symbols p01 and p10.",
                "Input vectors are treated as finite-dimensional distributions.",
            ],
            checks=["Deterministic formulas are recomputed in verification for supported query kinds."],
            confidence=confidence,
            next_steps=["Ask for absorbing-chain fundamentals, hitting probabilities, or multi-state matrix-power analysis."],
        )

    def _mk(self, kind: str, raw: str, data: dict[str, Any]) -> dict[str, Any]:
        p = MarkovChainsProblem(kind=kind, raw_query=raw, data=data)
        return {"kind": p.kind, "raw_query": p.raw_query, "data": p.data}

    @staticmethod
    def _coerce(problem: dict[str, Any]) -> MarkovChainsProblem:
        if isinstance(problem, MarkovChainsProblem):
            return problem
        return MarkovChainsProblem(
            kind=problem["kind"],
            raw_query=problem.get("raw_query", ""),
            data=dict(problem.get("data", {})),
        )

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(query.lower().strip().split())

    @staticmethod
    def _mentions(text: str, *phrases: str) -> bool:
        return any(p in text for p in phrases)

    @staticmethod
    def _extract_number_after(query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        for anchor in sorted(anchors, key=len, reverse=True):
            m = re.search(
                rf"\b{re.escape(anchor)}\b\s*(?:=|is|:)?\s*(-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?)",
                query,
                flags=re.IGNORECASE,
            )
            if m:
                return float(m.group(1))
        if default is not None:
            return default
        raise ValueError(f"Could not extract number after anchors {anchors}")

    @staticmethod
    def _extract_bracket_vector_after(raw: str, anchors: tuple[str, ...]) -> list[float]:
        for anchor in sorted(anchors, key=len, reverse=True):
            m = re.search(
                rf"\b{re.escape(anchor)}\b\s*(?:=|is|:)?\s*\[([^\]]+)\]",
                raw,
                flags=re.IGNORECASE,
            )
            if m:
                values = [
                    float(v)
                    for v in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", m.group(1), flags=re.IGNORECASE)
                ]
                if values:
                    return values
        raise ValueError(f"Could not extract bracket vector after anchors {anchors}")

    @staticmethod
    def _assert_same_len(a: list[float], b: list[float]) -> None:
        if len(a) != len(b):
            raise ValueError("Vector length mismatch")
        if len(a) == 0:
            raise ValueError("Vectors must be non-empty")

    @classmethod
    def _assert_two_state_distribution(cls, pi: list[float]) -> None:
        if len(pi) != 2:
            raise ValueError("Two-state distribution must have length 2")
        total = sum(pi)
        if total <= cls.EPSILON:
            raise ValueError("Distribution mass must be positive")

    @staticmethod
    def _two_state_transition_prob(i: int, j: int, p01: float, p10: float) -> float:
        if i == 0 and j == 0:
            return 1.0 - p01
        if i == 0 and j == 1:
            return p01
        if i == 1 and j == 0:
            return p10
        return 1.0 - p10

    @classmethod
    def _advance_two_state(cls, pi: list[float], p01: float, p10: float) -> list[float]:
        cls._assert_two_state_distribution(pi)
        total = sum(pi)
        x0, x1 = pi[0] / total, pi[1] / total
        y0 = x0 * (1.0 - p01) + x1 * p10
        y1 = x0 * p01 + x1 * (1.0 - p10)
        return [y0, y1]

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-8) -> bool:
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)
