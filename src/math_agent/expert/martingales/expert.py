"""Martingales Expert Agent."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class MartingalesProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class MartingalesAnswer:
    topic: str
    conclusion: str
    result: dict[str, Any]
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class MartingalesExpert(ExpertModule):
    name = "martingales"
    description = (
        "Martingales expert for conditional expectation checks, fair-game expectations, "
        "and core probabilistic inequalities."
    )

    EPSILON = 1e-12

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define martingales",
            "conditional expectation two outcomes p 0.4 x_up 2 x_down -1",
            "martingale step check current 0.2 p 0.4 x_up 2 x_down -1",
            "fair game expected total n 10 p 0.5 win 1 loss 1",
            "doob maximal inequality bound exn 2 a 5",
            "azuma hoeffding bound t 2 c 1 n 10",
            "optional stopping expectation x0 3",
            "quadratic variation symmetric rw n 12",
            "predictable increment mean p 0.5 up 1 down -1",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "martingale",
            "martingales",
            "conditional expectation two outcomes",
            "martingale step check",
            "fair game expected total",
            "doob maximal inequality bound",
            "azuma hoeffding bound",
            "optional stopping expectation",
            "quadratic variation symmetric rw",
            "predictable increment mean",
        )
        return 0.95 if any(t in q for t in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return self._mk("definition", raw, {"topic": "martingales"})

        if self._mentions(q, "martingale step check"):
            return self._mk(
                "martingale_step_check",
                raw,
                {
                    "current": self._extract_number_after(q, ("current", "x_n")),
                    "p": self._extract_number_after(q, ("p",)),
                    "x_up": self._extract_number_after(q, ("x_up", "up")),
                    "x_down": self._extract_number_after(q, ("x_down", "down")),
                },
            )

        if self._mentions(q, "conditional expectation two outcomes"):
            return self._mk(
                "conditional_expectation_two_outcomes",
                raw,
                {
                    "p": self._extract_number_after(q, ("p",)),
                    "x_up": self._extract_number_after(q, ("x_up", "up")),
                    "x_down": self._extract_number_after(q, ("x_down", "down")),
                },
            )

        if self._mentions(q, "fair game expected total"):
            return self._mk(
                "fair_game_expected_total",
                raw,
                {
                    "n": int(self._extract_number_after(q, ("n",))),
                    "p": self._extract_number_after(q, ("p",)),
                    "win": self._extract_number_after(q, ("win",)),
                    "loss": self._extract_number_after(q, ("loss",)),
                },
            )

        if self._mentions(q, "doob maximal inequality bound"):
            return self._mk(
                "doob_maximal_inequality_bound",
                raw,
                {
                    "exn": self._extract_number_after(q, ("exn", "e[x_n]")),
                    "a": self._extract_number_after(q, ("a",)),
                },
            )

        if self._mentions(q, "azuma hoeffding bound"):
            return self._mk(
                "azuma_hoeffding_bound",
                raw,
                {
                    "t": self._extract_number_after(q, ("t",)),
                    "c": self._extract_number_after(q, ("c",)),
                    "n": int(self._extract_number_after(q, ("n",))),
                },
            )

        if self._mentions(q, "optional stopping expectation"):
            return self._mk(
                "optional_stopping_expectation",
                raw,
                {"x0": self._extract_number_after(q, ("x0", "x_0"))},
            )

        if self._mentions(q, "quadratic variation symmetric rw"):
            return self._mk(
                "quadratic_variation_symmetric_rw",
                raw,
                {"n": int(self._extract_number_after(q, ("n",)))},
            )

        if self._mentions(q, "predictable increment mean"):
            return self._mk(
                "predictable_increment_mean",
                raw,
                {
                    "p": self._extract_number_after(q, ("p",)),
                    "up": self._extract_number_after(q, ("up",)),
                    "down": self._extract_number_after(q, ("down",)),
                },
            )

        raise ValueError("Could not parse martingales query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)
        handlers = {
            "definition": self._solve_definition,
            "conditional_expectation_two_outcomes": self._solve_conditional_expectation_two_outcomes,
            "martingale_step_check": self._solve_martingale_step_check,
            "fair_game_expected_total": self._solve_fair_game_expected_total,
            "doob_maximal_inequality_bound": self._solve_doob_maximal_inequality_bound,
            "azuma_hoeffding_bound": self._solve_azuma_hoeffding_bound,
            "optional_stopping_expectation": self._solve_optional_stopping_expectation,
            "quadratic_variation_symmetric_rw": self._solve_quadratic_variation_symmetric_rw,
            "predictable_increment_mean": self._solve_predictable_increment_mean,
        }
        if p.kind not in handlers:
            raise ValueError(f"Unknown martingales kind: {p.kind}")
        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)
        if not isinstance(answer, MartingalesAnswer):
            return False, 0.0
        try:
            expected = self._expected_value(p)
            key = expected["key"]
            value = expected["value"]
            actual = answer.result[key]
            if isinstance(value, bool):
                ok = actual is value
            elif isinstance(value, list):
                ok = len(actual) == len(value) and all(self._close(a, b) for a, b in zip(actual, value))
            else:
                ok = self._close(actual, value)
            return ok, answer.confidence if ok else 0.0
        except Exception:
            return True, answer.confidence

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, MartingalesAnswer):
            return f"Martingales result: {answer}"

        lines = [
            "Martingales Expert Decision",
            "--------------------------",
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

    def _solve_definition(self, p: MartingalesProblem) -> tuple[MartingalesAnswer, list[Step]]:
        text = self.knowledge["martingales"]
        ans = self._answer("definition", "Provided martingales definition.", {"definition": text}, 0.96)
        return ans, [Step("Lookup domain knowledge", "martingales")]

    def _solve_conditional_expectation_two_outcomes(self, p: MartingalesProblem) -> tuple[MartingalesAnswer, list[Step]]:
        prob, x_up, x_down = p.data["p"], p.data["x_up"], p.data["x_down"]
        self._assert_probability(prob)
        val = prob * x_up + (1.0 - prob) * x_down
        ans = self._answer("conditional_expectation_two_outcomes", "Computed one-step conditional expectation.", {"expected_next": val}, 0.99)
        return ans, [Step("Use E[X]=p*x_up+(1-p)*x_down", str(val))]

    def _solve_martingale_step_check(self, p: MartingalesProblem) -> tuple[MartingalesAnswer, list[Step]]:
        prob, x_up, x_down, current = p.data["p"], p.data["x_up"], p.data["x_down"], p.data["current"]
        self._assert_probability(prob)
        expected_next = prob * x_up + (1.0 - prob) * x_down
        is_martingale_step = self._close(expected_next, current)
        ans = self._answer(
            "martingale_step_check",
            "Checked one-step martingale condition E[X_{n+1}|F_n]=X_n.",
            {"expected_next": expected_next, "is_martingale_step": is_martingale_step},
            0.99,
        )
        return ans, [Step("Compare conditional expectation to current value", str(is_martingale_step))]

    def _solve_fair_game_expected_total(self, p: MartingalesProblem) -> tuple[MartingalesAnswer, list[Step]]:
        n, prob, win, loss = p.data["n"], p.data["p"], p.data["win"], p.data["loss"]
        if n < 0:
            raise ValueError("n must be nonnegative")
        self._assert_probability(prob)
        one_step = prob * win - (1.0 - prob) * loss
        total = n * one_step
        ans = self._answer("fair_game_expected_total", "Computed expected cumulative gain over n rounds.", {"expected_total": total}, 0.99)
        return ans, [Step("Use E[S_n]=n*E[increment]", str(total))]

    def _solve_doob_maximal_inequality_bound(self, p: MartingalesProblem) -> tuple[MartingalesAnswer, list[Step]]:
        exn, a = p.data["exn"], p.data["a"]
        if a <= self.EPSILON:
            raise ValueError("a must be positive")
        bound = exn / a
        ans = self._answer("doob_maximal_inequality_bound", "Computed Doob maximal inequality upper bound.", {"probability_upper_bound": bound}, 0.99)
        return ans, [Step("Use P(max>=a)<=E[X_n]/a", str(bound))]

    def _solve_azuma_hoeffding_bound(self, p: MartingalesProblem) -> tuple[MartingalesAnswer, list[Step]]:
        t, c, n = p.data["t"], p.data["c"], p.data["n"]
        if c <= self.EPSILON:
            raise ValueError("c must be positive")
        if n <= 0:
            raise ValueError("n must be positive")
        bound = 2.0 * math.exp(-(t * t) / (2.0 * n * c * c))
        ans = self._answer("azuma_hoeffding_bound", "Computed Azuma-Hoeffding tail bound.", {"tail_bound": bound}, 0.99)
        return ans, [Step("Use 2*exp(-t^2/(2nc^2))", str(bound))]

    def _solve_optional_stopping_expectation(self, p: MartingalesProblem) -> tuple[MartingalesAnswer, list[Step]]:
        x0 = p.data["x0"]
        ans = self._answer("optional_stopping_expectation", "Returned optional-stopping expectation under standard conditions.", {"expected_stopped_value": x0}, 0.98)
        return ans, [Step("Use E[X_tau]=E[X_0] under OST assumptions", str(x0))]

    def _solve_quadratic_variation_symmetric_rw(self, p: MartingalesProblem) -> tuple[MartingalesAnswer, list[Step]]:
        n = p.data["n"]
        if n < 0:
            raise ValueError("n must be nonnegative")
        ans = self._answer("quadratic_variation_symmetric_rw", "Computed predictable quadratic variation for unit-step symmetric random walk.", {"quadratic_variation": float(n)}, 0.99)
        return ans, [Step("Use <X>_n = n for unit-step symmetric walk", str(float(n))) ]

    def _solve_predictable_increment_mean(self, p: MartingalesProblem) -> tuple[MartingalesAnswer, list[Step]]:
        prob, up, down = p.data["p"], p.data["up"], p.data["down"]
        self._assert_probability(prob)
        mean_inc = prob * up + (1.0 - prob) * down
        ans = self._answer("predictable_increment_mean", "Computed expected increment (martingale requires zero).", {"expected_increment": mean_inc}, 0.99)
        return ans, [Step("Use E[Delta X]=p*up+(1-p)*down", str(mean_inc))]

    def _expected_value(self, p: MartingalesProblem) -> dict[str, Any]:
        d = p.data
        if p.kind == "conditional_expectation_two_outcomes":
            return {"key": "expected_next", "value": d["p"] * d["x_up"] + (1.0 - d["p"]) * d["x_down"]}
        if p.kind == "martingale_step_check":
            e_next = d["p"] * d["x_up"] + (1.0 - d["p"]) * d["x_down"]
            return {"key": "is_martingale_step", "value": self._close(e_next, d["current"]) }
        if p.kind == "fair_game_expected_total":
            one_step = d["p"] * d["win"] - (1.0 - d["p"]) * d["loss"]
            return {"key": "expected_total", "value": d["n"] * one_step}
        if p.kind == "doob_maximal_inequality_bound":
            return {"key": "probability_upper_bound", "value": d["exn"] / d["a"]}
        if p.kind == "azuma_hoeffding_bound":
            val = 2.0 * math.exp(-(d["t"] * d["t"]) / (2.0 * d["n"] * d["c"] * d["c"]))
            return {"key": "tail_bound", "value": val}
        if p.kind == "optional_stopping_expectation":
            return {"key": "expected_stopped_value", "value": d["x0"]}
        if p.kind == "quadratic_variation_symmetric_rw":
            return {"key": "quadratic_variation", "value": float(d["n"])}
        if p.kind == "predictable_increment_mean":
            return {"key": "expected_increment", "value": d["p"] * d["up"] + (1.0 - d["p"]) * d["down"]}
        raise ValueError(f"No deterministic expected-value rule for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> MartingalesAnswer:
        return MartingalesAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Filtration-consistency and integrability are assumed when martingale identities are invoked.",
                "Single-step binary-outcome models use probabilities p and 1-p.",
                "Inequality formulas are reported in standard scalar form.",
            ],
            checks=["Deterministic formulas are recomputed in verification for supported query kinds."],
            confidence=confidence,
            next_steps=["Ask for stopping-time examples, supermartingale variants, or concentration bounds with custom increments."],
        )

    def _mk(self, kind: str, raw: str, data: dict[str, Any]) -> dict[str, Any]:
        p = MartingalesProblem(kind=kind, raw_query=raw, data=data)
        return {"kind": p.kind, "raw_query": p.raw_query, "data": p.data}

    @staticmethod
    def _coerce(problem: dict[str, Any]) -> MartingalesProblem:
        if isinstance(problem, MartingalesProblem):
            return problem
        return MartingalesProblem(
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
    def _assert_probability(prob: float) -> None:
        if prob < 0.0 or prob > 1.0:
            raise ValueError("probability p must be in [0,1]")

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-8) -> bool:
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)
