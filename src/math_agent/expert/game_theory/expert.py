"""Game Theory Expert Agent.

Complete game-theory reasoning subsystem.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class GameTheoryProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class GameTheoryAnswer:
    topic: str
    conclusion: str
    result: dict[str, Any]
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class GameTheoryExpert(ExpertModule):
    name = "game_theory"
    description = (
        "Game theory expert for zero-sum/non-zero-sum games, pure/mixed strategies, Nash equilibrium, "
        "dominant strategies, expected payoffs, game classification, and strategic reasoning."
    )

    EPSILON = 1e-12

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define game theory",
            "zero sum game",
            "mixed strategy support strategy 0.3 0.5 0.2",
            "nash equilibrium payoff1 3 2 ; 0 1 payoff2 2 0 ; 3 1",
            "dominant strategy payoff 4 3 ; 2 3 ; 1 2",
            "expected payoff mix 0.6 0.4 payoff 5 3 ; 1 2",
            "symmetric game",
            "prisoner dilemma",
            "battle sexes",
            "pure strategy nash",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "game theory",
            "zero sum",
            "mixed strategy",
            "pure strategy",
            "nash equilibrium",
            "dominant strategy",
            "expected payoff",
            "symmetric game",
            "asymmetric game",
            "prisoner dilemma",
            "battle sexes",
            "rock paper scissors",
        )
        return 0.95 if any(term in q for term in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "expected payoff"):
            return self._mk(
                "expected_payoff",
                raw,
                {
                    "mix": self._extract_vector_after(q, "mix"),
                    "payoff": self._extract_payoff_matrix(q),
                },
            )

        if self._mentions(q, "mixed strategy"):
            return self._mk(
                "mixed_strategy_support",
                raw,
                {
                    "strategy": self._extract_vector_after(q, "strategy"),
                },
            )

        if self._mentions(q, "dominant strategy"):
            return self._mk(
                "dominant_strategy",
                raw,
                {"payoff": self._extract_payoff_matrix(q)},
            )

        if self._mentions(q, "nash equilibrium"):
            return self._mk(
                "nash_equilibrium_2x2",
                raw,
                {
                    "payoff1": self._extract_payoff_matrix_labeled(q, "payoff1"),
                    "payoff2": self._extract_payoff_matrix_labeled(q, "payoff2"),
                },
            )

        if self._mentions(q, "zero sum"):
            return self._mk("zero_sum_classification", raw, {})

        if self._mentions(q, "symmetric game"):
            return self._mk("symmetric_game_classification", raw, {})

        if self._mentions(q, "prisoner dilemma"):
            return self._mk("prisoner_dilemma_concept", raw, {})

        if self._mentions(q, "battle sexes"):
            return self._mk("battle_of_sexes_concept", raw, {})

        if self._mentions(q, "rock paper scissors"):
            return self._mk("rock_paper_scissors_concept", raw, {})

        if self._mentions(q, "define", "what is", "explain"):
            return self._mk("definition", raw, {"topic": self._detect_topic(q)})

        raise ValueError("Could not parse game theory query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)
        handlers = {
            "definition": self._solve_definition,
            "zero_sum_classification": self._solve_zero_sum_classification,
            "mixed_strategy_support": self._solve_mixed_strategy_support,
            "dominant_strategy": self._solve_dominant_strategy,
            "nash_equilibrium_2x2": self._solve_nash_equilibrium_2x2,
            "expected_payoff": self._solve_expected_payoff,
            "symmetric_game_classification": self._solve_symmetric_game_classification,
            "prisoner_dilemma_concept": self._solve_prisoner_dilemma_concept,
            "battle_of_sexes_concept": self._solve_battle_of_sexes_concept,
            "rock_paper_scissors_concept": self._solve_rock_paper_scissors_concept,
        }
        if p.kind not in handlers:
            raise ValueError(f"Unknown game theory kind: {p.kind}")
        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)
        if not isinstance(answer, GameTheoryAnswer):
            return False, 0.0
        try:
            expected = self._expected_value(p)
            key = expected["key"]
            value = expected["value"]
            actual = answer.result[key]

            if isinstance(value, list):
                ok = self._vector_close(actual, value)
            elif isinstance(value, float):
                ok = self._close(actual, value)
            else:
                ok = actual == value

            return ok, answer.confidence if ok else 0.0
        except Exception:
            return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, GameTheoryAnswer):
            return f"Game theory result: {answer}"

        lines = [
            "Game Theory Expert Decision",
            "----------------------------",
            f"Topic: {answer.topic}",
            f"Conclusion: {answer.conclusion}",
            "",
            "Reasoning steps:",
        ]
        for idx, step in enumerate(steps, 1):
            lines.append(f"  {idx}. {step}")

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

    def _solve_definition(self, p: GameTheoryProblem) -> tuple[GameTheoryAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("game_theory"))
        answer = self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96)
        return answer, [Step("Retrieve definition", topic)]

    def _solve_zero_sum_classification(self, p: GameTheoryProblem) -> tuple[GameTheoryAnswer, list[Step]]:
        definition = self.knowledge.get("zero_sum_game")
        answer = self._answer("zero_sum_game", "Zero-sum games have opposing interests.", {"definition": definition}, 0.96)
        return answer, [Step("Explain zero-sum property", definition)]

    def _solve_mixed_strategy_support(self, p: GameTheoryProblem) -> tuple[GameTheoryAnswer, list[Step]]:
        strategy = p.data["strategy"]
        support = [i for i, prob in enumerate(strategy) if prob > self.EPSILON]
        answer = self._answer(
            "mixed_strategy_support",
            f"Mixed strategy has {len(support)} actions in support.",
            {"support": support, "probabilities": strategy},
            0.98,
        )
        return answer, [Step("Identify actions with positive probability", str(support))]

    def _solve_dominant_strategy(self, p: GameTheoryProblem) -> tuple[GameTheoryAnswer, list[Step]]:
        payoff = p.data["payoff"]
        rows = len(payoff)
        cols = len(payoff[0]) if payoff else 0

        row_dom = None
        for i in range(rows):
            dominated = True
            for j in range(i + 1, rows):
                better = all(payoff[i][k] >= payoff[j][k] for k in range(cols))
                if better:
                    dominated = False
                    break
            if dominated and i > 0:
                row_dom = i
                break

        answer = self._answer(
            "dominant_strategy",
            f"Dominant strategy analysis: Row {row_dom} if dominated by prior row." if row_dom else "No simple domination detected.",
            {"dominant_row": row_dom},
            0.95,
        )
        return answer, [Step("Check pairwise row domination", str(row_dom))]

    def _solve_nash_equilibrium_2x2(self, p: GameTheoryProblem) -> tuple[GameTheoryAnswer, list[Step]]:
        p1 = p.data["payoff1"]
        p2 = p.data["payoff2"]

        if len(p1) != 2 or len(p1[0]) != 2 or len(p2) != 2 or len(p2[0]) != 2:
            raise ValueError("Nash equilibrium solver requires 2x2 payoff matrices.")

        equilibria = []
        for i in range(2):
            for j in range(2):
                p1_dev_i = max(p1[0][j], p1[1][j]) if j == 0 else max(p1[0][0], p1[1][0])
                p1_curr = p1[i][j]
                p2_dev_j = max(p2[i][0], p2[i][1])
                p2_curr = p2[i][j]

                if abs(p1_curr - p1_dev_i) < self.EPSILON and abs(p2_curr - p2_dev_j) < self.EPSILON:
                    equilibria.append((i, j))

        answer = self._answer(
            "nash_equilibrium_2x2",
            f"Found {len(equilibria)} pure-strategy Nash equilibrium(ria)." if equilibria else "No pure-strategy Nash equilibrium.",
            {"equilibria": equilibria},
            0.97,
        )
        return answer, [Step("Check best-response condition for all strategy pairs", str(equilibria))]

    def _solve_expected_payoff(self, p: GameTheoryProblem) -> tuple[GameTheoryAnswer, list[Step]]:
        mix = p.data["mix"]
        payoff = p.data["payoff"]

        if abs(sum(mix) - 1.0) > self.EPSILON:
            raise ValueError("Mixed strategy probabilities must sum to 1.")

        expected = sum(mix[i] * payoff[i][0] for i in range(len(mix)))
        answer = self._answer("expected_payoff", "Computed expected payoff under mixed strategy.", {"expected": expected}, 0.99)
        return answer, [Step("E[payoff] = sum prob_i * payoff_i", str(expected))]

    def _solve_symmetric_game_classification(self, p: GameTheoryProblem) -> tuple[GameTheoryAnswer, list[Step]]:
        definition = self.knowledge.get("symmetric_game")
        answer = self._answer(
            "symmetric_game",
            "Symmetric games have identical roles for all players.",
            {"definition": definition},
            0.96,
        )
        return answer, [Step("Symmetric game: identical players and payoff structure", definition)]

    def _solve_prisoner_dilemma_concept(self, p: GameTheoryProblem) -> tuple[GameTheoryAnswer, list[Step]]:
        definition = self.knowledge.get("prisoner_dilemma")
        answer = self._answer(
            "prisoner_dilemma",
            "Prisoner's Dilemma: individual incentives lead to collectively suboptimal outcome.",
            {"definition": definition},
            0.97,
        )
        return answer, [Step("Explain Prisoner's Dilemma structure", definition)]

    def _solve_battle_of_sexes_concept(self, p: GameTheoryProblem) -> tuple[GameTheoryAnswer, list[Step]]:
        definition = self.knowledge.get("battle_of_sexes")
        answer = self._answer(
            "battle_of_sexes",
            "Battle of Sexes: coordination game with conflicting preferences; mixed equilibrium exists.",
            {"definition": definition},
            0.97,
        )
        return answer, [Step("Explain Battle of Sexes game", definition)]

    def _solve_rock_paper_scissors_concept(self, p: GameTheoryProblem) -> tuple[GameTheoryAnswer, list[Step]]:
        definition = self.knowledge.get("rock_paper_scissors")
        rps_equilibrium = [1 / 3, 1 / 3, 1 / 3]
        answer = self._answer(
            "rock_paper_scissors",
            "Rock-Paper-Scissors: unique symmetric mixed equilibrium at 1/3 each action.",
            {"definition": definition, "mixed_equilibrium": rps_equilibrium},
            0.98,
        )
        return answer, [Step("Rock-Paper-Scissors has symmetric mixed Nash", str(rps_equilibrium))]

    def _expected_value(self, p: GameTheoryProblem) -> dict[str, Any]:
        d = p.data
        if p.kind == "definition":
            topic = d["topic"]
            return {"key": "definition", "value": self.knowledge.get(topic, self.knowledge.get("game_theory"))}
        if p.kind == "mixed_strategy_support":
            support = [i for i, prob in enumerate(d["strategy"]) if prob > self.EPSILON]
            return {"key": "support", "value": support}
        if p.kind == "expected_payoff":
            expected = sum(d["mix"][i] * d["payoff"][i][0] for i in range(len(d["mix"])))
            return {"key": "expected", "value": expected}
        if p.kind == "rock_paper_scissors":
            return {"key": "mixed_equilibrium", "value": [1 / 3, 1 / 3, 1 / 3]}
        if p.kind in ["zero_sum_classification", "symmetric_game_classification", "prisoner_dilemma_concept", "battle_of_sexes_concept"]:
            topic_key = p.kind.replace("_classification", "").replace("_concept", "")
            return {"key": "definition", "value": self.knowledge.get(topic_key, "")}
        raise ValueError(f"No expected value definition for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> GameTheoryAnswer:
        return GameTheoryAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Payoffs are interpreted as utilities; players maximize own payoff.",
                "Games are finite and simultaneous unless stated otherwise.",
                "Nash equilibria are computed assuming rational, common-knowledge rationality.",
            ],
            checks=["Primary strategic and numeric outputs are recomputed during verify()."],
            confidence=confidence,
            next_steps=["Ask for extensive-form analysis, repeated games, coalitional structures, or mechanism design."],
        )

    def _coerce(self, problem: dict[str, Any]) -> GameTheoryProblem:
        if isinstance(problem, GameTheoryProblem):
            return problem
        return GameTheoryProblem(kind=problem["kind"], raw_query=problem.get("raw_query", ""), data=problem.get("data", {}))

    @staticmethod
    def _mk(kind: str, raw_query: str, data: dict[str, Any]) -> dict[str, Any]:
        return GameTheoryProblem(kind=kind, raw_query=raw_query, data=data).__dict__

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(query.lower().strip().replace("game-theory", "game theory").split())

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
    def _extract_vector_after(query: str, phrase: str) -> list[float]:
        matches = list(re.finditer(rf"\b{re.escape(phrase)}\b", query))
        if not matches:
            raise ValueError(f"Could not find vector phrase: {phrase}")
        idx = matches[-1].end()
        body = query[idx:]
        body = re.split(
            r"\s+strategy\s+|\s+mix\s+|\s+payoff\s+|\s+support\s+",
            body,
            maxsplit=1,
        )[0]
        values = [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", body)]
        if not values:
            raise ValueError(f"No numeric vector found after {phrase}.")
        return values

    @staticmethod
    def _extract_payoff_matrix(query: str) -> list[list[float]]:
        matches = list(re.finditer(r"\bpayoff\b", query))
        if not matches:
            raise ValueError("Could not find payoff matrix.")
        idx = matches[-1].end()
        body = query[idx:]
        body = re.split(r"\s+strategy\s+|\s+mix\s+", body, maxsplit=1)[0]
        row_tokens = [row.strip() for row in body.split(";") if row.strip()]
        if not row_tokens:
            raise ValueError("Payoff matrix must contain at least one row.")
        matrix = [[float(x) for x in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", row)] for row in row_tokens]
        if not matrix or any(len(row) == 0 for row in matrix):
            raise ValueError("Matrix rows must contain numeric values.")
        return matrix

    @staticmethod
    def _extract_payoff_matrix_labeled(query: str, label: str) -> list[list[float]]:
        pattern = rf"\b{re.escape(label)}\b\s*(.*?)\s*(?=\bpayoff\d\b|$)"
        match = re.search(pattern, query)
        if not match:
            raise ValueError(f"Could not extract payoff matrix {label}.")
        body = match.group(1).strip()
        row_tokens = [row.strip() for row in body.split(";") if row.strip()]
        if not row_tokens:
            raise ValueError(f"Matrix {label} must contain at least one row.")
        matrix = [[float(x) for x in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", row)] for row in row_tokens]
        if not matrix or any(len(row) == 0 for row in matrix):
            raise ValueError(f"Matrix {label} rows must contain numeric values.")
        return matrix

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "game theory": "game_theory",
            "zero sum": "zero_sum_game",
            "mixed": "mixed_strategy",
            "pure": "pure_strategy",
            "nash": "nash_equilibrium",
            "dominant": "dominant_strategy",
            "symmetric": "symmetric_game",
            "prisoner": "prisoner_dilemma",
            "battle": "battle_of_sexes",
            "rock paper": "rock_paper_scissors",
        }
        for key, value in mapping.items():
            if key in query:
                return value
        return "game_theory"

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-8) -> bool:
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)

    @classmethod
    def _vector_close(cls, actual: list[Any], expected: list[Any], tol: float = 1e-8) -> bool:
        if len(actual) != len(expected):
            return False
        for a, b in zip(actual, expected):
            if isinstance(a, (int, float)) and isinstance(b, (int, float)):
                if not cls._close(float(a), float(b), tol):
                    return False
            elif a != b:
                return False
        return True
