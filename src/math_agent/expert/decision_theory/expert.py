"""Decision Theory Expert Agent.

Complete decision-theory reasoning subsystem.

Handles:
- decision theory definitions
- expected value
- expected utility
- expected loss
- Bayesian posterior update (binary hypothesis)
- decision matrix expected-value choice
- maximin criterion
- maximax criterion
- Laplace criterion
- Hurwicz alpha criterion
- regret table construction
- minimax regret decision
- expected value of perfect information (EVPI)
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class DecisionTheoryProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class DecisionTheoryAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class DecisionTheoryExpert(ExpertModule):
    name = "decision_theory"
    description = (
        "Decision theory expert for expected value/utility, Bayes updates, decision matrix criteria "
        "(maximin, maximax, Laplace, Hurwicz), regret analysis, minimax regret, and EVPI."
    )

    EPSILON = 1e-12

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define decision theory",
            "expected value outcomes 10 20 30 probabilities 0.2 0.3 0.5",
            "expected utility utilities 1 2 5 probabilities 0.2 0.3 0.5",
            "expected loss losses 1 4 9 probabilities 0.2 0.3 0.5",
            "bayes posterior prior 0.01 likelihood 0.95 false positive 0.05",
            "decision expected value payoffs 10 5;3 8 probabilities 0.6 0.4",
            "maximin payoffs 10 5;3 8",
            "maximax payoffs 10 5;3 8",
            "laplace payoffs 10 5;3 8",
            "hurwicz alpha 0.7 payoffs 10 5;3 8",
            "regret table payoffs 10 5;3 8",
            "minimax regret payoffs 10 5;3 8",
            "evpi payoffs 10 5;3 8 probabilities 0.6 0.4",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "decision theory",
            "expected value",
            "expected utility",
            "expected loss",
            "bayes posterior",
            "decision expected value",
            "maximin",
            "maximax",
            "laplace",
            "hurwicz",
            "regret table",
            "minimax regret",
            "evpi",
        )
        if any(term in q for term in terms):
            return 0.95
        return 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return DecisionTheoryProblem(
                kind="definition",
                raw_query=raw,
                data={"topic": self._detect_topic(q)},
            ).__dict__

        if self._mentions(q, "expected utility"):
            return DecisionTheoryProblem(
                kind="expected_utility",
                raw_query=raw,
                data={
                    "utilities": self._extract_vector_after(q, "utilities"),
                    "probabilities": self._extract_probability_vector_after(q, "probabilities"),
                },
            ).__dict__

        if self._mentions(q, "expected loss"):
            return DecisionTheoryProblem(
                kind="expected_loss",
                raw_query=raw,
                data={
                    "losses": self._extract_vector_after(q, "losses"),
                    "probabilities": self._extract_probability_vector_after(q, "probabilities"),
                },
            ).__dict__

        if self._mentions(q, "decision expected value"):
            return DecisionTheoryProblem(
                kind="decision_expected_value",
                raw_query=raw,
                data={
                    "payoffs": self._extract_matrix_after(raw, "payoffs"),
                    "probabilities": self._extract_probability_vector_after(q, "probabilities"),
                },
            ).__dict__

        if self._mentions(q, "minimax regret"):
            return DecisionTheoryProblem(
                kind="minimax_regret",
                raw_query=raw,
                data={"payoffs": self._extract_matrix_after(raw, "payoffs")},
            ).__dict__

        if self._mentions(q, "regret table"):
            return DecisionTheoryProblem(
                kind="regret_table",
                raw_query=raw,
                data={"payoffs": self._extract_matrix_after(raw, "payoffs")},
            ).__dict__

        if self._mentions(q, "hurwicz"):
            return DecisionTheoryProblem(
                kind="hurwicz",
                raw_query=raw,
                data={
                    "alpha": self._extract_probability_after(q, ("alpha",)),
                    "payoffs": self._extract_matrix_after(raw, "payoffs"),
                },
            ).__dict__

        if self._mentions(q, "laplace"):
            return DecisionTheoryProblem(
                kind="laplace",
                raw_query=raw,
                data={"payoffs": self._extract_matrix_after(raw, "payoffs")},
            ).__dict__

        if self._mentions(q, "maximin"):
            return DecisionTheoryProblem(
                kind="maximin",
                raw_query=raw,
                data={"payoffs": self._extract_matrix_after(raw, "payoffs")},
            ).__dict__

        if self._mentions(q, "maximax"):
            return DecisionTheoryProblem(
                kind="maximax",
                raw_query=raw,
                data={"payoffs": self._extract_matrix_after(raw, "payoffs")},
            ).__dict__

        if self._mentions(q, "evpi"):
            return DecisionTheoryProblem(
                kind="evpi",
                raw_query=raw,
                data={
                    "payoffs": self._extract_matrix_after(raw, "payoffs"),
                    "probabilities": self._extract_probability_vector_after(q, "probabilities"),
                },
            ).__dict__

        if self._mentions(q, "bayes posterior"):
            return DecisionTheoryProblem(
                kind="bayes_posterior",
                raw_query=raw,
                data={
                    "prior": self._extract_probability_after(q, ("prior",)),
                    "likelihood": self._extract_probability_after(q, ("likelihood", "sensitivity")),
                    "false_positive": self._extract_probability_after(q, ("false positive", "false_positive")),
                },
            ).__dict__

        if self._mentions(q, "expected value"):
            return DecisionTheoryProblem(
                kind="expected_value",
                raw_query=raw,
                data={
                    "outcomes": self._extract_vector_after(q, "outcomes"),
                    "probabilities": self._extract_probability_vector_after(q, "probabilities"),
                },
            ).__dict__

        raise ValueError("Could not parse decision theory query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)

        handlers = {
            "definition": self._solve_definition,
            "expected_value": self._solve_expected_value,
            "expected_utility": self._solve_expected_utility,
            "expected_loss": self._solve_expected_loss,
            "bayes_posterior": self._solve_bayes_posterior,
            "decision_expected_value": self._solve_decision_expected_value,
            "maximin": self._solve_maximin,
            "maximax": self._solve_maximax,
            "laplace": self._solve_laplace,
            "hurwicz": self._solve_hurwicz,
            "regret_table": self._solve_regret_table,
            "minimax_regret": self._solve_minimax_regret,
            "evpi": self._solve_evpi,
        }

        if p.kind not in handlers:
            raise ValueError(f"Unknown decision theory kind: {p.kind}")

        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)

        if not isinstance(answer, DecisionTheoryAnswer):
            return False, 0.0

        try:
            expected = self._expected_value(p)
            key = expected["key"]
            value = expected["value"]
            actual = answer.result[key]

            if isinstance(value, float):
                ok = self._close(actual, value)
            elif isinstance(value, list):
                ok = self._matrix_or_vector_close(actual, value)
            else:
                ok = actual == value

            return ok, answer.confidence if ok else 0.0
        except Exception:
            return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, DecisionTheoryAnswer):
            return f"Decision theory result: {answer}"

        lines = [
            "Decision Theory Expert Decision",
            "------------------------------",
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

    def _solve_definition(self, p: DecisionTheoryProblem) -> tuple[DecisionTheoryAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("decision_theory"))
        answer = self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96)
        return answer, [Step("Retrieve definition", topic)]

    def _solve_expected_value(self, p: DecisionTheoryProblem) -> tuple[DecisionTheoryAnswer, list[Step]]:
        outcomes = p.data["outcomes"]
        probabilities = p.data["probabilities"]
        self._require_same_length(outcomes, probabilities)
        self._validate_probabilities(probabilities)
        value = sum(outcome * prob for outcome, prob in zip(outcomes, probabilities))
        answer = self._answer("expected_value", "Computed expected value.", {"expected_value": value}, 0.99)
        return answer, [Step("Compute sum(outcome_i * p_i)", str(value))]

    def _solve_expected_utility(self, p: DecisionTheoryProblem) -> tuple[DecisionTheoryAnswer, list[Step]]:
        utilities = p.data["utilities"]
        probabilities = p.data["probabilities"]
        self._require_same_length(utilities, probabilities)
        self._validate_probabilities(probabilities)
        value = sum(u * prob for u, prob in zip(utilities, probabilities))
        answer = self._answer("expected_utility", "Computed expected utility.", {"expected_utility": value}, 0.99)
        return answer, [Step("Compute sum(utility_i * p_i)", str(value))]

    def _solve_expected_loss(self, p: DecisionTheoryProblem) -> tuple[DecisionTheoryAnswer, list[Step]]:
        losses = p.data["losses"]
        probabilities = p.data["probabilities"]
        self._require_same_length(losses, probabilities)
        self._validate_probabilities(probabilities)
        value = sum(loss * prob for loss, prob in zip(losses, probabilities))
        answer = self._answer("expected_loss", "Computed expected loss.", {"expected_loss": value}, 0.99)
        return answer, [Step("Compute sum(loss_i * p_i)", str(value))]

    def _solve_bayes_posterior(self, p: DecisionTheoryProblem) -> tuple[DecisionTheoryAnswer, list[Step]]:
        prior = p.data["prior"]
        likelihood = p.data["likelihood"]
        false_positive = p.data["false_positive"]

        numerator = likelihood * prior
        denominator = numerator + false_positive * (1 - prior)
        if denominator <= self.EPSILON:
            raise ValueError("Posterior denominator is zero.")

        posterior = numerator / denominator
        answer = self._answer("bayes_rule", "Computed posterior probability with Bayes rule.", {"posterior": posterior}, 0.99)
        return answer, [Step("Use Bayes posterior formula", str(posterior))]

    def _solve_decision_expected_value(self, p: DecisionTheoryProblem) -> tuple[DecisionTheoryAnswer, list[Step]]:
        payoffs = p.data["payoffs"]
        probs = p.data["probabilities"]
        self._validate_matrix(payoffs)
        self._require_same_length(payoffs[0], probs)
        self._validate_probabilities(probs)

        row_values = [sum(cell * prob for cell, prob in zip(row, probs)) for row in payoffs]
        best_index = max(range(len(row_values)), key=lambda i: row_values[i])
        answer = self._answer(
            "decision_matrix",
            "Selected action with maximum expected value.",
            {"row_expected_values": row_values, "best_action_index": best_index},
            0.99,
        )
        return answer, [Step("Compute expected value for each action row", str(row_values))]

    def _solve_maximin(self, p: DecisionTheoryProblem) -> tuple[DecisionTheoryAnswer, list[Step]]:
        payoffs = p.data["payoffs"]
        self._validate_matrix(payoffs)
        worst_per_action = [min(row) for row in payoffs]
        best_index = max(range(len(worst_per_action)), key=lambda i: worst_per_action[i])
        answer = self._answer(
            "maximin",
            "Selected action with best worst-case payoff.",
            {"worst_case_payoffs": worst_per_action, "best_action_index": best_index},
            0.99,
        )
        return answer, [Step("Maximize row minimum", str(worst_per_action))]

    def _solve_maximax(self, p: DecisionTheoryProblem) -> tuple[DecisionTheoryAnswer, list[Step]]:
        payoffs = p.data["payoffs"]
        self._validate_matrix(payoffs)
        best_per_action = [max(row) for row in payoffs]
        best_index = max(range(len(best_per_action)), key=lambda i: best_per_action[i])
        answer = self._answer(
            "maximax",
            "Selected action with best best-case payoff.",
            {"best_case_payoffs": best_per_action, "best_action_index": best_index},
            0.99,
        )
        return answer, [Step("Maximize row maximum", str(best_per_action))]

    def _solve_laplace(self, p: DecisionTheoryProblem) -> tuple[DecisionTheoryAnswer, list[Step]]:
        payoffs = p.data["payoffs"]
        self._validate_matrix(payoffs)
        n_states = len(payoffs[0])
        row_means = [sum(row) / n_states for row in payoffs]
        best_index = max(range(len(row_means)), key=lambda i: row_means[i])
        answer = self._answer(
            "laplace",
            "Selected action under equal-probability Laplace criterion.",
            {"laplace_scores": row_means, "best_action_index": best_index},
            0.99,
        )
        return answer, [Step("Average each row assuming equal state probabilities", str(row_means))]

    def _solve_hurwicz(self, p: DecisionTheoryProblem) -> tuple[DecisionTheoryAnswer, list[Step]]:
        alpha = p.data["alpha"]
        payoffs = p.data["payoffs"]
        self._validate_matrix(payoffs)

        scores = [alpha * max(row) + (1 - alpha) * min(row) for row in payoffs]
        best_index = max(range(len(scores)), key=lambda i: scores[i])
        answer = self._answer(
            "hurwicz",
            "Selected action using Hurwicz optimism-pessimism blend.",
            {"hurwicz_scores": scores, "best_action_index": best_index, "alpha": alpha},
            0.99,
        )
        return answer, [Step("Compute alpha*max(row)+(1-alpha)*min(row)", str(scores))]

    def _solve_regret_table(self, p: DecisionTheoryProblem) -> tuple[DecisionTheoryAnswer, list[Step]]:
        payoffs = p.data["payoffs"]
        regret = self._regret_matrix(payoffs)
        answer = self._answer("regret", "Computed regret table.", {"regret_matrix": regret}, 0.99)
        return answer, [Step("Subtract each payoff from state-wise best payoff", str(regret))]

    def _solve_minimax_regret(self, p: DecisionTheoryProblem) -> tuple[DecisionTheoryAnswer, list[Step]]:
        payoffs = p.data["payoffs"]
        regret = self._regret_matrix(payoffs)
        max_regret_per_action = [max(row) for row in regret]
        best_index = min(range(len(max_regret_per_action)), key=lambda i: max_regret_per_action[i])
        answer = self._answer(
            "minimax_regret",
            "Selected action minimizing maximum regret.",
            {"max_regret_per_action": max_regret_per_action, "best_action_index": best_index},
            0.99,
        )
        return answer, [Step("Compute regret matrix then minimize row maxima", str(max_regret_per_action))]

    def _solve_evpi(self, p: DecisionTheoryProblem) -> tuple[DecisionTheoryAnswer, list[Step]]:
        payoffs = p.data["payoffs"]
        probs = p.data["probabilities"]
        self._validate_matrix(payoffs)
        self._require_same_length(payoffs[0], probs)
        self._validate_probabilities(probs)

        row_values = [sum(cell * prob for cell, prob in zip(row, probs)) for row in payoffs]
        best_without_pi = max(row_values)

        per_state_best = [max(payoffs[row][col] for row in range(len(payoffs))) for col in range(len(probs))]
        expected_with_pi = sum(best * prob for best, prob in zip(per_state_best, probs))
        evpi = expected_with_pi - best_without_pi

        answer = self._answer(
            "evpi",
            "Computed expected value of perfect information.",
            {
                "best_without_perfect_information": best_without_pi,
                "expected_with_perfect_information": expected_with_pi,
                "evpi": evpi,
            },
            0.99,
        )
        return answer, [Step("EVPI = EV(with PI) - EV(without PI)", str(evpi))]

    def _expected_value(self, p: DecisionTheoryProblem) -> dict[str, Any]:
        d = p.data

        if p.kind == "definition":
            topic = d["topic"]
            return {"key": "definition", "value": self.knowledge.get(topic, self.knowledge["decision_theory"])}

        if p.kind == "expected_value":
            value = sum(outcome * prob for outcome, prob in zip(d["outcomes"], d["probabilities"]))
            return {"key": "expected_value", "value": value}

        if p.kind == "expected_utility":
            value = sum(utility * prob for utility, prob in zip(d["utilities"], d["probabilities"]))
            return {"key": "expected_utility", "value": value}

        if p.kind == "expected_loss":
            value = sum(loss * prob for loss, prob in zip(d["losses"], d["probabilities"]))
            return {"key": "expected_loss", "value": value}

        if p.kind == "bayes_posterior":
            numerator = d["likelihood"] * d["prior"]
            denominator = numerator + d["false_positive"] * (1 - d["prior"])
            return {"key": "posterior", "value": numerator / denominator}

        if p.kind == "decision_expected_value":
            row_values = [sum(cell * prob for cell, prob in zip(row, d["probabilities"])) for row in d["payoffs"]]
            best_index = max(range(len(row_values)), key=lambda i: row_values[i])
            return {"key": "best_action_index", "value": best_index}

        if p.kind == "maximin":
            worst = [min(row) for row in d["payoffs"]]
            best_index = max(range(len(worst)), key=lambda i: worst[i])
            return {"key": "best_action_index", "value": best_index}

        if p.kind == "maximax":
            best = [max(row) for row in d["payoffs"]]
            best_index = max(range(len(best)), key=lambda i: best[i])
            return {"key": "best_action_index", "value": best_index}

        if p.kind == "laplace":
            n_states = len(d["payoffs"][0])
            scores = [sum(row) / n_states for row in d["payoffs"]]
            best_index = max(range(len(scores)), key=lambda i: scores[i])
            return {"key": "best_action_index", "value": best_index}

        if p.kind == "hurwicz":
            alpha = d["alpha"]
            scores = [alpha * max(row) + (1 - alpha) * min(row) for row in d["payoffs"]]
            best_index = max(range(len(scores)), key=lambda i: scores[i])
            return {"key": "best_action_index", "value": best_index}

        if p.kind == "regret_table":
            return {"key": "regret_matrix", "value": self._regret_matrix(d["payoffs"]) }

        if p.kind == "minimax_regret":
            regret = self._regret_matrix(d["payoffs"])
            max_regret = [max(row) for row in regret]
            best_index = min(range(len(max_regret)), key=lambda i: max_regret[i])
            return {"key": "best_action_index", "value": best_index}

        if p.kind == "evpi":
            row_values = [sum(cell * prob for cell, prob in zip(row, d["probabilities"])) for row in d["payoffs"]]
            best_without_pi = max(row_values)
            per_state_best = [max(d["payoffs"][row][col] for row in range(len(d["payoffs"]))) for col in range(len(d["probabilities"]))]
            with_pi = sum(best * prob for best, prob in zip(per_state_best, d["probabilities"]))
            return {"key": "evpi", "value": with_pi - best_without_pi}

        raise ValueError(f"No verification expected value for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> DecisionTheoryAnswer:
        return DecisionTheoryAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Probabilities are interpreted as state probabilities and should sum to 1.",
                "Decision matrices use rows as actions and columns as states.",
                "Payoffs are treated as values to maximize; losses are minimized through expectation.",
                "Bayesian posterior helper assumes binary hypothesis with given prior, likelihood, and false-positive rate.",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=[
                "Ask for multi-attribute utility, sequential decisions, dynamic programming links, or decision-tree expansion."
            ],
        )

    def _coerce(self, problem: dict[str, Any]) -> DecisionTheoryProblem:
        if isinstance(problem, DecisionTheoryProblem):
            return problem
        return DecisionTheoryProblem(
            kind=problem["kind"],
            raw_query=problem["raw_query"],
            data=problem.get("data", {}),
        )

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(
            query.lower()
            .strip()
            .replace("minimax-regret", "minimax regret")
            .replace("false-positive", "false positive")
            .replace("decision-theory", "decision theory")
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
    def _extract_probability_after(cls, query: str, anchors: tuple[str, ...]) -> float:
        value = cls._extract_number_after(query, anchors)
        if value > 1 and value <= 100:
            value = value / 100.0
        if value < 0 or value > 1:
            raise ValueError("Probability must be in [0,1] (or 0..100%).")
        return value

    @staticmethod
    def _extract_vector_after(query: str, phrase: str) -> list[float]:
        pattern = rf"\b{re.escape(phrase)}\b\s+(.*?)(?=(\b(?:probabilities|payoffs|prior|likelihood|false positive|false_positive|alpha|outcomes|utilities|losses)\b\s|$))"
        match = re.search(pattern, query)
        if not match:
            raise ValueError(f"Could not find vector phrase: {phrase}")

        body = match.group(1)
        values = [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", body)]
        if not values:
            raise ValueError(f"No numeric vector found after {phrase}.")
        return values

    @classmethod
    def _extract_probability_vector_after(cls, query: str, phrase: str) -> list[float]:
        values = cls._extract_vector_after(query, phrase)
        if not values:
            raise ValueError("Probability vector cannot be empty.")

        if any(value > 1 for value in values):
            values = [value / 100.0 for value in values]

        return values

    @staticmethod
    def _extract_matrix_after(raw: str, phrase: str) -> list[list[float]]:
        idx = raw.lower().find(phrase.lower())
        if idx == -1:
            raise ValueError(f"Could not find matrix phrase: {phrase}")

        body = raw[idx + len(phrase):]
        for stopper in (" probabilities", " alpha", " prior", " likelihood", " false positive", " false_positive"):
            stop = body.lower().find(stopper)
            if stop != -1:
                body = body[:stop]
                break

        rows = [chunk.strip() for chunk in body.split(";") if chunk.strip()]
        matrix: list[list[float]] = []

        for row in rows:
            values = [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", row)]
            if values:
                matrix.append(values)

        if not matrix:
            raise ValueError("No matrix values found. Use format: payoffs a b;c d")

        width = len(matrix[0])
        if any(len(row) != width for row in matrix):
            raise ValueError("Matrix rows must have equal length.")

        return matrix

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "decision theory": "decision_theory",
            "expected value": "expected_value",
            "expected utility": "expected_utility",
            "expected loss": "expected_loss",
            "bayes": "bayes_rule",
            "maximin": "maximin",
            "maximax": "maximax",
            "laplace": "laplace",
            "hurwicz": "hurwicz",
            "regret": "regret",
            "minimax regret": "minimax_regret",
            "evpi": "evpi",
        }
        for key, value in mapping.items():
            if key in query:
                return value
        return "decision_theory"

    @classmethod
    def _validate_probabilities(cls, probabilities: list[float]) -> None:
        if not probabilities:
            raise ValueError("Probabilities cannot be empty.")
        if any(p < 0 or p > 1 for p in probabilities):
            raise ValueError("Each probability must be in [0,1].")
        if not math.isclose(sum(probabilities), 1.0, rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError("Probabilities must sum to 1.")

    @classmethod
    def _validate_matrix(cls, matrix: list[list[float]]) -> None:
        if not matrix:
            raise ValueError("Matrix cannot be empty.")
        width = len(matrix[0])
        if width == 0:
            raise ValueError("Matrix cannot have empty rows.")
        if any(len(row) != width for row in matrix):
            raise ValueError("Matrix rows must have equal length.")

    @staticmethod
    def _require_same_length(x: list[Any], y: list[Any]) -> None:
        if len(x) != len(y):
            raise ValueError("Vectors must have the same length.")
        if not x:
            raise ValueError("Vectors cannot be empty.")

    @classmethod
    def _regret_matrix(cls, payoffs: list[list[float]]) -> list[list[float]]:
        cls._validate_matrix(payoffs)
        cols = len(payoffs[0])
        state_best = [max(payoffs[row][col] for row in range(len(payoffs))) for col in range(cols)]
        return [[state_best[col] - payoffs[row][col] for col in range(cols)] for row in range(len(payoffs))]

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-9) -> bool:
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)

    @classmethod
    def _matrix_or_vector_close(cls, actual: list[Any], expected: list[Any], tol: float = 1e-9) -> bool:
        if len(actual) != len(expected):
            return False
        if actual and isinstance(actual[0], list):
            for row_a, row_e in zip(actual, expected):
                if len(row_a) != len(row_e):
                    return False
                if not all(cls._close(a, e, tol) for a, e in zip(row_a, row_e)):
                    return False
            return True
        return all(cls._close(a, e, tol) for a, e in zip(actual, expected))
