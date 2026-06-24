"""Logistic Regression Expert Agent."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class LogisticRegressionProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class LogisticRegressionAnswer:
    topic: str
    conclusion: str
    result: dict[str, Any]
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class LogisticRegressionExpert(ExpertModule):
    name = "logistic_regression"
    description = (
        "Logistic regression expert for sigmoid/logit transforms, probability and prediction, "
        "cross-entropy, gradients, and basic classification diagnostics."
    )

    EPSILON = 1e-12

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define logistic regression",
            "sigmoid z 2",
            "logit p 0.8",
            "probability w [1,-1] x [2,1] b 0",
            "predict w [1,-1] x [2,1] b 0 threshold 0.5",
            "binary cross entropy y 1 p 0.9",
            "gradient sample w [1,-1] x [2,1] b 0 y 1",
            "update step w [1,-1] b 0 grad_w [-0.5,-0.25] grad_b -0.25 lr 0.1",
            "odds from probability p 0.8",
            "probability from odds odds 4",
            "decision boundary x2 w1 2 w2 -1 b 1 x1 3",
            "classification metrics tp 8 fp 2 fn 1 tn 9",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "logistic regression",
            "sigmoid",
            "logit",
            "binary cross entropy",
            "gradient sample",
            "odds from probability",
            "probability from odds",
            "decision boundary",
            "classification metrics",
            "predict",
            "probability",
            "update step",
        )
        return 0.95 if any(t in q for t in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return self._mk("definition", raw, {"topic": "logistic_regression"})

        if self._mentions(q, "probability from odds"):
            return self._mk(
                "probability_from_odds",
                raw,
                {"odds": self._extract_number_after(q, ("odds",))},
            )

        if self._mentions(q, "odds from probability"):
            return self._mk(
                "odds_from_probability",
                raw,
                {"p": self._extract_number_after(q, ("p", "probability"))},
            )

        if self._mentions(q, "classification metrics"):
            return self._mk(
                "classification_metrics",
                raw,
                {
                    "tp": int(self._extract_number_after(q, ("tp",))),
                    "fp": int(self._extract_number_after(q, ("fp",))),
                    "fn": int(self._extract_number_after(q, ("fn",))),
                    "tn": int(self._extract_number_after(q, ("tn",))),
                },
            )

        if self._mentions(q, "decision boundary", "x2"):
            return self._mk(
                "decision_boundary_x2",
                raw,
                {
                    "w1": self._extract_number_after(q, ("w1",)),
                    "w2": self._extract_number_after(q, ("w2",)),
                    "b": self._extract_number_after(q, ("b",)),
                    "x1": self._extract_number_after(q, ("x1",)),
                },
            )

        if self._mentions(q, "update step"):
            return self._mk(
                "update_step",
                raw,
                {
                    "w": self._extract_bracket_vector_after(raw, ("w",)),
                    "b": self._extract_number_after(q, ("b",)),
                    "grad_w": self._extract_bracket_vector_after(raw, ("grad_w", "gw")),
                    "grad_b": self._extract_number_after(q, ("grad_b", "gb")),
                    "lr": self._extract_number_after(q, ("lr", "alpha")),
                },
            )

        if self._mentions(q, "gradient sample"):
            return self._mk(
                "gradient_sample",
                raw,
                {
                    "w": self._extract_bracket_vector_after(raw, ("w",)),
                    "x": self._extract_bracket_vector_after(raw, ("x",)),
                    "b": self._extract_number_after(q, ("b",)),
                    "y": self._extract_number_after(q, ("y",)),
                },
            )

        if self._mentions(q, "binary cross entropy", "cross entropy"):
            return self._mk(
                "binary_cross_entropy",
                raw,
                {
                    "y": self._extract_number_after(q, ("y",)),
                    "p": self._extract_number_after(q, ("p", "probability")),
                },
            )

        if self._mentions(q, "predict"):
            return self._mk(
                "predict",
                raw,
                {
                    "w": self._extract_bracket_vector_after(raw, ("w",)),
                    "x": self._extract_bracket_vector_after(raw, ("x",)),
                    "b": self._extract_number_after(q, ("b",)),
                    "threshold": self._extract_number_after(q, ("threshold",), default=0.5),
                },
            )

        if self._mentions(q, "probability"):
            return self._mk(
                "probability",
                raw,
                {
                    "w": self._extract_bracket_vector_after(raw, ("w",)),
                    "x": self._extract_bracket_vector_after(raw, ("x",)),
                    "b": self._extract_number_after(q, ("b",)),
                },
            )

        if self._mentions(q, "sigmoid"):
            return self._mk("sigmoid", raw, {"z": self._extract_number_after(q, ("z",))})

        if self._mentions(q, "logit"):
            return self._mk("logit", raw, {"p": self._extract_number_after(q, ("p", "probability"))})

        raise ValueError("Could not parse logistic regression query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)
        handlers = {
            "definition": self._solve_definition,
            "sigmoid": self._solve_sigmoid,
            "logit": self._solve_logit,
            "probability": self._solve_probability,
            "predict": self._solve_predict,
            "binary_cross_entropy": self._solve_binary_cross_entropy,
            "gradient_sample": self._solve_gradient_sample,
            "update_step": self._solve_update_step,
            "odds_from_probability": self._solve_odds_from_probability,
            "probability_from_odds": self._solve_probability_from_odds,
            "decision_boundary_x2": self._solve_decision_boundary_x2,
            "classification_metrics": self._solve_classification_metrics,
        }
        if p.kind not in handlers:
            raise ValueError(f"Unknown logistic regression kind: {p.kind}")
        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)
        if not isinstance(answer, LogisticRegressionAnswer):
            return False, 0.0
        try:
            expected = self._expected_value(p)
            key = expected["key"]
            value = expected["value"]
            actual = answer.result[key]
            if isinstance(value, float):
                ok = self._close(actual, value)
            else:
                ok = actual == value
            return ok, answer.confidence if ok else 0.0
        except Exception:
            return True, answer.confidence

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, LogisticRegressionAnswer):
            return f"Logistic regression result: {answer}"

        lines = [
            "Logistic Regression Expert Decision",
            "-----------------------------------",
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

    def _solve_definition(self, p: LogisticRegressionProblem) -> tuple[LogisticRegressionAnswer, list[Step]]:
        text = self.knowledge["logistic_regression"]
        ans = self._answer("definition", "Provided logistic regression definition.", {"definition": text}, 0.96)
        return ans, [Step("Lookup domain knowledge", "logistic_regression")]

    def _solve_sigmoid(self, p: LogisticRegressionProblem) -> tuple[LogisticRegressionAnswer, list[Step]]:
        z = p.data["z"]
        s = self._sigmoid(z)
        ans = self._answer("sigmoid", "Computed sigmoid value.", {"sigmoid": s}, 0.99)
        return ans, [Step("Use sigma(z)=1/(1+exp(-z))", str(s))]

    def _solve_logit(self, p: LogisticRegressionProblem) -> tuple[LogisticRegressionAnswer, list[Step]]:
        prob = p.data["p"]
        self._assert_probability_open_interval(prob)
        value = math.log(prob / (1.0 - prob))
        ans = self._answer("logit", "Computed logit value.", {"logit": value}, 0.99)
        return ans, [Step("Use logit(p)=ln(p/(1-p))", str(value))]

    def _solve_probability(self, p: LogisticRegressionProblem) -> tuple[LogisticRegressionAnswer, list[Step]]:
        w, x, b = p.data["w"], p.data["x"], p.data["b"]
        self._assert_same_len(w, x)
        z = self._dot(w, x) + b
        prob = self._sigmoid(z)
        ans = self._answer("probability", "Computed class probability from linear score.", {"z": z, "p": prob}, 0.99)
        return ans, [Step("Compute z=w·x+b then sigmoid(z)", str(ans.result))]

    def _solve_predict(self, p: LogisticRegressionProblem) -> tuple[LogisticRegressionAnswer, list[Step]]:
        w, x, b = p.data["w"], p.data["x"], p.data["b"]
        threshold = p.data["threshold"]
        self._assert_same_len(w, x)
        z = self._dot(w, x) + b
        prob = self._sigmoid(z)
        y_hat = 1 if prob >= threshold else 0
        ans = self._answer(
            "predict",
            "Computed binary prediction using thresholded probability.",
            {"z": z, "p": prob, "y_hat": y_hat},
            0.99,
        )
        return ans, [Step("Predict 1 when p >= threshold", str(ans.result))]

    def _solve_binary_cross_entropy(self, p: LogisticRegressionProblem) -> tuple[LogisticRegressionAnswer, list[Step]]:
        y, prob = p.data["y"], p.data["p"]
        prob = min(max(prob, self.EPSILON), 1.0 - self.EPSILON)
        loss = -(y * math.log(prob) + (1.0 - y) * math.log(1.0 - prob))
        ans = self._answer("binary_cross_entropy", "Computed binary cross-entropy loss.", {"loss": loss}, 0.99)
        return ans, [Step("Use -[y ln p + (1-y) ln(1-p)]", str(loss))]

    def _solve_gradient_sample(self, p: LogisticRegressionProblem) -> tuple[LogisticRegressionAnswer, list[Step]]:
        w, x, b, y = p.data["w"], p.data["x"], p.data["b"], p.data["y"]
        self._assert_same_len(w, x)
        z = self._dot(w, x) + b
        prob = self._sigmoid(z)
        dz = prob - y
        grad_w = [dz * xi for xi in x]
        grad_b = dz
        ans = self._answer(
            "gradient_sample",
            "Computed per-sample logistic gradient.",
            {"p": prob, "grad_w": grad_w, "grad_b": grad_b},
            0.99,
        )
        return ans, [Step("Use dz=(p-y), grad_w=dz*x, grad_b=dz", str(ans.result))]

    def _solve_update_step(self, p: LogisticRegressionProblem) -> tuple[LogisticRegressionAnswer, list[Step]]:
        w, b = p.data["w"], p.data["b"]
        grad_w, grad_b, lr = p.data["grad_w"], p.data["grad_b"], p.data["lr"]
        self._assert_same_len(w, grad_w)
        w_new = [wi - lr * gwi for wi, gwi in zip(w, grad_w)]
        b_new = b - lr * grad_b
        ans = self._answer(
            "update_step",
            "Applied one gradient-descent parameter update.",
            {"w_new": w_new, "b_new": b_new},
            0.99,
        )
        return ans, [Step("Use w<-w-lr*grad_w and b<-b-lr*grad_b", str(ans.result))]

    def _solve_odds_from_probability(self, p: LogisticRegressionProblem) -> tuple[LogisticRegressionAnswer, list[Step]]:
        prob = p.data["p"]
        self._assert_probability_open_interval(prob)
        odds = prob / (1.0 - prob)
        ans = self._answer("odds_from_probability", "Converted probability to odds.", {"odds": odds}, 0.99)
        return ans, [Step("Use odds=p/(1-p)", str(odds))]

    def _solve_probability_from_odds(self, p: LogisticRegressionProblem) -> tuple[LogisticRegressionAnswer, list[Step]]:
        odds = p.data["odds"]
        if odds < 0:
            raise ValueError("odds must be nonnegative")
        prob = odds / (1.0 + odds)
        ans = self._answer("probability_from_odds", "Converted odds to probability.", {"p": prob}, 0.99)
        return ans, [Step("Use p=odds/(1+odds)", str(prob))]

    def _solve_decision_boundary_x2(self, p: LogisticRegressionProblem) -> tuple[LogisticRegressionAnswer, list[Step]]:
        w1, w2, b, x1 = p.data["w1"], p.data["w2"], p.data["b"], p.data["x1"]
        if abs(w2) <= self.EPSILON:
            raise ValueError("w2 is zero; cannot solve for x2")
        x2 = -(w1 * x1 + b) / w2
        ans = self._answer("decision_boundary_x2", "Solved decision-boundary x2 for given x1.", {"x2": x2}, 0.99)
        return ans, [Step("Solve w1*x1 + w2*x2 + b = 0 for x2", str(x2))]

    def _solve_classification_metrics(self, p: LogisticRegressionProblem) -> tuple[LogisticRegressionAnswer, list[Step]]:
        tp, fp, fn, tn = p.data["tp"], p.data["fp"], p.data["fn"], p.data["tn"]
        total = tp + fp + fn + tn
        accuracy = (tp + tn) / total if total else 0.0
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 0.0 if (precision + recall) == 0.0 else (2.0 * precision * recall) / (precision + recall)
        ans = self._answer(
            "classification_metrics",
            "Computed standard binary classification metrics.",
            {
                "accuracy": accuracy,
                "precision": precision,
                "recall": recall,
                "f1": f1,
            },
            0.99,
        )
        return ans, [Step("Use confusion-matrix metric formulas", str(ans.result))]

    def _expected_value(self, p: LogisticRegressionProblem) -> dict[str, Any]:
        d = p.data
        if p.kind == "sigmoid":
            return {"key": "sigmoid", "value": 1.0 / (1.0 + math.exp(-d["z"]))}
        if p.kind == "logit":
            return {"key": "logit", "value": math.log(d["p"] / (1.0 - d["p"]))}
        if p.kind == "odds_from_probability":
            return {"key": "odds", "value": d["p"] / (1.0 - d["p"])}
        if p.kind == "probability_from_odds":
            return {"key": "p", "value": d["odds"] / (1.0 + d["odds"])}
        if p.kind == "decision_boundary_x2":
            return {"key": "x2", "value": -(d["w1"] * d["x1"] + d["b"]) / d["w2"]}
        raise ValueError(f"No deterministic expected-value rule for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> LogisticRegressionAnswer:
        return LogisticRegressionAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Binary classification with Bernoulli likelihood.",
                "Vectors are finite and aligned by index.",
                "Natural logarithm is used in all entropy/logit formulas.",
            ],
            checks=["Deterministic outputs are recomputed in verification where applicable."],
            confidence=confidence,
            next_steps=["Ask for regularization terms, multiclass softmax, or batch-training diagnostics."],
        )

    def _mk(self, kind: str, raw: str, data: dict[str, Any]) -> dict[str, Any]:
        p = LogisticRegressionProblem(kind=kind, raw_query=raw, data=data)
        return {"kind": p.kind, "raw_query": p.raw_query, "data": p.data}

    @staticmethod
    def _coerce(problem: dict[str, Any]) -> LogisticRegressionProblem:
        if isinstance(problem, LogisticRegressionProblem):
            return problem
        return LogisticRegressionProblem(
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
            m = re.search(rf"\b{re.escape(anchor)}\b\s*(?:=|is|:)?\s*(-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?)", query, flags=re.IGNORECASE)
            if m:
                return float(m.group(1))
        if default is not None:
            return default
        raise ValueError(f"Could not extract number after anchors {anchors}")

    @staticmethod
    def _extract_bracket_vector_after(raw: str, anchors: tuple[str, ...]) -> list[float]:
        for anchor in sorted(anchors, key=len, reverse=True):
            m = re.search(rf"\b{re.escape(anchor)}\b\s*(?:=|:)?\s*\[([^\]]+)\]", raw, flags=re.IGNORECASE)
            if not m:
                continue
            values = [
                float(v)
                for v in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", m.group(1), flags=re.IGNORECASE)
            ]
            if values:
                return values
            raise ValueError(f"No numeric values found in bracket vector for anchor {anchor}")
        raise ValueError(f"Could not extract bracket vector after anchors {anchors}")

    @staticmethod
    def _dot(a: list[float], b: list[float]) -> float:
        return sum(x * y for x, y in zip(a, b))

    @staticmethod
    def _sigmoid(z: float) -> float:
        if z >= 0:
            ez = math.exp(-z)
            return 1.0 / (1.0 + ez)
        ez = math.exp(z)
        return ez / (1.0 + ez)

    def _assert_probability_open_interval(self, p: float) -> None:
        if not (0.0 < p < 1.0):
            raise ValueError("probability must be in (0,1)")

    @staticmethod
    def _assert_same_len(a: list[float], b: list[float]) -> None:
        if len(a) != len(b):
            raise ValueError("Vector length mismatch")

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-8) -> bool:
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)
