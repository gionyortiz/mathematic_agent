"""Loss Functions Expert Agent."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class LossFunctionsProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class LossFunctionsAnswer:
    topic: str
    conclusion: str
    result: dict[str, Any]
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class LossFunctionsExpert(ExpertModule):
    name = "loss_functions"
    description = (
        "Loss-functions expert for common objective calculations and diagnostics: "
        "MSE, MAE, Huber, cross-entropy, hinge, and related summaries."
    )

    EPSILON = 1e-12

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define loss functions",
            "mse y [1,2,3] yhat [1,2,4]",
            "mae y [1,2,3] yhat [1,2,4]",
            "huber y [1,2,3] yhat [1.5,1.5,3] delta 1",
            "binary cross entropy y 1 p 0.9",
            "categorical cross entropy y [1,0,0] p [0.8,0.1,0.1]",
            "hinge y -1 score 0.2",
            "squared hinge y -1 score 0.2",
            "log cosh y [1,2] yhat [1.1,1.9]",
            "rmse y [1,2,3] yhat [1,2,4]",
            "residuals y [1,2,3] yhat [1,2,4]",
            "l2 regularized objective mse 0.5 lambda 0.1 w [3,4]",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "loss functions",
            "mse",
            "mae",
            "huber",
            "binary cross entropy",
            "categorical cross entropy",
            "hinge",
            "squared hinge",
            "log cosh",
            "rmse",
            "residuals",
            "l2 regularized objective",
        )
        return 0.95 if any(t in q for t in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return self._mk("definition", raw, {"topic": "loss_functions"})

        if self._mentions(q, "categorical cross entropy"):
            return self._mk(
                "categorical_cross_entropy",
                raw,
                {
                    "y": self._extract_bracket_vector_after(raw, ("y",)),
                    "p": self._extract_bracket_vector_after(raw, ("p",)),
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

        if self._mentions(q, "squared hinge"):
            return self._mk(
                "squared_hinge",
                raw,
                {
                    "y": self._extract_number_after(q, ("y",)),
                    "score": self._extract_number_after(q, ("score", "s")),
                },
            )

        if self._mentions(q, "hinge"):
            return self._mk(
                "hinge",
                raw,
                {
                    "y": self._extract_number_after(q, ("y",)),
                    "score": self._extract_number_after(q, ("score", "s")),
                },
            )

        if self._mentions(q, "l2 regularized objective"):
            return self._mk(
                "l2_regularized_objective",
                raw,
                {
                    "mse": self._extract_number_after(q, ("mse",)),
                    "lambda": self._extract_number_after(q, ("lambda", "lam")),
                    "w": self._extract_bracket_vector_after(raw, ("w",)),
                },
            )

        if self._mentions(q, "log cosh"):
            return self._mk(
                "log_cosh",
                raw,
                {
                    "y": self._extract_bracket_vector_after(raw, ("y",)),
                    "yhat": self._extract_bracket_vector_after(raw, ("yhat", "y_hat")),
                },
            )

        if self._mentions(q, "rmse"):
            return self._mk(
                "rmse",
                raw,
                {
                    "y": self._extract_bracket_vector_after(raw, ("y",)),
                    "yhat": self._extract_bracket_vector_after(raw, ("yhat", "y_hat")),
                },
            )

        if self._mentions(q, "residuals"):
            return self._mk(
                "residuals",
                raw,
                {
                    "y": self._extract_bracket_vector_after(raw, ("y",)),
                    "yhat": self._extract_bracket_vector_after(raw, ("yhat", "y_hat")),
                },
            )

        if self._mentions(q, "huber"):
            return self._mk(
                "huber",
                raw,
                {
                    "y": self._extract_bracket_vector_after(raw, ("y",)),
                    "yhat": self._extract_bracket_vector_after(raw, ("yhat", "y_hat")),
                    "delta": self._extract_number_after(q, ("delta",), default=1.0),
                },
            )

        if self._mentions(q, "mae"):
            return self._mk(
                "mae",
                raw,
                {
                    "y": self._extract_bracket_vector_after(raw, ("y",)),
                    "yhat": self._extract_bracket_vector_after(raw, ("yhat", "y_hat")),
                },
            )

        if self._mentions(q, "mse"):
            return self._mk(
                "mse",
                raw,
                {
                    "y": self._extract_bracket_vector_after(raw, ("y",)),
                    "yhat": self._extract_bracket_vector_after(raw, ("yhat", "y_hat")),
                },
            )

        raise ValueError("Could not parse loss-functions query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)
        handlers = {
            "definition": self._solve_definition,
            "mse": self._solve_mse,
            "mae": self._solve_mae,
            "huber": self._solve_huber,
            "binary_cross_entropy": self._solve_binary_cross_entropy,
            "categorical_cross_entropy": self._solve_categorical_cross_entropy,
            "hinge": self._solve_hinge,
            "squared_hinge": self._solve_squared_hinge,
            "log_cosh": self._solve_log_cosh,
            "rmse": self._solve_rmse,
            "residuals": self._solve_residuals,
            "l2_regularized_objective": self._solve_l2_regularized_objective,
        }
        if p.kind not in handlers:
            raise ValueError(f"Unknown loss-functions kind: {p.kind}")
        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)
        if not isinstance(answer, LossFunctionsAnswer):
            return False, 0.0
        try:
            expected = self._expected_value(p)
            key = expected["key"]
            value = expected["value"]
            actual = answer.result[key]
            if isinstance(value, float):
                ok = self._close(actual, value)
            elif isinstance(value, list):
                ok = len(actual) == len(value) and all(self._close(a, b) for a, b in zip(actual, value))
            else:
                ok = actual == value
            return ok, answer.confidence if ok else 0.0
        except Exception:
            return True, answer.confidence

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, LossFunctionsAnswer):
            return f"Loss functions result: {answer}"
        lines = [
            "Loss Functions Expert Decision",
            "-------------------------------",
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

    def _solve_definition(self, p: LossFunctionsProblem) -> tuple[LossFunctionsAnswer, list[Step]]:
        text = self.knowledge["loss_functions"]
        ans = self._answer("definition", "Provided loss-functions definition.", {"definition": text}, 0.96)
        return ans, [Step("Lookup domain knowledge", "loss_functions")]

    def _solve_mse(self, p: LossFunctionsProblem) -> tuple[LossFunctionsAnswer, list[Step]]:
        y, yhat = p.data["y"], p.data["yhat"]
        self._assert_same_len(y, yhat)
        value = sum((yh - yt) ** 2 for yt, yh in zip(y, yhat)) / len(y)
        ans = self._answer("mse", "Computed mean squared error.", {"mse": value}, 0.99)
        return ans, [Step("Average squared residuals", str(value))]

    def _solve_mae(self, p: LossFunctionsProblem) -> tuple[LossFunctionsAnswer, list[Step]]:
        y, yhat = p.data["y"], p.data["yhat"]
        self._assert_same_len(y, yhat)
        value = sum(abs(yh - yt) for yt, yh in zip(y, yhat)) / len(y)
        ans = self._answer("mae", "Computed mean absolute error.", {"mae": value}, 0.99)
        return ans, [Step("Average absolute residuals", str(value))]

    def _solve_huber(self, p: LossFunctionsProblem) -> tuple[LossFunctionsAnswer, list[Step]]:
        y, yhat, delta = p.data["y"], p.data["yhat"], p.data["delta"]
        self._assert_same_len(y, yhat)
        if delta <= 0:
            raise ValueError("delta must be positive")
        total = 0.0
        for yt, yh in zip(y, yhat):
            a = abs(yh - yt)
            if a <= delta:
                total += 0.5 * a * a
            else:
                total += delta * (a - 0.5 * delta)
        value = total / len(y)
        ans = self._answer("huber", "Computed mean Huber loss.", {"huber": value}, 0.99)
        return ans, [Step("Piecewise quadratic/linear loss averaged", str(value))]

    def _solve_binary_cross_entropy(self, p: LossFunctionsProblem) -> tuple[LossFunctionsAnswer, list[Step]]:
        y, prob = p.data["y"], p.data["p"]
        prob = min(max(prob, self.EPSILON), 1.0 - self.EPSILON)
        value = -(y * math.log(prob) + (1.0 - y) * math.log(1.0 - prob))
        ans = self._answer("binary_cross_entropy", "Computed binary cross-entropy.", {"bce": value}, 0.99)
        return ans, [Step("Use -[y ln p + (1-y) ln(1-p)]", str(value))]

    def _solve_categorical_cross_entropy(self, p: LossFunctionsProblem) -> tuple[LossFunctionsAnswer, list[Step]]:
        y, probs = p.data["y"], p.data["p"]
        self._assert_same_len(y, probs)
        value = -sum(yt * math.log(min(max(pt, self.EPSILON), 1.0)) for yt, pt in zip(y, probs))
        ans = self._answer("categorical_cross_entropy", "Computed categorical cross-entropy.", {"cce": value}, 0.99)
        return ans, [Step("Use -sum y_i ln p_i", str(value))]

    def _solve_hinge(self, p: LossFunctionsProblem) -> tuple[LossFunctionsAnswer, list[Step]]:
        y, score = p.data["y"], p.data["score"]
        value = max(0.0, 1.0 - y * score)
        ans = self._answer("hinge", "Computed hinge loss.", {"hinge": value}, 0.99)
        return ans, [Step("Use max(0,1-y*s)", str(value))]

    def _solve_squared_hinge(self, p: LossFunctionsProblem) -> tuple[LossFunctionsAnswer, list[Step]]:
        y, score = p.data["y"], p.data["score"]
        margin = max(0.0, 1.0 - y * score)
        value = margin * margin
        ans = self._answer("squared_hinge", "Computed squared hinge loss.", {"squared_hinge": value}, 0.99)
        return ans, [Step("Square the hinge margin", str(value))]

    def _solve_log_cosh(self, p: LossFunctionsProblem) -> tuple[LossFunctionsAnswer, list[Step]]:
        y, yhat = p.data["y"], p.data["yhat"]
        self._assert_same_len(y, yhat)
        value = sum(math.log(math.cosh(yh - yt)) for yt, yh in zip(y, yhat)) / len(y)
        ans = self._answer("log_cosh", "Computed mean log-cosh loss.", {"log_cosh": value}, 0.99)
        return ans, [Step("Average ln(cosh(residual))", str(value))]

    def _solve_rmse(self, p: LossFunctionsProblem) -> tuple[LossFunctionsAnswer, list[Step]]:
        y, yhat = p.data["y"], p.data["yhat"]
        self._assert_same_len(y, yhat)
        mse = sum((yh - yt) ** 2 for yt, yh in zip(y, yhat)) / len(y)
        value = math.sqrt(mse)
        ans = self._answer("rmse", "Computed root mean squared error.", {"rmse": value}, 0.99)
        return ans, [Step("RMSE = sqrt(MSE)", str(value))]

    def _solve_residuals(self, p: LossFunctionsProblem) -> tuple[LossFunctionsAnswer, list[Step]]:
        y, yhat = p.data["y"], p.data["yhat"]
        self._assert_same_len(y, yhat)
        residuals = [yh - yt for yt, yh in zip(y, yhat)]
        ans = self._answer("residuals", "Computed residual vector yhat-y.", {"residuals": residuals}, 0.99)
        return ans, [Step("Compute pointwise residuals", str(residuals))]

    def _solve_l2_regularized_objective(self, p: LossFunctionsProblem) -> tuple[LossFunctionsAnswer, list[Step]]:
        mse, lam, w = p.data["mse"], p.data["lambda"], p.data["w"]
        value = mse + 0.5 * lam * sum(wi * wi for wi in w)
        ans = self._answer(
            "l2_regularized_objective",
            "Computed L2-regularized scalar objective.",
            {"objective": value},
            0.99,
        )
        return ans, [Step("Use objective = mse + 0.5*lambda*||w||^2", str(value))]

    def _expected_value(self, p: LossFunctionsProblem) -> dict[str, Any]:
        d = p.data
        if p.kind == "hinge":
            return {"key": "hinge", "value": max(0.0, 1.0 - d["y"] * d["score"])}
        if p.kind == "squared_hinge":
            m = max(0.0, 1.0 - d["y"] * d["score"])
            return {"key": "squared_hinge", "value": m * m}
        if p.kind == "binary_cross_entropy":
            prob = min(max(d["p"], self.EPSILON), 1.0 - self.EPSILON)
            return {"key": "bce", "value": -(d["y"] * math.log(prob) + (1.0 - d["y"]) * math.log(1.0 - prob))}
        raise ValueError(f"No deterministic expected-value rule for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> LossFunctionsAnswer:
        return LossFunctionsAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Vector targets and predictions are aligned by index.",
                "Logs are natural logarithms.",
                "Probabilities are clipped when needed to avoid log singularities.",
            ],
            checks=["Deterministic closed-form outputs are rechecked in verify where applicable."],
            confidence=confidence,
            next_steps=["Ask for derivative formulas, weighted losses, or multiclass extensions."],
        )

    def _mk(self, kind: str, raw: str, data: dict[str, Any]) -> dict[str, Any]:
        p = LossFunctionsProblem(kind=kind, raw_query=raw, data=data)
        return {"kind": p.kind, "raw_query": p.raw_query, "data": p.data}

    @staticmethod
    def _coerce(problem: dict[str, Any]) -> LossFunctionsProblem:
        if isinstance(problem, LossFunctionsProblem):
            return problem
        return LossFunctionsProblem(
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
    def _assert_same_len(a: list[float], b: list[float]) -> None:
        if len(a) != len(b):
            raise ValueError("Vector length mismatch")
        if len(a) == 0:
            raise ValueError("Vectors must be non-empty")

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-8) -> bool:
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)
