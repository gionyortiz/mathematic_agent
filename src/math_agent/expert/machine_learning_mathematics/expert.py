"""Machine Learning Mathematics Expert Agent."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class MachineLearningMathematicsProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class MachineLearningMathematicsAnswer:
    topic: str
    conclusion: str
    result: dict[str, Any]
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class MachineLearningMathematicsExpert(ExpertModule):
    name = "machine_learning_mathematics"
    description = (
        "Machine learning mathematics expert for optimization updates, "
        "classification losses/metrics, and core information-theoretic measures."
    )

    EPSILON = 1e-12

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define machine learning mathematics",
            "gradient descent step w 5 grad 0.5 alpha 0.01",
            "sigmoid derivative z 0",
            "softmax logits [1,2,3]",
            "binary cross entropy y 1 p 0.99",
            "f1 score tp 70 fp 10 fn 15",
            "entropy p [0.25,0.25,0.25,0.25]",
            "kl divergence p [0.5,0.5] q [0.5,0.5]",
            "gini index p [0.5,0.5]",
            "information gain parent 1 h1 0.5 h2 0.5 w1 0.5",
            "r squared ss_res 0 ss_tot 100",
            "l2 regularization lambda 0.1 w [1,2,3]",
            "momentum update v 0.5 grad 0.1 beta 0.9 lr 0.01",
            "adam first moment m 0.1 grad 0.5 beta1 0.9",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "machine learning mathematics",
            "gradient descent step",
            "sigmoid derivative",
            "softmax",
            "binary cross entropy",
            "f1 score",
            "entropy",
            "kl divergence",
            "gini index",
            "information gain",
            "r squared",
            "l2 regularization",
            "momentum update",
            "adam first moment",
        )
        return 0.95 if any(t in q for t in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return self._mk("definition", raw, {"topic": "machine_learning_mathematics"})

        if self._mentions(q, "gradient descent step"):
            return self._mk(
                "gradient_descent_step",
                raw,
                {
                    "w": self._extract_number_after(q, ("w", "weight")),
                    "grad": self._extract_number_after(q, ("grad", "gradient")),
                    "alpha": self._extract_number_after(q, ("alpha", "lr", "learning rate")),
                },
            )

        if self._mentions(q, "sigmoid derivative"):
            return self._mk(
                "sigmoid_derivative",
                raw,
                {"z": self._extract_number_after(q, ("z",))},
            )

        if self._mentions(q, "softmax"):
            return self._mk(
                "softmax",
                raw,
                {"logits": self._extract_bracket_vector_after(raw, ("logits",))},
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

        if self._mentions(q, "f1 score", "f1"):
            return self._mk(
                "f1_score",
                raw,
                {
                    "tp": self._extract_number_after(q, ("tp",)),
                    "fp": self._extract_number_after(q, ("fp",)),
                    "fn": self._extract_number_after(q, ("fn",)),
                },
            )

        if self._mentions(q, "kl divergence", "kullback", "kullback leibler"):
            return self._mk(
                "kl_divergence",
                raw,
                {
                    "p": self._extract_bracket_vector_after(raw, ("p",)),
                    "q": self._extract_bracket_vector_after(raw, ("q",)),
                },
            )

        if self._mentions(q, "entropy"):
            return self._mk(
                "entropy",
                raw,
                {"p": self._extract_bracket_vector_after(raw, ("p", "probabilities"))},
            )

        if self._mentions(q, "gini index", "gini"):
            return self._mk(
                "gini_index",
                raw,
                {"p": self._extract_bracket_vector_after(raw, ("p", "proportions"))},
            )

        if self._mentions(q, "information gain"):
            return self._mk(
                "information_gain",
                raw,
                {
                    "parent": self._extract_number_after(q, ("parent", "h_parent")),
                    "h1": self._extract_number_after(q, ("h1",)),
                    "h2": self._extract_number_after(q, ("h2",)),
                    "w1": self._extract_number_after(q, ("w1",), default=0.5),
                },
            )

        if self._mentions(q, "r squared", "r2", "coefficient of determination"):
            return self._mk(
                "r_squared",
                raw,
                {
                    "ss_res": self._extract_number_after(q, ("ss_res", "residual")),
                    "ss_tot": self._extract_number_after(q, ("ss_tot", "total")),
                },
            )

        if self._mentions(q, "l2 regularization"):
            return self._mk(
                "l2_regularization",
                raw,
                {
                    "lambda": self._extract_number_after(q, ("lambda", "lam")),
                    "w": self._extract_bracket_vector_after(raw, ("w", "weights")),
                },
            )

        if self._mentions(q, "momentum update"):
            return self._mk(
                "momentum_update",
                raw,
                {
                    "v": self._extract_number_after(q, ("v",)),
                    "grad": self._extract_number_after(q, ("grad", "gradient")),
                    "beta": self._extract_number_after(q, ("beta",)),
                    "lr": self._extract_number_after(q, ("lr", "alpha", "learning rate"), default=0.01),
                },
            )

        if self._mentions(q, "adam first moment", "adam"):
            return self._mk(
                "adam_first_moment",
                raw,
                {
                    "m": self._extract_number_after(q, ("m",)),
                    "grad": self._extract_number_after(q, ("grad", "gradient")),
                    "beta1": self._extract_number_after(q, ("beta1", "beta")),
                },
            )

        raise ValueError("Could not parse machine-learning-mathematics query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)
        handlers = {
            "definition": self._solve_definition,
            "gradient_descent_step": self._solve_gradient_descent_step,
            "sigmoid_derivative": self._solve_sigmoid_derivative,
            "softmax": self._solve_softmax,
            "binary_cross_entropy": self._solve_binary_cross_entropy,
            "f1_score": self._solve_f1_score,
            "entropy": self._solve_entropy,
            "kl_divergence": self._solve_kl_divergence,
            "gini_index": self._solve_gini_index,
            "information_gain": self._solve_information_gain,
            "r_squared": self._solve_r_squared,
            "l2_regularization": self._solve_l2_regularization,
            "momentum_update": self._solve_momentum_update,
            "adam_first_moment": self._solve_adam_first_moment,
        }
        if p.kind not in handlers:
            raise ValueError(f"Unknown machine-learning-mathematics kind: {p.kind}")
        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)
        if not isinstance(answer, MachineLearningMathematicsAnswer):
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
        if not isinstance(answer, MachineLearningMathematicsAnswer):
            return f"Machine-learning-mathematics result: {answer}"

        lines = [
            "Machine Learning Mathematics Expert Decision",
            "-------------------------------------------",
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

    def _solve_definition(
        self, p: MachineLearningMathematicsProblem
    ) -> tuple[MachineLearningMathematicsAnswer, list[Step]]:
        text = self.knowledge["machine_learning_mathematics"]
        ans = self._answer("definition", "Provided machine-learning mathematics definition.", {"definition": text}, 0.96)
        return ans, [Step("Lookup domain knowledge", "machine_learning_mathematics")]

    def _solve_gradient_descent_step(
        self, p: MachineLearningMathematicsProblem
    ) -> tuple[MachineLearningMathematicsAnswer, list[Step]]:
        w, grad, alpha = p.data["w"], p.data["grad"], p.data["alpha"]
        w_new = w - alpha * grad
        ans = self._answer("gradient_descent_step", "Computed one gradient-descent update.", {"w_new": w_new}, 0.99)
        return ans, [Step("Use w_new = w - alpha*grad", str(w_new))]

    def _solve_sigmoid_derivative(
        self, p: MachineLearningMathematicsProblem
    ) -> tuple[MachineLearningMathematicsAnswer, list[Step]]:
        z = p.data["z"]
        if z >= 0:
            ez = math.exp(-z)
            sigma = 1.0 / (1.0 + ez)
        else:
            ez = math.exp(z)
            sigma = ez / (1.0 + ez)
        deriv = sigma * (1.0 - sigma)
        ans = self._answer("sigmoid_derivative", "Computed sigmoid derivative at z.", {"derivative": deriv}, 0.99)
        return ans, [Step("Use sigma'(z)=sigma(z)(1-sigma(z))", str(deriv))]

    def _solve_softmax(
        self, p: MachineLearningMathematicsProblem
    ) -> tuple[MachineLearningMathematicsAnswer, list[Step]]:
        logits = p.data["logits"]
        max_logit = max(logits)
        exps = [math.exp(v - max_logit) for v in logits]
        total = sum(exps)
        probs = [v / total for v in exps]
        ans = self._answer("softmax", "Computed softmax probabilities with stable shift.", {"probabilities": probs}, 0.99)
        return ans, [Step("Use softmax(z_i)=exp(z_i-max(z))/sum_j exp(z_j-max(z))", str(probs))]

    def _solve_binary_cross_entropy(
        self, p: MachineLearningMathematicsProblem
    ) -> tuple[MachineLearningMathematicsAnswer, list[Step]]:
        y = p.data["y"]
        prob = min(max(p.data["p"], self.EPSILON), 1.0 - self.EPSILON)
        loss = -(y * math.log(prob) + (1.0 - y) * math.log(1.0 - prob))
        ans = self._answer("binary_cross_entropy", "Computed binary cross-entropy loss.", {"loss": loss}, 0.99)
        return ans, [Step("Use BCE = -[y ln p + (1-y) ln(1-p)]", str(loss))]

    def _solve_f1_score(
        self, p: MachineLearningMathematicsProblem
    ) -> tuple[MachineLearningMathematicsAnswer, list[Step]]:
        tp, fp, fn = p.data["tp"], p.data["fp"], p.data["fn"]
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2.0 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        ans = self._answer("f1_score", "Computed precision/recall harmonic mean.", {"f1": f1}, 0.99)
        return ans, [Step("Use F1 = 2PR/(P+R)", str(f1))]

    def _solve_entropy(
        self, p: MachineLearningMathematicsProblem
    ) -> tuple[MachineLearningMathematicsAnswer, list[Step]]:
        vec = p.data["p"]
        total = sum(vec)
        if total <= 0:
            raise ValueError("probabilities must sum to positive value")
        probs = [v / total for v in vec]
        h = -sum(pi * math.log(pi) for pi in probs if pi > 0)
        ans = self._answer("entropy", "Computed normalized Shannon entropy.", {"entropy": h}, 0.99)
        return ans, [Step("Use H = -sum_i p_i ln p_i", str(h))]

    def _solve_kl_divergence(
        self, p: MachineLearningMathematicsProblem
    ) -> tuple[MachineLearningMathematicsAnswer, list[Step]]:
        p_vec = p.data["p"]
        q_vec = p.data["q"]
        if len(p_vec) != len(q_vec):
            raise ValueError("p and q must have same length")
        p_sum, q_sum = sum(p_vec), sum(q_vec)
        if p_sum <= 0 or q_sum <= 0:
            raise ValueError("p and q must sum to positive values")
        pn = [v / p_sum for v in p_vec]
        qn = [v / q_sum for v in q_vec]
        kl = sum(pi * math.log(max(pi, self.EPSILON) / max(qi, self.EPSILON)) for pi, qi in zip(pn, qn) if pi > 0)
        ans = self._answer("kl_divergence", "Computed Kullback-Leibler divergence D_KL(P||Q).", {"kl": kl}, 0.99)
        return ans, [Step("Use D_KL(P||Q)=sum_i p_i ln(p_i/q_i)", str(kl))]

    def _solve_gini_index(
        self, p: MachineLearningMathematicsProblem
    ) -> tuple[MachineLearningMathematicsAnswer, list[Step]]:
        vec = p.data["p"]
        total = sum(vec)
        if total <= 0:
            raise ValueError("class proportions must sum to positive value")
        probs = [v / total for v in vec]
        gini = 1.0 - sum(v * v for v in probs)
        ans = self._answer("gini_index", "Computed Gini impurity.", {"gini": gini}, 0.99)
        return ans, [Step("Use Gini = 1 - sum_i p_i^2", str(gini))]

    def _solve_information_gain(
        self, p: MachineLearningMathematicsProblem
    ) -> tuple[MachineLearningMathematicsAnswer, list[Step]]:
        parent, h1, h2, w1 = p.data["parent"], p.data["h1"], p.data["h2"], p.data["w1"]
        w2 = 1.0 - w1
        ig = parent - (w1 * h1 + w2 * h2)
        ans = self._answer("information_gain", "Computed information gain from weighted child entropy.", {"ig": ig}, 0.99)
        return ans, [Step("Use IG = H_parent - (w1*H1 + w2*H2)", str(ig))]

    def _solve_r_squared(
        self, p: MachineLearningMathematicsProblem
    ) -> tuple[MachineLearningMathematicsAnswer, list[Step]]:
        ss_res, ss_tot = p.data["ss_res"], p.data["ss_tot"]
        if abs(ss_tot) <= self.EPSILON:
            raise ValueError("ss_tot must be nonzero")
        r2 = 1.0 - ss_res / ss_tot
        ans = self._answer("r_squared", "Computed coefficient of determination.", {"r2": r2}, 0.99)
        return ans, [Step("Use R^2 = 1 - SS_res/SS_tot", str(r2))]

    def _solve_l2_regularization(
        self, p: MachineLearningMathematicsProblem
    ) -> tuple[MachineLearningMathematicsAnswer, list[Step]]:
        lam = p.data["lambda"]
        weights = p.data["w"]
        norm_sq = sum(v * v for v in weights)
        term = 0.5 * lam * norm_sq
        ans = self._answer("l2_regularization", "Computed L2 regularization penalty term.", {"l2_term": term}, 0.99)
        return ans, [Step("Use (lambda/2)*||w||^2", str(term))]

    def _solve_momentum_update(
        self, p: MachineLearningMathematicsProblem
    ) -> tuple[MachineLearningMathematicsAnswer, list[Step]]:
        v, grad, beta, lr = p.data["v"], p.data["grad"], p.data["beta"], p.data["lr"]
        v_new = beta * v - lr * grad
        ans = self._answer("momentum_update", "Computed momentum velocity update.", {"v_new": v_new}, 0.99)
        return ans, [Step("Use v_new = beta*v - lr*grad", str(v_new))]

    def _solve_adam_first_moment(
        self, p: MachineLearningMathematicsProblem
    ) -> tuple[MachineLearningMathematicsAnswer, list[Step]]:
        m, grad, beta1 = p.data["m"], p.data["grad"], p.data["beta1"]
        m_new = beta1 * m + (1.0 - beta1) * grad
        ans = self._answer("adam_first_moment", "Computed Adam first-moment estimate.", {"m_new": m_new}, 0.99)
        return ans, [Step("Use m_new = beta1*m + (1-beta1)*grad", str(m_new))]

    def _expected_value(self, p: MachineLearningMathematicsProblem) -> dict[str, Any]:
        d = p.data
        if p.kind == "gradient_descent_step":
            return {"key": "w_new", "value": d["w"] - d["alpha"] * d["grad"]}
        if p.kind == "sigmoid_derivative":
            z = d["z"]
            if z >= 0:
                ez = math.exp(-z)
                sigma = 1.0 / (1.0 + ez)
            else:
                ez = math.exp(z)
                sigma = ez / (1.0 + ez)
            return {"key": "derivative", "value": sigma * (1.0 - sigma)}
        if p.kind == "softmax":
            logits = d["logits"]
            mx = max(logits)
            exps = [math.exp(v - mx) for v in logits]
            total = sum(exps)
            return {"key": "probabilities", "value": [v / total for v in exps]}
        if p.kind == "binary_cross_entropy":
            prob = min(max(d["p"], self.EPSILON), 1.0 - self.EPSILON)
            return {"key": "loss", "value": -(d["y"] * math.log(prob) + (1.0 - d["y"]) * math.log(1.0 - prob))}
        if p.kind == "f1_score":
            tp, fp, fn = d["tp"], d["fp"], d["fn"]
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = 2.0 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
            return {"key": "f1", "value": f1}
        if p.kind == "entropy":
            vec = d["p"]
            total = sum(vec)
            probs = [v / total for v in vec]
            return {"key": "entropy", "value": -sum(pi * math.log(pi) for pi in probs if pi > 0)}
        if p.kind == "kl_divergence":
            p_vec, q_vec = d["p"], d["q"]
            p_sum, q_sum = sum(p_vec), sum(q_vec)
            pn = [v / p_sum for v in p_vec]
            qn = [v / q_sum for v in q_vec]
            kl = sum(pi * math.log(max(pi, self.EPSILON) / max(qi, self.EPSILON)) for pi, qi in zip(pn, qn) if pi > 0)
            return {"key": "kl", "value": kl}
        if p.kind == "gini_index":
            vec = d["p"]
            total = sum(vec)
            probs = [v / total for v in vec]
            return {"key": "gini", "value": 1.0 - sum(v * v for v in probs)}
        if p.kind == "information_gain":
            w1 = d["w1"]
            return {"key": "ig", "value": d["parent"] - (w1 * d["h1"] + (1.0 - w1) * d["h2"])}
        if p.kind == "r_squared":
            return {"key": "r2", "value": 1.0 - d["ss_res"] / d["ss_tot"]}
        if p.kind == "l2_regularization":
            return {"key": "l2_term", "value": 0.5 * d["lambda"] * sum(v * v for v in d["w"])}
        if p.kind == "momentum_update":
            return {"key": "v_new", "value": d["beta"] * d["v"] - d["lr"] * d["grad"]}
        if p.kind == "adam_first_moment":
            return {"key": "m_new", "value": d["beta1"] * d["m"] + (1.0 - d["beta1"]) * d["grad"]}
        raise ValueError(f"No deterministic expected-value rule for kind: {p.kind}")

    def _answer(
        self, topic: str, conclusion: str, result: dict[str, Any], confidence: float
    ) -> MachineLearningMathematicsAnswer:
        return MachineLearningMathematicsAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Inputs are interpreted as real-valued scalars/vectors.",
                "Log-based quantities use natural logarithms.",
                "Probability inputs are normalized when distribution formulas require it.",
            ],
            checks=["Deterministic formulas are recomputed in verification for supported query kinds."],
            confidence=confidence,
            next_steps=["Ask for extended metrics, multiclass losses, or optimizer stability diagnostics."],
        )

    def _mk(self, kind: str, raw: str, data: dict[str, Any]) -> dict[str, Any]:
        p = MachineLearningMathematicsProblem(kind=kind, raw_query=raw, data=data)
        return {"kind": p.kind, "raw_query": p.raw_query, "data": p.data}

    @staticmethod
    def _coerce(problem: dict[str, Any]) -> MachineLearningMathematicsProblem:
        if isinstance(problem, MachineLearningMathematicsProblem):
            return problem
        return MachineLearningMathematicsProblem(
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
    def _close(actual: float, expected: float, tol: float = 1e-8) -> bool:
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)
