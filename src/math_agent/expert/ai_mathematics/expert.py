"""AI Mathematics Expert Agent.

Complete AI mathematics reasoning subsystem.

Handles:
- gradient descent
- learning-rate updates
- mean squared error
- mean absolute error
- binary cross entropy
- categorical cross entropy
- entropy
- KL divergence
- sigmoid
- softmax
- ReLU
- tanh
- dot product
- vector norm
- cosine similarity
- linear regression prediction
- logistic regression probability
- classification metrics
- confusion matrix metrics
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class AIMathematicsProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class AIMathematicsAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class AIMathematicsExpert(ExpertModule):
    name = "ai_mathematics"
    description = (
        "AI mathematics expert for loss functions, optimization, gradient descent, "
        "activations, entropy, cross entropy, KL divergence, similarity, regression, "
        "and classification metrics."
    )

    EPSILON = 1e-12

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "gradient descent weight 10 gradient 0.5 learning rate 0.1",
            "mse actual 1 2 3 predicted 1 2 4",
            "mae actual 1 2 3 predicted 1 2 4",
            "sigmoid 2",
            "relu -5",
            "tanh 1",
            "softmax 1 2 3",
            "entropy probabilities 0.5 0.5",
            "binary cross entropy y 1 p 0.9",
            "categorical cross entropy true 0 1 0 predicted 0.1 0.8 0.1",
            "kl divergence p 0.5 0.5 q 0.9 0.1",
            "dot product 1 2 3 and 4 5 6",
            "vector norm 3 4",
            "cosine similarity 1 0 and 0 1",
            "linear prediction weights 2 3 features 4 5 bias 1",
            "logistic probability weights 2 3 features 4 5 bias 1",
            "classification metrics tp 50 fp 10 tn 100 fn 5",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)

        terms = (
            "ai mathematics",
            "machine learning math",
            "deep learning math",
            "gradient descent",
            "learning rate",
            "loss function",
            "mse",
            "mae",
            "cross entropy",
            "binary cross entropy",
            "categorical cross entropy",
            "entropy",
            "kl divergence",
            "softmax",
            "sigmoid",
            "relu",
            "tanh",
            "activation",
            "backpropagation",
            "dot product",
            "vector norm",
            "cosine similarity",
            "linear prediction",
            "logistic probability",
            "classification metrics",
            "confusion matrix",
            "precision",
            "recall",
            "f1",
            "accuracy",
        )

        if any(term in q for term in terms):
            return 0.95

        return 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "gradient descent"):
            return AIMathematicsProblem(
                kind="gradient_descent_update",
                raw_query=raw,
                data={
                    "weight": self._extract_number_after(q, ("weight", "w")),
                    "gradient": self._extract_number_after(q, ("gradient", "grad")),
                    "learning_rate": self._extract_number_after(q, ("learning rate", "lr", "alpha")),
                },
            ).__dict__

        if self._mentions(q, "mse", "mean squared error"):
            actual, predicted = self._extract_two_vectors(q, ("actual", "y"), ("predicted", "prediction", "yhat"))
            return AIMathematicsProblem(
                kind="mean_squared_error",
                raw_query=raw,
                data={"actual": actual, "predicted": predicted},
            ).__dict__

        if self._mentions(q, "mae", "mean absolute error"):
            actual, predicted = self._extract_two_vectors(q, ("actual", "y"), ("predicted", "prediction", "yhat"))
            return AIMathematicsProblem(
                kind="mean_absolute_error",
                raw_query=raw,
                data={"actual": actual, "predicted": predicted},
            ).__dict__

        if self._mentions(q, "binary cross entropy", "bce"):
            return AIMathematicsProblem(
                kind="binary_cross_entropy",
                raw_query=raw,
                data={
                    "y": self._extract_number_after(q, ("y", "true", "label")),
                    "p": self._extract_number_after(q, ("p", "probability", "predicted")),
                },
            ).__dict__

        if self._mentions(q, "categorical cross entropy", "cross entropy"):
            true, predicted = self._extract_two_vectors(q, ("true", "actual", "y"), ("predicted", "prediction", "p"))
            return AIMathematicsProblem(
                kind="categorical_cross_entropy",
                raw_query=raw,
                data={"true": true, "predicted": predicted},
            ).__dict__

        if self._mentions(q, "kl divergence", "kullback"):
            p_vec, q_vec = self._extract_two_vectors(q, ("p",), ("q",))
            return AIMathematicsProblem(
                kind="kl_divergence",
                raw_query=raw,
                data={"p": p_vec, "q": q_vec},
            ).__dict__

        if self._mentions(q, "entropy"):
            probabilities = self._extract_vector_after(q, ("probabilities", "probability", "p"))
            return AIMathematicsProblem(
                kind="entropy",
                raw_query=raw,
                data={"probabilities": probabilities},
            ).__dict__

        if self._mentions(q, "softmax"):
            return AIMathematicsProblem(
                kind="softmax",
                raw_query=raw,
                data={"values": self._extract_numbers(q)},
            ).__dict__

        if self._mentions(q, "sigmoid"):
            return AIMathematicsProblem(
                kind="sigmoid",
                raw_query=raw,
                data={"x": self._first_number(q)},
            ).__dict__

        if self._mentions(q, "relu"):
            return AIMathematicsProblem(
                kind="relu",
                raw_query=raw,
                data={"x": self._first_number(q)},
            ).__dict__

        if self._mentions(q, "tanh"):
            return AIMathematicsProblem(
                kind="tanh",
                raw_query=raw,
                data={"x": self._first_number(q)},
            ).__dict__

        if self._mentions(q, "dot product"):
            a, b = self._extract_two_vectors(q, ("dot product", "vector", "a"), ("and", "b"))
            return AIMathematicsProblem(
                kind="dot_product",
                raw_query=raw,
                data={"a": a, "b": b},
            ).__dict__

        if self._mentions(q, "vector norm", "norm"):
            return AIMathematicsProblem(
                kind="vector_norm",
                raw_query=raw,
                data={"vector": self._extract_numbers(q)},
            ).__dict__

        if self._mentions(q, "cosine similarity"):
            a, b = self._extract_two_vectors(q, ("cosine similarity", "vector", "a"), ("and", "b"))
            return AIMathematicsProblem(
                kind="cosine_similarity",
                raw_query=raw,
                data={"a": a, "b": b},
            ).__dict__

        if self._mentions(q, "linear prediction"):
            return AIMathematicsProblem(
                kind="linear_prediction",
                raw_query=raw,
                data={
                    "weights": self._extract_vector_after(q, ("weights", "weight")),
                    "features": self._extract_vector_after(q, ("features", "feature", "x")),
                    "bias": self._extract_number_after(q, ("bias", "b"), default=0.0),
                },
            ).__dict__

        if self._mentions(q, "logistic probability", "logistic regression"):
            return AIMathematicsProblem(
                kind="logistic_probability",
                raw_query=raw,
                data={
                    "weights": self._extract_vector_after(q, ("weights", "weight")),
                    "features": self._extract_vector_after(q, ("features", "feature", "x")),
                    "bias": self._extract_number_after(q, ("bias", "b"), default=0.0),
                },
            ).__dict__

        if self._mentions(q, "classification metrics", "confusion matrix", "precision", "recall", "f1", "accuracy"):
            return AIMathematicsProblem(
                kind="classification_metrics",
                raw_query=raw,
                data={
                    "tp": self._extract_number_after(q, ("tp", "true positive", "true positives")),
                    "fp": self._extract_number_after(q, ("fp", "false positive", "false positives")),
                    "tn": self._extract_number_after(q, ("tn", "true negative", "true negatives")),
                    "fn": self._extract_number_after(q, ("fn", "false negative", "false negatives")),
                },
            ).__dict__

        raise ValueError("Could not parse AI mathematics query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)

        handlers = {
            "gradient_descent_update": self._solve_gradient_descent,
            "mean_squared_error": self._solve_mse,
            "mean_absolute_error": self._solve_mae,
            "binary_cross_entropy": self._solve_bce,
            "categorical_cross_entropy": self._solve_cce,
            "kl_divergence": self._solve_kl,
            "entropy": self._solve_entropy,
            "softmax": self._solve_softmax,
            "sigmoid": self._solve_sigmoid,
            "relu": self._solve_relu,
            "tanh": self._solve_tanh,
            "dot_product": self._solve_dot,
            "vector_norm": self._solve_norm,
            "cosine_similarity": self._solve_cosine,
            "linear_prediction": self._solve_linear_prediction,
            "logistic_probability": self._solve_logistic_probability,
            "classification_metrics": self._solve_classification_metrics,
        }

        if p.kind not in handlers:
            raise ValueError(f"Unknown AI mathematics kind: {p.kind}")

        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)

        if not isinstance(answer, AIMathematicsAnswer):
            return False, 0.0

        try:
            expected = self._expected_value(p)
            key = expected["key"]
            value = expected["value"]

            if isinstance(value, list):
                ok = self._vector_close(answer.result[key], value)
            else:
                ok = self._close(answer.result[key], value)

            return ok, answer.confidence if ok else 0.0

        except Exception:
            return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, AIMathematicsAnswer):
            return f"AI mathematics result: {answer}"

        lines = [
            "AI Mathematics Expert Decision",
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

    def _solve_gradient_descent(self, p: AIMathematicsProblem) -> tuple[AIMathematicsAnswer, list[Step]]:
        w = p.data["weight"]
        grad = p.data["gradient"]
        lr = p.data["learning_rate"]
        new_weight = w - lr * grad

        answer = AIMathematicsAnswer(
            topic="gradient_descent",
            conclusion="Updated the parameter using gradient descent.",
            result={"new_weight": new_weight},
            assumptions=["Gradient points in direction of increasing loss.", "Learning rate is positive."],
            checks=[f"w_new = {w} - {lr} * {grad} = {new_weight}"],
            confidence=0.99,
            next_steps=["Ask for multi-parameter gradient descent or backpropagation step."],
        )
        return answer, [Step("Apply gradient descent update", f"w_new = w - alpha*grad = {new_weight}")]

    def _solve_mse(self, p: AIMathematicsProblem) -> tuple[AIMathematicsAnswer, list[Step]]:
        actual = p.data["actual"]
        predicted = p.data["predicted"]
        self._same_length(actual, predicted)
        mse = sum((a - y) ** 2 for a, y in zip(actual, predicted)) / len(actual)

        answer = AIMathematicsAnswer(
            topic="mean_squared_error",
            conclusion="Computed mean squared error.",
            result={"mse": mse},
            assumptions=["Actual and predicted vectors are aligned."],
            checks=[f"MSE over {len(actual)} samples = {mse}"],
            confidence=0.99,
            next_steps=["Ask for RMSE or gradient of MSE."],
        )
        return answer, [Step("Compute average squared residual", f"MSE = {mse}")]

    def _solve_mae(self, p: AIMathematicsProblem) -> tuple[AIMathematicsAnswer, list[Step]]:
        actual = p.data["actual"]
        predicted = p.data["predicted"]
        self._same_length(actual, predicted)
        mae = sum(abs(a - y) for a, y in zip(actual, predicted)) / len(actual)

        answer = AIMathematicsAnswer(
            topic="mean_absolute_error",
            conclusion="Computed mean absolute error.",
            result={"mae": mae},
            assumptions=["Actual and predicted vectors are aligned."],
            checks=[f"MAE over {len(actual)} samples = {mae}"],
            confidence=0.99,
            next_steps=["Ask for MSE comparison."],
        )
        return answer, [Step("Compute average absolute residual", f"MAE = {mae}")]

    def _solve_bce(self, p: AIMathematicsProblem) -> tuple[AIMathematicsAnswer, list[Step]]:
        y = self._probability(p.data["y"], "y")
        prob = self._clip_probability(p.data["p"])
        bce = -(y * math.log(prob) + (1 - y) * math.log(1 - prob))

        answer = AIMathematicsAnswer(
            topic="binary_cross_entropy",
            conclusion="Computed binary cross entropy loss.",
            result={"binary_cross_entropy": bce},
            assumptions=["y is 0 or 1, or a probability target.", "Predicted probability is clipped for numerical safety."],
            checks=[f"BCE = -[y log(p) + (1-y)log(1-p)] = {bce}"],
            confidence=0.98,
            next_steps=["Ask for sigmoid + BCE combined gradient."],
        )
        return answer, [Step("Apply BCE formula", f"BCE = {bce}")]

    def _solve_cce(self, p: AIMathematicsProblem) -> tuple[AIMathematicsAnswer, list[Step]]:
        true = p.data["true"]
        predicted = [self._clip_probability(x) for x in p.data["predicted"]]
        self._same_length(true, predicted)
        cce = -sum(y * math.log(prob) for y, prob in zip(true, predicted))

        answer = AIMathematicsAnswer(
            topic="categorical_cross_entropy",
            conclusion="Computed categorical cross entropy.",
            result={"categorical_cross_entropy": cce},
            assumptions=["True labels are one-hot or probability distribution.", "Predicted values are probabilities."],
            checks=[f"CCE = -sum(y_i log(p_i)) = {cce}"],
            confidence=0.98,
            next_steps=["Ask for softmax probabilities from logits."],
        )
        return answer, [Step("Apply CCE formula", f"CCE = {cce}")]

    def _solve_entropy(self, p: AIMathematicsProblem) -> tuple[AIMathematicsAnswer, list[Step]]:
        probabilities = [self._clip_probability(x) for x in p.data["probabilities"]]
        entropy = -sum(prob * math.log2(prob) for prob in probabilities)

        answer = AIMathematicsAnswer(
            topic="entropy",
            conclusion="Computed Shannon entropy in bits.",
            result={"entropy": entropy, "unit": "bits"},
            assumptions=["Probabilities should sum to 1."],
            checks=[f"H = -sum(p log2(p)) = {entropy}"],
            confidence=0.97,
            next_steps=["Ask for cross entropy or KL divergence."],
        )
        return answer, [Step("Apply entropy formula", f"H = {entropy} bits")]

    def _solve_kl(self, p: AIMathematicsProblem) -> tuple[AIMathematicsAnswer, list[Step]]:
        p_vec = [self._clip_probability(x) for x in p.data["p"]]
        q_vec = [self._clip_probability(x) for x in p.data["q"]]
        self._same_length(p_vec, q_vec)
        kl = sum(pi * math.log(pi / qi) for pi, qi in zip(p_vec, q_vec))

        answer = AIMathematicsAnswer(
            topic="kl_divergence",
            conclusion="Computed KL divergence D_KL(P || Q).",
            result={"kl_divergence": kl},
            assumptions=["P and Q are probability distributions over the same support."],
            checks=[f"KL = sum(p log(p/q)) = {kl}"],
            confidence=0.96,
            next_steps=["Ask for cross entropy relation H(P,Q)=H(P)+KL(P||Q)."],
        )
        return answer, [Step("Apply KL divergence formula", f"D_KL = {kl}")]

    def _solve_softmax(self, p: AIMathematicsProblem) -> tuple[AIMathematicsAnswer, list[Step]]:
        values = p.data["values"]
        max_value = max(values)
        exps = [math.exp(x - max_value) for x in values]
        total = sum(exps)
        probs = [x / total for x in exps]

        answer = AIMathematicsAnswer(
            topic="softmax",
            conclusion="Converted logits into probabilities using stable softmax.",
            result={"softmax": probs},
            assumptions=["Input values are logits."],
            checks=[f"Probabilities sum to {sum(probs)}"],
            confidence=0.99,
            next_steps=["Ask for categorical cross entropy using these probabilities."],
        )
        return answer, [Step("Apply stable softmax", f"softmax = {probs}")]

    def _solve_sigmoid(self, p: AIMathematicsProblem) -> tuple[AIMathematicsAnswer, list[Step]]:
        x = p.data["x"]
        value = 1 / (1 + math.exp(-x))

        answer = AIMathematicsAnswer(
            topic="sigmoid",
            conclusion="Computed sigmoid activation.",
            result={"sigmoid": value},
            assumptions=["Input is a scalar logit."],
            checks=[f"sigmoid(x)=1/(1+e^-x)={value}"],
            confidence=0.99,
            next_steps=["Ask for logistic regression probability."],
        )
        return answer, [Step("Apply sigmoid", f"sigmoid({x}) = {value}")]

    def _solve_relu(self, p: AIMathematicsProblem) -> tuple[AIMathematicsAnswer, list[Step]]:
        x = p.data["x"]
        value = max(0.0, x)

        answer = AIMathematicsAnswer(
            topic="relu",
            conclusion="Computed ReLU activation.",
            result={"relu": value},
            assumptions=["ReLU(x)=max(0,x)."],
            checks=[f"ReLU({x}) = {value}"],
            confidence=0.99,
            next_steps=["Ask for derivative of ReLU."],
        )
        return answer, [Step("Apply ReLU", f"max(0,{x})={value}")]

    def _solve_tanh(self, p: AIMathematicsProblem) -> tuple[AIMathematicsAnswer, list[Step]]:
        x = p.data["x"]
        value = math.tanh(x)

        answer = AIMathematicsAnswer(
            topic="tanh",
            conclusion="Computed hyperbolic tangent activation.",
            result={"tanh": value},
            assumptions=["Input is scalar."],
            checks=[f"tanh({x}) = {value}"],
            confidence=0.99,
            next_steps=["Ask for activation comparison with sigmoid."],
        )
        return answer, [Step("Apply tanh", f"tanh({x})={value}")]

    def _solve_dot(self, p: AIMathematicsProblem) -> tuple[AIMathematicsAnswer, list[Step]]:
        a = p.data["a"]
        b = p.data["b"]
        self._same_length(a, b)
        value = sum(x * y for x, y in zip(a, b))

        answer = AIMathematicsAnswer(
            topic="dot_product",
            conclusion="Computed vector dot product.",
            result={"dot_product": value},
            assumptions=["Vectors have equal length."],
            checks=[f"sum(a_i b_i) = {value}"],
            confidence=0.99,
            next_steps=["Ask for cosine similarity or linear prediction."],
        )
        return answer, [Step("Compute dot product", f"a dot b = {value}")]

    def _solve_norm(self, p: AIMathematicsProblem) -> tuple[AIMathematicsAnswer, list[Step]]:
        vector = p.data["vector"]
        value = math.sqrt(sum(x * x for x in vector))

        answer = AIMathematicsAnswer(
            topic="vector_norm",
            conclusion="Computed Euclidean L2 norm.",
            result={"norm": value},
            assumptions=["Using L2 norm."],
            checks=[f"||x|| = sqrt(sum(x_i^2)) = {value}"],
            confidence=0.99,
            next_steps=["Ask for cosine similarity."],
        )
        return answer, [Step("Compute L2 norm", f"||x||={value}")]

    def _solve_cosine(self, p: AIMathematicsProblem) -> tuple[AIMathematicsAnswer, list[Step]]:
        a = p.data["a"]
        b = p.data["b"]
        self._same_length(a, b)

        dot = sum(x * y for x, y in zip(a, b))
        norm_a = math.sqrt(sum(x * x for x in a))
        norm_b = math.sqrt(sum(x * x for x in b))

        if norm_a == 0 or norm_b == 0:
            raise ValueError("Cosine similarity is undefined for zero vectors.")

        cosine = dot / (norm_a * norm_b)

        answer = AIMathematicsAnswer(
            topic="cosine_similarity",
            conclusion="Computed cosine similarity.",
            result={"cosine_similarity": cosine},
            assumptions=["Vectors are nonzero and equal length."],
            checks=[f"cosine = dot/(||a||*||b||) = {cosine}"],
            confidence=0.99,
            next_steps=["Ask for vector norm or embedding similarity."],
        )
        return answer, [Step("Compute cosine similarity", f"cosine={cosine}")]

    def _solve_linear_prediction(self, p: AIMathematicsProblem) -> tuple[AIMathematicsAnswer, list[Step]]:
        weights = p.data["weights"]
        features = p.data["features"]
        bias = p.data["bias"]
        self._same_length(weights, features)

        prediction = sum(w * x for w, x in zip(weights, features)) + bias

        answer = AIMathematicsAnswer(
            topic="linear_prediction",
            conclusion="Computed linear model prediction y = w dot x + b.",
            result={"prediction": prediction},
            assumptions=["Weights and features are aligned."],
            checks=[f"prediction = w dot x + b = {prediction}"],
            confidence=0.99,
            next_steps=["Ask for logistic probability or MSE."],
        )
        return answer, [Step("Compute linear prediction", f"y = w dot x + b = {prediction}")]

    def _solve_logistic_probability(self, p: AIMathematicsProblem) -> tuple[AIMathematicsAnswer, list[Step]]:
        weights = p.data["weights"]
        features = p.data["features"]
        bias = p.data["bias"]
        self._same_length(weights, features)

        logit = sum(w * x for w, x in zip(weights, features)) + bias
        probability = 1 / (1 + math.exp(-logit))

        answer = AIMathematicsAnswer(
            topic="logistic_probability",
            conclusion="Computed logistic regression probability.",
            result={"logit": logit, "probability": probability},
            assumptions=["Binary logistic model.", "Probability = sigmoid(w dot x+b)."],
            checks=[f"p = sigmoid({logit}) = {probability}"],
            confidence=0.99,
            next_steps=["Ask for binary cross entropy from this probability."],
        )
        return answer, [Step("Compute logit then sigmoid", f"logit={logit}, p={probability}")]

    def _solve_classification_metrics(self, p: AIMathematicsProblem) -> tuple[AIMathematicsAnswer, list[Step]]:
        tp = p.data["tp"]
        fp = p.data["fp"]
        tn = p.data["tn"]
        fn = p.data["fn"]

        total = tp + fp + tn + fn
        accuracy = (tp + tn) / total if total else 0.0
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        specificity = tn / (tn + fp) if (tn + fp) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

        answer = AIMathematicsAnswer(
            topic="classification_metrics",
            conclusion="Computed classification metrics from confusion matrix values.",
            result={
                "accuracy": accuracy,
                "precision": precision,
                "recall": recall,
                "specificity": specificity,
                "f1": f1,
            },
            assumptions=["tp, fp, tn, fn are nonnegative counts."],
            checks=[f"total = {total}"],
            confidence=0.99,
            next_steps=["Ask for ROC/AUC or threshold optimization."],
        )
        return answer, [Step("Compute metrics", f"accuracy={accuracy}, precision={precision}, recall={recall}, f1={f1}")]

    def _expected_value(self, p: AIMathematicsProblem) -> dict[str, Any]:
        data = p.data

        if p.kind == "gradient_descent_update":
            return {"key": "new_weight", "value": data["weight"] - data["learning_rate"] * data["gradient"]}

        if p.kind == "mean_squared_error":
            self._same_length(data["actual"], data["predicted"])
            return {
                "key": "mse",
                "value": sum((a - y) ** 2 for a, y in zip(data["actual"], data["predicted"])) / len(data["actual"]),
            }

        if p.kind == "mean_absolute_error":
            self._same_length(data["actual"], data["predicted"])
            return {
                "key": "mae",
                "value": sum(abs(a - y) for a, y in zip(data["actual"], data["predicted"])) / len(data["actual"]),
            }

        if p.kind == "binary_cross_entropy":
            y = data["y"]
            prob = self._clip_probability(data["p"])
            return {"key": "binary_cross_entropy", "value": -(y * math.log(prob) + (1 - y) * math.log(1 - prob))}

        if p.kind == "categorical_cross_entropy":
            true = data["true"]
            predicted = [self._clip_probability(x) for x in data["predicted"]]
            return {"key": "categorical_cross_entropy", "value": -sum(y * math.log(prob) for y, prob in zip(true, predicted))}

        if p.kind == "entropy":
            probabilities = [self._clip_probability(x) for x in data["probabilities"]]
            return {"key": "entropy", "value": -sum(prob * math.log2(prob) for prob in probabilities)}

        if p.kind == "kl_divergence":
            p_vec = [self._clip_probability(x) for x in data["p"]]
            q_vec = [self._clip_probability(x) for x in data["q"]]
            return {"key": "kl_divergence", "value": sum(pi * math.log(pi / qi) for pi, qi in zip(p_vec, q_vec))}

        if p.kind == "softmax":
            values = data["values"]
            max_value = max(values)
            exps = [math.exp(x - max_value) for x in values]
            total = sum(exps)
            return {"key": "softmax", "value": [x / total for x in exps]}

        if p.kind == "sigmoid":
            return {"key": "sigmoid", "value": 1 / (1 + math.exp(-data["x"]))}

        if p.kind == "relu":
            return {"key": "relu", "value": max(0.0, data["x"])}

        if p.kind == "tanh":
            return {"key": "tanh", "value": math.tanh(data["x"])}

        if p.kind == "dot_product":
            self._same_length(data["a"], data["b"])
            return {"key": "dot_product", "value": sum(x * y for x, y in zip(data["a"], data["b"]))}

        if p.kind == "vector_norm":
            return {"key": "norm", "value": math.sqrt(sum(x * x for x in data["vector"]))}

        if p.kind == "cosine_similarity":
            a = data["a"]
            b = data["b"]
            self._same_length(a, b)
            dot = sum(x * y for x, y in zip(a, b))
            norm_a = math.sqrt(sum(x * x for x in a))
            norm_b = math.sqrt(sum(x * x for x in b))
            return {"key": "cosine_similarity", "value": dot / (norm_a * norm_b)}

        if p.kind == "linear_prediction":
            self._same_length(data["weights"], data["features"])
            return {"key": "prediction", "value": sum(w * x for w, x in zip(data["weights"], data["features"])) + data["bias"]}

        if p.kind == "logistic_probability":
            self._same_length(data["weights"], data["features"])
            logit = sum(w * x for w, x in zip(data["weights"], data["features"])) + data["bias"]
            return {"key": "probability", "value": 1 / (1 + math.exp(-logit))}

        if p.kind == "classification_metrics":
            tp, fp, tn, fn = data["tp"], data["fp"], data["tn"], data["fn"]
            total = tp + fp + tn + fn
            return {"key": "accuracy", "value": (tp + tn) / total if total else 0.0}

        raise ValueError(f"No verification expected value for kind: {p.kind}")

    def _coerce(self, problem: dict[str, Any]) -> AIMathematicsProblem:
        if isinstance(problem, AIMathematicsProblem):
            return problem
        return AIMathematicsProblem(
            kind=problem["kind"],
            raw_query=problem["raw_query"],
            data=problem.get("data", {}),
        )

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(query.lower().strip().split())

    @staticmethod
    def _mentions(query: str, *phrases: str) -> bool:
        return any(phrase in query for phrase in phrases)

    @staticmethod
    def _extract_numbers(query: str) -> list[float]:
        return [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?(?:e-?\d+)?", query)]

    @classmethod
    def _first_number(cls, query: str) -> float:
        values = cls._extract_numbers(query)
        if not values:
            raise ValueError("Expected at least one number.")
        return values[0]

    @staticmethod
    def _extract_number_after(query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        for anchor in sorted(anchors, key=len, reverse=True):
            pattern = rf"{re.escape(anchor)}\s*(?:=|is|:)?\s*(-?\d+(?:\.\d+)?(?:e-?\d+)?)"
            match = re.search(pattern, query)
            if match:
                return float(match.group(1))

        if default is not None:
            return default

        raise ValueError(f"Could not extract number after anchors {anchors}.")

    @classmethod
    def _extract_vector_after(cls, query: str, anchors: tuple[str, ...]) -> list[float]:
        for anchor in sorted(anchors, key=len, reverse=True):
            pattern = rf"{re.escape(anchor)}\s*((?:-?\d+(?:\.\d+)?(?:e-?\d+)?\s*)+)"
            match = re.search(pattern, query)
            if match:
                return cls._extract_numbers(match.group(1))

        values = cls._extract_numbers(query)
        if values:
            return values

        raise ValueError(f"Could not extract vector after anchors {anchors}.")

    @classmethod
    def _extract_two_vectors(
        cls,
        query: str,
        first_anchors: tuple[str, ...],
        second_anchors: tuple[str, ...],
    ) -> tuple[list[float], list[float]]:
        _ = first_anchors
        numbers = cls._extract_numbers(query)

        if " and " in query:
            left, right = query.split(" and ", 1)
            left_nums = cls._extract_numbers(left)
            right_nums = cls._extract_numbers(right)
            if left_nums and right_nums:
                return left_nums, right_nums

        for second_anchor in sorted(second_anchors, key=len, reverse=True):
            if second_anchor in query:
                before, after = query.split(second_anchor, 1)
                left_nums = cls._extract_numbers(before)
                right_nums = cls._extract_numbers(after)
                if left_nums and right_nums:
                    return left_nums, right_nums

        if len(numbers) % 2 == 0 and len(numbers) >= 2:
            mid = len(numbers) // 2
            return numbers[:mid], numbers[mid:]

        raise ValueError("Could not extract two vectors.")

    @staticmethod
    def _same_length(a: list[float], b: list[float]) -> None:
        if len(a) != len(b):
            raise ValueError("Vectors must have the same length.")
        if not a:
            raise ValueError("Vectors cannot be empty.")

    @staticmethod
    def _probability(value: float, name: str) -> float:
        if value < 0 or value > 1:
            raise ValueError(f"{name} must be between 0 and 1.")
        return value

    @classmethod
    def _clip_probability(cls, value: float) -> float:
        return min(max(value, cls.EPSILON), 1 - cls.EPSILON)

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-9) -> bool:
        return math.isclose(actual, expected, rel_tol=tol, abs_tol=tol)

    @classmethod
    def _vector_close(cls, actual: list[float], expected: list[float]) -> bool:
        return len(actual) == len(expected) and all(cls._close(a, b) for a, b in zip(actual, expected))
