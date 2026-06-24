"""Backpropagation Mathematics Expert Agent.

Complete backpropagation mathematics reasoning subsystem.

Handles:
- chain rule
- computational graph reasoning
- scalar derivative propagation
- sigmoid derivative
- tanh derivative
- ReLU derivative
- linear neuron forward pass
- linear neuron gradient
- MSE gradient
- binary cross entropy gradient
- softmax cross entropy gradient
- one-layer neural update
- gradient descent update
- vanishing/exploding gradient explanation
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class BackpropagationProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class BackpropagationAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class BackpropagationMathematicsExpert(ExpertModule):
    name = "backpropagation_mathematics"
    description = (
        "Backpropagation mathematics expert for chain rule, neural gradients, "
        "activation derivatives, loss gradients, softmax-cross-entropy, and "
        "gradient descent updates."
    )

    EPSILON = 1e-12

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "chain rule outer 3 inner 4",
            "sigmoid derivative x 2",
            "tanh derivative x 1",
            "relu derivative x -3",
            "linear neuron weights 2 3 inputs 4 5 bias 1",
            "linear neuron gradients weights 2 3 inputs 4 5 bias 1 upstream 0.5",
            "mse gradient prediction 4 target 3",
            "binary cross entropy gradient y 1 p 0.9",
            "softmax cross entropy logits 1 2 3 true 0 0 1",
            "gradient descent weight 10 gradient 0.5 learning rate 0.1",
            "one neuron update weights 2 3 inputs 4 5 bias 1 target 20 learning rate 0.01",
            "define vanishing gradient",
            "define exploding gradient",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)

        terms = (
            "backpropagation",
            "backprop",
            "chain rule",
            "gradient",
            "derivative",
            "activation derivative",
            "sigmoid derivative",
            "tanh derivative",
            "relu derivative",
            "mse gradient",
            "cross entropy gradient",
            "softmax cross entropy",
            "linear neuron",
            "neural gradient",
            "gradient descent",
            "vanishing gradient",
            "exploding gradient",
            "upstream gradient",
        )

        if any(term in q for term in terms):
            return 0.95

        return 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return BackpropagationProblem(
                kind="definition",
                raw_query=raw,
                data={"topic": self._detect_topic(q)},
            ).__dict__

        if self._mentions(q, "chain rule"):
            return BackpropagationProblem(
                kind="chain_rule_scalar",
                raw_query=raw,
                data={
                    "outer_derivative": self._extract_number_after(q, ("outer", "df_du")),
                    "inner_derivative": self._extract_number_after(q, ("inner", "du_dx")),
                },
            ).__dict__

        if self._mentions(q, "sigmoid derivative"):
            return BackpropagationProblem(
                kind="sigmoid_derivative",
                raw_query=raw,
                data={"x": self._extract_number_after(q, ("x",), default=self._last_number(q))},
            ).__dict__

        if self._mentions(q, "tanh derivative"):
            return BackpropagationProblem(
                kind="tanh_derivative",
                raw_query=raw,
                data={"x": self._extract_number_after(q, ("x",), default=self._last_number(q))},
            ).__dict__

        if self._mentions(q, "relu derivative"):
            return BackpropagationProblem(
                kind="relu_derivative",
                raw_query=raw,
                data={"x": self._extract_number_after(q, ("x",), default=self._last_number(q))},
            ).__dict__

        if self._mentions(q, "linear neuron gradients"):
            return BackpropagationProblem(
                kind="linear_neuron_gradients",
                raw_query=raw,
                data={
                    "weights": self._extract_vector_after(q, ("weights", "weight")),
                    "inputs": self._extract_vector_after(q, ("inputs", "input", "features")),
                    "bias": self._extract_number_after(q, ("bias", "b"), default=0.0),
                    "upstream": self._extract_number_after(
                        q, ("upstream", "upstream gradient", "dout"), default=1.0
                    ),
                },
            ).__dict__

        if self._mentions(q, "linear neuron"):
            return BackpropagationProblem(
                kind="linear_neuron_forward",
                raw_query=raw,
                data={
                    "weights": self._extract_vector_after(q, ("weights", "weight")),
                    "inputs": self._extract_vector_after(q, ("inputs", "input", "features")),
                    "bias": self._extract_number_after(q, ("bias", "b"), default=0.0),
                },
            ).__dict__

        if self._mentions(q, "mse gradient"):
            return BackpropagationProblem(
                kind="mse_gradient",
                raw_query=raw,
                data={
                    "prediction": self._extract_number_after(q, ("prediction", "pred", "yhat")),
                    "target": self._extract_number_after(q, ("target", "y")),
                },
            ).__dict__

        if self._mentions(q, "binary cross entropy gradient", "bce gradient"):
            return BackpropagationProblem(
                kind="binary_cross_entropy_gradient",
                raw_query=raw,
                data={
                    "y": self._extract_number_after(q, ("y", "target", "label")),
                    "p": self._extract_number_after(q, ("p", "prediction", "probability")),
                },
            ).__dict__

        if self._mentions(q, "softmax cross entropy"):
            return BackpropagationProblem(
                kind="softmax_cross_entropy_gradient",
                raw_query=raw,
                data={
                    "logits": self._extract_vector_after(q, ("logits", "logit")),
                    "true": self._extract_vector_after(q, ("true", "target", "label", "y")),
                },
            ).__dict__

        if self._mentions(q, "gradient descent"):
            return BackpropagationProblem(
                kind="gradient_descent_update",
                raw_query=raw,
                data={
                    "weight": self._extract_number_after(q, ("weight", "w")),
                    "gradient": self._extract_number_after(q, ("gradient", "grad")),
                    "learning_rate": self._extract_number_after(q, ("learning rate", "lr", "alpha")),
                },
            ).__dict__

        if self._mentions(q, "one neuron update"):
            return BackpropagationProblem(
                kind="one_neuron_mse_update",
                raw_query=raw,
                data={
                    "weights": self._extract_vector_after(q, ("weights", "weight")),
                    "inputs": self._extract_vector_after(q, ("inputs", "input")),
                    "bias": self._extract_number_after(q, ("bias", "b"), default=0.0),
                    "target": self._extract_number_after(q, ("target", "y")),
                    "learning_rate": self._extract_number_after(q, ("learning rate", "lr", "alpha")),
                },
            ).__dict__

        raise ValueError("Could not parse backpropagation mathematics query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)

        handlers = {
            "definition": self._solve_definition,
            "chain_rule_scalar": self._solve_chain_rule,
            "sigmoid_derivative": self._solve_sigmoid_derivative,
            "tanh_derivative": self._solve_tanh_derivative,
            "relu_derivative": self._solve_relu_derivative,
            "linear_neuron_forward": self._solve_linear_forward,
            "linear_neuron_gradients": self._solve_linear_gradients,
            "mse_gradient": self._solve_mse_gradient,
            "binary_cross_entropy_gradient": self._solve_bce_gradient,
            "softmax_cross_entropy_gradient": self._solve_softmax_ce_gradient,
            "gradient_descent_update": self._solve_gradient_descent,
            "one_neuron_mse_update": self._solve_one_neuron_update,
        }

        if p.kind not in handlers:
            raise ValueError(f"Unknown backpropagation kind: {p.kind}")

        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)

        if not isinstance(answer, BackpropagationAnswer):
            return False, 0.0

        try:
            expected = self._expected_value(p)
            key = expected["key"]
            value = expected["value"]
            actual = answer.result[key]

            if isinstance(value, list):
                ok = self._vector_close(actual, value)
            else:
                ok = self._close(actual, value)

            return ok, answer.confidence if ok else 0.0
        except Exception:
            return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, BackpropagationAnswer):
            return f"Backpropagation mathematics result: {answer}"

        lines = [
            "Backpropagation Mathematics Expert Decision",
            "------------------------------------------",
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

    def _solve_definition(self, p: BackpropagationProblem) -> tuple[BackpropagationAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("backpropagation_mathematics"))

        answer = BackpropagationAnswer(
            topic=topic,
            conclusion=f"Defined {topic.replace('_', ' ')}.",
            result={"definition": definition},
            assumptions=["Conceptual backpropagation query."],
            checks=["Definition retrieved from local knowledge base."],
            confidence=0.96,
            next_steps=["Ask for chain rule, activation derivative, or full neuron update."],
        )
        return answer, [Step("Retrieve definition", topic)]

    def _solve_chain_rule(self, p: BackpropagationProblem) -> tuple[BackpropagationAnswer, list[Step]]:
        outer = p.data["outer_derivative"]
        inner = p.data["inner_derivative"]
        gradient = outer * inner

        answer = self._answer(
            "chain_rule",
            "Computed scalar chain-rule gradient.",
            {"gradient": gradient, "outer_derivative": outer, "inner_derivative": inner},
            0.99,
        )
        return answer, [Step("Apply chain rule", f"df/dx = df/du * du/dx = {outer} * {inner} = {gradient}")]

    def _solve_sigmoid_derivative(self, p: BackpropagationProblem) -> tuple[BackpropagationAnswer, list[Step]]:
        x = p.data["x"]
        sigmoid = self._sigmoid(x)
        derivative = sigmoid * (1 - sigmoid)

        answer = self._answer(
            "sigmoid_derivative",
            "Computed sigmoid derivative.",
            {"x": x, "sigmoid": sigmoid, "derivative": derivative},
            0.99,
        )
        return answer, [Step("Use sigma'(x)=sigma(x)(1-sigma(x))", str(derivative))]

    def _solve_tanh_derivative(self, p: BackpropagationProblem) -> tuple[BackpropagationAnswer, list[Step]]:
        x = p.data["x"]
        tanh_value = math.tanh(x)
        derivative = 1 - tanh_value**2

        answer = self._answer(
            "tanh_derivative",
            "Computed tanh derivative.",
            {"x": x, "tanh": tanh_value, "derivative": derivative},
            0.99,
        )
        return answer, [Step("Use tanh'(x)=1-tanh^2(x)", str(derivative))]

    def _solve_relu_derivative(self, p: BackpropagationProblem) -> tuple[BackpropagationAnswer, list[Step]]:
        x = p.data["x"]
        derivative = 1.0 if x > 0 else 0.0

        answer = self._answer(
            "relu_derivative",
            "Computed ReLU derivative.",
            {"x": x, "derivative": derivative},
            0.98,
        )
        return answer, [Step("Use ReLU derivative", f"x={x}, derivative={derivative}")]

    def _solve_linear_forward(self, p: BackpropagationProblem) -> tuple[BackpropagationAnswer, list[Step]]:
        weights = p.data["weights"]
        inputs = p.data["inputs"]
        bias = p.data["bias"]
        self._same_length(weights, inputs)

        output = sum(w * x for w, x in zip(weights, inputs)) + bias

        answer = self._answer(
            "linear_neuron_forward",
            "Computed linear neuron forward pass z = w·x + b.",
            {"output": output, "weights": weights, "inputs": inputs, "bias": bias},
            0.99,
        )
        return answer, [Step("Compute z=w·x+b", str(output))]

    def _solve_linear_gradients(self, p: BackpropagationProblem) -> tuple[BackpropagationAnswer, list[Step]]:
        weights = p.data["weights"]
        inputs = p.data["inputs"]
        upstream = p.data["upstream"]
        self._same_length(weights, inputs)

        dw = [upstream * x for x in inputs]
        dx = [upstream * w for w in weights]
        db = upstream

        answer = self._answer(
            "linear_neuron_gradients",
            "Computed local gradients for z=w·x+b.",
            {"dw": dw, "dx": dx, "db": db},
            0.99,
        )
        return answer, [Step("Backprop through linear neuron", f"dw={dw}, dx={dx}, db={db}")]

    def _solve_mse_gradient(self, p: BackpropagationProblem) -> tuple[BackpropagationAnswer, list[Step]]:
        prediction = p.data["prediction"]
        target = p.data["target"]
        gradient = 2 * (prediction - target)

        answer = self._answer(
            "mse_gradient",
            "Computed derivative of squared error loss L=(yhat-y)^2.",
            {"gradient": gradient, "prediction": prediction, "target": target},
            0.99,
        )
        return answer, [Step("Differentiate squared error", f"dL/dyhat = 2({prediction}-{target}) = {gradient}")]

    def _solve_bce_gradient(self, p: BackpropagationProblem) -> tuple[BackpropagationAnswer, list[Step]]:
        y = self._probability(p.data["y"], "target")
        prob = self._clip_probability(p.data["p"])
        gradient = (prob - y) / (prob * (1 - prob))

        answer = self._answer(
            "binary_cross_entropy_gradient",
            "Computed BCE gradient with respect to predicted probability.",
            {"gradient": gradient, "y": y, "p": prob},
            0.98,
        )
        return answer, [Step("Differentiate BCE wrt p", f"dL/dp = (p-y)/(p(1-p)) = {gradient}")]

    def _solve_softmax_ce_gradient(self, p: BackpropagationProblem) -> tuple[BackpropagationAnswer, list[Step]]:
        logits = p.data["logits"]
        true = p.data["true"]
        self._same_length(logits, true)

        probs = self._softmax(logits)
        gradient = [prob - target for prob, target in zip(probs, true)]

        answer = self._answer(
            "softmax_cross_entropy_gradient",
            "Computed softmax-cross-entropy gradient wrt logits.",
            {"softmax": probs, "gradient": gradient},
            0.99,
        )
        return answer, [Step("Use softmax CE simplification", f"gradient = softmax(logits)-y = {gradient}")]

    def _solve_gradient_descent(self, p: BackpropagationProblem) -> tuple[BackpropagationAnswer, list[Step]]:
        weight = p.data["weight"]
        gradient = p.data["gradient"]
        learning_rate = p.data["learning_rate"]
        new_weight = weight - learning_rate * gradient

        answer = self._answer(
            "gradient_descent_update",
            "Updated parameter using gradient descent.",
            {
                "new_weight": new_weight,
                "weight": weight,
                "gradient": gradient,
                "learning_rate": learning_rate,
            },
            0.99,
        )
        return answer, [Step("Apply w_new=w-lr*grad", str(new_weight))]

    def _solve_one_neuron_update(self, p: BackpropagationProblem) -> tuple[BackpropagationAnswer, list[Step]]:
        weights = p.data["weights"]
        inputs = p.data["inputs"]
        bias = p.data["bias"]
        target = p.data["target"]
        lr = p.data["learning_rate"]
        self._same_length(weights, inputs)

        prediction = sum(w * x for w, x in zip(weights, inputs)) + bias
        loss = (prediction - target) ** 2
        dloss_dpred = 2 * (prediction - target)

        weight_gradients = [dloss_dpred * x for x in inputs]
        bias_gradient = dloss_dpred

        updated_weights = [w - lr * grad for w, grad in zip(weights, weight_gradients)]
        updated_bias = bias - lr * bias_gradient

        answer = self._answer(
            "one_neuron_mse_update",
            "Performed one backpropagation update for a linear neuron with MSE loss.",
            {
                "prediction": prediction,
                "loss": loss,
                "weight_gradients": weight_gradients,
                "bias_gradient": bias_gradient,
                "updated_weights": updated_weights,
                "updated_bias": updated_bias,
            },
            0.98,
        )
        return answer, [
            Step("Forward pass", f"prediction={prediction}"),
            Step("Compute loss", f"loss={loss}"),
            Step("Backpropagate MSE gradient", f"dL/dpred={dloss_dpred}"),
            Step("Update weights and bias", f"weights={updated_weights}, bias={updated_bias}"),
        ]

    def _expected_value(self, p: BackpropagationProblem) -> dict[str, Any]:
        d = p.data

        if p.kind == "chain_rule_scalar":
            return {"key": "gradient", "value": d["outer_derivative"] * d["inner_derivative"]}

        if p.kind == "sigmoid_derivative":
            s = self._sigmoid(d["x"])
            return {"key": "derivative", "value": s * (1 - s)}

        if p.kind == "tanh_derivative":
            t = math.tanh(d["x"])
            return {"key": "derivative", "value": 1 - t * t}

        if p.kind == "relu_derivative":
            return {"key": "derivative", "value": 1.0 if d["x"] > 0 else 0.0}

        if p.kind == "linear_neuron_forward":
            self._same_length(d["weights"], d["inputs"])
            return {
                "key": "output",
                "value": sum(w * x for w, x in zip(d["weights"], d["inputs"])) + d["bias"],
            }

        if p.kind == "linear_neuron_gradients":
            self._same_length(d["weights"], d["inputs"])
            return {"key": "dw", "value": [d["upstream"] * x for x in d["inputs"]]}

        if p.kind == "mse_gradient":
            return {"key": "gradient", "value": 2 * (d["prediction"] - d["target"])}

        if p.kind == "binary_cross_entropy_gradient":
            prob = self._clip_probability(d["p"])
            return {"key": "gradient", "value": (prob - d["y"]) / (prob * (1 - prob))}

        if p.kind == "softmax_cross_entropy_gradient":
            probs = self._softmax(d["logits"])
            return {"key": "gradient", "value": [prob - y for prob, y in zip(probs, d["true"])]}

        if p.kind == "gradient_descent_update":
            return {"key": "new_weight", "value": d["weight"] - d["learning_rate"] * d["gradient"]}

        if p.kind == "one_neuron_mse_update":
            prediction = sum(w * x for w, x in zip(d["weights"], d["inputs"])) + d["bias"]
            return {"key": "prediction", "value": prediction}

        raise ValueError(f"No verification expected value for kind: {p.kind}")

    def _answer(
        self, topic: str, conclusion: str, result: dict[str, Any], confidence: float
    ) -> BackpropagationAnswer:
        return BackpropagationAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Scalar/vector gradients are interpreted in standard neural-network convention.",
                "Inputs are numeric and already normalized if needed.",
                "Gradient descent minimizes the loss by stepping opposite the gradient.",
            ],
            checks=["Result is recomputed independently during verification."],
            confidence=confidence,
            next_steps=["Ask for multi-layer backpropagation, Jacobian, or optimizer update."],
        )

    def _coerce(self, problem: dict[str, Any]) -> BackpropagationProblem:
        if isinstance(problem, BackpropagationProblem):
            return problem
        return BackpropagationProblem(
            kind=problem["kind"],
            raw_query=problem["raw_query"],
            data=problem.get("data", {}),
        )

    @staticmethod
    def _sigmoid(x: float) -> float:
        return 1 / (1 + math.exp(-x))

    @classmethod
    def _softmax(cls, values: list[float]) -> list[float]:
        if not values:
            raise ValueError("Softmax requires at least one value.")
        max_value = max(values)
        exps = [math.exp(v - max_value) for v in values]
        total = sum(exps)
        return [v / total for v in exps]

    @classmethod
    def _clip_probability(cls, value: float) -> float:
        return min(max(value, cls.EPSILON), 1 - cls.EPSILON)

    @staticmethod
    def _probability(value: float, name: str) -> float:
        if value < 0 or value > 1:
            raise ValueError(f"{name} must be between 0 and 1.")
        return value

    @staticmethod
    def _same_length(a: list[float], b: list[float]) -> None:
        if len(a) != len(b):
            raise ValueError("Vectors must have the same length.")
        if not a:
            raise ValueError("Vectors cannot be empty.")

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(query.lower().strip().replace("backprop", "backpropagation").split())

    @staticmethod
    def _mentions(query: str, *phrases: str) -> bool:
        return any(phrase in query for phrase in phrases)

    @staticmethod
    def _extract_numbers(query: str) -> list[float]:
        return [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e-?\d+)?", query)]

    @classmethod
    def _last_number(cls, query: str) -> float:
        values = cls._extract_numbers(query)
        if not values:
            raise ValueError("Expected at least one number.")
        return values[-1]

    @staticmethod
    def _extract_number_after(
        query: str, anchors: tuple[str, ...], default: float | None = None
    ) -> float:
        for anchor in sorted(anchors, key=len, reverse=True):
            pattern = rf"\b{re.escape(anchor)}\b\s*(?:=|is|:)?\s*(-?\d+(?:\.\d+)?(?:e-?\d+)?)"
            match = re.search(pattern, query)
            if match:
                return float(match.group(1))

        if default is not None:
            return default

        raise ValueError(f"Could not extract number after anchors {anchors}.")

    @classmethod
    def _extract_vector_after(cls, query: str, anchors: tuple[str, ...]) -> list[float]:
        for anchor in sorted(anchors, key=len, reverse=True):
            pattern = rf"\b{re.escape(anchor)}\b\s*((?:-?\d+(?:\.\d+)?(?:e-?\d+)?\s*)+)"
            match = re.search(pattern, query)
            if match:
                return cls._extract_numbers(match.group(1))

        raise ValueError(f"Could not extract vector after anchors {anchors}.")

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "backpropagation": "backpropagation_mathematics",
            "chain rule": "chain_rule",
            "gradient descent": "gradient_descent",
            "sigmoid derivative": "sigmoid_derivative",
            "tanh derivative": "tanh_derivative",
            "relu derivative": "relu_derivative",
            "mse gradient": "mse_gradient",
            "cross entropy": "cross_entropy_gradient",
            "softmax": "softmax_cross_entropy",
            "vanishing gradient": "vanishing_gradient",
            "exploding gradient": "exploding_gradient",
            "computational graph": "computational_graph",
        }

        for key, value in mapping.items():
            if key in query:
                return value

        return "backpropagation_mathematics"

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-9) -> bool:
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)

    @classmethod
    def _vector_close(cls, actual: list[float], expected: list[float]) -> bool:
        return len(actual) == len(expected) and all(cls._close(a, b) for a, b in zip(actual, expected))
