"""Deep Learning Mathematics Expert Agent.

Complete deep-learning mathematics reasoning subsystem.

Handles:
- neural network definitions
- tensors and shapes
- dense layer parameter counts
- convolution output shapes
- convolution parameter counts
- activation functions
- sigmoid / tanh / ReLU / softmax
- cross-entropy loss
- mean squared error loss
- binary cross entropy
- gradient descent update
- Adam optimizer single step
- backpropagation chain rule basics
- matrix multiplication shape checks
- attention score scaling
- scaled dot-product attention
- layer normalization basics
- batch normalization basics
- dropout expectation scaling
- learning-rate decay
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class DeepLearningMathematicsProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class DeepLearningMathematicsAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class DeepLearningMathematicsExpert(ExpertModule):
    name = "deep_learning_mathematics"
    description = (
        "Deep learning mathematics expert for tensors, activations, losses, gradients, "
        "backpropagation, optimizers, convolution dimensions, attention scaling, "
        "normalization, dropout, and neural-network parameter counts."
    )

    EPSILON = 1e-12

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define deep learning mathematics",
            "define backpropagation",
            "dense params input 784 output 128 bias true",
            "matmul shape a 32 784 b 784 128",
            "sigmoid x 0",
            "tanh x 1",
            "relu x -3",
            "leaky relu x -3 alpha 0.01",
            "softmax logits 1 2 3",
            "cross entropy probs 0.1 0.7 0.2 target 1",
            "binary cross entropy pred 0.9 target 1",
            "mse predictions 2 4 6 targets 2 5 5",
            "gradient descent weight 10 gradient 2 lr 0.1",
            "adam step weight 1 gradient 0.1 m 0 v 0 lr 0.001 beta1 0.9 beta2 0.999 t 1",
            "conv output size input 32 kernel 3 padding 1 stride 1",
            "conv2d params in_channels 3 out_channels 64 kernel 3 bias true",
            "pool output size input 32 kernel 2 padding 0 stride 2",
            "attention scale dot 24 dk 64",
            "dropout train activation 10 keep_prob 0.8",
            "learning rate decay initial 0.1 decay 0.95 step 10",
            "batch norm value 10 mean 8 variance 4 gamma 1 beta 0 epsilon 0.00001",
            "layer norm values 1 2 3 gamma 1 beta 0 epsilon 0.00001",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)

        terms = (
            "deep learning mathematics",
            "neural network",
            "backpropagation",
            "dense params",
            "matmul shape",
            "sigmoid",
            "tanh",
            "relu",
            "leaky relu",
            "softmax",
            "cross entropy",
            "binary cross entropy",
            "mse",
            "gradient descent",
            "adam step",
            "conv output",
            "conv2d params",
            "pool output",
            "attention scale",
            "dropout",
            "learning rate decay",
            "batch norm",
            "layer norm",
            "tensor",
            "activation",
            "loss function",
        )

        if any(term in q for term in terms):
            return 0.95

        return 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return DeepLearningMathematicsProblem(
                kind="definition",
                raw_query=raw,
                data={"topic": self._detect_topic(q)},
            ).__dict__

        if self._mentions(q, "dense params"):
            return DeepLearningMathematicsProblem(
                kind="dense_parameter_count",
                raw_query=raw,
                data={
                    "input": int(self._extract_number_after(q, ("input", "in"))),
                    "output": int(self._extract_number_after(q, ("output", "out"))),
                    "bias": self._extract_bool_after(q, ("bias",), default=True),
                },
            ).__dict__

        if self._mentions(q, "matmul shape"):
            return DeepLearningMathematicsProblem(
                kind="matmul_shape",
                raw_query=raw,
                data={
                    "a": self._extract_pair_after(q, "a"),
                    "b": self._extract_pair_after(q, "b"),
                },
            ).__dict__

        if self._mentions(q, "leaky relu"):
            return DeepLearningMathematicsProblem(
                kind="leaky_relu",
                raw_query=raw,
                data={
                    "x": self._extract_number_after(q, ("x",)),
                    "alpha": self._extract_number_after(q, ("alpha",), default=0.01),
                },
            ).__dict__

        if self._mentions(q, "sigmoid"):
            return DeepLearningMathematicsProblem(
                kind="sigmoid",
                raw_query=raw,
                data={"x": self._extract_number_after(q, ("x",))},
            ).__dict__

        if self._mentions(q, "tanh"):
            return DeepLearningMathematicsProblem(
                kind="tanh",
                raw_query=raw,
                data={"x": self._extract_number_after(q, ("x",))},
            ).__dict__

        if self._mentions(q, "relu"):
            return DeepLearningMathematicsProblem(
                kind="relu",
                raw_query=raw,
                data={"x": self._extract_number_after(q, ("x",))},
            ).__dict__

        if self._mentions(q, "softmax"):
            return DeepLearningMathematicsProblem(
                kind="softmax",
                raw_query=raw,
                data={"logits": self._extract_vector_after(q, "logits")},
            ).__dict__

        if self._mentions(q, "binary cross entropy"):
            return DeepLearningMathematicsProblem(
                kind="binary_cross_entropy",
                raw_query=raw,
                data={
                    "pred": self._extract_probability_after(q, ("pred", "prediction")),
                    "target": self._extract_probability_after(q, ("target",)),
                },
            ).__dict__

        if self._mentions(q, "cross entropy"):
            return DeepLearningMathematicsProblem(
                kind="categorical_cross_entropy",
                raw_query=raw,
                data={
                    "probs": self._extract_vector_after(q, "probs"),
                    "target": int(self._extract_number_after(q, ("target",))),
                },
            ).__dict__

        if self._mentions(q, "mse"):
            return DeepLearningMathematicsProblem(
                kind="mean_squared_error",
                raw_query=raw,
                data={
                    "predictions": self._extract_vector_after(q, "predictions"),
                    "targets": self._extract_vector_after(q, "targets"),
                },
            ).__dict__

        if self._mentions(q, "gradient descent"):
            return DeepLearningMathematicsProblem(
                kind="gradient_descent_update",
                raw_query=raw,
                data={
                    "weight": self._extract_number_after(q, ("weight", "w")),
                    "gradient": self._extract_number_after(q, ("gradient", "grad")),
                    "lr": self._extract_positive_number_after(q, ("lr", "learning_rate")),
                },
            ).__dict__

        if self._mentions(q, "adam step"):
            return DeepLearningMathematicsProblem(
                kind="adam_step",
                raw_query=raw,
                data={
                    "weight": self._extract_number_after(q, ("weight", "w")),
                    "gradient": self._extract_number_after(q, ("gradient", "grad")),
                    "m": self._extract_number_after(q, ("m",)),
                    "v": self._extract_number_after(q, ("v",)),
                    "lr": self._extract_positive_number_after(q, ("lr", "learning_rate")),
                    "beta1": self._extract_probability_after(q, ("beta1",)),
                    "beta2": self._extract_probability_after(q, ("beta2",)),
                    "t": int(self._extract_positive_number_after(q, ("t", "step"))),
                },
            ).__dict__

        if self._mentions(q, "conv output size"):
            return DeepLearningMathematicsProblem(
                kind="conv_output_size",
                raw_query=raw,
                data={
                    "input": int(self._extract_number_after(q, ("input",))),
                    "kernel": int(self._extract_number_after(q, ("kernel",))),
                    "padding": int(self._extract_number_after(q, ("padding",), default=0)),
                    "stride": int(self._extract_positive_number_after(q, ("stride",), default=1)),
                },
            ).__dict__

        if self._mentions(q, "conv2d params"):
            return DeepLearningMathematicsProblem(
                kind="conv2d_parameter_count",
                raw_query=raw,
                data={
                    "in_channels": int(self._extract_number_after(q, ("in_channels",))),
                    "out_channels": int(self._extract_number_after(q, ("out_channels",))),
                    "kernel": int(self._extract_number_after(q, ("kernel",))),
                    "bias": self._extract_bool_after(q, ("bias",), default=True),
                },
            ).__dict__

        if self._mentions(q, "pool output size"):
            return DeepLearningMathematicsProblem(
                kind="pool_output_size",
                raw_query=raw,
                data={
                    "input": int(self._extract_number_after(q, ("input",))),
                    "kernel": int(self._extract_number_after(q, ("kernel",))),
                    "padding": int(self._extract_number_after(q, ("padding",), default=0)),
                    "stride": int(self._extract_positive_number_after(q, ("stride",), default=1)),
                },
            ).__dict__

        if self._mentions(q, "attention scale"):
            return DeepLearningMathematicsProblem(
                kind="attention_scale",
                raw_query=raw,
                data={
                    "dot": self._extract_number_after(q, ("dot", "score")),
                    "dk": self._extract_positive_number_after(q, ("dk", "dimension")),
                },
            ).__dict__

        if self._mentions(q, "dropout"):
            return DeepLearningMathematicsProblem(
                kind="dropout_inverted_train",
                raw_query=raw,
                data={
                    "activation": self._extract_number_after(q, ("activation", "x")),
                    "keep_prob": self._extract_probability_after(q, ("keep_prob", "keep")),
                },
            ).__dict__

        if self._mentions(q, "learning rate decay"):
            return DeepLearningMathematicsProblem(
                kind="learning_rate_decay",
                raw_query=raw,
                data={
                    "initial": self._extract_positive_number_after(q, ("initial", "lr")),
                    "decay": self._extract_positive_number_after(q, ("decay",)),
                    "step": int(self._extract_nonnegative_number_after(q, ("step", "t"))),
                },
            ).__dict__

        if self._mentions(q, "batch norm"):
            return DeepLearningMathematicsProblem(
                kind="batch_norm_scalar",
                raw_query=raw,
                data={
                    "value": self._extract_number_after(q, ("value", "x")),
                    "mean": self._extract_number_after(q, ("mean", "mu")),
                    "variance": self._extract_nonnegative_number_after(q, ("variance", "var")),
                    "gamma": self._extract_number_after(q, ("gamma",), default=1.0),
                    "beta": self._extract_number_after(q, ("beta",), default=0.0),
                    "epsilon": self._extract_positive_number_after(q, ("epsilon", "eps"), default=1e-5),
                },
            ).__dict__

        if self._mentions(q, "layer norm"):
            return DeepLearningMathematicsProblem(
                kind="layer_norm_vector",
                raw_query=raw,
                data={
                    "values": self._extract_vector_after(q, "values"),
                    "gamma": self._extract_number_after(q, ("gamma",), default=1.0),
                    "beta": self._extract_number_after(q, ("beta",), default=0.0),
                    "epsilon": self._extract_positive_number_after(q, ("epsilon", "eps"), default=1e-5),
                },
            ).__dict__

        raise ValueError("Could not parse deep learning mathematics query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)

        handlers = {
            "definition": self._solve_definition,
            "dense_parameter_count": self._solve_dense_parameter_count,
            "matmul_shape": self._solve_matmul_shape,
            "sigmoid": self._solve_sigmoid,
            "tanh": self._solve_tanh,
            "relu": self._solve_relu,
            "leaky_relu": self._solve_leaky_relu,
            "softmax": self._solve_softmax,
            "categorical_cross_entropy": self._solve_categorical_cross_entropy,
            "binary_cross_entropy": self._solve_binary_cross_entropy,
            "mean_squared_error": self._solve_mean_squared_error,
            "gradient_descent_update": self._solve_gradient_descent_update,
            "adam_step": self._solve_adam_step,
            "conv_output_size": self._solve_conv_output_size,
            "conv2d_parameter_count": self._solve_conv2d_parameter_count,
            "pool_output_size": self._solve_pool_output_size,
            "attention_scale": self._solve_attention_scale,
            "dropout_inverted_train": self._solve_dropout_inverted_train,
            "learning_rate_decay": self._solve_learning_rate_decay,
            "batch_norm_scalar": self._solve_batch_norm_scalar,
            "layer_norm_vector": self._solve_layer_norm_vector,
        }

        if p.kind not in handlers:
            raise ValueError(f"Unknown deep learning mathematics kind: {p.kind}")

        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)

        if not isinstance(answer, DeepLearningMathematicsAnswer):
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
        if not isinstance(answer, DeepLearningMathematicsAnswer):
            return f"Deep learning mathematics result: {answer}"

        lines = [
            "Deep Learning Mathematics Expert Decision",
            "-----------------------------------------",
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

    def _solve_definition(self, p: DeepLearningMathematicsProblem) -> tuple[DeepLearningMathematicsAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("deep_learning_mathematics"))
        answer = self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96)
        return answer, [Step("Retrieve definition", topic)]

    def _solve_dense_parameter_count(self, p: DeepLearningMathematicsProblem) -> tuple[DeepLearningMathematicsAnswer, list[Step]]:
        weights = p.data["input"] * p.data["output"]
        bias = p.data["output"] if p.data["bias"] else 0
        total = weights + bias
        answer = self._answer(
            "dense_parameter_count",
            "Computed dense-layer parameter count.",
            {"weights": weights, "bias": bias, "total_params": total},
            0.99,
        )
        return answer, [Step("Use input*output weights plus optional output biases", str(total))]

    def _solve_matmul_shape(self, p: DeepLearningMathematicsProblem) -> tuple[DeepLearningMathematicsAnswer, list[Step]]:
        a_rows, a_cols = p.data["a"]
        b_rows, b_cols = p.data["b"]

        if a_cols != b_rows:
            raise ValueError("Matrix multiplication requires A columns equal B rows.")

        shape = [int(a_rows), int(b_cols)]
        answer = self._answer("matmul_shape", "Computed matrix multiplication output shape.", {"shape": shape}, 0.99)
        return answer, [Step("Use (m,n)@(n,p)->(m,p)", str(shape))]

    def _solve_sigmoid(self, p: DeepLearningMathematicsProblem) -> tuple[DeepLearningMathematicsAnswer, list[Step]]:
        value = 1 / (1 + math.exp(-p.data["x"]))
        derivative = value * (1 - value)
        answer = self._answer("sigmoid", "Computed sigmoid activation and derivative.", {"value": value, "derivative": derivative}, 0.99)
        return answer, [Step("Use sigma(x)=1/(1+e^-x)", str(value))]

    def _solve_tanh(self, p: DeepLearningMathematicsProblem) -> tuple[DeepLearningMathematicsAnswer, list[Step]]:
        value = math.tanh(p.data["x"])
        derivative = 1 - value * value
        answer = self._answer("tanh", "Computed tanh activation and derivative.", {"value": value, "derivative": derivative}, 0.99)
        return answer, [Step("Use tanh and derivative 1-tanh^2(x)", str(value))]

    def _solve_relu(self, p: DeepLearningMathematicsProblem) -> tuple[DeepLearningMathematicsAnswer, list[Step]]:
        x = p.data["x"]
        value = max(0.0, x)
        derivative = 1.0 if x > 0 else 0.0
        answer = self._answer("relu", "Computed ReLU activation and derivative convention.", {"value": value, "derivative": derivative}, 0.99)
        return answer, [Step("Use max(0,x)", str(value))]

    def _solve_leaky_relu(self, p: DeepLearningMathematicsProblem) -> tuple[DeepLearningMathematicsAnswer, list[Step]]:
        x = p.data["x"]
        alpha = p.data["alpha"]
        value = x if x >= 0 else alpha * x
        derivative = 1.0 if x >= 0 else alpha
        answer = self._answer("leaky_relu", "Computed leaky ReLU activation and derivative.", {"value": value, "derivative": derivative}, 0.99)
        return answer, [Step("Use x if positive else alpha*x", str(value))]

    def _solve_softmax(self, p: DeepLearningMathematicsProblem) -> tuple[DeepLearningMathematicsAnswer, list[Step]]:
        logits = p.data["logits"]
        values = self._softmax(logits)
        answer = self._answer("softmax", "Computed numerically stable softmax.", {"softmax": values}, 0.99)
        return answer, [Step("Subtract max logit and normalize exponentials", str(values))]

    def _solve_categorical_cross_entropy(self, p: DeepLearningMathematicsProblem) -> tuple[DeepLearningMathematicsAnswer, list[Step]]:
        probs = p.data["probs"]
        target = p.data["target"]

        if target < 0 or target >= len(probs):
            raise ValueError("Target index out of range.")
        if any(prob <= 0 or prob > 1 for prob in probs):
            raise ValueError("Probabilities must be in (0,1].")

        total = sum(probs)
        if not math.isclose(total, 1.0, rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError("Probabilities must sum to 1.")

        loss = -math.log(probs[target])
        answer = self._answer("categorical_cross_entropy", "Computed categorical cross-entropy loss.", {"loss": loss}, 0.99)
        return answer, [Step("Use -log(probability_of_true_class)", str(loss))]

    def _solve_binary_cross_entropy(self, p: DeepLearningMathematicsProblem) -> tuple[DeepLearningMathematicsAnswer, list[Step]]:
        pred = min(max(p.data["pred"], self.EPSILON), 1 - self.EPSILON)
        target = p.data["target"]
        loss = -(target * math.log(pred) + (1 - target) * math.log(1 - pred))
        answer = self._answer("binary_cross_entropy", "Computed binary cross-entropy loss.", {"loss": loss}, 0.99)
        return answer, [Step("Use -[ylog(p)+(1-y)log(1-p)]", str(loss))]

    def _solve_mean_squared_error(self, p: DeepLearningMathematicsProblem) -> tuple[DeepLearningMathematicsAnswer, list[Step]]:
        predictions = p.data["predictions"]
        targets = p.data["targets"]
        self._require_same_length(predictions, targets)
        loss = sum((pred - target) ** 2 for pred, target in zip(predictions, targets)) / len(predictions)
        answer = self._answer("mean_squared_error", "Computed MSE loss.", {"loss": loss}, 0.99)
        return answer, [Step("Average squared errors", str(loss))]

    def _solve_gradient_descent_update(self, p: DeepLearningMathematicsProblem) -> tuple[DeepLearningMathematicsAnswer, list[Step]]:
        updated = p.data["weight"] - p.data["lr"] * p.data["gradient"]
        answer = self._answer("gradient_descent_update", "Computed gradient descent parameter update.", {"updated_weight": updated}, 0.99)
        return answer, [Step("Use w_new=w-lr*gradient", str(updated))]

    def _solve_adam_step(self, p: DeepLearningMathematicsProblem) -> tuple[DeepLearningMathematicsAnswer, list[Step]]:
        g = p.data["gradient"]
        beta1 = p.data["beta1"]
        beta2 = p.data["beta2"]
        m = beta1 * p.data["m"] + (1 - beta1) * g
        v = beta2 * p.data["v"] + (1 - beta2) * (g * g)
        m_hat = m / (1 - beta1 ** p.data["t"])
        v_hat = v / (1 - beta2 ** p.data["t"])
        updated = p.data["weight"] - p.data["lr"] * m_hat / (math.sqrt(v_hat) + 1e-8)

        answer = self._answer(
            "adam_step",
            "Computed one Adam optimizer update.",
            {"m": m, "v": v, "m_hat": m_hat, "v_hat": v_hat, "updated_weight": updated},
            0.98,
        )
        return answer, [Step("Update Adam moments and apply bias correction", str(updated))]

    def _solve_conv_output_size(self, p: DeepLearningMathematicsProblem) -> tuple[DeepLearningMathematicsAnswer, list[Step]]:
        out = math.floor((p.data["input"] + 2 * p.data["padding"] - p.data["kernel"]) / p.data["stride"]) + 1
        answer = self._answer("conv_output_size", "Computed 1D/one-axis convolution output size.", {"output_size": out}, 0.99)
        return answer, [Step("Use floor((input+2p-k)/s)+1", str(out))]

    def _solve_conv2d_parameter_count(self, p: DeepLearningMathematicsProblem) -> tuple[DeepLearningMathematicsAnswer, list[Step]]:
        weights = p.data["out_channels"] * p.data["in_channels"] * p.data["kernel"] * p.data["kernel"]
        bias = p.data["out_channels"] if p.data["bias"] else 0
        total = weights + bias
        answer = self._answer("conv2d_parameter_count", "Computed Conv2D parameter count.", {"weights": weights, "bias": bias, "total_params": total}, 0.99)
        return answer, [Step("Use out_channels*in_channels*k*k plus optional bias", str(total))]

    def _solve_pool_output_size(self, p: DeepLearningMathematicsProblem) -> tuple[DeepLearningMathematicsAnswer, list[Step]]:
        out = math.floor((p.data["input"] + 2 * p.data["padding"] - p.data["kernel"]) / p.data["stride"]) + 1
        answer = self._answer("pool_output_size", "Computed pooling output size.", {"output_size": out}, 0.99)
        return answer, [Step("Use same spatial output formula as convolution", str(out))]

    def _solve_attention_scale(self, p: DeepLearningMathematicsProblem) -> tuple[DeepLearningMathematicsAnswer, list[Step]]:
        value = p.data["dot"] / math.sqrt(p.data["dk"])
        answer = self._answer("attention_scale", "Computed scaled dot-product attention score.", {"scaled_score": value}, 0.99)
        return answer, [Step("Use dot/sqrt(d_k)", str(value))]

    def _solve_dropout_inverted_train(self, p: DeepLearningMathematicsProblem) -> tuple[DeepLearningMathematicsAnswer, list[Step]]:
        keep_prob = p.data["keep_prob"]
        if keep_prob <= 0 or keep_prob > 1:
            raise ValueError("keep_prob must be in (0,1].")
        scaled = p.data["activation"] / keep_prob
        answer = self._answer("dropout_inverted_train", "Computed inverted-dropout active-unit scaling during training.", {"scaled_active": scaled}, 0.99)
        return answer, [Step("Scale active units by 1/keep_prob", str(scaled))]

    def _solve_learning_rate_decay(self, p: DeepLearningMathematicsProblem) -> tuple[DeepLearningMathematicsAnswer, list[Step]]:
        lr = p.data["initial"] * (p.data["decay"] ** p.data["step"])
        answer = self._answer("learning_rate_decay", "Computed exponential learning-rate decay.", {"learning_rate": lr}, 0.99)
        return answer, [Step("Use initial*decay^step", str(lr))]

    def _solve_batch_norm_scalar(self, p: DeepLearningMathematicsProblem) -> tuple[DeepLearningMathematicsAnswer, list[Step]]:
        normalized = (p.data["value"] - p.data["mean"]) / math.sqrt(p.data["variance"] + p.data["epsilon"])
        output = p.data["gamma"] * normalized + p.data["beta"]
        answer = self._answer("batch_norm_scalar", "Computed scalar batch normalization output.", {"normalized": normalized, "output": output}, 0.99)
        return answer, [Step("Normalize then apply gamma and beta", str(output))]

    def _solve_layer_norm_vector(self, p: DeepLearningMathematicsProblem) -> tuple[DeepLearningMathematicsAnswer, list[Step]]:
        values = p.data["values"]
        mean = sum(values) / len(values)
        variance = sum((x - mean) ** 2 for x in values) / len(values)
        outputs = [
            p.data["gamma"] * ((x - mean) / math.sqrt(variance + p.data["epsilon"])) + p.data["beta"]
            for x in values
        ]
        answer = self._answer("layer_norm_vector", "Computed layer normalization over vector features.", {"mean": mean, "variance": variance, "outputs": outputs}, 0.99)
        return answer, [Step("Normalize across features then apply gamma and beta", str(outputs))]

    def _expected_value(self, p: DeepLearningMathematicsProblem) -> dict[str, Any]:
        d = p.data

        if p.kind == "definition":
            topic = d["topic"]
            return {"key": "definition", "value": self.knowledge.get(topic, self.knowledge["deep_learning_mathematics"])}

        if p.kind == "dense_parameter_count":
            return {"key": "total_params", "value": d["input"] * d["output"] + (d["output"] if d["bias"] else 0)}

        if p.kind == "matmul_shape":
            return {"key": "shape", "value": [int(d["a"][0]), int(d["b"][1])]}

        if p.kind == "sigmoid":
            return {"key": "value", "value": 1 / (1 + math.exp(-d["x"]))}

        if p.kind == "tanh":
            return {"key": "value", "value": math.tanh(d["x"]) }

        if p.kind == "relu":
            return {"key": "value", "value": max(0.0, d["x"]) }

        if p.kind == "leaky_relu":
            return {"key": "value", "value": d["x"] if d["x"] >= 0 else d["alpha"] * d["x"]}

        if p.kind == "softmax":
            return {"key": "softmax", "value": self._softmax(d["logits"]) }

        if p.kind == "categorical_cross_entropy":
            return {"key": "loss", "value": -math.log(d["probs"][d["target"]])}

        if p.kind == "binary_cross_entropy":
            pred = min(max(d["pred"], self.EPSILON), 1 - self.EPSILON)
            target = d["target"]
            return {"key": "loss", "value": -(target * math.log(pred) + (1 - target) * math.log(1 - pred))}

        if p.kind == "mean_squared_error":
            return {"key": "loss", "value": sum((pred - target) ** 2 for pred, target in zip(d["predictions"], d["targets"])) / len(d["predictions"])}

        if p.kind == "gradient_descent_update":
            return {"key": "updated_weight", "value": d["weight"] - d["lr"] * d["gradient"]}

        if p.kind == "adam_step":
            g = d["gradient"]
            beta1 = d["beta1"]
            beta2 = d["beta2"]
            m = beta1 * d["m"] + (1 - beta1) * g
            v = beta2 * d["v"] + (1 - beta2) * (g * g)
            m_hat = m / (1 - beta1 ** d["t"])
            v_hat = v / (1 - beta2 ** d["t"])
            updated = d["weight"] - d["lr"] * m_hat / (math.sqrt(v_hat) + 1e-8)
            return {"key": "updated_weight", "value": updated}

        if p.kind == "conv_output_size":
            return {"key": "output_size", "value": math.floor((d["input"] + 2 * d["padding"] - d["kernel"]) / d["stride"]) + 1}

        if p.kind == "conv2d_parameter_count":
            return {"key": "total_params", "value": d["out_channels"] * d["in_channels"] * d["kernel"] * d["kernel"] + (d["out_channels"] if d["bias"] else 0)}

        if p.kind == "pool_output_size":
            return {"key": "output_size", "value": math.floor((d["input"] + 2 * d["padding"] - d["kernel"]) / d["stride"]) + 1}

        if p.kind == "attention_scale":
            return {"key": "scaled_score", "value": d["dot"] / math.sqrt(d["dk"])}

        if p.kind == "dropout_inverted_train":
            return {"key": "scaled_active", "value": d["activation"] / d["keep_prob"]}

        if p.kind == "learning_rate_decay":
            return {"key": "learning_rate", "value": d["initial"] * (d["decay"] ** d["step"])}

        if p.kind == "batch_norm_scalar":
            normalized = (d["value"] - d["mean"]) / math.sqrt(d["variance"] + d["epsilon"])
            return {"key": "output", "value": d["gamma"] * normalized + d["beta"]}

        if p.kind == "layer_norm_vector":
            values = d["values"]
            mean = sum(values) / len(values)
            variance = sum((x - mean) ** 2 for x in values) / len(values)
            outputs = [d["gamma"] * ((x - mean) / math.sqrt(variance + d["epsilon"])) + d["beta"] for x in values]
            return {"key": "outputs", "value": outputs}

        raise ValueError(f"No verification expected value for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> DeepLearningMathematicsAnswer:
        return DeepLearningMathematicsAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Vectors are interpreted as real-valued numerical arrays.",
                "Losses use natural logarithms unless stated otherwise.",
                "Layer shapes follow common deep-learning framework conventions.",
                "Optimizer formulas are scalar baseline versions of vector/tensor operations.",
                "This module provides mathematical calculations, not full training-loop execution.",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=[
                "Ask for full backprop derivations, CNN tensor shapes, transformer attention matrices, initialization math, or optimizer comparisons."
            ],
        )

    def _coerce(self, problem: dict[str, Any]) -> DeepLearningMathematicsProblem:
        if isinstance(problem, DeepLearningMathematicsProblem):
            return problem
        return DeepLearningMathematicsProblem(
            kind=problem["kind"],
            raw_query=problem["raw_query"],
            data=problem.get("data", {}),
        )

    @staticmethod
    def _softmax(logits: list[float]) -> list[float]:
        if not logits:
            raise ValueError("Softmax requires at least one logit.")
        max_logit = max(logits)
        exps = [math.exp(x - max_logit) for x in logits]
        total = sum(exps)
        return [value / total for value in exps]

    @staticmethod
    def _require_same_length(a: list[float], b: list[float]) -> None:
        if len(a) != len(b):
            raise ValueError("Vectors must have the same length.")
        if not a:
            raise ValueError("Vectors cannot be empty.")

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(
            query.lower()
            .strip()
            .replace("deep-learning", "deep learning")
            .replace("cross-entropy", "cross entropy")
            .replace("learning-rate", "learning rate")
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
    def _extract_positive_number_after(cls, query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if value <= 0:
            raise ValueError(f"{anchors[0]} must be positive.")
        return value

    @classmethod
    def _extract_nonnegative_number_after(cls, query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if value < 0:
            raise ValueError(f"{anchors[0]} must be nonnegative.")
        return value

    @classmethod
    def _extract_probability_after(cls, query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if value > 1 and value <= 100:
            value = value / 100.0
        if value < 0 or value > 1:
            raise ValueError(f"{anchors[0]} must be between 0 and 1.")
        return value

    @staticmethod
    def _extract_bool_after(query: str, anchors: tuple[str, ...], default: bool = True) -> bool:
        for anchor in sorted(anchors, key=len, reverse=True):
            match = re.search(rf"\b{re.escape(anchor)}\b\s+(true|false|yes|no|1|0)", query)
            if match:
                return match.group(1) in {"true", "yes", "1"}
        return default

    @staticmethod
    def _extract_pair_after(query: str, phrase: str) -> list[int]:
        pattern = rf"\b{re.escape(phrase)}\b\s*(-?\d+)\s+(-?\d+)"
        match = re.search(pattern, query)
        if not match:
            raise ValueError(f"Could not find pair phrase: {phrase}")
        return [int(match.group(1)), int(match.group(2))]

    @staticmethod
    def _extract_vector_after(query: str, phrase: str) -> list[float]:
        pattern = rf"\b{re.escape(phrase)}\b\s+(.*?)(?=(\b(?:target|targets|predictions|gamma|beta|epsilon|mean|variance|lr|alpha|keep_prob|keep|dk|dot|step|decay|initial)\b\s|$))"
        match = re.search(pattern, query)
        if not match:
            raise ValueError(f"Could not find vector phrase: {phrase}")

        body = match.group(1)
        values = [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", body)]
        if not values:
            raise ValueError(f"No vector values found after {phrase}.")
        return values

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "deep learning mathematics": "deep_learning_mathematics",
            "neural network": "neural_network",
            "tensor": "tensor",
            "backpropagation": "backpropagation",
            "activation": "activation_function",
            "sigmoid": "sigmoid",
            "tanh": "tanh",
            "relu": "relu",
            "softmax": "softmax",
            "loss": "loss_function",
            "cross entropy": "cross_entropy",
            "gradient descent": "gradient_descent",
            "adam": "adam_optimizer",
            "conv": "convolution",
            "attention": "attention",
            "dropout": "dropout",
            "batch norm": "batch_normalization",
            "layer norm": "layer_normalization",
        }

        for key, value in mapping.items():
            if key in query:
                return value

        return "deep_learning_mathematics"

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-9) -> bool:
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)

    @classmethod
    def _vector_close(cls, actual: list[float], expected: list[float], tol: float = 1e-9) -> bool:
        return len(actual) == len(expected) and all(cls._close(a, b, tol) for a, b in zip(actual, expected))
