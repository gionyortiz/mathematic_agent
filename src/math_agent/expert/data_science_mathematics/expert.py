"""Data Science Mathematics Expert Agent.

Complete data-science mathematics reasoning subsystem.

Handles:
- dataset summaries
- feature vectors
- normalization
- standardization
- min-max scaling
- z-scores
- Euclidean distance
- Manhattan distance
- cosine similarity
- dot product
- covariance
- correlation
- simple linear regression
- prediction metrics
- classification metrics
- confusion matrix metrics
- entropy
- information gain
- PCA basics for 2D covariance matrices
- k-means centroid update
- train/test split math
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class DataScienceMathematicsProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class DataScienceMathematicsAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class DataScienceMathematicsExpert(ExpertModule):
    name = "data_science_mathematics"
    description = (
        "Data science mathematics expert for feature scaling, distances, similarity, "
        "covariance, correlation, regression, model metrics, classification metrics, "
        "entropy, information gain, PCA basics, k-means centroid updates, and dataset math."
    )

    EPSILON = 1e-12

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define data science mathematics",
            "mean data 1 2 3 4 5",
            "standardize data 1 2 3 4 5",
            "min max scale data 10 20 30",
            "z score value 85 mean 70 sd 10",
            "euclidean distance x 1 2 3 y 4 5 6",
            "manhattan distance x 1 2 3 y 4 5 6",
            "cosine similarity x 1 0 1 y 0 1 1",
            "dot product x 1 2 3 y 4 5 6",
            "covariance x 1 2 3 y 2 4 6 sample true",
            "correlation x 1 2 3 y 2 4 6",
            "linear regression x 1 2 3 y 2 4 6",
            "predict linear slope 2 intercept 1 x 5",
            "mse predictions 2 4 6 actual 2 5 5",
            "rmse predictions 2 4 6 actual 2 5 5",
            "mae predictions 2 4 6 actual 2 5 5",
            "r2 actual 2 4 6 predictions 2 5 5",
            "confusion metrics tp 50 fp 10 tn 80 fn 5",
            "entropy labels 0 0 1 1 1",
            "gini labels 0 0 1 1 1",
            "information gain parent 0 0 1 1 1 left 0 0 right 1 1 1",
            "pca 2d covariance xx 4 xy 2 yy 3",
            "kmeans centroid points 0 0;2 0;2 2",
            "train test counts total 100 test fraction 0.2",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)

        terms = (
            "data science mathematics",
            "feature scaling",
            "standardize data",
            "min max scale",
            "z score",
            "euclidean distance",
            "manhattan distance",
            "cosine similarity",
            "dot product",
            "covariance",
            "correlation",
            "linear regression",
            "predict linear",
            "mse",
            "rmse",
            "mae",
            "r2",
            "confusion metrics",
            "entropy labels",
            "gini labels",
            "information gain",
            "pca",
            "kmeans centroid",
            "train test counts",
        )

        if any(term in q for term in terms):
            return 0.95

        return 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return DataScienceMathematicsProblem(
                kind="definition",
                raw_query=raw,
                data={"topic": self._detect_topic(q)},
            ).__dict__

        if self._mentions(q, "mean data"):
            return DataScienceMathematicsProblem(
                kind="mean",
                raw_query=raw,
                data={"data": self._extract_vector_after(q, "data")},
            ).__dict__

        if self._mentions(q, "standardize data"):
            return DataScienceMathematicsProblem(
                kind="standardize",
                raw_query=raw,
                data={"data": self._extract_vector_after(q, "data")},
            ).__dict__

        if self._mentions(q, "min max scale"):
            return DataScienceMathematicsProblem(
                kind="min_max_scale",
                raw_query=raw,
                data={"data": self._extract_vector_after(q, "data")},
            ).__dict__

        if self._mentions(q, "z score"):
            return DataScienceMathematicsProblem(
                kind="z_score",
                raw_query=raw,
                data={
                    "value": self._extract_number_after(q, ("value", "x")),
                    "mean": self._extract_number_after(q, ("mean", "mu")),
                    "sd": self._extract_positive_number_after(q, ("sd", "sigma")),
                },
            ).__dict__

        if self._mentions(q, "euclidean distance"):
            return DataScienceMathematicsProblem(
                kind="euclidean_distance",
                raw_query=raw,
                data={"x": self._extract_vector_after(q, "x"), "y": self._extract_vector_after(q, "y")},
            ).__dict__

        if self._mentions(q, "manhattan distance"):
            return DataScienceMathematicsProblem(
                kind="manhattan_distance",
                raw_query=raw,
                data={"x": self._extract_vector_after(q, "x"), "y": self._extract_vector_after(q, "y")},
            ).__dict__

        if self._mentions(q, "cosine similarity"):
            return DataScienceMathematicsProblem(
                kind="cosine_similarity",
                raw_query=raw,
                data={"x": self._extract_vector_after(q, "x"), "y": self._extract_vector_after(q, "y")},
            ).__dict__

        if self._mentions(q, "dot product"):
            return DataScienceMathematicsProblem(
                kind="dot_product",
                raw_query=raw,
                data={"x": self._extract_vector_after(q, "x"), "y": self._extract_vector_after(q, "y")},
            ).__dict__

        if self._mentions(q, "pca 2d covariance"):
            return DataScienceMathematicsProblem(
                kind="pca_2d_covariance",
                raw_query=raw,
                data={
                    "xx": self._extract_number_after(q, ("xx",)),
                    "xy": self._extract_number_after(q, ("xy",)),
                    "yy": self._extract_number_after(q, ("yy",)),
                },
            ).__dict__

        if self._mentions(q, "covariance"):
            return DataScienceMathematicsProblem(
                kind="covariance",
                raw_query=raw,
                data={
                    "x": self._extract_vector_after(q, "x"),
                    "y": self._extract_vector_after(q, "y"),
                    "sample": self._extract_bool_after(q, ("sample",), default=True),
                },
            ).__dict__

        if self._mentions(q, "correlation"):
            return DataScienceMathematicsProblem(
                kind="correlation",
                raw_query=raw,
                data={"x": self._extract_vector_after(q, "x"), "y": self._extract_vector_after(q, "y")},
            ).__dict__

        if self._mentions(q, "linear regression"):
            return DataScienceMathematicsProblem(
                kind="linear_regression",
                raw_query=raw,
                data={"x": self._extract_vector_after(q, "x"), "y": self._extract_vector_after(q, "y")},
            ).__dict__

        if self._mentions(q, "predict linear"):
            return DataScienceMathematicsProblem(
                kind="linear_prediction",
                raw_query=raw,
                data={
                    "slope": self._extract_number_after(q, ("slope",)),
                    "intercept": self._extract_number_after(q, ("intercept",)),
                    "x": self._extract_number_after(q, ("x",)),
                },
            ).__dict__

        if self._mentions(q, "rmse"):
            return DataScienceMathematicsProblem(
                kind="rmse",
                raw_query=raw,
                data={
                    "predictions": self._extract_vector_after(q, "predictions"),
                    "actual": self._extract_vector_after(q, "actual"),
                },
            ).__dict__

        if self._mentions(q, "mse"):
            return DataScienceMathematicsProblem(
                kind="mse",
                raw_query=raw,
                data={
                    "predictions": self._extract_vector_after(q, "predictions"),
                    "actual": self._extract_vector_after(q, "actual"),
                },
            ).__dict__

        if self._mentions(q, "mae"):
            return DataScienceMathematicsProblem(
                kind="mae",
                raw_query=raw,
                data={
                    "predictions": self._extract_vector_after(q, "predictions"),
                    "actual": self._extract_vector_after(q, "actual"),
                },
            ).__dict__

        if self._mentions(q, "r2"):
            return DataScienceMathematicsProblem(
                kind="r2_score",
                raw_query=raw,
                data={
                    "actual": self._extract_vector_after(q, "actual"),
                    "predictions": self._extract_vector_after(q, "predictions"),
                },
            ).__dict__

        if self._mentions(q, "confusion metrics"):
            return DataScienceMathematicsProblem(
                kind="confusion_metrics",
                raw_query=raw,
                data={
                    "tp": self._extract_nonnegative_number_after(q, ("tp",)),
                    "fp": self._extract_nonnegative_number_after(q, ("fp",)),
                    "tn": self._extract_nonnegative_number_after(q, ("tn",)),
                    "fn": self._extract_nonnegative_number_after(q, ("fn",)),
                },
            ).__dict__

        if self._mentions(q, "entropy labels"):
            return DataScienceMathematicsProblem(
                kind="label_entropy",
                raw_query=raw,
                data={"labels": self._extract_labels_after(q, "labels")},
            ).__dict__

        if self._mentions(q, "gini labels"):
            return DataScienceMathematicsProblem(
                kind="gini_impurity",
                raw_query=raw,
                data={"labels": self._extract_labels_after(q, "labels")},
            ).__dict__

        if self._mentions(q, "information gain"):
            return DataScienceMathematicsProblem(
                kind="information_gain",
                raw_query=raw,
                data={
                    "parent": self._extract_labels_after(q, "parent"),
                    "left": self._extract_labels_after(q, "left"),
                    "right": self._extract_labels_after(q, "right"),
                },
            ).__dict__

        if self._mentions(q, "kmeans centroid"):
            return DataScienceMathematicsProblem(
                kind="kmeans_centroid",
                raw_query=raw,
                data={"points": self._extract_point_list_after(raw, "points")},
            ).__dict__

        if self._mentions(q, "train test counts"):
            return DataScienceMathematicsProblem(
                kind="train_test_counts",
                raw_query=raw,
                data={
                    "total": int(self._extract_nonnegative_number_after(q, ("total",))),
                    "test_fraction": self._extract_probability_after(q, ("test fraction", "test_fraction")),
                },
            ).__dict__

        raise ValueError("Could not parse data science mathematics query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)

        handlers = {
            "definition": self._solve_definition,
            "mean": self._solve_mean,
            "standardize": self._solve_standardize,
            "min_max_scale": self._solve_min_max_scale,
            "z_score": self._solve_z_score,
            "euclidean_distance": self._solve_euclidean_distance,
            "manhattan_distance": self._solve_manhattan_distance,
            "cosine_similarity": self._solve_cosine_similarity,
            "dot_product": self._solve_dot_product,
            "covariance": self._solve_covariance,
            "correlation": self._solve_correlation,
            "linear_regression": self._solve_linear_regression,
            "linear_prediction": self._solve_linear_prediction,
            "mse": self._solve_mse,
            "rmse": self._solve_rmse,
            "mae": self._solve_mae,
            "r2_score": self._solve_r2_score,
            "confusion_metrics": self._solve_confusion_metrics,
            "label_entropy": self._solve_label_entropy,
            "gini_impurity": self._solve_gini_impurity,
            "information_gain": self._solve_information_gain,
            "pca_2d_covariance": self._solve_pca_2d_covariance,
            "kmeans_centroid": self._solve_kmeans_centroid,
            "train_test_counts": self._solve_train_test_counts,
        }

        if p.kind not in handlers:
            raise ValueError(f"Unknown data science mathematics kind: {p.kind}")

        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)

        if not isinstance(answer, DataScienceMathematicsAnswer):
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
        if not isinstance(answer, DataScienceMathematicsAnswer):
            return f"Data science mathematics result: {answer}"

        lines = [
            "Data Science Mathematics Expert Decision",
            "----------------------------------------",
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

    def _solve_definition(self, p: DataScienceMathematicsProblem) -> tuple[DataScienceMathematicsAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("data_science_mathematics"))
        answer = self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96)
        return answer, [Step("Retrieve definition", topic)]

    def _solve_mean(self, p: DataScienceMathematicsProblem) -> tuple[DataScienceMathematicsAnswer, list[Step]]:
        value = self._mean(p.data["data"])
        answer = self._answer("mean", "Computed arithmetic mean.", {"mean": value}, 0.99)
        return answer, [Step("Sum values and divide by count", str(value))]

    def _solve_standardize(self, p: DataScienceMathematicsProblem) -> tuple[DataScienceMathematicsAnswer, list[Step]]:
        data = p.data["data"]
        mean = self._mean(data)
        sd = math.sqrt(self._variance(data, sample=False))
        if sd <= self.EPSILON:
            raise ValueError("Standardization requires nonconstant data.")
        standardized = [(x - mean) / sd for x in data]
        answer = self._answer(
            "standardization",
            "Standardized data using population standard deviation.",
            {"standardized": standardized, "mean": mean, "sd": sd},
            0.99,
        )
        return answer, [Step("Apply (x-mean)/sd for each value", str(standardized))]

    def _solve_min_max_scale(self, p: DataScienceMathematicsProblem) -> tuple[DataScienceMathematicsAnswer, list[Step]]:
        data = p.data["data"]
        mn, mx = min(data), max(data)
        if math.isclose(mx, mn):
            raise ValueError("Min-max scaling requires nonconstant data.")
        values = [(x - mn) / (mx - mn) for x in data]
        answer = self._answer("min_max_scaling", "Scaled data to [0,1].", {"scaled": values, "min": mn, "max": mx}, 0.99)
        return answer, [Step("Apply (x-min)/(max-min)", str(values))]

    def _solve_z_score(self, p: DataScienceMathematicsProblem) -> tuple[DataScienceMathematicsAnswer, list[Step]]:
        z = (p.data["value"] - p.data["mean"]) / p.data["sd"]
        answer = self._answer("z_score", "Computed z-score.", {"z_score": z}, 0.99)
        return answer, [Step("Use (value-mean)/sd", str(z))]

    def _solve_euclidean_distance(self, p: DataScienceMathematicsProblem) -> tuple[DataScienceMathematicsAnswer, list[Step]]:
        x, y = p.data["x"], p.data["y"]
        self._require_same_length(x, y)
        value = math.sqrt(sum((a - b) ** 2 for a, b in zip(x, y)))
        answer = self._answer("euclidean_distance", "Computed Euclidean distance.", {"distance": value}, 0.99)
        return answer, [Step("Use sqrt(sum((xi-yi)^2))", str(value))]

    def _solve_manhattan_distance(self, p: DataScienceMathematicsProblem) -> tuple[DataScienceMathematicsAnswer, list[Step]]:
        x, y = p.data["x"], p.data["y"]
        self._require_same_length(x, y)
        value = sum(abs(a - b) for a, b in zip(x, y))
        answer = self._answer("manhattan_distance", "Computed Manhattan distance.", {"distance": value}, 0.99)
        return answer, [Step("Use sum(abs(xi-yi))", str(value))]

    def _solve_cosine_similarity(self, p: DataScienceMathematicsProblem) -> tuple[DataScienceMathematicsAnswer, list[Step]]:
        x, y = p.data["x"], p.data["y"]
        self._require_same_length(x, y)
        numerator = self._dot(x, y)
        denominator = math.sqrt(self._dot(x, x)) * math.sqrt(self._dot(y, y))
        if denominator <= self.EPSILON:
            raise ValueError("Cosine similarity is undefined for zero-norm vectors.")
        value = numerator / denominator
        answer = self._answer("cosine_similarity", "Computed cosine similarity.", {"cosine_similarity": value}, 0.99)
        return answer, [Step("Use dot(x,y)/(||x||*||y||)", str(value))]

    def _solve_dot_product(self, p: DataScienceMathematicsProblem) -> tuple[DataScienceMathematicsAnswer, list[Step]]:
        x, y = p.data["x"], p.data["y"]
        self._require_same_length(x, y)
        value = self._dot(x, y)
        answer = self._answer("dot_product", "Computed dot product.", {"dot_product": value}, 0.99)
        return answer, [Step("Use sum(xi*yi)", str(value))]

    def _solve_covariance(self, p: DataScienceMathematicsProblem) -> tuple[DataScienceMathematicsAnswer, list[Step]]:
        value = self._covariance(p.data["x"], p.data["y"], sample=p.data["sample"])
        answer = self._answer("covariance", "Computed covariance.", {"covariance": value}, 0.99)
        return answer, [Step("Average paired deviations", str(value))]

    def _solve_correlation(self, p: DataScienceMathematicsProblem) -> tuple[DataScienceMathematicsAnswer, list[Step]]:
        value = self._correlation(p.data["x"], p.data["y"])
        answer = self._answer("correlation", "Computed Pearson correlation.", {"correlation": value}, 0.99)
        return answer, [Step("Normalize covariance by standard deviations", str(value))]

    def _solve_linear_regression(self, p: DataScienceMathematicsProblem) -> tuple[DataScienceMathematicsAnswer, list[Step]]:
        x, y = p.data["x"], p.data["y"]
        self._require_same_length(x, y)
        x_mean = self._mean(x)
        y_mean = self._mean(y)
        denominator = sum((xi - x_mean) ** 2 for xi in x)
        if denominator <= self.EPSILON:
            raise ValueError("Linear regression requires variation in x.")
        slope = sum((xi - x_mean) * (yi - y_mean) for xi, yi in zip(x, y)) / denominator
        intercept = y_mean - slope * x_mean
        answer = self._answer(
            "linear_regression",
            "Fitted simple linear regression by ordinary least squares.",
            {"slope": slope, "intercept": intercept},
            0.99,
        )
        return answer, [Step("Use OLS closed form for slope and intercept", str(answer.result))]

    def _solve_linear_prediction(self, p: DataScienceMathematicsProblem) -> tuple[DataScienceMathematicsAnswer, list[Step]]:
        y = p.data["slope"] * p.data["x"] + p.data["intercept"]
        answer = self._answer("linear_prediction", "Computed linear model prediction.", {"prediction": y}, 0.99)
        return answer, [Step("Use y=slope*x+intercept", str(y))]

    def _solve_mse(self, p: DataScienceMathematicsProblem) -> tuple[DataScienceMathematicsAnswer, list[Step]]:
        value = self._mse(p.data["predictions"], p.data["actual"])
        answer = self._answer("mse", "Computed mean squared error.", {"mse": value}, 0.99)
        return answer, [Step("Average squared errors", str(value))]

    def _solve_rmse(self, p: DataScienceMathematicsProblem) -> tuple[DataScienceMathematicsAnswer, list[Step]]:
        value = math.sqrt(self._mse(p.data["predictions"], p.data["actual"]))
        answer = self._answer("rmse", "Computed root mean squared error.", {"rmse": value}, 0.99)
        return answer, [Step("Take square root of MSE", str(value))]

    def _solve_mae(self, p: DataScienceMathematicsProblem) -> tuple[DataScienceMathematicsAnswer, list[Step]]:
        predictions, actual = p.data["predictions"], p.data["actual"]
        self._require_same_length(predictions, actual)
        value = self._mean([abs(pred - act) for pred, act in zip(predictions, actual)])
        answer = self._answer("mae", "Computed mean absolute error.", {"mae": value}, 0.99)
        return answer, [Step("Average absolute errors", str(value))]

    def _solve_r2_score(self, p: DataScienceMathematicsProblem) -> tuple[DataScienceMathematicsAnswer, list[Step]]:
        actual, predictions = p.data["actual"], p.data["predictions"]
        self._require_same_length(actual, predictions)
        actual_mean = self._mean(actual)
        ss_res = sum((a - pred) ** 2 for a, pred in zip(actual, predictions))
        ss_tot = sum((a - actual_mean) ** 2 for a in actual)
        if ss_tot <= self.EPSILON:
            raise ValueError("R2 is undefined when actual values have zero variance.")
        value = 1 - ss_res / ss_tot
        answer = self._answer("r2_score", "Computed R2 score.", {"r2": value}, 0.99)
        return answer, [Step("Use 1 - SS_res/SS_tot", str(value))]

    def _solve_confusion_metrics(self, p: DataScienceMathematicsProblem) -> tuple[DataScienceMathematicsAnswer, list[Step]]:
        tp, fp, tn, fn = p.data["tp"], p.data["fp"], p.data["tn"], p.data["fn"]
        total = tp + fp + tn + fn
        accuracy = (tp + tn) / total if total else 0.0
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        specificity = tn / (tn + fp) if tn + fp else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

        answer = self._answer(
            "confusion_metrics",
            "Computed classification metrics from confusion matrix.",
            {
                "accuracy": accuracy,
                "precision": precision,
                "recall": recall,
                "specificity": specificity,
                "f1": f1,
            },
            0.99,
        )
        return answer, [Step("Compute accuracy, precision, recall, specificity, and F1", str(answer.result))]

    def _solve_label_entropy(self, p: DataScienceMathematicsProblem) -> tuple[DataScienceMathematicsAnswer, list[Step]]:
        value = self._entropy(p.data["labels"])
        answer = self._answer("entropy", "Computed Shannon entropy of labels.", {"entropy": value}, 0.99)
        return answer, [Step("Use -sum p log2 p", str(value))]

    def _solve_gini_impurity(self, p: DataScienceMathematicsProblem) -> tuple[DataScienceMathematicsAnswer, list[Step]]:
        value = self._gini(p.data["labels"])
        answer = self._answer("gini_impurity", "Computed Gini impurity of labels.", {"gini": value}, 0.99)
        return answer, [Step("Use 1-sum p^2", str(value))]

    def _solve_information_gain(self, p: DataScienceMathematicsProblem) -> tuple[DataScienceMathematicsAnswer, list[Step]]:
        parent = p.data["parent"]
        left = p.data["left"]
        right = p.data["right"]
        total = len(left) + len(right)
        if total == 0:
            raise ValueError("Children cannot both be empty.")
        gain = self._entropy(parent) - (len(left) / total) * self._entropy(left) - (len(right) / total) * self._entropy(right)
        answer = self._answer("information_gain", "Computed entropy-based information gain.", {"information_gain": gain}, 0.99)
        return answer, [Step("Parent entropy minus weighted child entropy", str(gain))]

    def _solve_pca_2d_covariance(self, p: DataScienceMathematicsProblem) -> tuple[DataScienceMathematicsAnswer, list[Step]]:
        xx, xy, yy = p.data["xx"], p.data["xy"], p.data["yy"]
        trace = xx + yy
        determinant = xx * yy - xy * xy
        delta = math.sqrt(max(0.0, trace * trace - 4 * determinant))
        lambda1 = (trace + delta) / 2
        lambda2 = (trace - delta) / 2

        if abs(xy) > self.EPSILON:
            v1 = [lambda1 - yy, xy]
        else:
            v1 = [1.0, 0.0] if xx >= yy else [0.0, 1.0]

        norm = math.sqrt(self._dot(v1, v1))
        principal_vector = [v1[0] / norm, v1[1] / norm]

        answer = self._answer(
            "pca_2d_covariance",
            "Computed eigenvalues and principal direction for 2D covariance matrix.",
            {"eigenvalues": [lambda1, lambda2], "principal_vector": principal_vector},
            0.98,
        )
        return answer, [Step("Solve 2x2 covariance eigenproblem", str(answer.result))]

    def _solve_kmeans_centroid(self, p: DataScienceMathematicsProblem) -> tuple[DataScienceMathematicsAnswer, list[Step]]:
        points = p.data["points"]
        centroid = [self._mean([point[0] for point in points]), self._mean([point[1] for point in points])]
        answer = self._answer("kmeans_centroid", "Computed k-means centroid update.", {"centroid": centroid}, 0.99)
        return answer, [Step("Average x and y coordinates", str(centroid))]

    def _solve_train_test_counts(self, p: DataScienceMathematicsProblem) -> tuple[DataScienceMathematicsAnswer, list[Step]]:
        total = p.data["total"]
        if total <= 0:
            raise ValueError("total must be positive.")
        test_count = round(total * p.data["test_fraction"])
        train_count = total - test_count
        answer = self._answer(
            "train_test_counts",
            "Computed train/test split counts.",
            {"train_count": train_count, "test_count": test_count},
            0.99,
        )
        return answer, [Step("Round total*test_fraction for test count", f"train={train_count}, test={test_count}")]

    def _expected_value(self, p: DataScienceMathematicsProblem) -> dict[str, Any]:
        d = p.data

        if p.kind == "definition":
            topic = d["topic"]
            return {"key": "definition", "value": self.knowledge.get(topic, self.knowledge["data_science_mathematics"])}

        if p.kind == "mean":
            return {"key": "mean", "value": self._mean(d["data"])}

        if p.kind == "standardize":
            mean = self._mean(d["data"])
            sd = math.sqrt(self._variance(d["data"], sample=False))
            return {"key": "standardized", "value": [(x - mean) / sd for x in d["data"]]}

        if p.kind == "min_max_scale":
            mn = min(d["data"])
            mx = max(d["data"])
            return {"key": "scaled", "value": [(x - mn) / (mx - mn) for x in d["data"]]}

        if p.kind == "z_score":
            return {"key": "z_score", "value": (d["value"] - d["mean"]) / d["sd"]}

        if p.kind == "euclidean_distance":
            return {"key": "distance", "value": math.sqrt(sum((a - b) ** 2 for a, b in zip(d["x"], d["y"])))}

        if p.kind == "manhattan_distance":
            return {"key": "distance", "value": sum(abs(a - b) for a, b in zip(d["x"], d["y"]))}

        if p.kind == "cosine_similarity":
            num = self._dot(d["x"], d["y"])
            den = math.sqrt(self._dot(d["x"], d["x"])) * math.sqrt(self._dot(d["y"], d["y"]))
            return {"key": "cosine_similarity", "value": num / den}

        if p.kind == "dot_product":
            return {"key": "dot_product", "value": self._dot(d["x"], d["y"])}

        if p.kind == "covariance":
            return {"key": "covariance", "value": self._covariance(d["x"], d["y"], d["sample"])}

        if p.kind == "correlation":
            return {"key": "correlation", "value": self._correlation(d["x"], d["y"])}

        if p.kind == "linear_regression":
            x = d["x"]
            y = d["y"]
            x_mean = self._mean(x)
            y_mean = self._mean(y)
            den = sum((xi - x_mean) ** 2 for xi in x)
            slope = sum((xi - x_mean) * (yi - y_mean) for xi, yi in zip(x, y)) / den
            return {"key": "slope", "value": slope}

        if p.kind == "linear_prediction":
            return {"key": "prediction", "value": d["slope"] * d["x"] + d["intercept"]}

        if p.kind == "mse":
            return {"key": "mse", "value": self._mse(d["predictions"], d["actual"])}

        if p.kind == "rmse":
            return {"key": "rmse", "value": math.sqrt(self._mse(d["predictions"], d["actual"]))}

        if p.kind == "mae":
            return {"key": "mae", "value": self._mean([abs(pred - act) for pred, act in zip(d["predictions"], d["actual"])])}

        if p.kind == "r2_score":
            actual = d["actual"]
            predictions = d["predictions"]
            actual_mean = self._mean(actual)
            ss_res = sum((a - pred) ** 2 for a, pred in zip(actual, predictions))
            ss_tot = sum((a - actual_mean) ** 2 for a in actual)
            return {"key": "r2", "value": 1 - ss_res / ss_tot}

        if p.kind == "confusion_metrics":
            tp = d["tp"]
            fp = d["fp"]
            return {"key": "precision", "value": tp / (tp + fp) if tp + fp else 0.0}

        if p.kind == "label_entropy":
            return {"key": "entropy", "value": self._entropy(d["labels"])}

        if p.kind == "gini_impurity":
            return {"key": "gini", "value": self._gini(d["labels"])}

        if p.kind == "information_gain":
            parent = d["parent"]
            left = d["left"]
            right = d["right"]
            total = len(left) + len(right)
            value = self._entropy(parent) - (len(left) / total) * self._entropy(left) - (len(right) / total) * self._entropy(right)
            return {"key": "information_gain", "value": value}

        if p.kind == "pca_2d_covariance":
            xx = d["xx"]
            xy = d["xy"]
            yy = d["yy"]
            trace = xx + yy
            determinant = xx * yy - xy * xy
            delta = math.sqrt(max(0.0, trace * trace - 4 * determinant))
            lambda1 = (trace + delta) / 2
            lambda2 = (trace - delta) / 2
            return {"key": "eigenvalues", "value": [lambda1, lambda2]}

        if p.kind == "kmeans_centroid":
            points = d["points"]
            return {
                "key": "centroid",
                "value": [self._mean([pt[0] for pt in points]), self._mean([pt[1] for pt in points])],
            }

        if p.kind == "train_test_counts":
            test_count = round(d["total"] * d["test_fraction"])
            return {"key": "test_count", "value": test_count}

        raise ValueError(f"No verification expected value for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> DataScienceMathematicsAnswer:
        return DataScienceMathematicsAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Data are numeric unless label-specific methods are requested.",
                "Vectors must have matching dimensions for pairwise operations.",
                "Regression is simple ordinary least squares with one feature.",
                "PCA helper is limited to a 2D covariance matrix baseline.",
                "Classification metrics assume binary confusion-matrix counts.",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=[
                "Ask for multivariate regression, logistic regression, matrix PCA, clustering validation, or full pipeline preprocessing."
            ],
        )

    def _coerce(self, problem: dict[str, Any]) -> DataScienceMathematicsProblem:
        if isinstance(problem, DataScienceMathematicsProblem):
            return problem
        return DataScienceMathematicsProblem(
            kind=problem["kind"],
            raw_query=problem["raw_query"],
            data=problem.get("data", {}),
        )

    @staticmethod
    def _mean(data: list[float]) -> float:
        if not data:
            raise ValueError("Data cannot be empty.")
        return sum(data) / len(data)

    @classmethod
    def _variance(cls, data: list[float], sample: bool = True) -> float:
        if not data:
            raise ValueError("Data cannot be empty.")
        if sample and len(data) < 2:
            raise ValueError("Sample variance requires at least two values.")
        mean = cls._mean(data)
        denominator = len(data) - 1 if sample else len(data)
        return sum((x - mean) ** 2 for x in data) / denominator

    @staticmethod
    def _dot(x: list[float], y: list[float]) -> float:
        return sum(a * b for a, b in zip(x, y))

    @staticmethod
    def _require_same_length(x: list[Any], y: list[Any]) -> None:
        if len(x) != len(y):
            raise ValueError("Vectors must have the same length.")
        if not x:
            raise ValueError("Vectors cannot be empty.")

    @classmethod
    def _covariance(cls, x: list[float], y: list[float], sample: bool = True) -> float:
        cls._require_same_length(x, y)
        if sample and len(x) < 2:
            raise ValueError("Sample covariance requires at least two observations.")
        x_mean = cls._mean(x)
        y_mean = cls._mean(y)
        denominator = len(x) - 1 if sample else len(x)
        return sum((xi - x_mean) * (yi - y_mean) for xi, yi in zip(x, y)) / denominator

    @classmethod
    def _correlation(cls, x: list[float], y: list[float]) -> float:
        cls._require_same_length(x, y)
        covariance = cls._covariance(x, y, sample=False)
        sx = math.sqrt(cls._variance(x, sample=False))
        sy = math.sqrt(cls._variance(y, sample=False))
        if sx <= cls.EPSILON or sy <= cls.EPSILON:
            raise ValueError("Correlation is undefined when either vector has zero variance.")
        return covariance / (sx * sy)

    @classmethod
    def _mse(cls, predictions: list[float], actual: list[float]) -> float:
        cls._require_same_length(predictions, actual)
        return cls._mean([(pred - act) ** 2 for pred, act in zip(predictions, actual)])

    @classmethod
    def _entropy(cls, labels: list[str]) -> float:
        if not labels:
            raise ValueError("Labels cannot be empty.")
        counts: dict[str, int] = {}
        for label in labels:
            counts[label] = counts.get(label, 0) + 1
        total = len(labels)
        return -sum((count / total) * math.log2(count / total) for count in counts.values())

    @classmethod
    def _gini(cls, labels: list[str]) -> float:
        if not labels:
            raise ValueError("Labels cannot be empty.")
        counts: dict[str, int] = {}
        for label in labels:
            counts[label] = counts.get(label, 0) + 1
        total = len(labels)
        return 1 - sum((count / total) ** 2 for count in counts.values())

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(
            query.lower()
            .strip()
            .replace("min-max", "min max")
            .replace("data-science", "data science")
            .replace("r squared", "r2")
            .replace("information_gain", "information gain")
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
    def _extract_positive_number_after(cls, query: str, anchors: tuple[str, ...]) -> float:
        value = cls._extract_number_after(query, anchors)
        if value <= 0:
            raise ValueError(f"Expected positive value after {anchors}.")
        return value

    @classmethod
    def _extract_nonnegative_number_after(cls, query: str, anchors: tuple[str, ...]) -> float:
        value = cls._extract_number_after(query, anchors)
        if value < 0:
            raise ValueError(f"Expected nonnegative value after {anchors}.")
        return value

    @classmethod
    def _extract_probability_after(cls, query: str, anchors: tuple[str, ...]) -> float:
        value = cls._extract_number_after(query, anchors)
        if value > 1 and value <= 100:
            return value / 100.0
        if value < 0 or value > 1:
            raise ValueError("Probability must be in [0,1] (or 0..100%).")
        return value

    @staticmethod
    def _extract_bool_after(query: str, anchors: tuple[str, ...], default: bool = True) -> bool:
        for anchor in sorted(anchors, key=len, reverse=True):
            match = re.search(rf"\b{re.escape(anchor)}\b\s+(true|false|yes|no|1|0)", query)
            if match:
                return match.group(1) in {"true", "yes", "1"}
        return default

    @staticmethod
    def _extract_vector_after(query: str, phrase: str) -> list[float]:
        pattern = rf"\b{re.escape(phrase)}\b\s+(.*?)(?=(\b(?:data|x|y|actual|predictions|sample|mean|sd|slope|intercept|tp|fp|tn|fn|left|right|parent|test fraction|test_fraction|xx|xy|yy|total)\b\s|$))"
        match = re.search(pattern, query)
        if not match:
            raise ValueError(f"Could not find vector phrase: {phrase}")

        body = match.group(1)
        values = [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", body)]
        if not values:
            raise ValueError(f"No numeric vector found after {phrase}.")
        return values

    @staticmethod
    def _extract_labels_after(query: str, phrase: str) -> list[str]:
        pattern = rf"\b{re.escape(phrase)}\b\s+(.*?)(?=(\b(?:left|right|parent)\b\s|$))"
        match = re.search(pattern, query)
        if not match:
            raise ValueError(f"Could not find labels phrase: {phrase}")

        body = match.group(1)
        labels = re.findall(r"[a-zA-Z0-9_]+", body)
        if not labels:
            raise ValueError(f"No labels found after {phrase}.")
        return labels

    @staticmethod
    def _extract_point_list_after(raw: str, phrase: str) -> list[list[float]]:
        idx = raw.lower().find(phrase.lower())
        if idx == -1:
            raise ValueError(f"Could not find point list phrase: {phrase}")

        body = raw[idx + len(phrase):]
        chunks = [chunk.strip() for chunk in body.split(";") if chunk.strip()]
        points: list[list[float]] = []

        for chunk in chunks:
            nums = re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", chunk)
            if len(nums) >= 2:
                points.append([float(nums[0]), float(nums[1])])

        if not points:
            raise ValueError("No point list found. Use format: points x y;x y;...")

        return points

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "data science mathematics": "data_science_mathematics",
            "feature scaling": "feature_scaling",
            "standardize": "standardization",
            "min max": "min_max_scaling",
            "z score": "z_score",
            "distance": "distance_metrics",
            "cosine": "cosine_similarity",
            "covariance": "covariance",
            "correlation": "correlation",
            "linear regression": "linear_regression",
            "mse": "mean_squared_error",
            "rmse": "root_mean_squared_error",
            "mae": "mean_absolute_error",
            "r2": "r2_score",
            "confusion": "confusion_matrix_metrics",
            "entropy": "entropy",
            "gini": "gini_impurity",
            "information gain": "information_gain",
            "pca": "principal_component_analysis",
            "kmeans": "k_means",
            "train test": "train_test_split",
        }

        for key, value in mapping.items():
            if key in query:
                return value

        return "data_science_mathematics"

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-9) -> bool:
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)

    @classmethod
    def _vector_close(cls, actual: list[float], expected: list[float], tol: float = 1e-9) -> bool:
        return len(actual) == len(expected) and all(cls._close(a, b, tol) for a, b in zip(actual, expected))
