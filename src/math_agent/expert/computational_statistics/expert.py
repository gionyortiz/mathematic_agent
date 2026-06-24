"""Computational Statistics Expert Agent.

Complete computational-statistics reasoning subsystem.

Handles:
- descriptive statistics
- mean / variance / standard deviation
- z-scores
- covariance and correlation
- linear regression
- residuals and mean squared error
- bootstrap confidence intervals
- Monte Carlo estimation
- likelihood and log-likelihood
- maximum likelihood estimation basics
- binomial likelihood
- normal log-likelihood
- empirical distribution
- histogram bin counts
- random sampling concepts
- permutation test basics
- train/test split basics
"""

from __future__ import annotations

import math
import random
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class ComputationalStatisticsProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class ComputationalStatisticsAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class ComputationalStatisticsExpert(ExpertModule):
    name = "computational_statistics"
    description = (
        "Computational statistics expert for algorithmic statistics, descriptive statistics, "
        "resampling, bootstrapping, Monte Carlo estimation, likelihoods, regression, "
        "correlation, histogram binning, permutation tests, and train/test splitting."
    )

    EPSILON = 1e-12

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "mean data 1 2 3 4 5",
            "variance data 1 2 3 4 5 sample true",
            "standard deviation data 1 2 3 4 5 sample true",
            "z scores data 1 2 3 4 5",
            "covariance x 1 2 3 y 2 4 6 sample true",
            "correlation x 1 2 3 y 2 4 6",
            "linear regression x 1 2 3 y 2 4 6",
            "mse predictions 2 4 6 actual 2 5 5",
            "binomial likelihood successes 7 trials 10 p 0.6",
            "normal log likelihood data 1 2 3 mean 2 sd 1",
            "mle bernoulli successes 7 trials 10",
            "mle normal data 1 2 3 4 5",
            "histogram data 1 2 2 3 4 5 bins 2",
            "empirical cdf data 1 2 3 4 5 value 3",
            "bootstrap mean ci data 1 2 3 4 5 samples 1000 confidence 0.95 seed 42",
            "monte carlo pi samples 10000 seed 42",
            "permutation test mean difference group1 1 2 3 group2 4 5 6 permutations 1000 seed 42",
            "train test split data 1 2 3 4 5 6 test fraction 0.33 seed 42",
            "define computational statistics",
            "define bootstrap",
            "define monte carlo",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)

        terms = (
            "computational statistics",
            "mean data",
            "variance data",
            "standard deviation",
            "z scores",
            "covariance",
            "correlation",
            "linear regression",
            "mse",
            "mean squared error",
            "likelihood",
            "log likelihood",
            "mle",
            "histogram",
            "empirical cdf",
            "bootstrap",
            "monte carlo",
            "permutation test",
            "train test split",
            "resampling",
            "sampling",
        )

        if any(term in q for term in terms):
            return 0.95

        return 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return ComputationalStatisticsProblem(
                kind="definition",
                raw_query=raw,
                data={"topic": self._detect_topic(q)},
            ).__dict__

        if self._mentions(q, "bootstrap mean ci"):
            return ComputationalStatisticsProblem(
                kind="bootstrap_mean_ci",
                raw_query=raw,
                data={
                    "data": self._extract_vector_after(q, "data"),
                    "samples": int(self._extract_number_after(q, ("samples",), default=1000)),
                    "confidence": self._extract_probability_after(q, ("confidence",), default=0.95),
                    "seed": int(self._extract_number_after(q, ("seed",), default=0)),
                },
            ).__dict__

        if self._mentions(q, "monte carlo pi"):
            return ComputationalStatisticsProblem(
                kind="monte_carlo_pi",
                raw_query=raw,
                data={
                    "samples": int(self._extract_number_after(q, ("samples",), default=10000)),
                    "seed": int(self._extract_number_after(q, ("seed",), default=0)),
                },
            ).__dict__

        if self._mentions(q, "permutation test"):
            return ComputationalStatisticsProblem(
                kind="permutation_test_mean_difference",
                raw_query=raw,
                data={
                    "group1": self._extract_vector_after(q, "group1"),
                    "group2": self._extract_vector_after(q, "group2"),
                    "permutations": int(self._extract_number_after(q, ("permutations",), default=1000)),
                    "seed": int(self._extract_number_after(q, ("seed",), default=0)),
                },
            ).__dict__

        if self._mentions(q, "train test split"):
            return ComputationalStatisticsProblem(
                kind="train_test_split",
                raw_query=raw,
                data={
                    "data": self._extract_vector_after(q, "data"),
                    "test_fraction": self._extract_probability_after(q, ("test fraction", "test_fraction"), default=0.2),
                    "seed": int(self._extract_number_after(q, ("seed",), default=0)),
                },
            ).__dict__

        if self._mentions(q, "mean data"):
            return ComputationalStatisticsProblem(
                kind="mean",
                raw_query=raw,
                data={"data": self._extract_vector_after(q, "data")},
            ).__dict__

        if self._mentions(q, "variance data"):
            return ComputationalStatisticsProblem(
                kind="variance",
                raw_query=raw,
                data={
                    "data": self._extract_vector_after(q, "data"),
                    "sample": self._extract_bool_after(q, ("sample",), default=True),
                },
            ).__dict__

        if self._mentions(q, "standard deviation"):
            return ComputationalStatisticsProblem(
                kind="standard_deviation",
                raw_query=raw,
                data={
                    "data": self._extract_vector_after(q, "data"),
                    "sample": self._extract_bool_after(q, ("sample",), default=True),
                },
            ).__dict__

        if self._mentions(q, "z scores"):
            return ComputationalStatisticsProblem(
                kind="z_scores",
                raw_query=raw,
                data={"data": self._extract_vector_after(q, "data")},
            ).__dict__

        if self._mentions(q, "covariance"):
            return ComputationalStatisticsProblem(
                kind="covariance",
                raw_query=raw,
                data={
                    "x": self._extract_vector_after(q, "x"),
                    "y": self._extract_vector_after(q, "y"),
                    "sample": self._extract_bool_after(q, ("sample",), default=True),
                },
            ).__dict__

        if self._mentions(q, "correlation"):
            return ComputationalStatisticsProblem(
                kind="correlation",
                raw_query=raw,
                data={
                    "x": self._extract_vector_after(q, "x"),
                    "y": self._extract_vector_after(q, "y"),
                },
            ).__dict__

        if self._mentions(q, "linear regression"):
            return ComputationalStatisticsProblem(
                kind="linear_regression",
                raw_query=raw,
                data={
                    "x": self._extract_vector_after(q, "x"),
                    "y": self._extract_vector_after(q, "y"),
                },
            ).__dict__

        if self._mentions(q, "mse", "mean squared error"):
            return ComputationalStatisticsProblem(
                kind="mean_squared_error",
                raw_query=raw,
                data={
                    "predictions": self._extract_vector_after(q, "predictions"),
                    "actual": self._extract_vector_after(q, "actual"),
                },
            ).__dict__

        if self._mentions(q, "binomial likelihood"):
            return ComputationalStatisticsProblem(
                kind="binomial_likelihood",
                raw_query=raw,
                data={
                    "successes": int(self._extract_number_after(q, ("successes", "k"))),
                    "trials": int(self._extract_number_after(q, ("trials", "n"))),
                    "p": self._extract_probability_after(q, ("p",)),
                },
            ).__dict__

        if self._mentions(q, "normal log likelihood"):
            return ComputationalStatisticsProblem(
                kind="normal_log_likelihood",
                raw_query=raw,
                data={
                    "data": self._extract_vector_after(q, "data"),
                    "mean": self._extract_number_after(q, ("mean", "mu")),
                    "sd": self._extract_positive_number_after(q, ("sd", "sigma")),
                },
            ).__dict__

        if self._mentions(q, "mle bernoulli"):
            return ComputationalStatisticsProblem(
                kind="mle_bernoulli",
                raw_query=raw,
                data={
                    "successes": int(self._extract_number_after(q, ("successes", "k"))),
                    "trials": int(self._extract_number_after(q, ("trials", "n"))),
                },
            ).__dict__

        if self._mentions(q, "mle normal"):
            return ComputationalStatisticsProblem(
                kind="mle_normal",
                raw_query=raw,
                data={"data": self._extract_vector_after(q, "data")},
            ).__dict__

        if self._mentions(q, "histogram"):
            return ComputationalStatisticsProblem(
                kind="histogram",
                raw_query=raw,
                data={
                    "data": self._extract_vector_after(q, "data"),
                    "bins": int(self._extract_number_after(q, ("bins",))),
                },
            ).__dict__

        if self._mentions(q, "empirical cdf"):
            return ComputationalStatisticsProblem(
                kind="empirical_cdf",
                raw_query=raw,
                data={
                    "data": self._extract_vector_after(q, "data"),
                    "value": self._extract_number_after(q, ("value", "x")),
                },
            ).__dict__

        raise ValueError("Could not parse computational statistics query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)

        handlers = {
            "definition": self._solve_definition,
            "mean": self._solve_mean,
            "variance": self._solve_variance,
            "standard_deviation": self._solve_standard_deviation,
            "z_scores": self._solve_z_scores,
            "covariance": self._solve_covariance,
            "correlation": self._solve_correlation,
            "linear_regression": self._solve_linear_regression,
            "mean_squared_error": self._solve_mse,
            "binomial_likelihood": self._solve_binomial_likelihood,
            "normal_log_likelihood": self._solve_normal_log_likelihood,
            "mle_bernoulli": self._solve_mle_bernoulli,
            "mle_normal": self._solve_mle_normal,
            "histogram": self._solve_histogram,
            "empirical_cdf": self._solve_empirical_cdf,
            "bootstrap_mean_ci": self._solve_bootstrap_mean_ci,
            "monte_carlo_pi": self._solve_monte_carlo_pi,
            "permutation_test_mean_difference": self._solve_permutation_test,
            "train_test_split": self._solve_train_test_split,
        }

        if p.kind not in handlers:
            raise ValueError(f"Unknown computational statistics kind: {p.kind}")

        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)

        if not isinstance(answer, ComputationalStatisticsAnswer):
            return False, 0.0

        try:
            expected = self._expected_value(p)
            key = expected["key"]
            value = expected["value"]
            actual = answer.result[key]

            if isinstance(value, float):
                ok = self._close(actual, value)
            elif isinstance(value, list):
                ok = self._vector_close(actual, value)
            else:
                ok = actual == value

            return ok, answer.confidence if ok else 0.0
        except Exception:
            return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, ComputationalStatisticsAnswer):
            return f"Computational statistics result: {answer}"

        lines = [
            "Computational Statistics Expert Decision",
            "---------------------------------------",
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

    def _solve_definition(self, p: ComputationalStatisticsProblem) -> tuple[ComputationalStatisticsAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("computational_statistics"))
        answer = self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96)
        return answer, [Step("Retrieve definition", topic)]

    def _solve_mean(self, p: ComputationalStatisticsProblem) -> tuple[ComputationalStatisticsAnswer, list[Step]]:
        data = self._validate_data(p.data["data"])
        value = self._mean(data)
        answer = self._answer("mean", "Computed arithmetic mean.", {"mean": value}, 0.99)
        return answer, [Step("Sum data and divide by count", str(value))]

    def _solve_variance(self, p: ComputationalStatisticsProblem) -> tuple[ComputationalStatisticsAnswer, list[Step]]:
        data = self._validate_data(p.data["data"])
        value = self._variance(data, p.data["sample"])
        answer = self._answer("variance", "Computed variance.", {"variance": value, "sample": p.data["sample"]}, 0.99)
        return answer, [Step("Average squared deviations", str(value))]

    def _solve_standard_deviation(self, p: ComputationalStatisticsProblem) -> tuple[ComputationalStatisticsAnswer, list[Step]]:
        data = self._validate_data(p.data["data"])
        variance = self._variance(data, p.data["sample"])
        value = math.sqrt(variance)
        answer = self._answer(
            "standard_deviation",
            "Computed standard deviation.",
            {"standard_deviation": value, "sample": p.data["sample"]},
            0.99,
        )
        return answer, [Step("Take square root of variance", str(value))]

    def _solve_z_scores(self, p: ComputationalStatisticsProblem) -> tuple[ComputationalStatisticsAnswer, list[Step]]:
        data = self._validate_data(p.data["data"])
        mean = self._mean(data)
        sd = math.sqrt(self._variance(data, sample=False))
        if sd <= self.EPSILON:
            raise ValueError("Z-scores require nonzero standard deviation.")

        z_scores = [(x - mean) / sd for x in data]
        answer = self._answer("z_scores", "Computed population z-scores.", {"z_scores": z_scores, "mean": mean, "sd": sd}, 0.99)
        return answer, [Step("Standardize each value", str(z_scores))]

    def _solve_covariance(self, p: ComputationalStatisticsProblem) -> tuple[ComputationalStatisticsAnswer, list[Step]]:
        x = self._validate_data(p.data["x"])
        y = self._validate_data(p.data["y"])
        value = self._covariance(x, y, p.data["sample"])
        answer = self._answer("covariance", "Computed covariance.", {"covariance": value, "sample": p.data["sample"]}, 0.99)
        return answer, [Step("Average paired deviations", str(value))]

    def _solve_correlation(self, p: ComputationalStatisticsProblem) -> tuple[ComputationalStatisticsAnswer, list[Step]]:
        x = self._validate_data(p.data["x"])
        y = self._validate_data(p.data["y"])
        value = self._correlation(x, y)
        answer = self._answer("correlation", "Computed Pearson correlation.", {"correlation": value}, 0.99)
        return answer, [Step("Divide covariance by product of standard deviations", str(value))]

    def _solve_linear_regression(self, p: ComputationalStatisticsProblem) -> tuple[ComputationalStatisticsAnswer, list[Step]]:
        x = self._validate_data(p.data["x"])
        y = self._validate_data(p.data["y"])
        self._require_same_length(x, y)

        x_mean = self._mean(x)
        y_mean = self._mean(y)
        numerator = sum((xi - x_mean) * (yi - y_mean) for xi, yi in zip(x, y))
        denominator = sum((xi - x_mean) ** 2 for xi in x)
        if abs(denominator) <= self.EPSILON:
            raise ValueError("Linear regression requires nonconstant x values.")

        slope = numerator / denominator
        intercept = y_mean - slope * x_mean
        predictions = [intercept + slope * xi for xi in x]
        residuals = [yi - yhat for yi, yhat in zip(y, predictions)]
        mse = self._mean([r * r for r in residuals])

        answer = self._answer(
            "linear_regression",
            "Fit simple linear regression y = intercept + slope*x.",
            {
                "slope": slope,
                "intercept": intercept,
                "predictions": predictions,
                "residuals": residuals,
                "mse": mse,
            },
            0.99,
        )
        return answer, [Step("Compute least-squares slope and intercept", f"slope={slope}, intercept={intercept}")]

    def _solve_mse(self, p: ComputationalStatisticsProblem) -> tuple[ComputationalStatisticsAnswer, list[Step]]:
        predictions = self._validate_data(p.data["predictions"])
        actual = self._validate_data(p.data["actual"])
        self._require_same_length(predictions, actual)
        mse = self._mean([(pred - obs) ** 2 for pred, obs in zip(predictions, actual)])

        answer = self._answer("mean_squared_error", "Computed mean squared error.", {"mse": mse}, 0.99)
        return answer, [Step("Average squared prediction errors", str(mse))]

    def _solve_binomial_likelihood(self, p: ComputationalStatisticsProblem) -> tuple[ComputationalStatisticsAnswer, list[Step]]:
        k = p.data["successes"]
        n = p.data["trials"]
        prob = p.data["p"]

        if not (0 <= k <= n):
            raise ValueError("successes must satisfy 0 <= successes <= trials.")

        likelihood = math.comb(n, k) * (prob**k) * ((1 - prob) ** (n - k))
        log_likelihood = math.log(likelihood) if likelihood > 0 else float("-inf")
        answer = self._answer("binomial_likelihood", "Computed binomial likelihood.", {"likelihood": likelihood, "log_likelihood": log_likelihood}, 0.99)
        return answer, [Step("Use C(n,k)p^k(1-p)^(n-k)", str(likelihood))]

    def _solve_normal_log_likelihood(self, p: ComputationalStatisticsProblem) -> tuple[ComputationalStatisticsAnswer, list[Step]]:
        data = self._validate_data(p.data["data"])
        mean = p.data["mean"]
        sd = self._positive(p.data["sd"], "sd")
        log_likelihood = sum(self._normal_log_pdf(x, mean, sd) for x in data)
        answer = self._answer("normal_log_likelihood", "Computed normal log-likelihood.", {"log_likelihood": log_likelihood}, 0.99)
        return answer, [Step("Sum normal log-density values", str(log_likelihood))]

    def _solve_mle_bernoulli(self, p: ComputationalStatisticsProblem) -> tuple[ComputationalStatisticsAnswer, list[Step]]:
        successes = p.data["successes"]
        trials = self._positive_int(p.data["trials"], "trials")
        if not (0 <= successes <= trials):
            raise ValueError("successes must satisfy 0 <= successes <= trials.")

        p_hat = successes / trials
        answer = self._answer("mle_bernoulli", "Computed Bernoulli/binomial MLE p_hat.", {"p_hat": p_hat}, 0.99)
        return answer, [Step("Use successes/trials", str(p_hat))]

    def _solve_mle_normal(self, p: ComputationalStatisticsProblem) -> tuple[ComputationalStatisticsAnswer, list[Step]]:
        data = self._validate_data(p.data["data"])
        mu_hat = self._mean(data)
        variance_mle = self._variance(data, sample=False)
        sd_mle = math.sqrt(variance_mle)
        answer = self._answer(
            "mle_normal",
            "Computed normal MLE estimates for mean and standard deviation.",
            {"mu_hat": mu_hat, "variance_mle": variance_mle, "sd_mle": sd_mle},
            0.99,
        )
        return answer, [Step("Use sample mean and population variance divisor n", f"mu={mu_hat}, variance={variance_mle}")]

    def _solve_histogram(self, p: ComputationalStatisticsProblem) -> tuple[ComputationalStatisticsAnswer, list[Step]]:
        data = self._validate_data(p.data["data"])
        bins = self._positive_int(p.data["bins"], "bins")
        counts, edges = self._histogram(data, bins)
        answer = self._answer("histogram", "Computed equal-width histogram bin counts.", {"counts": counts, "edges": edges}, 0.97)
        return answer, [Step("Split data range into equal-width bins", str(counts))]

    def _solve_empirical_cdf(self, p: ComputationalStatisticsProblem) -> tuple[ComputationalStatisticsAnswer, list[Step]]:
        data = self._validate_data(p.data["data"])
        value = p.data["value"]
        cdf = sum(x <= value for x in data) / len(data)
        answer = self._answer("empirical_cdf", "Computed empirical CDF at value.", {"cdf": cdf}, 0.99)
        return answer, [Step("Count fraction of data <= value", str(cdf))]

    def _solve_bootstrap_mean_ci(self, p: ComputationalStatisticsProblem) -> tuple[ComputationalStatisticsAnswer, list[Step]]:
        data = self._validate_data(p.data["data"])
        samples = self._positive_int(p.data["samples"], "samples")
        confidence = p.data["confidence"]
        seed = p.data["seed"]

        rng = random.Random(seed)
        bootstrap_means = []
        for _ in range(samples):
            resample = [rng.choice(data) for _ in data]
            bootstrap_means.append(self._mean(resample))

        alpha = 1 - confidence
        lower = self._quantile(bootstrap_means, alpha / 2)
        upper = self._quantile(bootstrap_means, 1 - alpha / 2)

        answer = self._answer(
            "bootstrap_mean_ci",
            "Computed percentile bootstrap confidence interval for the mean.",
            {"mean": self._mean(data), "lower": lower, "upper": upper, "samples": samples, "confidence": confidence},
            0.93,
        )
        return answer, [Step("Resample with replacement and take percentile interval", f"[{lower}, {upper}]")]

    def _solve_monte_carlo_pi(self, p: ComputationalStatisticsProblem) -> tuple[ComputationalStatisticsAnswer, list[Step]]:
        samples = self._positive_int(p.data["samples"], "samples")
        seed = p.data["seed"]
        rng = random.Random(seed)
        inside = 0

        for _ in range(samples):
            x = rng.random()
            y = rng.random()
            if x * x + y * y <= 1:
                inside += 1

        pi_estimate = 4 * inside / samples
        answer = self._answer(
            "monte_carlo_pi",
            "Estimated pi using Monte Carlo quarter-circle sampling.",
            {"pi_estimate": pi_estimate, "inside": inside, "samples": samples},
            0.92,
        )
        return answer, [Step("Estimate area ratio of quarter circle", str(pi_estimate))]

    def _solve_permutation_test(self, p: ComputationalStatisticsProblem) -> tuple[ComputationalStatisticsAnswer, list[Step]]:
        group1 = self._validate_data(p.data["group1"])
        group2 = self._validate_data(p.data["group2"])
        permutations = self._positive_int(p.data["permutations"], "permutations")
        seed = p.data["seed"]

        observed = abs(self._mean(group1) - self._mean(group2))
        combined = group1 + group2
        n1 = len(group1)
        rng = random.Random(seed)
        extreme = 0

        for _ in range(permutations):
            shuffled = combined[:]
            rng.shuffle(shuffled)
            diff = abs(self._mean(shuffled[:n1]) - self._mean(shuffled[n1:]))
            if diff >= observed:
                extreme += 1

        p_value = (extreme + 1) / (permutations + 1)
        answer = self._answer(
            "permutation_test_mean_difference",
            "Computed approximate permutation-test p-value for mean difference.",
            {"observed_difference": observed, "p_value": p_value, "permutations": permutations},
            0.90,
        )
        return answer, [Step("Shuffle labels and compare mean differences", str(p_value))]

    def _solve_train_test_split(self, p: ComputationalStatisticsProblem) -> tuple[ComputationalStatisticsAnswer, list[Step]]:
        data = self._validate_data(p.data["data"])
        test_fraction = p.data["test_fraction"]
        seed = p.data["seed"]
        rng = random.Random(seed)

        shuffled = data[:]
        rng.shuffle(shuffled)
        test_count = max(1, round(len(data) * test_fraction))
        test = shuffled[:test_count]
        train = shuffled[test_count:]

        answer = self._answer(
            "train_test_split",
            "Split data into train and test subsets.",
            {"train": train, "test": test, "train_size": len(train), "test_size": len(test)},
            0.96,
        )
        return answer, [Step("Shuffle with seed and split by test fraction", f"train={len(train)}, test={len(test)}")]

    def _expected_value(self, p: ComputationalStatisticsProblem) -> dict[str, Any]:
        d = p.data

        if p.kind == "mean":
            return {"key": "mean", "value": self._mean(d["data"])}

        if p.kind == "variance":
            return {"key": "variance", "value": self._variance(d["data"], d["sample"])}

        if p.kind == "standard_deviation":
            return {"key": "standard_deviation", "value": math.sqrt(self._variance(d["data"], d["sample"]))}

        if p.kind == "covariance":
            return {"key": "covariance", "value": self._covariance(d["x"], d["y"], d["sample"]) }

        if p.kind == "correlation":
            return {"key": "correlation", "value": self._correlation(d["x"], d["y"]) }

        if p.kind == "mean_squared_error":
            return {"key": "mse", "value": self._mean([(p1 - a1) ** 2 for p1, a1 in zip(d["predictions"], d["actual"])])}

        if p.kind == "mle_bernoulli":
            return {"key": "p_hat", "value": d["successes"] / d["trials"]}

        if p.kind == "mle_normal":
            return {"key": "mu_hat", "value": self._mean(d["data"])}

        if p.kind == "empirical_cdf":
            return {"key": "cdf", "value": sum(x <= d["value"] for x in d["data"]) / len(d["data"])}

        raise ValueError(f"No verification expected value for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> ComputationalStatisticsAnswer:
        return ComputationalStatisticsAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Data are numeric and finite.",
                "Bootstrap, Monte Carlo, and permutation methods use pseudo-random simulation with optional seed.",
                "Regression is ordinary least squares for one predictor.",
                "Likelihood functions assume the stated distributional model.",
                "This module provides statistical computation, not causal proof by itself.",
            ],
            checks=["Result is recomputed independently during verification where deterministic."],
            confidence=confidence,
            next_steps=["Ask for robust estimators, GLMs, MCMC, EM algorithm, kernel density estimation, or cross-validation."],
        )

    def _coerce(self, problem: dict[str, Any]) -> ComputationalStatisticsProblem:
        if isinstance(problem, ComputationalStatisticsProblem):
            return problem
        return ComputationalStatisticsProblem(
            kind=problem["kind"],
            raw_query=problem["raw_query"],
            data=problem.get("data", {}),
        )

    @staticmethod
    def _validate_data(data: list[float]) -> list[float]:
        if not data:
            raise ValueError("Data cannot be empty.")
        return [float(x) for x in data]

    @staticmethod
    def _require_same_length(x: list[float], y: list[float]) -> None:
        if len(x) != len(y):
            raise ValueError("Vectors must have the same length.")
        if not x:
            raise ValueError("Vectors cannot be empty.")

    @classmethod
    def _mean(cls, data: list[float]) -> float:
        return sum(data) / len(data)

    @classmethod
    def _variance(cls, data: list[float], sample: bool = True) -> float:
        if sample and len(data) < 2:
            raise ValueError("Sample variance requires at least two values.")
        mean = cls._mean(data)
        denominator = len(data) - 1 if sample else len(data)
        return sum((x - mean) ** 2 for x in data) / denominator

    @classmethod
    def _covariance(cls, x: list[float], y: list[float], sample: bool = True) -> float:
        cls._require_same_length(x, y)
        if sample and len(x) < 2:
            raise ValueError("Sample covariance requires at least two paired values.")

        x_mean = cls._mean(x)
        y_mean = cls._mean(y)
        denominator = len(x) - 1 if sample else len(x)
        return sum((xi - x_mean) * (yi - y_mean) for xi, yi in zip(x, y)) / denominator

    @classmethod
    def _correlation(cls, x: list[float], y: list[float]) -> float:
        cls._require_same_length(x, y)
        cov = cls._covariance(x, y, sample=False)
        sx = math.sqrt(cls._variance(x, sample=False))
        sy = math.sqrt(cls._variance(y, sample=False))

        if sx <= cls.EPSILON or sy <= cls.EPSILON:
            raise ValueError("Correlation requires nonzero variance in both vectors.")

        return cov / (sx * sy)

    @staticmethod
    def _normal_log_pdf(x: float, mean: float, sd: float) -> float:
        return -0.5 * math.log(2 * math.pi * sd * sd) - ((x - mean) ** 2) / (2 * sd * sd)

    @staticmethod
    def _histogram(data: list[float], bins: int) -> tuple[list[int], list[float]]:
        minimum = min(data)
        maximum = max(data)

        if math.isclose(minimum, maximum):
            return [len(data)] + [0] * (bins - 1), [minimum + i for i in range(bins + 1)]

        width = (maximum - minimum) / bins
        counts = [0] * bins
        edges = [minimum + i * width for i in range(bins + 1)]

        for value in data:
            index = int((value - minimum) / width)
            if index == bins:
                index = bins - 1
            counts[index] += 1

        return counts, edges

    @staticmethod
    def _quantile(values: list[float], q: float) -> float:
        sorted_values = sorted(values)
        if not sorted_values:
            raise ValueError("Cannot compute quantile of empty list.")
        if q <= 0:
            return sorted_values[0]
        if q >= 1:
            return sorted_values[-1]

        position = q * (len(sorted_values) - 1)
        lower = math.floor(position)
        upper = math.ceil(position)

        if lower == upper:
            return sorted_values[lower]

        weight = position - lower
        return sorted_values[lower] * (1 - weight) + sorted_values[upper] * weight

    @staticmethod
    def _positive(value: float, name: str) -> float:
        if value <= 0:
            raise ValueError(f"{name} must be positive.")
        return value

    @staticmethod
    def _positive_int(value: int, name: str) -> int:
        value = int(value)
        if value <= 0:
            raise ValueError(f"{name} must be positive.")
        return value

    @staticmethod
    def _probability(value: float, name: str) -> float:
        if value < 0 or value > 1:
            raise ValueError(f"{name} must be between 0 and 1.")
        return value

    @classmethod
    def _extract_probability_after(cls, query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if value > 1 and value <= 100:
            value = value / 100.0
        return cls._probability(value, anchors[0])

    @classmethod
    def _extract_positive_number_after(cls, query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        return cls._positive(value, anchors[0])

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(
            query.lower()
            .strip()
            .replace("computational-statistics", "computational statistics")
            .replace("train/test", "train test")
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

    @staticmethod
    def _extract_vector_after(query: str, phrase: str) -> list[float]:
        idx = query.find(phrase)
        if idx == -1:
            raise ValueError(f"Could not find vector phrase: {phrase}")

        body = query[idx + len(phrase) :]
        body = re.split(
            r"\s+data\s+|\s+x\s+|\s+y\s+|\s+predictions\s+|\s+actual\s+|\s+group1\s+|\s+group2\s+|"
            r"\s+sample\s+|\s+samples\s+|\s+confidence\s+|\s+seed\s+|\s+bins\s+|\s+value\s+|"
            r"\s+mean\s+|\s+sd\s+|\s+permutations\s+|\s+test fraction\s+",
            body,
            maxsplit=1,
        )

        numbers = [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", body[0])]
        if not numbers:
            raise ValueError(f"No numeric vector found after {phrase}.")

        return numbers

    @staticmethod
    def _extract_bool_after(query: str, anchors: tuple[str, ...], default: bool = True) -> bool:
        for anchor in anchors:
            pattern = rf"\b{re.escape(anchor)}\b\s+(true|false|yes|no|1|0)"
            match = re.search(pattern, query)
            if match:
                return match.group(1) in {"true", "yes", "1"}
        return default

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "computational statistics": "computational_statistics",
            "bootstrap": "bootstrap",
            "monte carlo": "monte_carlo",
            "likelihood": "likelihood",
            "log likelihood": "log_likelihood",
            "mle": "maximum_likelihood_estimation",
            "regression": "regression",
            "correlation": "correlation",
            "covariance": "covariance",
            "histogram": "histogram",
            "empirical cdf": "empirical_distribution",
            "permutation test": "permutation_test",
            "train test": "train_test_split",
            "resampling": "resampling",
        }

        for key, value in mapping.items():
            if key in query:
                return value

        return "computational_statistics"

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-9) -> bool:
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)

    @classmethod
    def _vector_close(cls, actual: list[float], expected: list[float], tol: float = 1e-9) -> bool:
        return len(actual) == len(expected) and all(cls._close(a, b, tol=tol) for a, b in zip(actual, expected))
