"""Estimation Theory Expert Agent.

Complete estimation-theory reasoning subsystem.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class EstimationTheoryProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class EstimationTheoryAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class EstimationTheoryExpert(ExpertModule):
    name = "estimation_theory"
    description = (
        "Estimation theory expert for estimators, bias, variance, MSE, standard error, "
        "confidence intervals, MLE, method of moments, Fisher information, Cramer-Rao lower bounds, "
        "Bayesian Beta-Bernoulli estimation, weighted estimators, and scalar Kalman updates."
    )

    EPSILON = 1e-12

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define estimation theory",
            "define estimator bias",
            "bias expected_estimator 10 true_parameter 8",
            "variance estimates 1 2 3 4",
            "mse bias 2 variance 5",
            "sample mean values 1 2 3 4",
            "sample variance values 1 2 3 4",
            "standard error sigma 10 n 25",
            "confidence interval estimate 50 se 2 critical 1.96",
            "gaussian mle mean values 1 2 3 4",
            "gaussian mle variance values 1 2 3 4",
            "bernoulli mle successes 7 trials 10",
            "poisson mle counts 2 3 4 1",
            "method moments mean values 1 2 3 4",
            "fisher normal mean n 25 sigma 2",
            "crlb normal mean n 25 sigma 2",
            "fisher bernoulli n 10 p 0.5",
            "crlb bernoulli n 10 p 0.5",
            "beta bernoulli posterior alpha 2 beta 3 successes 7 failures 3",
            "beta bernoulli posterior mean alpha 2 beta 3 successes 7 failures 3",
            "beta bernoulli map alpha 2 beta 3 successes 7 failures 3",
            "weighted mean values 10 20 30 weights 0.2 0.3 0.5",
            "kalman predict mean 10 variance 2 process_variance 0.5",
            "kalman update prior_mean 10 prior_variance 2 measurement 12 measurement_variance 1",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "estimation theory",
            "estimator bias",
            "bias expected_estimator",
            "variance estimates",
            "mse",
            "sample mean",
            "sample variance",
            "standard error",
            "confidence interval",
            "gaussian mle",
            "bernoulli mle",
            "poisson mle",
            "method moments",
            "fisher",
            "crlb",
            "beta bernoulli",
            "weighted mean",
            "kalman predict",
            "kalman update",
        )
        return 0.95 if any(term in q for term in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "bias expected_estimator"):
            return self._mk(
                "bias",
                raw,
                {
                    "expected_estimator": self._extract_number_after(q, ("expected_estimator", "expected")),
                    "true_parameter": self._extract_number_after(q, ("true_parameter", "true")),
                },
            )
        if self._mentions(q, "variance estimates"):
            return self._mk(
                "estimator_variance_from_estimates",
                raw,
                {"estimates": self._extract_vector_after(q, "estimates")},
            )
        if self._mentions(q, "mse"):
            return self._mk(
                "mean_squared_error_from_bias_variance",
                raw,
                {
                    "bias": self._extract_number_after(q, ("bias",)),
                    "variance": self._extract_nonnegative_number_after(q, ("variance",)),
                },
            )
        if self._mentions(q, "sample mean"):
            return self._mk("sample_mean", raw, {"values": self._extract_vector_after(q, "values")})
        if self._mentions(q, "sample variance"):
            return self._mk("sample_variance_unbiased", raw, {"values": self._extract_vector_after(q, "values")})
        if self._mentions(q, "standard error"):
            return self._mk(
                "standard_error",
                raw,
                {
                    "sigma": self._extract_nonnegative_number_after(q, ("sigma", "sd")),
                    "n": int(self._extract_positive_number_after(q, ("n",))),
                },
            )
        if self._mentions(q, "confidence interval"):
            return self._mk(
                "confidence_interval",
                raw,
                {
                    "estimate": self._extract_number_after(q, ("estimate",)),
                    "se": self._extract_nonnegative_number_after(q, ("se", "standard_error")),
                    "critical": self._extract_nonnegative_number_after(q, ("critical", "z")),
                },
            )
        if self._mentions(q, "gaussian mle mean"):
            return self._mk("gaussian_mle_mean", raw, {"values": self._extract_vector_after(q, "values")})
        if self._mentions(q, "gaussian mle variance"):
            return self._mk("gaussian_mle_variance", raw, {"values": self._extract_vector_after(q, "values")})
        if self._mentions(q, "bernoulli mle"):
            return self._mk(
                "bernoulli_mle",
                raw,
                {
                    "successes": int(self._extract_nonnegative_number_after(q, ("successes",))),
                    "trials": int(self._extract_positive_number_after(q, ("trials", "n"))),
                },
            )
        if self._mentions(q, "poisson mle"):
            return self._mk("poisson_mle", raw, {"counts": self._extract_vector_after(q, "counts")})
        if self._mentions(q, "method moments mean"):
            return self._mk("method_of_moments_mean", raw, {"values": self._extract_vector_after(q, "values")})
        if self._mentions(q, "fisher normal mean"):
            return self._mk(
                "fisher_information_normal_mean",
                raw,
                {
                    "n": int(self._extract_positive_number_after(q, ("n",))),
                    "sigma": self._extract_positive_number_after(q, ("sigma", "sd")),
                },
            )
        if self._mentions(q, "crlb normal mean"):
            return self._mk(
                "crlb_normal_mean",
                raw,
                {
                    "n": int(self._extract_positive_number_after(q, ("n",))),
                    "sigma": self._extract_positive_number_after(q, ("sigma", "sd")),
                },
            )
        if self._mentions(q, "fisher bernoulli"):
            return self._mk(
                "fisher_information_bernoulli",
                raw,
                {
                    "n": int(self._extract_positive_number_after(q, ("n",))),
                    "p": self._extract_probability_open_after(q, ("p",)),
                },
            )
        if self._mentions(q, "crlb bernoulli"):
            return self._mk(
                "crlb_bernoulli",
                raw,
                {
                    "n": int(self._extract_positive_number_after(q, ("n",))),
                    "p": self._extract_probability_open_after(q, ("p",)),
                },
            )
        if self._mentions(q, "beta bernoulli posterior mean"):
            return self._mk("beta_bernoulli_posterior_mean", raw, self._extract_beta_bernoulli(q))
        if self._mentions(q, "beta bernoulli map"):
            return self._mk("beta_bernoulli_map", raw, self._extract_beta_bernoulli(q))
        if self._mentions(q, "beta bernoulli posterior"):
            return self._mk("beta_bernoulli_posterior", raw, self._extract_beta_bernoulli(q))
        if self._mentions(q, "weighted mean"):
            return self._mk(
                "weighted_mean",
                raw,
                {
                    "values": self._extract_vector_after(q, "values"),
                    "weights": self._extract_vector_after(q, "weights"),
                },
            )
        if self._mentions(q, "kalman predict"):
            return self._mk(
                "kalman_scalar_predict",
                raw,
                {
                    "mean": self._extract_number_after(q, ("mean",)),
                    "variance": self._extract_nonnegative_number_after(q, ("variance",)),
                    "process_variance": self._extract_nonnegative_number_after(q, ("process_variance", "q")),
                },
            )
        if self._mentions(q, "kalman update"):
            return self._mk(
                "kalman_scalar_update",
                raw,
                {
                    "prior_mean": self._extract_number_after(q, ("prior_mean",)),
                    "prior_variance": self._extract_nonnegative_number_after(q, ("prior_variance",)),
                    "measurement": self._extract_number_after(q, ("measurement", "z")),
                    "measurement_variance": self._extract_positive_number_after(q, ("measurement_variance", "r")),
                },
            )
        if self._mentions(q, "define", "what is", "explain"):
            return self._mk("definition", raw, {"topic": self._detect_topic(q)})

        raise ValueError("Could not parse estimation theory query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)

        handlers = {
            "definition": self._solve_definition,
            "bias": self._solve_bias,
            "estimator_variance_from_estimates": self._solve_estimator_variance_from_estimates,
            "mean_squared_error_from_bias_variance": self._solve_mse_from_bias_variance,
            "sample_mean": self._solve_sample_mean,
            "sample_variance_unbiased": self._solve_sample_variance_unbiased,
            "standard_error": self._solve_standard_error,
            "confidence_interval": self._solve_confidence_interval,
            "gaussian_mle_mean": self._solve_gaussian_mle_mean,
            "gaussian_mle_variance": self._solve_gaussian_mle_variance,
            "bernoulli_mle": self._solve_bernoulli_mle,
            "poisson_mle": self._solve_poisson_mle,
            "method_of_moments_mean": self._solve_method_of_moments_mean,
            "fisher_information_normal_mean": self._solve_fisher_information_normal_mean,
            "crlb_normal_mean": self._solve_crlb_normal_mean,
            "fisher_information_bernoulli": self._solve_fisher_information_bernoulli,
            "crlb_bernoulli": self._solve_crlb_bernoulli,
            "beta_bernoulli_posterior": self._solve_beta_bernoulli_posterior,
            "beta_bernoulli_posterior_mean": self._solve_beta_bernoulli_posterior_mean,
            "beta_bernoulli_map": self._solve_beta_bernoulli_map,
            "weighted_mean": self._solve_weighted_mean,
            "kalman_scalar_predict": self._solve_kalman_scalar_predict,
            "kalman_scalar_update": self._solve_kalman_scalar_update,
        }

        if p.kind not in handlers:
            raise ValueError(f"Unknown estimation theory kind: {p.kind}")

        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)

        if not isinstance(answer, EstimationTheoryAnswer):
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
        if not isinstance(answer, EstimationTheoryAnswer):
            return f"Estimation theory result: {answer}"

        lines = [
            "Estimation Theory Expert Decision",
            "---------------------------------",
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
        return notes_for(self._coerce(problem).kind)

    def _solve_definition(self, p: EstimationTheoryProblem) -> tuple[EstimationTheoryAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("estimation_theory"))
        answer = self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96)
        return answer, [Step("Retrieve definition", topic)]

    def _solve_bias(self, p: EstimationTheoryProblem) -> tuple[EstimationTheoryAnswer, list[Step]]:
        bias = p.data["expected_estimator"] - p.data["true_parameter"]
        answer = self._answer("bias", "Computed estimator bias.", {"bias": bias}, 0.99)
        return answer, [Step("Use Bias(theta_hat)=E[theta_hat]-theta", str(bias))]

    def _solve_estimator_variance_from_estimates(
        self, p: EstimationTheoryProblem
    ) -> tuple[EstimationTheoryAnswer, list[Step]]:
        variance = self._sample_variance(p.data["estimates"])
        answer = self._answer(
            "estimator_variance_from_estimates",
            "Computed sample variance of estimator realizations.",
            {"variance": variance},
            0.99,
        )
        return answer, [Step("Use unbiased sample variance over estimator realizations", str(variance))]

    def _solve_mse_from_bias_variance(self, p: EstimationTheoryProblem) -> tuple[EstimationTheoryAnswer, list[Step]]:
        mse = p.data["variance"] + p.data["bias"] ** 2
        answer = self._answer(
            "mean_squared_error",
            "Computed MSE from bias-variance decomposition.",
            {"mse": mse},
            0.99,
        )
        return answer, [Step("Use MSE=Var(theta_hat)+Bias(theta_hat)^2", str(mse))]

    def _solve_sample_mean(self, p: EstimationTheoryProblem) -> tuple[EstimationTheoryAnswer, list[Step]]:
        mean = self._mean(p.data["values"])
        answer = self._answer("sample_mean", "Computed sample mean estimator.", {"mean": mean}, 0.99)
        return answer, [Step("Use xbar=sum(x_i)/n", str(mean))]

    def _solve_sample_variance_unbiased(
        self, p: EstimationTheoryProblem
    ) -> tuple[EstimationTheoryAnswer, list[Step]]:
        variance = self._sample_variance(p.data["values"])
        answer = self._answer("sample_variance_unbiased", "Computed unbiased sample variance.", {"variance": variance}, 0.99)
        return answer, [Step("Use sum((x_i-xbar)^2)/(n-1)", str(variance))]

    def _solve_standard_error(self, p: EstimationTheoryProblem) -> tuple[EstimationTheoryAnswer, list[Step]]:
        se = p.data["sigma"] / math.sqrt(p.data["n"])
        answer = self._answer("standard_error", "Computed standard error of sample mean.", {"se": se}, 0.99)
        return answer, [Step("Use SE=sigma/sqrt(n)", str(se))]

    def _solve_confidence_interval(self, p: EstimationTheoryProblem) -> tuple[EstimationTheoryAnswer, list[Step]]:
        margin = p.data["critical"] * p.data["se"]
        lower = p.data["estimate"] - margin
        upper = p.data["estimate"] + margin
        answer = self._answer(
            "confidence_interval",
            "Computed symmetric confidence interval.",
            {"lower": lower, "upper": upper, "margin": margin},
            0.99,
        )
        return answer, [Step("Use estimate +/- critical*SE", f"[{lower}, {upper}]")]

    def _solve_gaussian_mle_mean(self, p: EstimationTheoryProblem) -> tuple[EstimationTheoryAnswer, list[Step]]:
        mean = self._mean(p.data["values"])
        answer = self._answer("gaussian_mle_mean", "Computed Gaussian MLE for mean.", {"mean_mle": mean}, 0.99)
        return answer, [Step("For Gaussian with unknown mean, MLE mu is sample mean", str(mean))]

    def _solve_gaussian_mle_variance(
        self, p: EstimationTheoryProblem
    ) -> tuple[EstimationTheoryAnswer, list[Step]]:
        values = p.data["values"]
        mean = self._mean(values)
        variance = sum((x - mean) ** 2 for x in values) / len(values)
        answer = self._answer(
            "gaussian_mle_variance",
            "Computed Gaussian MLE for variance.",
            {"variance_mle": variance},
            0.99,
        )
        return answer, [Step("Gaussian MLE variance divides by n, not n-1", str(variance))]

    def _solve_bernoulli_mle(self, p: EstimationTheoryProblem) -> tuple[EstimationTheoryAnswer, list[Step]]:
        if p.data["successes"] > p.data["trials"]:
            raise ValueError("Successes cannot exceed trials.")
        estimate = p.data["successes"] / p.data["trials"]
        answer = self._answer("bernoulli_mle", "Computed Bernoulli MLE for p.", {"p_mle": estimate}, 0.99)
        return answer, [Step("Use p_hat=successes/trials", str(estimate))]

    def _solve_poisson_mle(self, p: EstimationTheoryProblem) -> tuple[EstimationTheoryAnswer, list[Step]]:
        counts = p.data["counts"]
        if any(x < 0 for x in counts):
            raise ValueError("Poisson counts must be nonnegative.")
        estimate = self._mean(counts)
        answer = self._answer("poisson_mle", "Computed Poisson MLE for lambda.", {"lambda_mle": estimate}, 0.99)
        return answer, [Step("Poisson MLE lambda is sample mean", str(estimate))]

    def _solve_method_of_moments_mean(
        self, p: EstimationTheoryProblem
    ) -> tuple[EstimationTheoryAnswer, list[Step]]:
        mean = self._mean(p.data["values"])
        answer = self._answer(
            "method_of_moments_mean",
            "Computed first-moment method-of-moments estimate.",
            {"moment_estimate": mean},
            0.99,
        )
        return answer, [Step("Match theoretical first moment to sample mean", str(mean))]

    def _solve_fisher_information_normal_mean(
        self, p: EstimationTheoryProblem
    ) -> tuple[EstimationTheoryAnswer, list[Step]]:
        info = p.data["n"] / (p.data["sigma"] ** 2)
        answer = self._answer(
            "fisher_information_normal_mean",
            "Computed Fisher information for normal mean with known sigma.",
            {"information": info},
            0.99,
        )
        return answer, [Step("Use I(mu)=n/sigma^2", str(info))]

    def _solve_crlb_normal_mean(self, p: EstimationTheoryProblem) -> tuple[EstimationTheoryAnswer, list[Step]]:
        bound = (p.data["sigma"] ** 2) / p.data["n"]
        answer = self._answer(
            "crlb_normal_mean",
            "Computed Cramer-Rao lower bound for unbiased normal-mean estimators.",
            {"crlb": bound},
            0.99,
        )
        return answer, [Step("CRLB=1/I=sigma^2/n", str(bound))]

    def _solve_fisher_information_bernoulli(
        self, p: EstimationTheoryProblem
    ) -> tuple[EstimationTheoryAnswer, list[Step]]:
        info = p.data["n"] / (p.data["p"] * (1 - p.data["p"]))
        answer = self._answer(
            "fisher_information_bernoulli",
            "Computed Fisher information for Bernoulli p.",
            {"information": info},
            0.99,
        )
        return answer, [Step("Use I(p)=n/[p(1-p)]", str(info))]

    def _solve_crlb_bernoulli(self, p: EstimationTheoryProblem) -> tuple[EstimationTheoryAnswer, list[Step]]:
        bound = p.data["p"] * (1 - p.data["p"]) / p.data["n"]
        answer = self._answer("crlb_bernoulli", "Computed Cramer-Rao lower bound for Bernoulli p.", {"crlb": bound}, 0.99)
        return answer, [Step("CRLB=1/I=p(1-p)/n", str(bound))]

    def _solve_beta_bernoulli_posterior(
        self, p: EstimationTheoryProblem
    ) -> tuple[EstimationTheoryAnswer, list[Step]]:
        alpha_post = p.data["alpha"] + p.data["successes"]
        beta_post = p.data["beta"] + p.data["failures"]
        answer = self._answer(
            "beta_bernoulli_posterior",
            "Computed Beta-Bernoulli posterior parameters.",
            {"alpha_posterior": alpha_post, "beta_posterior": beta_post},
            0.99,
        )
        return answer, [Step("Use Beta(alpha+s, beta+f)", str(answer.result))]

    def _solve_beta_bernoulli_posterior_mean(
        self, p: EstimationTheoryProblem
    ) -> tuple[EstimationTheoryAnswer, list[Step]]:
        alpha_post = p.data["alpha"] + p.data["successes"]
        beta_post = p.data["beta"] + p.data["failures"]
        mean = alpha_post / (alpha_post + beta_post)
        answer = self._answer("beta_bernoulli_posterior_mean", "Computed Beta posterior mean.", {"posterior_mean": mean}, 0.99)
        return answer, [Step("Use alpha_post/(alpha_post+beta_post)", str(mean))]

    def _solve_beta_bernoulli_map(self, p: EstimationTheoryProblem) -> tuple[EstimationTheoryAnswer, list[Step]]:
        alpha_post = p.data["alpha"] + p.data["successes"]
        beta_post = p.data["beta"] + p.data["failures"]

        if alpha_post > 1 and beta_post > 1:
            map_estimate = (alpha_post - 1) / (alpha_post + beta_post - 2)
        elif alpha_post <= 1 and beta_post > 1:
            map_estimate = 0.0
        elif alpha_post > 1 and beta_post <= 1:
            map_estimate = 1.0
        else:
            map_estimate = 0.5

        answer = self._answer("beta_bernoulli_map", "Computed Beta posterior MAP estimate.", {"map": map_estimate}, 0.97)
        return answer, [Step("For Beta(a,b), interior MAP is (a-1)/(a+b-2) when a,b>1", str(map_estimate))]

    def _solve_weighted_mean(self, p: EstimationTheoryProblem) -> tuple[EstimationTheoryAnswer, list[Step]]:
        values = p.data["values"]
        weights = p.data["weights"]
        if len(values) != len(weights):
            raise ValueError("Values and weights must have same length.")
        if any(w < 0 for w in weights):
            raise ValueError("Weights must be nonnegative.")
        total = sum(weights)
        if total < self.EPSILON:
            raise ValueError("Weights must sum to a positive value.")

        weighted = sum(v * w for v, w in zip(values, weights)) / total
        answer = self._answer("weighted_mean", "Computed weighted mean estimator.", {"weighted_mean": weighted}, 0.99)
        return answer, [Step("Use sum(w_i*x_i)/sum(w_i)", str(weighted))]

    def _solve_kalman_scalar_predict(self, p: EstimationTheoryProblem) -> tuple[EstimationTheoryAnswer, list[Step]]:
        predicted_mean = p.data["mean"]
        predicted_variance = p.data["variance"] + p.data["process_variance"]
        answer = self._answer(
            "kalman_scalar_predict",
            "Computed scalar Kalman prediction with identity transition.",
            {"predicted_mean": predicted_mean, "predicted_variance": predicted_variance},
            0.98,
        )
        return answer, [Step("Identity predict: mean unchanged, variance += process variance", str(answer.result))]

    def _solve_kalman_scalar_update(self, p: EstimationTheoryProblem) -> tuple[EstimationTheoryAnswer, list[Step]]:
        prior_variance = p.data["prior_variance"]
        measurement_variance = p.data["measurement_variance"]
        denominator = prior_variance + measurement_variance
        if denominator < self.EPSILON:
            raise ValueError("prior_variance + measurement_variance must be positive.")

        kalman_gain = prior_variance / denominator
        posterior_mean = p.data["prior_mean"] + kalman_gain * (p.data["measurement"] - p.data["prior_mean"])
        posterior_variance = (1 - kalman_gain) * prior_variance
        answer = self._answer(
            "kalman_scalar_update",
            "Computed scalar Kalman measurement update.",
            {
                "kalman_gain": kalman_gain,
                "posterior_mean": posterior_mean,
                "posterior_variance": posterior_variance,
            },
            0.98,
        )
        return answer, [Step("Use K=P/(P+R), then update mean and variance", str(answer.result))]

    def _expected_value(self, p: EstimationTheoryProblem) -> dict[str, Any]:
        d = p.data

        if p.kind == "bias":
            return {"key": "bias", "value": d["expected_estimator"] - d["true_parameter"]}
        if p.kind == "estimator_variance_from_estimates":
            return {"key": "variance", "value": self._sample_variance(d["estimates"])}
        if p.kind == "mean_squared_error_from_bias_variance":
            return {"key": "mse", "value": d["variance"] + d["bias"] ** 2}
        if p.kind == "sample_mean":
            return {"key": "mean", "value": self._mean(d["values"])}
        if p.kind == "sample_variance_unbiased":
            return {"key": "variance", "value": self._sample_variance(d["values"])}
        if p.kind == "standard_error":
            return {"key": "se", "value": d["sigma"] / math.sqrt(d["n"])}
        if p.kind == "confidence_interval":
            return {"key": "lower", "value": d["estimate"] - d["critical"] * d["se"]}
        if p.kind == "gaussian_mle_mean":
            return {"key": "mean_mle", "value": self._mean(d["values"])}
        if p.kind == "gaussian_mle_variance":
            m = self._mean(d["values"])
            return {"key": "variance_mle", "value": sum((x - m) ** 2 for x in d["values"]) / len(d["values"])}
        if p.kind == "bernoulli_mle":
            return {"key": "p_mle", "value": d["successes"] / d["trials"]}
        if p.kind == "poisson_mle":
            return {"key": "lambda_mle", "value": self._mean(d["counts"])}
        if p.kind == "method_of_moments_mean":
            return {"key": "moment_estimate", "value": self._mean(d["values"])}
        if p.kind == "fisher_information_normal_mean":
            return {"key": "information", "value": d["n"] / (d["sigma"] ** 2)}
        if p.kind == "crlb_normal_mean":
            return {"key": "crlb", "value": d["sigma"] ** 2 / d["n"]}
        if p.kind == "fisher_information_bernoulli":
            return {"key": "information", "value": d["n"] / (d["p"] * (1 - d["p"]))}
        if p.kind == "crlb_bernoulli":
            return {"key": "crlb", "value": d["p"] * (1 - d["p"]) / d["n"]}
        if p.kind == "beta_bernoulli_posterior":
            return {"key": "alpha_posterior", "value": d["alpha"] + d["successes"]}
        if p.kind == "beta_bernoulli_posterior_mean":
            alpha_post = d["alpha"] + d["successes"]
            beta_post = d["beta"] + d["failures"]
            return {"key": "posterior_mean", "value": alpha_post / (alpha_post + beta_post)}
        if p.kind == "beta_bernoulli_map":
            alpha_post = d["alpha"] + d["successes"]
            beta_post = d["beta"] + d["failures"]
            if alpha_post > 1 and beta_post > 1:
                value = (alpha_post - 1) / (alpha_post + beta_post - 2)
            elif alpha_post <= 1 and beta_post > 1:
                value = 0.0
            elif alpha_post > 1 and beta_post <= 1:
                value = 1.0
            else:
                value = 0.5
            return {"key": "map", "value": value}
        if p.kind == "weighted_mean":
            return {
                "key": "weighted_mean",
                "value": sum(v * w for v, w in zip(d["values"], d["weights"])) / sum(d["weights"]),
            }
        if p.kind == "kalman_scalar_predict":
            return {"key": "predicted_variance", "value": d["variance"] + d["process_variance"]}
        if p.kind == "kalman_scalar_update":
            k = d["prior_variance"] / (d["prior_variance"] + d["measurement_variance"])
            return {"key": "kalman_gain", "value": k}

        raise ValueError(f"No verification expected value for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> EstimationTheoryAnswer:
        return EstimationTheoryAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Samples are treated as numeric observations.",
                "Unbiased sample variance divides by n-1.",
                "Gaussian MLE variance divides by n.",
                "Confidence interval helper assumes a supplied critical value.",
                "CRLB statements apply to unbiased estimators under regularity conditions.",
                "Kalman helpers use scalar identity-dynamics baseline formulas.",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=[
                "Ask for multivariate estimation, least squares, BLUE estimators, Kalman filters, "
                "maximum likelihood derivations, Bayesian conjugate priors, MAP/MMSE estimators, or Cramer-Rao proofs."
            ],
        )

    def _coerce(self, problem: dict[str, Any]) -> EstimationTheoryProblem:
        if isinstance(problem, EstimationTheoryProblem):
            return problem
        return EstimationTheoryProblem(
            kind=problem["kind"],
            raw_query=problem["raw_query"],
            data=problem.get("data", {}),
        )

    @staticmethod
    def _mk(kind: str, raw_query: str, data: dict[str, Any]) -> dict[str, Any]:
        return EstimationTheoryProblem(kind=kind, raw_query=raw_query, data=data).__dict__

    @staticmethod
    def _mean(values: list[float]) -> float:
        if not values:
            raise ValueError("Values cannot be empty.")
        return sum(values) / len(values)

    @classmethod
    def _sample_variance(cls, values: list[float]) -> float:
        if len(values) < 2:
            raise ValueError("At least two values are required for sample variance.")
        mu = cls._mean(values)
        return sum((x - mu) ** 2 for x in values) / (len(values) - 1)

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(
            query.lower()
            .strip()
            .replace("estimation-theory", "estimation theory")
            .replace("cramer-rao", "crlb")
            .replace("cramer rao", "crlb")
            .replace("cramér-rao", "crlb")
            .replace("maximum likelihood", "mle")
            .replace("method of moments", "method moments")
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
    def _extract_positive_number_after(
        cls, query: str, anchors: tuple[str, ...], default: float | None = None
    ) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if value <= 0:
            raise ValueError(f"{anchors[0]} must be positive.")
        return value

    @classmethod
    def _extract_nonnegative_number_after(
        cls, query: str, anchors: tuple[str, ...], default: float | None = None
    ) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if value < 0:
            raise ValueError(f"{anchors[0]} must be nonnegative.")
        return value

    @classmethod
    def _extract_probability_open_after(cls, query: str, anchors: tuple[str, ...]) -> float:
        value = cls._extract_number_after(query, anchors)
        if not 0 < value < 1:
            raise ValueError(f"{anchors[0]} must be strictly between 0 and 1.")
        return value

    @staticmethod
    def _extract_vector_after(query: str, phrase: str) -> list[float]:
        idx = query.find(phrase)
        if idx == -1:
            raise ValueError(f"Could not find vector phrase: {phrase}")

        body = query[idx + len(phrase):]
        body = re.split(
            r"\s+weights\s+|\s+values\s+|\s+counts\s+|\s+sigma\s+|\s+n\s+|"
            r"\s+critical\s+|\s+alpha\s+|\s+beta\s+|\s+successes\s+|\s+failures\s+",
            body,
            maxsplit=1,
        )[0]

        values = [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", body)]
        if not values:
            raise ValueError(f"No numeric vector found after {phrase}.")
        return values

    @classmethod
    def _extract_beta_bernoulli(cls, query: str) -> dict[str, float]:
        alpha = cls._extract_positive_number_after(query, ("alpha",))
        beta = cls._extract_positive_number_after(query, ("beta",))
        successes = int(cls._extract_nonnegative_number_after(query, ("successes",)))
        failures = int(cls._extract_nonnegative_number_after(query, ("failures",)))
        return {"alpha": alpha, "beta": beta, "successes": successes, "failures": failures}

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "estimation theory": "estimation_theory",
            "estimator": "estimator",
            "bias": "bias",
            "variance": "variance",
            "mse": "mean_squared_error",
            "standard error": "standard_error",
            "confidence": "confidence_interval",
            "mle": "maximum_likelihood_estimation",
            "method moments": "method_of_moments",
            "fisher": "fisher_information",
            "crlb": "cramer_rao_lower_bound",
            "bayesian": "bayesian_estimation",
            "beta bernoulli": "beta_bernoulli_model",
            "kalman": "kalman_filter",
            "weighted": "weighted_estimator",
        }
        for key, value in mapping.items():
            if key in query:
                return value
        return "estimation_theory"

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-8) -> bool:
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)

    @classmethod
    def _vector_close(cls, actual: list[float], expected: list[float], tol: float = 1e-8) -> bool:
        return len(actual) == len(expected) and all(cls._close(a, b, tol) for a, b in zip(actual, expected))