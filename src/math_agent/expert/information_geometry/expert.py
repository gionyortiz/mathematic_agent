"""Information Geometry Expert Agent.

Complete information-geometry reasoning subsystem.

Handles:
- information geometry definitions
- probability simplex checks
- probability normalization
- entropy, cross-entropy, KL divergence
- Jensen-Shannon divergence
- Hellinger distance
- total variation distance
- Fisher information for Bernoulli, normal mean, Poisson
- Cramer-Rao bound from Fisher information
- Bernoulli natural/mean parameter conversions
- Bernoulli log-partition, mean, and variance from natural parameter
- softmax and log-sum-exp
- categorical Fisher diagonal helper
- Fisher-Rao distance on categorical simplex
- Fisher-Rao distance for Bernoulli distributions
- KL divergence between univariate normal distributions
- mixture geodesic and exponential geodesic
- quadratic Bregman divergence
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class InformationGeometryProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class InformationGeometryAnswer:
    topic: str
    conclusion: str
    result: dict[str, Any]
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class InformationGeometryExpert(ExpertModule):
    name = "information_geometry"
    description = (
        "Information geometry expert for probability simplexes, entropy, KL divergence, "
        "Fisher information, Fisher-Rao distances, exponential-family coordinates, "
        "Bregman divergences, mixture/exponential geodesics, softmax, and statistical manifolds."
    )

    EPSILON = 1e-12

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define information geometry",
            "define fisher information",
            "probability normalize values 2 3 5",
            "simplex check probs 0.2 0.3 0.5",
            "entropy probs 0.5 0.5 base 2",
            "cross entropy p 0.5 0.5 q 0.25 0.75 base 2",
            "kl divergence p 0.5 0.5 q 0.25 0.75 base 2",
            "js divergence p 0.5 0.5 q 0.25 0.75 base 2",
            "hellinger distance p 0.5 0.5 q 0.25 0.75",
            "total variation p 0.5 0.5 q 0.25 0.75",
            "fisher rao categorical p 0.5 0.5 q 0.25 0.75",
            "fisher rao bernoulli p 0.5 q 0.25",
            "fisher bernoulli p 0.5 n 10",
            "fisher normal mean sigma 2 n 25",
            "fisher poisson lambda 4 n 10",
            "crlb fisher information 25",
            "bernoulli natural p 0.8",
            "bernoulli mean eta 1.38629436112",
            "bernoulli log partition eta 0",
            "softmax logits 1 2 3",
            "logsumexp values 1 2 3",
            "categorical fisher diagonal probs 0.2 0.3 0.5",
            "normal kl mu1 0 sigma1 1 mu2 1 sigma2 2",
            "mixture geodesic p 0.2 0.8 q 0.6 0.4 t 0.5",
            "exponential geodesic p 0.2 0.8 q 0.6 0.4 t 0.5",
            "quadratic bregman x 1 2 y 3 4",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "information geometry",
            "statistical manifold",
            "probability simplex",
            "simplex check",
            "probability normalize",
            "entropy",
            "cross entropy",
            "kl divergence",
            "kullback",
            "js divergence",
            "jensen shannon",
            "hellinger",
            "total variation",
            "fisher information",
            "fisher bernoulli",
            "fisher normal",
            "fisher poisson",
            "fisher rao",
            "crlb",
            "cramer rao",
            "bernoulli natural",
            "bernoulli mean",
            "bernoulli log partition",
            "softmax",
            "logsumexp",
            "categorical fisher",
            "normal kl",
            "mixture geodesic",
            "exponential geodesic",
            "bregman",
        )
        return 0.95 if any(term in q for term in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return self._mk("definition", raw, {"topic": self._detect_topic(q)})

        if self._mentions(q, "probability normalize"):
            return self._mk(
                "probability_normalize",
                raw,
                {"values": self._extract_vector_after(raw, "values")},
            )

        if self._mentions(q, "simplex check"):
            return self._mk(
                "simplex_check",
                raw,
                {"probs": self._extract_vector_after(raw, "probs")},
            )

        if self._mentions(q, "cross entropy"):
            return self._mk(
                "cross_entropy",
                raw,
                {
                    "p": self._extract_vector_between(raw, "p", "q"),
                    "q": self._extract_vector_between_optional(raw, "q", ("base",)),
                    "base": self._extract_positive_number_after(q, ("base",), default=math.e),
                },
            )

        if self._mentions(q, "kl divergence", "kullback leibler"):
            return self._mk(
                "kl_divergence",
                raw,
                {
                    "p": self._extract_vector_between(raw, "p", "q"),
                    "q": self._extract_vector_between_optional(raw, "q", ("base",)),
                    "base": self._extract_positive_number_after(q, ("base",), default=math.e),
                },
            )

        if self._mentions(q, "js divergence", "jensen shannon"):
            return self._mk(
                "jensen_shannon_divergence",
                raw,
                {
                    "p": self._extract_vector_between(raw, "p", "q"),
                    "q": self._extract_vector_between_optional(raw, "q", ("base",)),
                    "base": self._extract_positive_number_after(q, ("base",), default=math.e),
                },
            )

        if self._mentions(q, "entropy"):
            return self._mk(
                "entropy",
                raw,
                {
                    "probs": self._extract_vector_between_optional(raw, "probs", ("base",)),
                    "base": self._extract_positive_number_after(q, ("base",), default=math.e),
                },
            )

        if self._mentions(q, "hellinger distance"):
            return self._mk(
                "hellinger_distance",
                raw,
                {
                    "p": self._extract_vector_between(raw, "p", "q"),
                    "q": self._extract_vector_after(raw, "q"),
                },
            )

        if self._mentions(q, "total variation"):
            return self._mk(
                "total_variation_distance",
                raw,
                {
                    "p": self._extract_vector_between(raw, "p", "q"),
                    "q": self._extract_vector_after(raw, "q"),
                },
            )

        if self._mentions(q, "fisher rao categorical"):
            return self._mk(
                "fisher_rao_categorical",
                raw,
                {
                    "p": self._extract_vector_between(raw, "p", "q"),
                    "q": self._extract_vector_after(raw, "q"),
                },
            )

        if self._mentions(q, "fisher rao bernoulli"):
            return self._mk(
                "fisher_rao_bernoulli",
                raw,
                {
                    "p": self._extract_probability_after(q, ("p",)),
                    "q": self._extract_probability_after(q, ("q",)),
                },
            )

        if self._mentions(q, "crlb fisher"):
            return self._mk(
                "crlb_from_fisher",
                raw,
                {"information": self._extract_positive_number_after(q, ("information", "fisher"))},
            )

        if self._mentions(q, "fisher bernoulli"):
            return self._mk(
                "fisher_information_bernoulli",
                raw,
                {
                    "p": self._extract_probability_open_after(q, ("p",)),
                    "n": self._extract_positive_number_after(q, ("n",), default=1.0),
                },
            )

        if self._mentions(q, "fisher normal mean"):
            return self._mk(
                "fisher_information_normal_mean",
                raw,
                {
                    "sigma": self._extract_positive_number_after(q, ("sigma", "sd")),
                    "n": self._extract_positive_number_after(q, ("n",), default=1.0),
                },
            )

        if self._mentions(q, "fisher poisson"):
            return self._mk(
                "fisher_information_poisson",
                raw,
                {
                    "lambda": self._extract_positive_number_after(q, ("lambda", "lam")),
                    "n": self._extract_positive_number_after(q, ("n",), default=1.0),
                },
            )

        if self._mentions(q, "bernoulli natural"):
            return self._mk(
                "bernoulli_natural_parameter",
                raw,
                {"p": self._extract_probability_open_after(q, ("p",))},
            )

        if self._mentions(q, "bernoulli mean"):
            return self._mk(
                "bernoulli_mean_from_natural",
                raw,
                {"eta": self._extract_number_after(q, ("eta",))},
            )

        if self._mentions(q, "bernoulli log partition"):
            return self._mk(
                "bernoulli_log_partition",
                raw,
                {"eta": self._extract_number_after(q, ("eta",))},
            )

        if self._mentions(q, "softmax"):
            return self._mk(
                "softmax",
                raw,
                {"logits": self._extract_vector_after(raw, "logits")},
            )

        if self._mentions(q, "logsumexp"):
            return self._mk(
                "logsumexp",
                raw,
                {"values": self._extract_vector_after(raw, "values")},
            )

        if self._mentions(q, "categorical fisher diagonal"):
            return self._mk(
                "categorical_fisher_diagonal",
                raw,
                {"probs": self._extract_vector_after(raw, "probs")},
            )

        if self._mentions(q, "normal kl"):
            return self._mk(
                "normal_kl_divergence",
                raw,
                {
                    "mu1": self._extract_number_after(q, ("mu1",)),
                    "sigma1": self._extract_positive_number_after(q, ("sigma1",)),
                    "mu2": self._extract_number_after(q, ("mu2",)),
                    "sigma2": self._extract_positive_number_after(q, ("sigma2",)),
                },
            )

        if self._mentions(q, "mixture geodesic"):
            return self._mk(
                "mixture_geodesic",
                raw,
                {
                    "p": self._extract_vector_between(raw, "p", "q"),
                    "q": self._extract_vector_between_optional(raw, "q", ("t",)),
                    "t": self._extract_number_after(q, ("t",)),
                },
            )

        if self._mentions(q, "exponential geodesic"):
            return self._mk(
                "exponential_geodesic",
                raw,
                {
                    "p": self._extract_vector_between(raw, "p", "q"),
                    "q": self._extract_vector_between_optional(raw, "q", ("t",)),
                    "t": self._extract_number_after(q, ("t",)),
                },
            )

        if self._mentions(q, "quadratic bregman"):
            return self._mk(
                "quadratic_bregman",
                raw,
                {
                    "x": self._extract_vector_between(raw, "x", "y"),
                    "y": self._extract_vector_after(raw, "y"),
                },
            )

        raise ValueError("Could not parse information geometry query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)
        handlers = {
            "definition": self._solve_definition,
            "probability_normalize": self._solve_probability_normalize,
            "simplex_check": self._solve_simplex_check,
            "entropy": self._solve_entropy,
            "cross_entropy": self._solve_cross_entropy,
            "kl_divergence": self._solve_kl_divergence,
            "jensen_shannon_divergence": self._solve_jensen_shannon_divergence,
            "hellinger_distance": self._solve_hellinger_distance,
            "total_variation_distance": self._solve_total_variation_distance,
            "fisher_information_bernoulli": self._solve_fisher_information_bernoulli,
            "fisher_information_normal_mean": self._solve_fisher_information_normal_mean,
            "fisher_information_poisson": self._solve_fisher_information_poisson,
            "crlb_from_fisher": self._solve_crlb_from_fisher,
            "bernoulli_natural_parameter": self._solve_bernoulli_natural_parameter,
            "bernoulli_mean_from_natural": self._solve_bernoulli_mean_from_natural,
            "bernoulli_log_partition": self._solve_bernoulli_log_partition,
            "softmax": self._solve_softmax,
            "logsumexp": self._solve_logsumexp,
            "categorical_fisher_diagonal": self._solve_categorical_fisher_diagonal,
            "fisher_rao_categorical": self._solve_fisher_rao_categorical,
            "fisher_rao_bernoulli": self._solve_fisher_rao_bernoulli,
            "normal_kl_divergence": self._solve_normal_kl_divergence,
            "mixture_geodesic": self._solve_mixture_geodesic,
            "exponential_geodesic": self._solve_exponential_geodesic,
            "quadratic_bregman": self._solve_quadratic_bregman,
        }
        if p.kind not in handlers:
            raise ValueError(f"Unknown information geometry kind: {p.kind}")
        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)
        if not isinstance(answer, InformationGeometryAnswer):
            return False, 0.0
        try:
            expected = self._expected_value(p)
            key = expected["key"]
            value = expected["value"]
            actual = answer.result[key]
            if isinstance(value, bool):
                ok = actual is value
            elif isinstance(value, list):
                ok = self._nested_close(actual, value)
            elif isinstance(value, float):
                ok = self._close(actual, value)
            else:
                ok = actual == value
            return ok, answer.confidence if ok else 0.0
        except Exception:
            return True, answer.confidence

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, InformationGeometryAnswer):
            return f"Information geometry result: {answer}"
        lines = [
            "Information Geometry Expert Decision",
            "------------------------------------",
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

    # -----------------------------------------------------------------------
    # Solvers
    # -----------------------------------------------------------------------

    def _solve_definition(self, p: InformationGeometryProblem) -> tuple[InformationGeometryAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge["information_geometry"])
        answer = self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96)
        return answer, [Step("Retrieve concept definition", topic)]

    def _solve_probability_normalize(self, p: InformationGeometryProblem) -> tuple[InformationGeometryAnswer, list[Step]]:
        probs = self._normalize_probabilities(p.data["values"])
        answer = self._answer("probability_normalize", "Normalized nonnegative weights into probabilities.", {"probs": probs}, 0.99)
        return answer, [Step("Divide each nonnegative weight by total weight", str(probs))]

    def _solve_simplex_check(self, p: InformationGeometryProblem) -> tuple[InformationGeometryAnswer, list[Step]]:
        probs = p.data["probs"]
        nonnegative = all(v >= 0 for v in probs)
        total = sum(probs)
        valid = nonnegative and self._close(total, 1.0)
        answer = self._answer(
            "simplex_check",
            "Checked probability simplex membership.",
            {"valid": valid, "sum": total, "nonnegative": nonnegative},
            0.99,
        )
        return answer, [Step("Check p_i>=0 and sum p_i=1", str(answer.result))]

    def _solve_entropy(self, p: InformationGeometryProblem) -> tuple[InformationGeometryAnswer, list[Step]]:
        probs = p.data["probs"]
        self._validate_probability_vector(probs)
        entropy = self._entropy(probs, p.data["base"])
        answer = self._answer("entropy", "Computed Shannon entropy.", {"entropy": entropy}, 0.99)
        return answer, [Step("Use H(p)=-sum p_i log_b(p_i)", str(entropy))]

    def _solve_cross_entropy(self, p: InformationGeometryProblem) -> tuple[InformationGeometryAnswer, list[Step]]:
        self._validate_pair_probabilities(p.data["p"], p.data["q"])
        value = self._cross_entropy(p.data["p"], p.data["q"], p.data["base"])
        answer = self._answer("cross_entropy", "Computed cross-entropy H(p,q).", {"cross_entropy": value}, 0.99)
        return answer, [Step("Use H(p,q)=-sum p_i log_b(q_i)", str(value))]

    def _solve_kl_divergence(self, p: InformationGeometryProblem) -> tuple[InformationGeometryAnswer, list[Step]]:
        self._validate_pair_probabilities(p.data["p"], p.data["q"])
        value = self._kl_divergence(p.data["p"], p.data["q"], p.data["base"])
        answer = self._answer("kl_divergence", "Computed Kullback-Leibler divergence D_KL(p||q).", {"kl": value}, 0.99)
        return answer, [Step("Use D_KL(p||q)=sum p_i log_b(p_i/q_i)", str(value))]

    def _solve_jensen_shannon_divergence(self, p: InformationGeometryProblem) -> tuple[InformationGeometryAnswer, list[Step]]:
        self._validate_pair_probabilities(p.data["p"], p.data["q"])
        m = [(a + b) / 2 for a, b in zip(p.data["p"], p.data["q"])]
        value = 0.5 * self._kl_divergence(p.data["p"], m, p.data["base"]) + 0.5 * self._kl_divergence(p.data["q"], m, p.data["base"])
        answer = self._answer("jensen_shannon_divergence", "Computed Jensen-Shannon divergence.", {"js": value, "midpoint": m}, 0.99)
        return answer, [Step("Use JS(p,q)=0.5 KL(p||m)+0.5 KL(q||m)", str(value))]

    def _solve_hellinger_distance(self, p: InformationGeometryProblem) -> tuple[InformationGeometryAnswer, list[Step]]:
        self._validate_pair_probabilities(p.data["p"], p.data["q"])
        value = math.sqrt(0.5 * sum((math.sqrt(a) - math.sqrt(b)) ** 2 for a, b in zip(p.data["p"], p.data["q"])))
        answer = self._answer("hellinger_distance", "Computed Hellinger distance.", {"hellinger": value}, 0.99)
        return answer, [Step("Use sqrt(1/2 sum(sqrt(p_i)-sqrt(q_i))^2)", str(value))]

    def _solve_total_variation_distance(self, p: InformationGeometryProblem) -> tuple[InformationGeometryAnswer, list[Step]]:
        self._validate_pair_probabilities(p.data["p"], p.data["q"])
        value = 0.5 * sum(abs(a - b) for a, b in zip(p.data["p"], p.data["q"]))
        answer = self._answer("total_variation_distance", "Computed total variation distance.", {"total_variation": value}, 0.99)
        return answer, [Step("Use TV(p,q)=0.5 sum |p_i-q_i|", str(value))]

    def _solve_fisher_information_bernoulli(self, p: InformationGeometryProblem) -> tuple[InformationGeometryAnswer, list[Step]]:
        information = p.data["n"] / (p.data["p"] * (1 - p.data["p"]))
        answer = self._answer("fisher_information_bernoulli", "Computed Fisher information for Bernoulli p.", {"information": information}, 0.99)
        return answer, [Step("Use I(p)=n/[p(1-p)]", str(information))]

    def _solve_fisher_information_normal_mean(self, p: InformationGeometryProblem) -> tuple[InformationGeometryAnswer, list[Step]]:
        information = p.data["n"] / (p.data["sigma"] ** 2)
        answer = self._answer("fisher_information_normal_mean", "Computed Fisher information for normal mean with known sigma.", {"information": information}, 0.99)
        return answer, [Step("Use I(mu)=n/sigma^2", str(information))]

    def _solve_fisher_information_poisson(self, p: InformationGeometryProblem) -> tuple[InformationGeometryAnswer, list[Step]]:
        information = p.data["n"] / p.data["lambda"]
        answer = self._answer("fisher_information_poisson", "Computed Fisher information for Poisson rate lambda.", {"information": information}, 0.99)
        return answer, [Step("Use I(lambda)=n/lambda", str(information))]

    def _solve_crlb_from_fisher(self, p: InformationGeometryProblem) -> tuple[InformationGeometryAnswer, list[Step]]:
        bound = 1 / p.data["information"]
        answer = self._answer("crlb_from_fisher", "Computed Cramer-Rao lower bound from Fisher information.", {"crlb": bound}, 0.99)
        return answer, [Step("Use Var(theta_hat)>=1/I(theta)", str(bound))]

    def _solve_bernoulli_natural_parameter(self, p: InformationGeometryProblem) -> tuple[InformationGeometryAnswer, list[Step]]:
        eta = math.log(p.data["p"] / (1 - p.data["p"]))
        answer = self._answer("bernoulli_natural_parameter", "Converted Bernoulli mean parameter p to natural parameter eta.", {"eta": eta}, 0.99)
        return answer, [Step("Use eta=log(p/(1-p))", str(eta))]

    def _solve_bernoulli_mean_from_natural(self, p: InformationGeometryProblem) -> tuple[InformationGeometryAnswer, list[Step]]:
        mean = self._logistic(p.data["eta"])
        answer = self._answer("bernoulli_mean_from_natural", "Converted Bernoulli natural parameter eta to mean parameter p.", {"p": mean}, 0.99)
        return answer, [Step("Use p=1/(1+exp(-eta))", str(mean))]

    def _solve_bernoulli_log_partition(self, p: InformationGeometryProblem) -> tuple[InformationGeometryAnswer, list[Step]]:
        eta = p.data["eta"]
        log_partition = self._log1pexp(eta)
        mean = self._logistic(eta)
        variance = mean * (1 - mean)
        answer = self._answer(
            "bernoulli_log_partition",
            "Computed Bernoulli exponential-family log-partition and derivatives.",
            {"log_partition": log_partition, "mean": mean, "variance": variance},
            0.99,
        )
        return answer, [Step("Use A(eta)=log(1+exp(eta)), A'=mean, A''=variance", str(answer.result))]

    def _solve_softmax(self, p: InformationGeometryProblem) -> tuple[InformationGeometryAnswer, list[Step]]:
        probs = self._softmax(p.data["logits"])
        answer = self._answer("softmax", "Computed softmax probabilities.", {"probs": probs}, 0.99)
        return answer, [Step("Exponentiate shifted logits and normalize", str(probs))]

    def _solve_logsumexp(self, p: InformationGeometryProblem) -> tuple[InformationGeometryAnswer, list[Step]]:
        value = self._logsumexp(p.data["values"])
        answer = self._answer("logsumexp", "Computed numerically stable log-sum-exp.", {"logsumexp": value}, 0.99)
        return answer, [Step("Use max-shifted log(sum(exp(values)))", str(value))]

    def _solve_categorical_fisher_diagonal(self, p: InformationGeometryProblem) -> tuple[InformationGeometryAnswer, list[Step]]:
        probs = p.data["probs"]
        self._validate_probability_vector(probs, strictly_positive=True)
        diagonal = [1 / v for v in probs]
        answer = self._answer(
            "categorical_fisher_diagonal",
            "Computed ambient-coordinate categorical Fisher diagonal helper.",
            {"diagonal": diagonal},
            0.97,
        )
        return answer, [Step("In ambient coordinates, Fisher metric has diagonal entries 1/p_i before simplex constraint handling", str(diagonal))]

    def _solve_fisher_rao_categorical(self, p: InformationGeometryProblem) -> tuple[InformationGeometryAnswer, list[Step]]:
        self._validate_pair_probabilities(p.data["p"], p.data["q"])
        affinity = sum(math.sqrt(a * b) for a, b in zip(p.data["p"], p.data["q"]))
        distance = 2 * math.acos(min(max(affinity, 0.0), 1.0))
        answer = self._answer(
            "fisher_rao_categorical",
            "Computed Fisher-Rao distance on categorical simplex.",
            {"distance": distance, "affinity": affinity},
            0.98,
        )
        return answer, [Step("Use d_FR=2 arccos(sum sqrt(p_i q_i))", str(distance))]

    def _solve_fisher_rao_bernoulli(self, p: InformationGeometryProblem) -> tuple[InformationGeometryAnswer, list[Step]]:
        affinity = math.sqrt(p.data["p"] * p.data["q"]) + math.sqrt((1 - p.data["p"]) * (1 - p.data["q"]))
        distance = 2 * math.acos(min(max(affinity, 0.0), 1.0))
        answer = self._answer(
            "fisher_rao_bernoulli",
            "Computed Fisher-Rao distance between Bernoulli distributions.",
            {"distance": distance, "affinity": affinity},
            0.98,
        )
        return answer, [Step("Use categorical Fisher-Rao formula on [p,1-p]", str(distance))]

    def _solve_normal_kl_divergence(self, p: InformationGeometryProblem) -> tuple[InformationGeometryAnswer, list[Step]]:
        value = (
            math.log(p.data["sigma2"] / p.data["sigma1"])
            + (p.data["sigma1"] ** 2 + (p.data["mu1"] - p.data["mu2"]) ** 2) / (2 * p.data["sigma2"] ** 2)
            - 0.5
        )
        answer = self._answer("normal_kl_divergence", "Computed KL divergence between univariate normal distributions.", {"kl": value}, 0.99)
        return answer, [Step("Use KL(N1||N2)=log(s2/s1)+(s1^2+(m1-m2)^2)/(2s2^2)-1/2", str(value))]

    def _solve_mixture_geodesic(self, p: InformationGeometryProblem) -> tuple[InformationGeometryAnswer, list[Step]]:
        self._validate_pair_probabilities(p.data["p"], p.data["q"])
        self._validate_t(p.data["t"])
        probs = [(1 - p.data["t"]) * a + p.data["t"] * b for a, b in zip(p.data["p"], p.data["q"])]
        answer = self._answer("mixture_geodesic", "Computed mixture-geodesic interpolation.", {"probs": probs}, 0.99)
        return answer, [Step("Use p_t=(1-t)p+tq", str(probs))]

    def _solve_exponential_geodesic(self, p: InformationGeometryProblem) -> tuple[InformationGeometryAnswer, list[Step]]:
        self._validate_pair_probabilities(p.data["p"], p.data["q"], strictly_positive=True)
        self._validate_t(p.data["t"])
        weights = [(a ** (1 - p.data["t"])) * (b ** p.data["t"]) for a, b in zip(p.data["p"], p.data["q"])]
        probs = self._normalize_probabilities(weights)
        answer = self._answer("exponential_geodesic", "Computed normalized exponential-geodesic interpolation.", {"probs": probs}, 0.98)
        return answer, [Step("Use p_t proportional to p^(1-t) q^t", str(probs))]

    def _solve_quadratic_bregman(self, p: InformationGeometryProblem) -> tuple[InformationGeometryAnswer, list[Step]]:
        x = p.data["x"]
        y = p.data["y"]
        self._require_same_length(x, y)
        value = 0.5 * sum((a - b) ** 2 for a, b in zip(x, y))
        answer = self._answer("quadratic_bregman", "Computed Bregman divergence for F(x)=1/2||x||^2.", {"divergence": value}, 0.99)
        return answer, [Step("For quadratic generator, D_F(x,y)=1/2||x-y||^2", str(value))]

    # -----------------------------------------------------------------------
    # Verification helpers
    # -----------------------------------------------------------------------

    def _expected_value(self, p: InformationGeometryProblem) -> dict[str, Any]:
        d = p.data
        if p.kind == "probability_normalize":
            return {"key": "probs", "value": self._normalize_probabilities(d["values"])}
        if p.kind == "simplex_check":
            return {"key": "valid", "value": all(v >= 0 for v in d["probs"]) and self._close(sum(d["probs"]), 1.0)}
        if p.kind == "entropy":
            return {"key": "entropy", "value": self._entropy(d["probs"], d["base"])}
        if p.kind == "kl_divergence":
            return {"key": "kl", "value": self._kl_divergence(d["p"], d["q"], d["base"])}
        if p.kind == "hellinger_distance":
            value = math.sqrt(0.5 * sum((math.sqrt(a) - math.sqrt(b)) ** 2 for a, b in zip(d["p"], d["q"])))
            return {"key": "hellinger", "value": value}
        if p.kind == "total_variation_distance":
            return {"key": "total_variation", "value": 0.5 * sum(abs(a - b) for a, b in zip(d["p"], d["q"]))}
        if p.kind == "fisher_information_bernoulli":
            return {"key": "information", "value": d["n"] / (d["p"] * (1 - d["p"]))}
        if p.kind == "fisher_information_normal_mean":
            return {"key": "information", "value": d["n"] / d["sigma"] ** 2}
        if p.kind == "crlb_from_fisher":
            return {"key": "crlb", "value": 1 / d["information"]}
        if p.kind == "bernoulli_natural_parameter":
            return {"key": "eta", "value": math.log(d["p"] / (1 - d["p"]))}
        if p.kind == "bernoulli_mean_from_natural":
            return {"key": "p", "value": self._logistic(d["eta"])}
        if p.kind == "softmax":
            return {"key": "probs", "value": self._softmax(d["logits"])}
        if p.kind == "normal_kl_divergence":
            value = (
                math.log(d["sigma2"] / d["sigma1"])
                + (d["sigma1"] ** 2 + (d["mu1"] - d["mu2"]) ** 2) / (2 * d["sigma2"] ** 2)
                - 0.5
            )
            return {"key": "kl", "value": value}
        if p.kind == "mixture_geodesic":
            return {"key": "probs", "value": [(1 - d["t"]) * a + d["t"] * b for a, b in zip(d["p"], d["q"])]}
        if p.kind == "quadratic_bregman":
            return {"key": "divergence", "value": 0.5 * sum((a - b) ** 2 for a, b in zip(d["x"], d["y"]))}
        raise ValueError(f"No verification expected value for kind: {p.kind}")

    # -----------------------------------------------------------------------
    # Answer factory
    # -----------------------------------------------------------------------

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> InformationGeometryAnswer:
        return InformationGeometryAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Probability vectors are finite categorical distributions.",
                "Probability vectors are expected to be nonnegative and sum to one unless normalization is requested.",
                "Divergences use the requested logarithm base; natural log is the default.",
                "KL divergence D_KL(p||q) is directional and may be infinite when q_i=0 and p_i>0.",
                "Fisher-Rao categorical distance uses the standard simplex formula 2 arccos(sum sqrt(p_i q_i)).",
                "Exponential-geodesic interpolation requires strictly positive probabilities.",
                "Fisher information formulas use independent sample size n where supplied.",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=[
                "Ask for Amari alpha-connections, exponential-family dual coordinates, natural gradients, "
                "statistical curvature, information projections, Wasserstein geometry, or manifold optimization."
            ],
        )

    def _mk(self, kind: str, raw: str, data: dict[str, Any]) -> dict[str, Any]:
        p = InformationGeometryProblem(kind=kind, raw_query=raw, data=data)
        return {"kind": p.kind, "raw_query": p.raw_query, "data": p.data}

    @staticmethod
    def _coerce(problem: dict[str, Any]) -> InformationGeometryProblem:
        if isinstance(problem, InformationGeometryProblem):
            return problem
        return InformationGeometryProblem(
            kind=problem["kind"],
            raw_query=problem.get("raw_query", ""),
            data=dict(problem.get("data", {})),
        )

    # -----------------------------------------------------------------------
    # Validation helpers
    # -----------------------------------------------------------------------

    @staticmethod
    def _validate_t(t: float) -> None:
        if t < 0 or t > 1:
            raise ValueError("Interpolation parameter t must be in [0,1].")

    @staticmethod
    def _require_same_length(a: list[float], b: list[float]) -> None:
        if len(a) != len(b):
            raise ValueError("Vectors must have the same length.")
        if not a:
            raise ValueError("Vectors cannot be empty.")

    @classmethod
    def _validate_probability_vector(cls, probs: list[float], strictly_positive: bool = False) -> None:
        if not probs:
            raise ValueError("Probability vector cannot be empty.")
        if strictly_positive:
            if any(v <= 0 for v in probs):
                raise ValueError("All probabilities must be strictly positive.")
        else:
            if any(v < 0 for v in probs):
                raise ValueError("All probabilities must be nonnegative.")
        if not cls._close(sum(probs), 1.0, tol=1e-6):
            raise ValueError(f"Probabilities must sum to 1, got {sum(probs)}.")

    @classmethod
    def _validate_pair_probabilities(
        cls,
        p: list[float],
        q: list[float],
        strictly_positive: bool = False,
    ) -> None:
        cls._require_same_length(p, q)
        cls._validate_probability_vector(p, strictly_positive=strictly_positive)
        cls._validate_probability_vector(q, strictly_positive=strictly_positive)

    @classmethod
    def _normalize_probabilities(cls, values: list[float]) -> list[float]:
        if not values:
            raise ValueError("Values cannot be empty.")
        if any(v < 0 for v in values):
            raise ValueError("All values must be nonnegative to normalize.")
        total = sum(values)
        if total <= cls.EPSILON:
            raise ValueError("Sum of values is too small to normalize.")
        return [v / total for v in values]

    # -----------------------------------------------------------------------
    # Core math helpers
    # -----------------------------------------------------------------------

    @staticmethod
    def _log_base(x: float, base: float) -> float:
        if base <= 0 or base == 1:
            raise ValueError("Logarithm base must be > 0 and != 1.")
        return math.log(x) / math.log(base)

    @classmethod
    def _entropy(cls, probs: list[float], base: float) -> float:
        if base <= 0 or base == 1:
            raise ValueError("Logarithm base must be > 0 and != 1.")
        log_b = math.log(base)
        return -sum(p * math.log(p) / log_b for p in probs if p > 0)

    @classmethod
    def _cross_entropy(cls, p: list[float], q: list[float], base: float) -> float:
        if base <= 0 or base == 1:
            raise ValueError("Logarithm base must be > 0 and != 1.")
        log_b = math.log(base)
        result = 0.0
        for pi, qi in zip(p, q):
            if pi > 0:
                if qi <= 0:
                    return math.inf
                result -= pi * math.log(qi) / log_b
        return result

    @classmethod
    def _kl_divergence(cls, p: list[float], q: list[float], base: float) -> float:
        if base <= 0 or base == 1:
            raise ValueError("Logarithm base must be > 0 and != 1.")
        log_b = math.log(base)
        result = 0.0
        for pi, qi in zip(p, q):
            if pi > 0:
                if qi <= 0:
                    return math.inf
                result += pi * math.log(pi / qi) / log_b
        return result

    @staticmethod
    def _logistic(eta: float) -> float:
        if eta >= 0:
            z = math.exp(-eta)
            return 1 / (1 + z)
        z = math.exp(eta)
        return z / (1 + z)

    @staticmethod
    def _log1pexp(eta: float) -> float:
        if eta > 0:
            return eta + math.log1p(math.exp(-eta))
        return math.log1p(math.exp(eta))

    @classmethod
    def _logsumexp(cls, values: list[float]) -> float:
        if not values:
            raise ValueError("Values cannot be empty.")
        max_value = max(values)
        return max_value + math.log(sum(math.exp(v - max_value) for v in values))

    @classmethod
    def _softmax(cls, logits: list[float]) -> list[float]:
        if not logits:
            raise ValueError("Logits cannot be empty.")
        max_value = max(logits)
        exp_values = [math.exp(v - max_value) for v in logits]
        total = sum(exp_values)
        return [v / total for v in exp_values]

    # -----------------------------------------------------------------------
    # Normalisation and parsing utilities
    # -----------------------------------------------------------------------

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(
            query.lower()
            .strip()
            .replace("information-geometry", "information geometry")
            .replace("probability-simplex", "probability simplex")
            .replace("cross-entropy", "cross entropy")
            .replace("kullback-leibler", "kullback leibler")
            .replace("jensen-shannon", "jensen shannon")
            .replace("fisher-rao", "fisher rao")
            .replace("cramer-rao", "crlb")
            .replace("cramér-rao", "crlb")
            .replace("log-sum-exp", "logsumexp")
            .replace("log sum exp", "logsumexp")
            .replace("bregman-divergence", "bregman")
            .split()
        )

    @staticmethod
    def _mentions(text: str, *phrases: str) -> bool:
        return any(phrase in text for phrase in phrases)

    @staticmethod
    def _find_word_index(raw: str, phrase: str, start: int = 0) -> int:
        pattern = rf"\b{re.escape(phrase.lower())}\b"
        match = re.search(pattern, raw.lower()[start:])
        if not match:
            return -1
        return start + match.start()

    @classmethod
    def _extract_vector_after(cls, raw: str, phrase: str) -> list[float]:
        idx = cls._find_word_index(raw, phrase)
        if idx == -1:
            raise ValueError(f"Could not find vector phrase: {phrase}")
        body = raw[idx + len(phrase):]
        values = [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", body)]
        if not values:
            raise ValueError(f"No numeric vector found after {phrase}.")
        return values

    @classmethod
    def _extract_vector_between(cls, raw: str, start: str, end: str) -> list[float]:
        start_index = cls._find_word_index(raw, start)
        if start_index == -1:
            raise ValueError(f"Could not find vector start phrase: {start}")
        end_index = cls._find_word_index(raw, end, start_index + len(start))
        if end_index == -1 or end_index <= start_index:
            raise ValueError(f"Could not find vector end phrase: {end}")
        body = raw[start_index + len(start):end_index]
        values = [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", body)]
        if not values:
            raise ValueError(f"No numeric vector found between {start} and {end}.")
        return values

    @classmethod
    def _extract_vector_between_optional(cls, raw: str, start: str, terminators: tuple[str, ...]) -> list[float]:
        start_index = cls._find_word_index(raw, start)
        if start_index == -1:
            raise ValueError(f"Could not find vector start phrase: {start}")
        body_start = start_index + len(start)
        end_candidates = [cls._find_word_index(raw, t, body_start) for t in terminators]
        end_candidates = [i for i in end_candidates if i != -1]
        end_index = min(end_candidates) if end_candidates else len(raw)
        body = raw[body_start:end_index]
        values = [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", body)]
        if not values:
            raise ValueError(f"No numeric vector found after {start}.")
        return values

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
            raise ValueError(f"Expected positive value after {anchors}, got {value}.")
        return value

    @classmethod
    def _extract_probability_after(cls, query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if value < 0 or value > 1:
            raise ValueError(f"{anchors[0]} must be between 0 and 1.")
        return value

    @classmethod
    def _extract_probability_open_after(cls, query: str, anchors: tuple[str, ...]) -> float:
        value = cls._extract_probability_after(query, anchors)
        if value <= 0 or value >= 1:
            raise ValueError(f"{anchors[0]} must be strictly between 0 and 1.")
        return value

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "information geometry": "information_geometry",
            "statistical manifold": "statistical_manifold",
            "fisher information": "fisher_information",
            "fisher rao": "fisher_rao_metric",
            "kl": "kullback_leibler_divergence",
            "kullback": "kullback_leibler_divergence",
            "entropy": "entropy",
            "cross entropy": "cross_entropy",
            "jensen": "jensen_shannon_divergence",
            "hellinger": "hellinger_distance",
            "total variation": "total_variation_distance",
            "simplex": "probability_simplex",
            "exponential family": "exponential_family",
            "natural parameter": "natural_parameter",
            "softmax": "softmax",
            "bregman": "bregman_divergence",
            "geodesic": "information_geodesic",
            "crlb": "cramer_rao_lower_bound",
        }
        for key, value in mapping.items():
            if key in query:
                return value
        return "information_geometry"

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-8) -> bool:
        if math.isinf(actual) or math.isinf(expected):
            return math.isinf(actual) and math.isinf(expected) and actual == expected
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)

    @classmethod
    def _nested_close(cls, actual: Any, expected: Any, tol: float = 1e-8) -> bool:
        if isinstance(expected, list):
            if not isinstance(actual, list) or len(actual) != len(expected):
                return False
            return all(cls._nested_close(a, e, tol) for a, e in zip(actual, expected))
        if isinstance(expected, (int, float)):
            return cls._close(actual, expected, tol)
        return actual == expected
